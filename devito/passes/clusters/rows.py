from itertools import groupby
from operator import attrgetter, itemgetter

import sympy

from devito.data import RIGHT
from devito.finite_differences import IndexDerivative
from devito.symbolics import retrieve_indexed, xreplace_indices
from devito.tools import filter_ordered, timed_pass
from devito.types import RowsDimension
from devito.types.dimension import RankOffset, StencilDimension, SubDimension

__all__ = ['split_constant_rows', 'split_rows']


@timed_pass()
def split_rows(clusters, sregistry=None, **kwargs):
    """
    Split the Clusters with weights by row (see `RowWeights`) into one Cluster per
    range of rows of the same weights, these then being constants.

        for z = z_m ... z_M              for z0 = z_m ... MIN(z_M, 2 - io_z)
          u[z] = w0[z]*v[z] + ...  -->     u[z0] = -1.5*v[z0] + 2*v[z0 + 1] + ...
                                          for z1 = MAX(z_m, 3 - io_z) ... z_M
                                            u[z1] = 0.5*v[z1 + 1] - 0.5*v[z1 - 1]

    The rows are global, counted from the first point with `io_z` the offset of the
    MPI rank from it, or back from the last with `ie_z` that from the last, so a
    rank runs the rows of each range it holds, halo included. The weights of zero
    drop out of the constants. With weights by row along several Dimensions, the
    Clusters are split along each in turn; along a blocked Dimension, the loop
    within the blocks is.

    This takes place once the temporaries of the nested derivatives exist, so that
    the rows of a range read those of the other ranges, rather than computing them
    over again.

    Parameters
    ----------
    clusters : tuple of Clusters
        Input Clusters, subject of the pass.
    sregistry : SymbolRegistry
        The symbol registry, to name the Dimensions of the ranges.
    """
    splitter = _Splitter(_weight_rows, sregistry, strict=True)
    return [i for c in clusters for i in splitter.split(c)]


@timed_pass()
def split_constant_rows(clusters, sregistry=None, **kwargs):
    """
    Split the Clusters reading Functions that are constants from a row on, as their
    Grid tells (see `Grid.constant_rows`), e.g. the metric terms of a CurvilinearGrid
    below its curved rows, into a Cluster over the rows before and one over the rows
    from where they read only the constants, which they then read instead.

    This takes place before the temporaries of the derivatives are made, so that
    those of the rows of the constants read the constants too.

    Parameters
    ----------
    clusters : tuple of Clusters
        Input Clusters, subject of the pass.
    sregistry : SymbolRegistry
        The symbol registry, to name the Dimensions of the ranges.
    """
    splitter = _Splitter(_ConstantReads(), sregistry, strict=False)
    return [i for c in clusters for i in splitter.split(c)]


def _weight_rows(cluster):
    """The rows of each `RowWeight` `cluster` reads."""
    return {i: _WeightRows(i) for i in retrieve_indexed(cluster.exprs)
            if i.function.is_RowWeight}


class _ConstantReads:

    """The rows of each Function a Cluster reads that is a constant from a row on."""

    def __init__(self):
        self._constants = {}

    def __call__(self, cluster):
        reads = {}
        for i in retrieve_indexed(cluster.exprs):
            f = i.function
            if f not in self._constants:
                grid = getattr(f, 'grid', None)
                self._constants[f] = None if grid is None else grid.constant_rows(f)
            if self._constants[f] is not None:
                reads[i] = _ConstantRows(i, *self._constants[f])
        return reads


class _WeightRows:

    """The rows of a `RowWeight` read by `indexed`."""

    def __init__(self, indexed):
        self._indexed = indexed
        self._dim = indexed.function.dimensions[0]

    @property
    def root(self):
        return self._dim.root

    @property
    def nrows(self):
        """The number of rows of the tables from the first point and the last."""
        weights = self._indexed.function.weights
        return len(weights.start), len(weights.end)

    def check(self, size):
        """Raise if the tables overlap along a Dimension of `size` points."""
        if sum(self.nrows) > size:
            raise ValueError(f"The `start` and `end` weights of "
                             f"{self._indexed.function.weights} overlap along "
                             f"{self.root}, of {size} points")

    def offsets(self, dim):
        """The rows `indexed` reads, as offsets from the point of `dim`."""
        offsets = _offsets(self._indexed, self._dim, dim)
        if offsets is None or len(offsets) > 1:
            raise NotImplementedError(f"Weights by row read at {self._indexed}, not "
                                      f"at a row of {dim}")
        return offsets

    def value(self, row, size):
        """
        The weight at `row`, a global point along a Dimension of `size` points,
        from whichever table holds it, with the digits of a float64.
        """
        function = self._indexed.function
        back = size - 1 - row
        if back < 0 or back < len(function.weights.end):
            return sympy.Float(function.value(back, True), 17)
        return sympy.Float(function.value(row), 17)


class _ConstantRows:

    """The rows of a Function, a constant from row `first` of `dim` on."""

    def __init__(self, indexed, dim, first, value):
        self._indexed = indexed
        self._dim = dim
        self._first = first
        self._value = value

    @property
    def root(self):
        return self._dim.root

    @property
    def nrows(self):
        """The number of rows before the constant, from the first point and the last."""
        return self._first, 0

    def check(self, size):
        """Nothing to check: the rows before the constant are any."""

    def offsets(self, dim):
        """The rows `indexed` reads, as offsets from the point of `dim`, or None."""
        return _offsets(self._indexed, self._dim, dim)

    def value(self, row, size):
        """The value at `row`, a global point, or None before the constant."""
        return self._value if row >= self._first else None


class _Splitter:

    """
    Split Clusters over the ranges of their rows of the same values of the reads
    `collect` gives. If not `strict`, a Cluster stays as is along a Dimension it
    can't be split along.
    """

    def __init__(self, collect, sregistry, strict):
        self._collect = collect
        self._sregistry = sregistry
        self._strict = strict
        self._cache = {}
        self._ends = {}

    def split(self, cluster, done=()):
        """`cluster` over each range of its rows, along each root but those `done`."""
        reads = {i: r for i, r in self._collect(cluster).items() if r.root not in done}
        if not reads:
            return [cluster]

        # The outermost Dimension first, the next ones in the Clusters it gives
        roots = filter_ordered(r.root for r in reads.values())
        ispace = [i.dim.root for i in cluster.ispace]
        missing = [r for r in roots if r not in ispace]
        if missing:
            if not self._strict:
                return [cluster]
            raise NotImplementedError(f"Rows along {missing}, which {cluster} does "
                                      "not iterate over")
        root = min(roots, key=ispace.index)
        reads = {i: r for i, r in reads.items() if r.root is root}

        return [i for c in self._split(cluster, root, reads)
                for i in self.split(c, done + (root,))]

    def _end(self, root):
        """The offset of the rank from the last point of `root`, one per Operator."""
        if root not in self._ends:
            self._ends[root] = RankOffset(name=f'ie_{root.name}', side=RIGHT, root=root)
        return self._ends[root]

    def _split(self, cluster, root, reads):
        """`cluster` over each range of its rows along `root` of the same values."""
        # Blocked, the loop within the blocks, the one the reads are at
        interval = [i for i in cluster.ispace if i.dim.root is root][-1]
        dim = interval.dim
        if dim in cluster.guards:
            if not self._strict:
                return [cluster]
            raise NotImplementedError(f"Rows along {dim}, guarded in {cluster}")

        # The rows each read is at, from the point of the iteration
        offsets = {i: r.offsets(dim) for i, r in reads.items()}
        if any(o is None for o in offsets.values()):
            return [cluster]

        grid = next(iter(reads)).function.grid
        size = grid.shape[grid.dimensions.index(root)]
        for r in reads.values():
            r.check(size)

        # The ranges of rows of the same values, from the first point and back from
        # the last, the interior between them. When those of the edges meet, as they
        # reach the rows around the tables, those along the whole Dimension instead
        reach = max(abs(o) for v in offsets.values() for o in v) + 1
        nstart, nend = (max(r.nrows[from_end] for r in reads.values())
                        for from_end in (False, True))
        if nstart + nend + 2*reach <= size:
            head = _edge(reads, offsets, reach, nstart, size, False)
            tail = _edge(reads, offsets, reach, nend, size, True)
            interior = _Range(head[-1].low, tail[-1].high, head[-1].row, False)
            ranges = head[:-1] + [interior] + tail[-2::-1]
        else:
            ranges = _edge(reads, offsets, reach, size, size, False)

        # Those the iteration may reach, if its bounds are known
        bounds = _global_bounds(_unblocked(dim), size)
        if bounds is not None:
            first, last = bounds[0] + interval.lower, bounds[1] + interval.upper
            ranges = [r for r in ranges if r.reaches(first, last, size)]
        if not ranges:
            raise NotImplementedError(f"Rows along {dim}, of no rows in {cluster}")

        origin = grid.origin_isymbols[root]
        end = self._end(root)
        processed = []
        for n, r in enumerate(ranges):
            subs = {i: v for i, v in r.values(reads, offsets, size).items()
                    if v is not None}
            exprs = [_substituted(e, subs) for e in cluster.exprs]
            if len(ranges) == 1:
                processed.append(cluster.rebuild(exprs=exprs))
                continue

            # The range, open at the ends of the iteration
            low = None if n == 0 or r.low is None else _local(r.low, root, origin, end)
            high = None if n == len(ranges) - 1 or r.high is None else \
                _local(r.high, root, origin, end)
            key = (dim, interval.lower, interval.upper, low, high)
            if key not in self._cache:
                low = dim.symbolic_min if low is None else \
                    sympy.Max(dim.symbolic_min, low - interval.lower)
                high = _high(dim) if high is None else \
                    sympy.Min(_high(dim), high - interval.upper)
                name = self._sregistry.make_name(prefix=f'{dim.name}_r')
                self._cache[key] = RowsDimension(name=name, symbolic_min=low,
                                                 symbolic_max=high,
                                                 symbolic_size=high - low + 1,
                                                 parent=dim)
            rdim = self._cache[key]

            # Only the indices: the temporaries keep their Dimensions
            exprs = xreplace_indices(exprs, {dim: rdim})
            ispace = cluster.ispace.switch(dim, rdim)
            properties = cluster.properties.drop(dim)
            properties = properties.add(rdim, cluster.properties.get(dim, ()))
            processed.append(cluster.rebuild(exprs=exprs, ispace=ispace,
                                             properties=properties))
        return processed


class _Range:

    """
    A range of rows of the same values, those at `row`. Its `low` and `high` ends
    are each a row and whether it is counted back from the last point, or None for
    an open end; `row` is counted back from the last point if `from_end`.
    """

    def __init__(self, low, high, row, from_end):
        self._low = low
        self._high = high
        self._row = row
        self._from_end = from_end

    @property
    def low(self):
        return self._low

    @property
    def high(self):
        return self._high

    @property
    def row(self):
        return self._row

    def values(self, reads, offsets, size):
        """
        The value each of `reads` takes over the range, the same at all of its
        `offsets`, or None if it varies, along a Dimension of `size` points.
        """
        row = _global((self._row, self._from_end), size)
        return dict(zip(reads, _values_at(reads, offsets, row, size), strict=True))

    def reaches(self, first, last, size):
        """True if the range has a global point within `first` and `last`."""
        low, high = (None if b is None else _global(b, size)
                     for b in (self._low, self._high))
        return (high is None or high >= first) and (low is None or low <= last)


def _global(bound, size):
    """The global point of `bound`, a row and whether counted from the last point."""
    row, from_end = bound
    return size - 1 - row if from_end else row


def _local(bound, root, origin, end):
    """
    The local point of `bound`, with `origin` and `end` the offsets of the rank. The
    rows are those of the grid, whatever the bounds of the iteration.
    """
    row, from_end = bound
    return root.symbolic_size - 1 + end - row if from_end else row - origin


def _edge(reads, offsets, reach, nrows, size, from_end):
    """
    The ranges of rows of the same values over the `nrows` from the first point,
    or back from the last if `from_end`, and the rows around them they reach, in
    order away from it, the last reaching into the interior.
    """
    keyed = [(_values_at(reads, offsets, _global((row, from_end), size), size), row)
             for row in range(-reach, nrows + reach)]
    groups = [[row for _, row in g] for _, g in groupby(keyed, key=itemgetter(0))]
    ranges = []
    for n, g in enumerate(groups):
        near = None if n == 0 else (g[0], from_end)
        far = None if n == len(groups) - 1 else (g[-1], from_end)
        # From the last point, the far end is the low one
        low, high = (far, near) if from_end else (near, far)
        ranges.append(_Range(low, high, g[0], from_end))
    return ranges


def _values_at(reads, offsets, row, size):
    """
    The value each of `reads` takes at `row`, a global point, the same at all of
    its `offsets` from it, or all None if any of them varies.
    """
    values = []
    for i, r in reads.items():
        at = {r.value(row + o, size) for o in offsets[i]}
        values.append(at.pop() if len(at) == 1 else None)
    if None in values:
        return (None,)*len(values)
    return tuple(values)


def _substituted(expr, subs):
    """
    `expr` with `subs`, each derivative that is not expanded, of an argument then
    the same at all its points, e.g. a constant, as that argument times the sum of
    its weights.
    """
    mapper = dict(subs)
    for i in sorted(expr.find(IndexDerivative), key=attrgetter('depth')):
        base = i.base.xreplace(mapper)
        if not set(i.dimensions) & base.free_symbols:
            mapper[i] = base*sum(i.weights.function.weights)
    return expr.xreplace(mapper)


def _offsets(indexed, along, dim):
    """
    The rows `indexed` reads along `along`, as offsets from the point of `dim`,
    over the points of its stencil if any, e.g. of a derivative not expanded; None
    if not at rows of `dim`.
    """
    function = indexed.function
    position = function.dimensions.index(along)
    offset = indexed.indices[position].subs(dim, 0) - function._size_halo[along].left
    stencils = [d for d in offset.free_symbols if isinstance(d, StencilDimension)]
    if len(stencils) > 1 or not offset.subs({d: 0 for d in stencils}).is_Integer:
        return None
    if not stencils:
        return (int(offset),)
    d, = stencils
    return tuple(sorted({int(offset.subs(d, i)) for i in d.range}))


def _unblocked(dim):
    """The Dimension `dim` is a block of, if a block Dimension, else `dim`."""
    while dim.is_Block:
        dim = dim.parent
    return dim


def _high(dim):
    """
    The last point of `dim`, within that of the Dimension it is a block of, which
    the blocks of the ranges do not otherwise get.
    """
    if not dim.is_Block:
        return dim.symbolic_max
    return sympy.Min(dim.symbolic_max, _unblocked(dim).symbolic_max)


def _global_bounds(dim, size):
    """
    The first and last global points of `dim`, of `size` points at the root, or
    None if only known at runtime.
    """
    if not dim.is_Derived:
        return 0, size - 1
    if not isinstance(dim, SubDimension):
        return None
    bounds = _global_bounds(dim.parent, size)
    if bounds is None:
        return None
    first, last = bounds
    ltkn, rtkn = (t.value for t in dim.thickness)
    if rtkn is None:
        return first, first + ltkn - 1
    if ltkn is None:
        return last - rtkn + 1, last
    return first + ltkn, last - rtkn
