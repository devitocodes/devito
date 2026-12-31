from itertools import groupby
from operator import itemgetter

import sympy

from devito.data import RIGHT
from devito.symbolics import retrieve_indexed, xreplace_indices
from devito.tools import filter_ordered, timed_pass
from devito.types import RowsDimension
from devito.types.dimension import RankOffset, SubDimension

__all__ = ['split_rows']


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
    cache = {}
    ends = {}
    processed = []
    for c in clusters:
        processed.extend(_split_all(c, sregistry, cache, ends))
    return processed


def _split_all(cluster, sregistry, cache, ends):
    """`cluster` over each range of its rows of the same weights, along each root."""
    reads = {i for i in retrieve_indexed(cluster.exprs) if i.function.is_RowWeight}
    if not reads:
        return [cluster]

    # The outermost Dimension first, the next ones in the Clusters it gives
    roots = filter_ordered(i.function.dimensions[0].root for i in reads)
    ispace = [i.dim.root for i in cluster.ispace]
    missing = [r for r in roots if r not in ispace]
    if missing:
        raise NotImplementedError(f"Weights by row along {missing}, which {cluster} "
                                  "does not iterate over")
    root = min(roots, key=ispace.index)
    reads = {i for i in reads if i.function.dimensions[0].root is root}

    return [i for c in _split(cluster, root, reads, sregistry, cache, ends)
            for i in _split_all(c, sregistry, cache, ends)]


def _split(cluster, root, reads, sregistry, cache, ends):
    """`cluster` over each range of its rows along `root` of the same weights."""
    # Blocked, the loop within the blocks, the one the weights are read at
    interval = [i for i in cluster.ispace if i.dim.root is root][-1]
    dim = interval.dim
    if dim in cluster.guards:
        raise NotImplementedError(f"Weights by row along {dim}, guarded in {cluster}")

    # The row each weight is read at, from the point of the iteration
    offsets = {i: _offset(i, dim) for i in reads}

    # The tables, which must not overlap
    grid = next(iter(reads)).function.grid
    size = grid.shape[grid.dimensions.index(root)]
    for weights in {i.function.weights for i in reads}:
        if len(weights.start) + len(weights.end) > size:
            raise ValueError(f"The `start` and `end` weights of {weights} overlap "
                             f"along {root}, of {size} points")

    # The ranges of rows of the same weights, from the first point and back from the
    # last, the interior between them. When those of the edges meet, as they reach
    # the rows around the tables, those along the whole Dimension instead
    reach = max(abs(o) for o in offsets.values()) + 1
    nstart, nend = (max(len(i.function.weights.end if from_end else
                            i.function.weights.start) for i in reads)
                    for from_end in (False, True))
    if nstart + nend + 2*reach <= size:
        head = _edge(offsets, reach, nstart, size, False)
        tail = _edge(offsets, reach, nend, size, True)
        interior = _Range(head[-1].low, tail[-1].high, head[-1].row, False)
        ranges = head[:-1] + [interior] + tail[-2::-1]
    else:
        ranges = _edge(offsets, reach, size, size, False)

    # Those the iteration may reach, if its bounds are known
    bounds = _global_bounds(_unblocked(dim), size)
    if bounds is not None:
        first, last = bounds[0] + interval.lower, bounds[1] + interval.upper
        ranges = [r for r in ranges if r.reaches(first, last, size)]
    if not ranges:
        raise NotImplementedError(f"Weights by row along {dim}, of no rows in "
                                  f"{cluster}")

    origin = grid.origin_isymbols[root]
    if root not in ends:
        ends[root] = RankOffset(name=f'ie_{root.name}', side=RIGHT, root=root)
    end = ends[root]
    processed = []
    for n, r in enumerate(ranges):
        # The digits of the float64 weights, which those of SymPy fall short of
        subs = {i: sympy.Float(r.value(i, o, size), 17) for i, o in offsets.items()}
        if len(ranges) == 1:
            exprs = [e.xreplace(subs) for e in cluster.exprs]
            processed.append(cluster.rebuild(exprs=exprs))
            continue

        # The range, open at the ends of the iteration
        low = None if n == 0 or r.low is None else _local(r.low, root, origin, end)
        high = None if n == len(ranges) - 1 or r.high is None else \
            _local(r.high, root, origin, end)
        key = (dim, interval.lower, interval.upper, low, high)
        if key not in cache:
            low = dim.symbolic_min if low is None else \
                sympy.Max(dim.symbolic_min, low - interval.lower)
            high = _high(dim) if high is None else \
                sympy.Min(_high(dim), high - interval.upper)
            name = sregistry.make_name(prefix=f'{dim.name}_r')
            cache[key] = RowsDimension(name=name, symbolic_min=low,
                                       symbolic_max=high, symbolic_size=high - low + 1,
                                       parent=dim)
        rdim = cache[key]

        # Only the indices: the temporaries keep their Dimensions
        exprs = xreplace_indices([e.xreplace(subs) for e in cluster.exprs], {dim: rdim})
        ispace = cluster.ispace.switch(dim, rdim)
        properties = cluster.properties.drop(dim)
        properties = properties.add(rdim, cluster.properties.get(dim, ()))
        processed.append(cluster.rebuild(exprs=exprs, ispace=ispace,
                                         properties=properties))
    return processed


class _Range:

    """
    A range of rows of the same weights, those at `row`. Its `low` and `high` ends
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

    def value(self, indexed, offset, size):
        """
        The weight `indexed` reads at `offset` rows from the points of the range,
        along a Dimension of `size` points.
        """
        return _weight(indexed, _global((self._row, self._from_end), size) + offset,
                       size)

    def reaches(self, first, last, size):
        """True if the range has a global point within `first` and `last`."""
        low, high = (None if b is None else _global(b, size)
                     for b in (self._low, self._high))
        return (high is None or high >= first) and (low is None or low <= last)


def _weight(indexed, row, size):
    """
    The weight `indexed` reads at `row`, a global point along a Dimension of `size`
    points, from whichever table holds it.
    """
    weights = indexed.function
    back = size - 1 - row
    if back < 0 or back < len(weights.weights.end):
        return weights.value(back, True)
    return weights.value(row)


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


def _edge(offsets, reach, nrows, size, from_end):
    """
    The ranges of rows of the same weights over the `nrows` from the first point,
    or back from the last if `from_end`, and the rows around them they reach, in
    order away from it, the last reaching into the interior.
    """
    keyed = [(_weights_at(_global((row, from_end), size), offsets, size), row)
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


def _weights_at(row, offsets, size):
    """
    The weights read at `row`, a global point, `offsets` giving the rows they are
    at from it.
    """
    return tuple(sorted((str(i), _weight(i, row + o, size)) for i, o in offsets.items()))


def _offset(indexed, dim):
    """The offset, in rows, of the row `indexed` reads from the point of `dim`."""
    index, = indexed.indices
    function = indexed.function
    offset = index.subs(dim, 0) - function._size_halo[function.dimensions[0]].left
    if not offset.is_Integer:
        raise NotImplementedError(f"Weights by row read at {index}, not at a row "
                                  f"of {dim}")
    return int(offset)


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
