from collections import Counter, OrderedDict, defaultdict, namedtuple
from functools import cached_property, singledispatch
from itertools import groupby

import numpy as np
import sympy

from devito.exceptions import CompilationError
from devito.finite_differences import EvalDerivative, IndexDerivative, Weights
from devito.ir import (
    PARALLEL_IF_PVT, SEPARABLE, SEQUENTIAL, Cluster, ClusterGroup, ExprGeometry, Forward,
    Interval, IntervalGroup, IterationSpace, LabeledVector, Properties, Queue, Vector,
    WaitLock, extrema, maximum, minimum, normalize_properties, normalize_syncs,
    relax_properties, unbounded, vmax, vmin
)
from devito.passes.clusters.cse import _cse
from devito.passes.clusters.utils import expose_tuning_knobs
from devito.symbolics import (
    Uxmapper, estimate_cost, retrieve_dimensions, retrieve_functions, reuse_if_untouched,
    search, sympy_dtype, uxreplace
)
from devito.tools import (
    Reconstructable, Stamp, as_mapper, as_tuple, flatten, generator, is_integer, split,
    timed_pass
)
from devito.types import (
    CustomDimension, Eq, Hyperplane, IncrDimension, Indexed, ModuloDimension, Size,
    StencilDimension, Symbol, Temp, TempArray, TempFunction
)
from devito.types.grid import MultiSubDimension

__all__ = ['cire']


@timed_pass(name='cire')
def cire(clusters, mode, sregistry, options, platform):
    """
    Cross-iteration redundancies elimination.

    Parameters
    ----------
    cluster : list of Cluster
        Input Clusters, subject of the optimization pass.
    mode : str
        The transformation mode. Accepted: ['invariants', 'sops'].
        * 'invariants' is for sub-expressions that are invariant w.r.t. one or
          more Dimensions.
        * 'sops' stands for sums-of-products, that is redundancies are searched
          across all expressions in sum-of-product form.
    sregistry : SymbolRegistry
        The symbol registry, to create unique temporary names.
    options : dict
        The optimization options.
        Accepted: ['min-storage', 'cire-maxpar', 'cire-rotate'].
        * 'min-storage': if True, the pass will try to minimize the amount of
          storage introduced for the tensor temporaries. This might also reduce
          the operation count. On the other hand, this might affect fusion and
          therefore data locality. Defaults to False (legacy).
        * 'cire-maxpar': if True, privilege parallelism over working set size,
          that is the pass will try to create as many parallel loops as possible,
          even though this will require more space (Dimensions) for the temporaries.
          Defaults to False.
        * 'cire-rotate': if True, the pass will use modulo indexing for the
          outermost Dimension iterated over by the temporaries. This will sacrifice
          a parallel loop for a reduced working set size. Defaults to False (legacy).
    platform : Platform
        The underlying platform. Used to optimize the shape of the introduced
        tensor symbols.

    Examples
    --------
    1) 'invariants'. Here's an expensive expression invariant w.r.t. `t`

    t0 = (cos(a[x,y,z])*sin(b[x,y,z]))*c[t,x,y,z]

    which after CIRE becomes

    t1[x,y,z] = cos(a[x,y,z])*sin(b[x,y,z])
    t0 = t1[x,y,z]*c[t,x,y,z]

    2) 'sops'. Below we see two expressions in sum-of-product form (in this
    case, the sum degenerates to a single product).

    t0 = 2.0*a[x,y,z]*b[x,y,z]
    t1 = 3.0*a[x,y,z+1]*b[x,y,z+1]

    CIRE detects that these two expressions are actually redundant and rewrites
    them as:

    t2[x,y,z] = a[x,y,z]*b[x,y,z]
    t0 = 2.0*t2[x,y,z]
    t1 = 3.0*t2[x,y,z+1]
    """
    # NOTE: Handle prematurely expanded derivatives -- current default on
    # several backends, but soon to become legacy
    if mode == 'sops':
        mode = 'eval-derivs' if options['expand'] else 'index-derivs'

    for cls in modes[mode]:
        transformer = cls(sregistry, options, platform)

        clusters = transformer.process(clusters)

    return clusters


class CireTransformer:

    """
    Abstract base class for transformers implementing a CIRE variant.
    """

    #: Whether the aliases are computed only where they are read (see `shared_reads`)
    narrow = False

    def __init__(self, sregistry, options, platform):
        self.sregistry = sregistry
        self.platform = platform

        self.opt_block_temps = options['cire-block-temps']
        self.opt_minstorage = options['min-storage']
        self.opt_rotate = options['cire-rotate']
        self.opt_ftemps = options['cire-ftemps']
        self.opt_mingain = options['cire-mingain']
        self.opt_minmem = options['cire-minmem']
        self.opt_min_dtype = options['scalar-min-type']
        self.opt_multisubdomain = True

    def _aliases_from_clusters(self, cgroup, exclude, meta):
        # [Clusters]_n -> [Schedule]_m
        variants = []
        extractions = []
        for mapper in self._generate(cgroup, exclude):
            # Clusters -> AliasList
            found = collect(mapper.extracted, meta, self.opt_minstorage)
            exprs, aliases = self._choose(found, cgroup, mapper)

            # AliasList -> Schedule
            schedule = lower_aliases(
                aliases, meta, self.opt_maxpar, self.opt_block_temps
            )

            variants.append(make_variant(schedule, exprs, mapper))
            extractions.append((aliases, exprs, mapper))

        if not variants:
            return []

        # [Schedule]_m -> Schedule (s.t. best memory/flops trade-off)
        variant = self._select(variants)

        # The selected aliases are computed only where they are read, the
        # trade-off of each variant weighed as if they spanned the same intervals.
        # The temporaries of blocks recompute their halo in each block, not those of
        # the whole grid, and the rotations reuse theirs along the same intervals
        blocked = self.opt_block_temps and any(d.is_Block for d in meta.ispace.itdims)
        if self.narrow and blocked and not self.opt_rotate:
            index = [id(i) for i in variants].index(id(variant))
            aliases, exprs, mapper = extractions[index]
            schedule = lower_aliases(
                shared_reads(aliases), meta, self.opt_maxpar, self.opt_block_temps,
                read=True
            )
            schedule, exprs = make_variant(schedule, exprs, mapper)
        else:
            schedule, exprs = variant

        # Schedule -> Schedule (optimization)
        if self.opt_maxpar == 'basic':
            schedule = optimize_schedule_maxpar_basic(schedule)
        elif self.opt_maxpar == 'compact':
            schedule = optimize_schedule_maxpar_compact(schedule)

        # Schedule -> Schedule (optimization)
        if self.opt_rotate:
            schedule = optimize_schedule_rotations(schedule, self.sregistry)

        # Schedule -> [Clusters]_k
        processed, subs = lower_schedule(schedule, meta, self.sregistry,
                                         self.opt_ftemps, self.opt_min_dtype,
                                         self.opt_minmem)

        # The temporaries are computed before the Clusters reading them, so they
        # wait for the same locks, e.g. on data streamed in asynchronously
        processed = [i.rebuild(syncs=_waits(i, cgroup)) for i in processed]

        # [Clusters]_k -> [Clusters]_k (optimization)
        if self.opt_multisubdomain:
            processed = optimize_clusters_msds(processed)

        # [Clusters]_m -> [Clusters]_{m}
        rebuilt = []
        for c in cgroup:
            n = len(c.exprs)
            cexprs, exprs = exprs[:n], exprs[n:]

            cexprs = [uxreplace(e, subs) for e in cexprs]

            ispace = c.ispace.augment(schedule.dmapper)
            ispace = ispace.augment(schedule.rmapper)

            rebuilt.append(c.rebuild(exprs=cexprs, ispace=ispace))

        assert len(exprs) == 0

        # [Clusters]_m -> [Clusters]_m (optimization)
        if not self.opt_block_temps:
            rebuilt = expose_tuning_knobs(rebuilt, self.sregistry)

        processed.extend(rebuilt)

        return processed

    def process(self, clusters):
        raise NotImplementedError

    def _generate(self, cgroup, exclude):
        """
        Generate one or more extractions from a ClusterGroup. An extraction is a
        set of CIRE candidates which may be turned into aliases. Two different
        extractions may contain overlapping sub-expressions and, therefore,
        should be processed and evaluated independently. An extraction won't
        contain any of the symbols appearing in ``exclude``.
        """
        raise NotImplementedError

    def _lookup_key(self, c):
        """
        Create a key for the given Cluster. Clusters with same key may be
        processed together in the search for CIRE candidates. Clusters should
        have a different key if they must not be processed together, e.g.,
        when this would lead to violation of data dependencies.
        """
        raise NotImplementedError

    def _choose(self, aliases, cgroup, mapper):
        """
        Analyze the detected aliases and, after applying a cost model to rule
        out the aliases with a bad memory/flops trade-off, inject them into the
        original expressions.
        """
        exprs = cgroup.exprs

        aliases = AliasList(aliases)
        if not aliases:
            return exprs, aliases

        # `score < m` => discarded
        # `score > M` => optimized
        # `m <= score <= M` => maybe optimized, depends on heuristics
        m = self.opt_mingain
        M = self.opt_mingain*3

        # Filter off the aliases with low score
        key = lambda a: a.score >= m
        aliases.filter(key)

        # Project the candidate aliases into `exprs` to derive the final
        # working set
        mapper = {k: v for k, v in mapper.items()
                  if v.free_symbols & set(aliases.aliaseds)}
        templated = [uxreplace(e, mapper) for e in exprs]
        owset = wset(templated)

        # Filter off the aliases with a weak flop-reduction / working-set tradeoff
        key = lambda a: \
            a.score > M or \
            m <= a.score <= M and (max(len(wset(a.pivot)), 1) >
                                   len(wset(a.pivot) & owset))
        aliases.filter(key)

        if not aliases:
            return exprs, aliases

        # Substitute the chosen aliasing sub-expressions
        mapper = {k: v for k, v in mapper.items()
                  if v.free_symbols & set(aliases.aliaseds)}
        exprs = [uxreplace(e, mapper) for e in exprs]

        return exprs, aliases

    def _select(self, variants):
        """
        Select the best variant out of a set of `variants`, weighing flops and
        working set.
        """
        raise NotImplementedError


class CireTransformerLegacy(CireTransformer):

    def _do_generate(self, exprs, exclude, cbk_search, cbk_compose=None):
        """
        Carry out the bulk of the work of ``_generate``.
        """
        counter = generator()
        make = lambda: Symbol(name=f'dummy{counter()}', dtype=np.float32)

        if cbk_compose is None:
            cbk_compose = lambda *args: None

        mapper = Uxmapper()
        for e in exprs:
            for i in cbk_search(e):
                if not i.is_commutative:
                    continue

                terms = cbk_compose(i)

                # NOTE: a term reading an unbound StencilDimension outside of any
                # Indexed is unsupported for now: aliases only translate Indexeds,
                # so it would be evaluated at the wrong stencil point. It could in
                # principle be hoisted too, but is currently left out of the alias.
                # E.g., the `halo=0` indicator `MAX(0, MIN(1, x + i0 - x_m + 1))`
                # in `u[x + i0]*w[i0]*MAX(0, MIN(1, x + i0 - x_m + 1))`
                if terms:
                    terms = [t for t in terms if not untranslatable(t)]
                    if not terms:
                        continue
                elif untranslatable(i):
                    continue

                # Make sure we won't break any data dependencies
                if terms:
                    free_symbols = set().union(*[i.free_symbols for i in terms])
                else:
                    free_symbols = i.free_symbols
                if {a.function for a in free_symbols} & exclude:
                    continue

                mapper.add(i, make, terms)

        return mapper


class CireInvariants(CireTransformerLegacy, Queue):

    def __init__(self, sregistry, options, platform):
        super().__init__(sregistry, options, platform)

        self.opt_maxpar = 'basic'
        self.opt_schedule_strategy = None

    def process(self, clusters):
        return self._process_fatd(clusters, 1, xtracted=[])

    @classmethod
    def _make_exclude(cls, clusters, d, p):
        """
        The symbols an extraction must not touch.
        """
        # Rule out extractions that would break data dependencies
        exclude = set().union(*[c.scope.writes for c in clusters])

        # Rule out extractions that depend on the Dimension currently investigated,
        # as they clearly wouldn't be invariants
        exclude.update({d, *p.sub_iterators})

        # An extraction is hoisted out of `d`, but it inherits its guard as it
        # is, so it must not be hoisted past any Dimension the guard reads, or
        # the guard would be evaluated where it is not defined. Excluding those
        # Dimensions keeps the extraction inside the loops defining them. A
        # SEQUENTIAL Dimension is exempt, its loop enclosing the extraction's own
        for c in clusters:
            exclude.update(
                i for i in c.guards.dimensions
                if not c.properties.is_sequential(i._defines)
            )

        return exclude

    def callback(self, clusters, prefix, xtracted=None):
        if not prefix:
            return clusters

        p = prefix[-1]
        d = p.dim

        if d.is_Virtual:
            return clusters

        exclude = self._make_exclude(clusters, d, p)

        key = lambda c: self._lookup_key(c, d)
        processed = list(clusters)
        for ak, group in as_mapper(clusters, key=key).items():
            g = [c for c in group if c.is_dense and c not in xtracted]
            if not g:
                continue

            made = self._aliases_from_clusters(ClusterGroup(g), exclude, ak)

            if made:
                idx = processed.index(g[0])
                for n, c in enumerate(g, -len(g)):
                    processed[processed.index(c)] = made.pop(n)
                processed[idx:idx] = made

                xtracted.extend(made)

        return processed

    def _lookup_key(self, c, d):
        ispace = c.ispace.reset()
        intervals = c.ispace.intervals.drop(d).reset()
        properties = Properties({d: relax_properties(v) for d, v in c.properties.items()})

        return AliasKey(ispace, intervals, c.dtype, c.guards, properties)

    def _select(self, variants):
        return pick_best(variants)


class CireInvariantsElementary(CireInvariants):

    def _generate(self, cgroup, exclude):
        exprs = cgroup.exprs

        # E.g., extract `sin(x)` and `sqrt(x)` from `a*sin(x)*sqrt(x)`
        rule = lambda e: e.is_Function or (e.is_Pow and e.exp.is_Number and 0 < e.exp < 1)
        cbk_search = lambda e: search(e, rule, 'all', 'bfs_first_hit')
        basextr = self._do_generate(exprs, exclude, cbk_search)
        if not basextr:
            return
        yield basextr

        # E.g., extract `sin(x)*cos(x)` from `a*sin(x)*cos(x)`
        def cbk_search(expr):
            found, others = split(expr.args, lambda a: a in basextr)
            ret = [expr] if found else []
            for a in others:
                ret.extend(cbk_search(a))
            return ret

        cbk_compose = lambda e: split(e.args, lambda a: a in basextr)[0]
        yield self._do_generate(exprs, exclude, cbk_search, cbk_compose)


class CireInvariantsDivs(CireInvariants):

    def _generate(self, cgroup, exclude):
        exprs = cgroup.exprs

        # E.g., extract `1/h_x`
        rule = lambda e: e.is_Pow and (not e.exp.is_Number or e.exp < 0)
        cbk_search = lambda e: search(e, rule, 'all', 'bfs_first_hit')
        yield self._do_generate(exprs, exclude, cbk_search)


class CireDerivatives(CireTransformerLegacy):

    #: Computed at every step, unlike the invariants, which are computed once
    narrow = True

    def __init__(self, sregistry, options, platform):
        super().__init__(sregistry, options, platform)

        self.opt_maxpar = options['cire-maxpar']
        self.opt_schedule_strategy = options['cire-schedule']
        self.opt_multisubdomain = False

    def process(self, clusters):
        processed = []
        for c in clusters:
            processed.extend(self._nested(c))

        return processed

    def _nested(self, c):
        """
        Return `c` with its derivatives replaced by temporaries, after the Clusters
        of those temporaries, each after those of its own derivatives in turn, e.g.
        the terms of a third derivative.
        """
        # Rule out Dimension-independent dependencies, e.g.:
        # r0 = ...
        # u[x, y] = ... r0*a[x, y] ...
        exclude = {i.source.access for i in c.scope.d_flow.independent()}

        made = self._aliases_from_clusters(
            ClusterGroup(c), exclude, self._lookup_key(c)
        )
        if not made:
            return [c]

        *temporaries, rebuilt = made
        processed = []
        for t in temporaries:
            nested = self._nested(t)
            # A temporary not stored along a Dimension is computed in the same
            # iteration as its readers along it, where its own temporaries cannot
            # extend along it
            if not all(_stored_along(t, i) for i in nested[:-1]):
                nested = [t]
            processed.extend(nested)

        return processed + [rebuilt]

    def _generate(self, cgroup, exclude):
        if not cgroup.is_dense:
            return

        exprs = cgroup.exprs

        # E.g., extract `u.dx*a*b` and `u.dx*a*c` from
        # `[(u.dx*a*b).dy`, `(u.dx*a*c).dy]`
        basextr = self._do_generate(exprs, exclude, self._cbk_search,
                                    self._cbk_compose)
        if not basextr:
            return
        yield basextr

        # E.g., extract `u.dx*a` from `[(u.dx*a*b).dy, (u.dx*a*c).dy]`
        # I.e., attempt extracting the largest common derivative-induced subexprs
        mappers = [deindexify(e) for e in basextr.extracted]
        counter = Counter(flatten(m.keys() for m in mappers))
        groups = as_mapper(counter, key=counter.get)
        grank = {k: sorted(v, key=lambda e: estimate_cost(e), reverse=True)
                 for k, v in groups.items()}

        candidates = sorted(grank, reverse=True)[:2]
        for i in candidates:
            lower_pri_elems = flatten([grank[j] for j in candidates if j != i])
            cbk_search = lambda e: self._cbk_search2(
                e, grank[i] + lower_pri_elems  # noqa: B023
            )
            yield self._do_generate(exprs, exclude, cbk_search, self._cbk_compose)

    def _lookup_key(self, c):
        return AliasKey(c.ispace, None, c.dtype, c.guards, c.properties)

    def _select(self, variants):
        if isinstance(self.opt_schedule_strategy, int):
            try:
                return variants[self.opt_schedule_strategy]
            except IndexError as e:
                raise CompilationError(
                    f"Illegal schedule {self.opt_schedule_strategy}; "
                    f"generated {len(variants)} schedules in total"
                ) from e

        return pick_best(variants)


class CireEvalDerivatives(CireDerivatives):

    def _cbk_compose(self, expr):
        return split_coeff(expr)[1]

    def _cbk_search(self, expr):
        if isinstance(expr, EvalDerivative) and not expr.base.is_Function:
            return expr.args
        else:
            return flatten(e for e in [self._cbk_search(a) for a in expr.args] if e)

    def _cbk_search2(self, expr, rank):
        ret = []
        for e in self._cbk_search(expr):
            mapper = deindexify(e)
            for i in rank:
                if i in mapper:
                    ret.extend(mapper[i])
                    break
        return ret


class CireIndexDerivatives(CireDerivatives):

    def _cbk_compose(self, expr):
        if expr.is_Pow:
            return (expr,)
        terms = []
        for a in expr.args:
            try:
                if not isinstance(a.function, Weights):
                    terms.append(a)
            except AttributeError:
                terms.append(a)
        return tuple(terms)

    def _cbk_search(self, expr):
        if isinstance(expr, IndexDerivative):
            return (expr.expr,)
        else:
            return flatten(e for e in [self._cbk_search(a) for a in expr.args] if e)

    def _cbk_search2(self, expr, rank):
        ret = []
        for e in self._cbk_search(expr):
            mapper = deindexify(e)
            for i in rank:
                found = [v.expr if isinstance(v, IndexDerivative) else v
                         for v in mapper.get(i, [])]
                if found:
                    ret.extend(found)
                    break
        return ret


# Subpass mapper
modes = {
    'invariants': [CireInvariantsElementary,
                   CireInvariantsDivs],
    'eval-derivs': [CireEvalDerivatives],   # NOTE: legacy pass
    'index-derivs': [CireIndexDerivatives],
}


def collect(extracted, meta, minstorage):
    """
    Find groups of aliasing expressions.

    We shall introduce the following (loose) terminology:

        * A ``terminal`` is the leaf of a mathematical operation. Terminals
          can be numbers (n), literals (l), or Indexeds (I).
        * ``R`` is the relaxation operator := ``R(n) = n``, ``R(l) = l``,
          ``R(I) = J``, where ``J`` has the same base as ``I`` but with all
          offsets stripped away. For example, ``R(a[i+2,j-1]) = a[i,j]``.
        * A ``relaxed expression`` is an expression in which all of the
          terminals are relaxed.

    Now we define the concept of aliasing. We say that an expression A
    aliases an expression B if:

        * ``R(A) == R(B)``
        * all pairwise Indexeds in A and B access memory locations at a
          fixed constant distance along each Dimension.

    For example, consider the following expressions:

        * a[i+1] + b[i+1]
        * a[i+1] + b[j+1]
        * a[i] + c[i]
        * a[i+2] - b[i+2]
        * a[i+2] + b[i]
        * a[i-1] + b[i-1]

    Out of the expressions above, the following alias to `a[i] + b[i]`:

        * a[i+1] + b[i+1] : same operands and operations, distance along i: 1
        * a[i-1] + b[i-1] : same operands and operations, distance along i: -1

    Whereas the following do not:

        * a[i+1] + b[j+1] : because at least one index differs
        * a[i] + c[i] : because at least one of the operands differs
        * a[i+2] - b[i+2] : because at least one operation differs
        * a[i+2] + b[i] : because the distances along ``i`` differ (+2 and +0)
    """
    # Find the potential aliases
    found = []
    for expr in extracted:
        assert not expr.is_Equality

        eg = ExprGeometry(expr)
        if eg.is_regular:
            found.append(eg)

    # Create groups of aliasing expressions
    mapper = OrderedDict()
    unseen = list(found)
    while unseen:
        c = unseen.pop(0)
        group = [c]
        for u in list(unseen):
            # Is `c` translated w.r.t. `u` ?
            if not c.translated(u):
                continue

            group.append(u)
            unseen.remove(u)
        group = Group(group, ispace=meta.ispace)

        k = group.dimensions_translated if minstorage else group.dimensions
        k = frozenset(d for d in k if not d.is_NonlinearDerived)

        mapper.setdefault(k, []).append(group)

    aliases = AliasList()
    queue = list(mapper.values())
    while queue:
        groups = queue.pop(0)

        while groups:
            # For each Dimension, determine the Minimum Intervals (MI) spanning
            # all of the Groups diameters
            # Example: x's largest_diameter=2  => [x[-2,0], x[-1,1], x[0,2]]
            # Note: Groups that cannot evaluate their diameter are dropped
            mapper = defaultdict(int)
            for g in list(groups):
                try:
                    mapper.update({d: max(mapper[d], v) for d, v in g.diameter.items()})
                except ValueError:
                    groups.remove(g)
            intervalss = {d: make_rotations_table(d, v) for d, v in mapper.items()}

            # For each Group, find a rotation that is compatible with a given MI
            mapper = {}
            for d, intervals in intervalss.items():
                # Not all groups may access all dimensions
                # Example: `d=t` and groups=[Group(...[t, x]...), Group(...[time, x]...)]
                impacted = [g for g in groups if d in g.dimensions]

                for interval in list(intervals):
                    found = {g: g.find_rotation_distance(d, interval) for g in impacted}
                    if all(distance is not None for distance in found.values()):
                        # `interval` is OK !
                        mapper[interval] = found
                        break

            if len(mapper) == len(intervalss):
                break

            # Try again with fewer groups
            # Heuristic: first try retaining the larger ones
            smallest = len(min(groups, key=len))
            fallback = groups
            groups, remainder = split(groups, lambda g: len(g) > smallest)  # noqa: B023
            if groups:
                queue.append(remainder)
            elif len(remainder) > 1:
                # No luck with the heuristic, e.g. there are two groups
                # and both have same `len`
                queue.append(fallback[1:])
                groups = [fallback.pop(0)]
            else:
                break

        for g in groups:
            c = g.pivot
            distances = defaultdict(int, [(i.dim, v.get(g)) for i, v in mapper.items()])

            # Create the basis alias
            offsets = [LabeledVector([(l, v[l] + distances[l]) for l in v.labels])
                       for v in c.offsets]
            subs = {i: i.function[[l + v.fromlabel(l, 0) for l in b]]
                    for i, b, v in zip(c.indexeds, c.bases, offsets, strict=True)}
            pivot = uxreplace(c.expr, subs)

            # Distance of each aliased expression from the basis alias
            aliaseds = []
            distances = []
            for i in g._items:
                aliaseds.append(extracted[i.expr])

                distance = [
                    o.distance(v) for o, v in zip(i.offsets, offsets, strict=True)
                ]
                distance = [(d, set(v)) for d, v in LabeledVector.transpose(*distance)]
                distances.append(LabeledVector([(d, v.pop()) for d, v in distance]))

            # Compute the alias score
            na = g.naliases
            nr = nredundants(meta.ispace, pivot)
            score = estimate_cost(pivot, True)*((na - 1) + nr)

            aliases.add(pivot, aliaseds, list(mapper), distances, score,
                        _read_intervals(mapper, distances))

    return aliases


def shared_reads(aliases):
    """
    Return `aliases`, each read over the union of the `read_intervals` of the
    aliases it shares a sub-expression with, directly or through others, within
    its `intervals`: computed over the same points, they are computed together,
    and the sub-expression once (see `_cse`), e.g. the gradient of a rotated
    Laplacian of which each alias is a component.
    """
    aliases = list(aliases)

    # The families of aliases sharing sub-expressions, by index, and their
    # sub-expressions
    families = []
    for n, a in enumerate(aliases):
        members, shared = {n}, _subexpressions(a.pivot)
        for family in [f for f in families if f[1] & shared]:
            families.remove(family)
            members |= family[0]
            shared |= family[1]
        families.append((members, shared))
    family = {n: members for members, _ in families for n in members}

    processed = AliasList()
    for n, a in enumerate(aliases):
        reads = [i for m in family[n] for i in aliases[m].read_intervals]
        read = [_span([i for i in reads if i.dim is interval.dim]).intersection(interval)
                for interval in a.intervals]
        processed.add(a.pivot, a.aliaseds, a.intervals, a.distances, a.score, read)
    return processed


def _span(intervals):
    """The smallest Interval containing `intervals`, along the same Dimension."""
    span, *others = intervals
    for i in others:
        span = span.union(i)
    return span


def _subexpressions(expr):
    """The sums of `expr` over several points, e.g. the stencils of derivatives."""
    return {i for i in sympy.preorder_traversal(expr)
            if i.is_Add and len(search(i, Indexed)) > 1}


def _read_intervals(intervals, distances):
    """
    The `intervals` of a Group, which span the diameters of all the Groups found
    with it, narrowed to the `distances` at which its aliased expressions read the
    alias, e.g. a single point along a Dimension it is not read along.
    """
    narrowed = []
    for interval in intervals:
        values = [i.fromlabel(interval.dim, 0) for i in distances]
        try:
            lower, upper = int(min(values)), int(max(values))
        except TypeError:
            # A symbolic distance, e.g. `x_m + 2`
            narrowed.append(interval)
            continue
        narrowed.append(Interval(interval.dim, lower, upper))
    return narrowed


def _stored_along(temporary, cluster):
    """
    True if the temporary Arrays written by `temporary` are stored along each
    Dimension along which `cluster` iterates past its points.
    """
    stored = {d.root for e in temporary.exprs for d in e.lhs.function.dimensions}
    return all(i.dim.root in stored for i in cluster.ispace
               if (i.lower, i.upper) != (0, 0))


def lower_aliases(aliases, meta, opt_maxpar, opt_block_temps, read=False):
    """
    Create a Schedule from an AliasList, with each alias computed over its
    intervals, or if `read` only over those where it is read.
    """
    dmapper = SubIterMapper()

    processed = []
    for a in aliases:
        intervals = a.read_intervals if read else a.intervals
        imapper = {
            **{i.dim: i for i in intervals},
            **{i.dim.parent: i for i in intervals if i.dim.is_NonlinearDerived}
        }

        writeto = []
        intervals = {}
        sub_iterators = {}
        indicess = [[] for _ in a.distances]
        bounds = {i.dim: i for i in meta.ispace}
        for i in meta.ispace:
            d = i.dim

            try:
                interval = imapper[d]
            except KeyError:
                if d in a.free_symbols:
                    # Special case: the Dimension appears within the alias but
                    # not as an Indexed index. Then, it needs to be added to
                    # the `writeto` region too
                    interval = i
                else:
                    # E.g., `x0_blk0` or (`a[y_m+1]` => `y not in imapper`)
                    intervals[d] = i
                    continue

            if not (writeto or
                    interval != interval.zero() or
                    (opt_maxpar and SEQUENTIAL not in meta.properties.get(d))):
                # The alias doesn't require a temporary Dimension along `d`
                intervals[d] = i
                continue

            assert not d.is_NonlinearDerived

            # `d` is necessarily part of the write-to region, so we have to
            # adjust the Interval's stamp. For example, consider `i=x[0,0]<1>`
            # and `interval=x[-4,4]<0>`; here we need to use `<1>` as stamp,
            # which is what appears in `ispace`. The alias is needed wherever
            # the Cluster iterates, which may extend past its own points, e.g.
            # the Cluster of an alias computed over the region of a larger one:
            # the write-to region is the sum of the two
            interval = interval.translate(i.lower, i.upper).lift(i.stamp)

            # Construct the write-to space, which will define the shape of the
            # temporary, and the iteration intervals in which it will be
            # populated
            if d.is_Block:
                if opt_block_temps:
                    sub_iterators[d] = dmapper.make(d)
                    writeto.append(interval)
                    intervals[d] = interval
                else:
                    # The Cluster may iterate past its own points along the parent
                    pd = d.parent
                    interval = interval.translate(bounds[pd].lower, bounds[pd].upper)
                    writeto.append(interval.relaxed)
                    # The lower/upper bounds belong to the parent BlockDimension
                    intervals[d] = interval.zero()
                    intervals[pd] = interval.switch(pd)
            else:
                writeto.append(interval.relaxed)
                intervals[d] = interval

            di = sub_iterators.get(d, d)
            # A sub-iterator counts from where the Cluster starts, `i.lower` away
            start = i.lower if d in sub_iterators else 0

            # Given the iteration `interval`, lower distances to indices
            for distance, indices in zip(a.distances, indicess, strict=True):
                v = distance[d] or 0
                try:
                    indices.append(di - interval.lower + start + v)
                except TypeError:
                    indices.append(di)

        # The alias write-to space
        writeto = IterationSpace(IntervalGroup(writeto), sub_iterators)

        # Avoid scalar aliases in the presence of guards, since hoisting them
        # might cause issues (see `test_dse.py::TestAliases::test_split_cond`)
        if not writeto and meta.guards:
            continue

        # The alias iteration space
        ispace = IterationSpace(
            IntervalGroup(intervals.values(), meta.ispace.relations),
            meta.ispace.sub_iterators, meta.ispace.directions
        )
        ispace = ispace.augment(sub_iterators)

        # For now, the guards coincide with the original ones, if any
        guards = meta.guards

        processed.append(
            ScheduledAlias(a.pivot, writeto, ispace, a.aliaseds, indicess, guards)
        )

    # The [ScheduledAliases] must be ordered so as to reuse as many of the
    # `ispace`'s IterationIntervals as possible in order to honor the
    # write-to region. Another fundamental reason for ordering is to ensure
    # deterministic code generation
    processed = sorted(processed, key=lambda i: cit(meta.ispace, i.ispace))

    return Schedule(*processed, dmapper=dict(dmapper), is_frame=aliases.is_frame)


def make_variant(schedule, exprs, mapper):
    """
    Create a Variant from a Schedule and the corresponding expressions.
    """
    # Some aliases may have been discarded along the way, and for
    # them we reinstate the original sub-expressions. `mapper.extracted` binds
    # each placeholder to exactly the (sub-)expression it replaced, including
    # for compound extractions, where the placeholder stands for a subset of
    # `expr.args` rather than for the whole `expr`
    retained = flatten(sa.aliaseds for sa in schedule)

    subs = {v: k for k, v in mapper.extracted.items() if v not in retained}

    exprs = [uxreplace(e, subs) for e in exprs]

    return Variant(schedule, exprs)


def optimize_schedule_rotations(schedule, sregistry):
    """
    Transform the schedule such that the tensor temporaries "rotate" along
    the outermost Dimension. This trades a parallel Dimension for a smaller
    working set size.
    """
    # The rotations Dimension is the outermost
    ridx = 0

    rmapper = defaultdict(list)
    processed = []
    for k, group in groupby(schedule, key=lambda i: i.writeto):
        g = list(group)

        try:
            candidate = k[ridx]
        except IndexError:
            # Degenerate alias (a scalar)
            processed.extend(g)
            continue
        d = candidate.dim

        try:
            ds = schedule.dmapper[d]
        except KeyError:
            # Can't do anything if `d` isn't a BlockDimension
            processed.extend(g)
            continue

        n = candidate.min_size
        assert n > 0

        iis = candidate.lower
        iib = candidate.upper

        name = sregistry.make_name(prefix=f'{d.root.name}ii')
        ii = ModuloDimension(name, ds, iis, incr=iib)

        cd = CustomDimension(name=f'{d.root.name}c', symbolic_min=ii,
                             symbolic_max=iib, symbolic_size=n)
        dsi = ModuloDimension(f'{ds.root.name}i', cd, cd + ds - iis, n)

        mapper = OrderedDict()
        for i in g:
            # Update `indicess` to use `xs0`, `xs1`, ...
            mds = []
            for indices in i.indicess:
                v = indices[ridx]
                try:
                    md = mapper[v]
                except KeyError:
                    name = sregistry.make_name(prefix=f'{d.root.name}r')
                    md = mapper.setdefault(v, ModuloDimension(name, ds, v, n))
                mds.append(md)
            indicess = [
                indices[:ridx] + [md] + indices[ridx + 1:]
                for md, indices in zip(mds, i.indicess, strict=True)
            ]

            # Update `writeto` by switching `d` to `dsi`
            intervals = k.intervals.switch(d, dsi).zero(dsi)
            sub_iterators = dict(k.sub_iterators)
            sub_iterators[d] = dsi
            writeto = IterationSpace(intervals, sub_iterators)

            # Transform `alias` by adding `i`
            pivot = i.pivot.xreplace({d: d + cd})

            # Extend `ispace` to iterate over rotations
            d1 = writeto[ridx+1].dim  # Note: we're by construction in-bounds here
            intervals = IntervalGroup(Interval(cd))
            rispace = IterationSpace(intervals, {cd: dsi}, {cd: Forward})
            aispace = i.ispace.zero(d)
            aispace = aispace.augment({d: mds + [ii]})
            ispace = IterationSpace.union(rispace, aispace, relations={(d, cd, d1)})

            processed.append(i._rebuild(
                pivot=pivot, writeto=writeto, ispace=ispace, indicess=indicess
            ))

        # Update the rotations mapper
        rmapper[d].extend(list(mapper.values()))

    return schedule.rebuild(*processed, rmapper=rmapper)


def optimize_schedule_maxpar_basic(schedule):
    """
    Trade fusion for more collapse-parallelism. This is more conservative than
    `optimize_schedule_maxpar_compact`, since if two IterationSpaces have
    different endpoints along the same Dimensions, they won't be fused together.
    """
    key = lambda i: (i.writeto, i.ispace)

    processed = []
    for (writeto0, ispace0), group in groupby(schedule, key=key):
        g = list(group)

        stamp = Stamp()
        dims = writeto0.itdims

        writeto = writeto0.lift(dims, stamp)
        ispace = ispace0.lift(dims, stamp)

        processed.extend(i._rebuild(writeto=writeto, ispace=ispace) for i in g)

    return schedule.rebuild(*processed)


def optimize_schedule_maxpar_compact(schedule):
    """
    Aggressively trade fusion for more collapse-parallelism. Unlike
    `optimize_schedule_maxpar_basic`, this will fuse together IterationSpaces with
    different endpoints along the same Dimensions by introducing guards to
    preserve the original semantics.
    """
    stamp = Stamp()

    # The union IterationSpace will enable maximal fusion
    ispace_union = IterationSpace.union(*[i.ispace for i in schedule])

    processed = []
    for sa in schedule:
        guards = sa.guards

        # Do we need to introduce guards to preserve the original semantics?
        for i in sa.active_dims:
            for d in i._defines:
                try:
                    int0, int1 = sa.ispace[d], ispace_union[d]
                except KeyError:
                    continue

                if int0 != int1:
                    guards = guards.xandg(i, sympy.And(
                        i >= int0.symbolic_min, i <= int0.symbolic_max
                    ))
                    break

        # This is conceptually identical to what we do for the `basic` mode
        dims = sa.writeto.itdims
        writeto = sa.writeto.lift(dims, stamp)
        ispace = ispace_union.lift(dims, stamp)

        processed.append(sa._rebuild(writeto=writeto, ispace=ispace, guards=guards))

    return schedule.rebuild(*processed)


def lower_schedule(schedule, meta, sregistry, opt_ftemps, opt_min_dtype, opt_minmem):
    """
    Turn a Schedule into a sequence of Clusters.
    """
    # Typical case -- the user does *not* "see" the CIRE-created temporaries
    make = TempFunction if opt_ftemps else TempArray

    clusters = []
    subs = {}
    for sa in schedule:
        pivot, writeto, ispace, aliaseds, indicess, guards = sa
        active_dims = sa.active_dims

        name = sregistry.make_name()

        if writeto:
            # The minimum halo required along each Dimension depends on `writeto`.
            # The user might suggest to go more relaxed about this via `opt_minmem`,
            # in which case we extend the halo based on the surrounding
            # Functions to minimize support variables such as strides etc
            min_halo = {i.dim: Size(abs(i.lower), abs(i.upper)) for i in writeto}

            functions = [] if opt_minmem else retrieve_functions(pivot)
            functions = [f for f in functions if not f.is_RowWeight]

            halo = dict(min_halo)
            for f in functions:
                for d, h0 in list(halo.items()):
                    try:
                        h1 = f._size_halo[d]
                    except KeyError:
                        continue
                    halo[d] = Size(max(h0.left, h1.left), max(h0.right, h1.right))

            shift = [halo[d].left - min_halo[d].left for d in writeto.itdims]
            halo = tuple(halo.values())

            # The dimensions of the Array, which together with `halo`, will define
            # its shape
            dimensions = sa.dimensions

            # The indices used to populate the Array
            indices = []
            for interval, i, s in zip(writeto, active_dims, shift, strict=True):
                try:
                    # E.g., `xs`
                    di, = writeto.sub_iterators[i]
                    indices.append(di + s)
                except (KeyError, ValueError):
                    # E.g., `z` -- a non-shifted Dimension
                    indices.append(i - interval.lower + s)

            dtype = sympy_dtype(pivot, base=meta.dtype)
            obj = make(name=name, dimensions=dimensions, halo=halo, dtype=dtype,
                       shift=shift)
            expression = Eq(obj[indices], uxreplace(pivot, subs))

            callback = lambda idx: obj[  # noqa: B023
                [i + s for i, s in zip(idx, shift, strict=True)]  # noqa: B023
            ]
        else:
            # Degenerate case: scalar expression
            assert writeto.size == 0

            dtype = sympy_dtype(pivot, base=meta.dtype, smin=opt_min_dtype)
            obj = Temp(name=name, dtype=dtype, is_const=True)
            expression = Eq(obj, uxreplace(pivot, subs))

            callback = lambda idx: obj  # noqa: B023

        # Create the substitution rules for the aliasing expressions
        subs.update({
            aliased: callback(indices)
            for aliased, indices in zip(aliaseds, indicess, strict=True)
        })

        properties = dict(meta.properties)

        # Drop or weaken parallelism if necessary
        for d, v in meta.properties.items():
            try:
                if any(i.is_Modulo for i in ispace.sub_iterators[d]):
                    properties[d] = normalize_properties(v, {SEQUENTIAL})
                elif d not in active_dims:
                    properties[d] = normalize_properties(v, {PARALLEL_IF_PVT})
            except KeyError:
                # Non-dimension key such as (x, y) for diagonal stencil u(x+i hx, y+i hy)
                pass

        # Track star-shaped stencils for potential future optimization
        if len(writeto) > 1 and schedule.is_frame:
            properties[Hyperplane(active_dims)] = {SEPARABLE}

        # Finally, build the alias Cluster
        clusters.append(Cluster(expression, ispace, guards, properties))

    return clusters, subs


def optimize_clusters_msds(clusters):
    """
    Relax the clusters by letting the expressions defined over MultiSubDomains to
    rather be computed over the entire domain. This increases the likelihood of
    code lifting by later passes.
    """
    processed = []
    for c in clusters:
        msds = [d for d in c.ispace.itdims if isinstance(d, MultiSubDimension)]
        # The ranges of rows of a MultiSubDimension, over those of its root instead
        rows = [d for d in c.ispace.itdims
                if d.is_Rows and isinstance(d.parent, MultiSubDimension)]
        if not msds and not rows:
            processed.append(c)
            continue

        mapper = {d: d.root for d in msds}
        for d in rows:
            bounds = {d.parent.symbolic_min: d.root.symbolic_min,
                      d.parent.symbolic_max: d.root.symbolic_max}
            low, high = (b.xreplace(bounds) for b in (d.symbolic_min, d.symbolic_max))
            mapper[d] = d._rebuild(name=f'{d.name}_{d.root.name}', parent=d.root,
                                   symbolic_min=low, symbolic_max=high,
                                   symbolic_size=high - low + 1)

        processed.append(c.subs(mapper))

    return processed


def pick_best(variants):
    """
    Return the variant with the best theoretical performance.
    """
    best = None
    for i in variants:
        # Flops in the two sweeps
        flops0 = i.schedule.cost
        flops1 = estimate_cost(i.exprs, True)

        flops = flops0 + flops1

        # Estimate the data movement in the two sweeps

        # With cross-loop blocking, a Function appearing in both sweeps is
        # much more likely to be in cache during the second sweep, hence
        # we count it only once
        functions0 = set()
        functions1 = set()
        for sa in i.schedule:
            indexeds0 = search(sa.pivot, Indexed)

            if any(d.is_Block for d in sa.ispace.itdims):
                functions1.update({i.function for i in indexeds0})
            else:
                functions0.update({i.function for i in indexeds0})

        indexeds1 = search(i.exprs, Indexed)
        functions1.update({i.function for i in indexeds1})

        # Filter out objects that are extremely likely to be in cache if not
        # in registers
        functions0 = {f for f in functions0 if f.ndim >= 2}
        functions1 = {f for f in functions1 if f.ndim >= 2}

        nfunctions0 = len(functions0)
        nfunctions1 = len(functions1)

        # All temporaries impact data movement, but some kind of temporaries
        # are more likely to be in cache than others, so they are given a
        # lighter weight
        for ii in indexeds1:
            grid = ii.function.grid
            if grid is None:
                continue

            ntemps = 0
            for sa in i.schedule:
                if len(sa.writeto) < grid.dim:
                    # Tiny temporary, extremely likely to be in cache, hardly
                    # impacting data movement in a significant way
                    ntemps += 0.1
                elif any(d.is_Block for d in sa.writeto.itdims):
                    # Cross-loop blocking temporary, likely to be in some level
                    # of cache (but unlikely to be in the fastest level)
                    ntemps += 1
                else:
                    # Grid-size temporary, likely _not_ to be in cache, and
                    # therefore requiring at least two costly accesses per
                    # grid point
                    ntemps += 2

            ntemps = int(ntemps)

            break
        else:
            ntemps = len(i.schedule)

        ws = ntemps + nfunctions0 + nfunctions1

        if best is None:
            best, best_flops, best_ws = i, flops, ws
            continue

        delta_flops = flops - best_flops
        delta_ws = ws - best_ws

        # Magic sauce
        # The coefficients were obtained empirically studying the behaviour
        # of different variants in several kernels and platforms
        # Intuitively, it's like trading 70 operations for 1 temporary
        ws_curve = lambda x: (-1 / 70)*x

        if delta_ws <= ws_curve(delta_flops):
            best, best_flops, best_ws = i, flops, ws

    return best


# Utilities


class Group(tuple):

    """
    A collection of aliasing expressions.
    """

    def __new__(cls, items, ispace=None):
        # Expand out the StencilDimensions, if any
        processed = []
        for c in items:
            sdims = [d for d in unbounded(c.expr) if d.is_Stencil]
            if not sdims:
                processed.append(c)
                continue

            f0 = lambda e: minimum(e, sdims)  # noqa: B023
            f1 = lambda e: maximum(e, sdims)  # noqa: B023

            for f in (f0, f1):
                expr = f(c.expr)
                indexeds = [f(i) for i in c.indexeds]
                offsets = [LabeledVector([(d, f(i)) for d, i in v.items()])
                           for v in c.offsets]

                processed.append(ExprGeometry(expr, indexeds, c.bases, offsets))

        obj = super().__new__(cls, processed)
        obj._items = items
        obj._ispace = ispace

        return obj

    def __repr__(self):
        return "Group({})".format(", ".join([str(i) for i in self]))

    def find_rotation_distance(self, d, interval):
        """
        The distance from the Group pivot of a rotation along `d`
        such that it is still possible to safely iterate over `interval`.
        """
        assert d is interval.dim

        for rotation, distance in self._pivot_legal_rotations[d]:
            # Does `rotation` cover the `interval` ?
            if rotation.union(interval) != rotation:
                continue

            # Infer the `rotation`'s min_intervals from the pivot's
            min_interval = self._pivot_min_intervals[d].translate(-distance)

            # Does the `interval` actually cover the `rotation`'s `min_interval`?
            if interval.union(min_interval) == interval:
                return distance

        return None

    @cached_property
    def Toffsets(self):
        return [
            LabeledVector.transpose(*i)
            for i in zip(*[i.offsets for i in self], strict=True)
        ]

    @cached_property
    def diameter(self):
        """
        The size of the iteration space required to evaluate all aliasing
        expressions in this Group, along each Dimension.
        """
        ret = defaultdict(int)
        for i in self.Toffsets:
            for d, v in i:
                if d not in self._ispace:
                    continue
                try:
                    distance = int(max(v) - min(v))
                except TypeError as e:
                    # An entry in `v` has symbolic components, e.g. `x_m + 2`
                    if len(set(v)) == 1:
                        continue
                    else:
                        # Worst-case scenario, we rarely end up here
                        # Resort to the fast vector-based comparison machinery
                        # (rather than the slower sympy.simplify)
                        items = [Vector(i) for i in v]
                        distance, = vmax(*items) - vmin(*items)
                        if not is_integer(distance):
                            raise ValueError('Distrance is not an integer') from e
                ret[d] = max(ret[d], distance)

        return ret

    @property
    def pivot(self):
        """
        A deterministically chosen reference for this Group.
        """
        return self[0]

    @property
    def dimensions(self):
        return frozenset(self.diameter)

    @property
    def dimensions_translated(self):
        return frozenset(d for d, v in self.diameter.items() if v > 0)

    @property
    def naliases(self):
        na = len(self._items)

        udims = set().union(*[unbounded(c.expr) for c in self._items])
        sdims = [d for d in udims if d.is_Stencil]
        implicit = int(np.prod([i._size for i in sdims]))

        return na*max(implicit, 1)

    @cached_property
    def _pivot_legal_rotations(self):
        """
        All legal rotations along each Dimension for the Group pivot.
        """
        ret = {}
        for d, (maxd, mini) in self._pivot_legal_shifts.items():
            # Rotation size = mini (min-increment) - maxd (max-decrement)
            v = mini - maxd

            # Build the table of all possible rotations
            m = make_rotations_table(d, v)

            distances = []
            for rotation in m:
                # Distance of the rotation `i` from `c`
                distance = maxd - rotation.lower
                assert distance == mini - rotation.upper
                distances.append(distance)

            ret[d] = list(zip(m, distances, strict=True))

        return ret

    @cached_property
    def _pivot_min_intervals(self):
        """
        The minimum Interval along each Dimension such that by evaluating the
        pivot, all other items are evaluated too.
        """
        c = self.pivot

        ret = defaultdict(lambda: [np.inf, -np.inf])
        for i in self:
            distance = [o.distance(v) for o, v in zip(i.offsets, c.offsets, strict=True)]
            distance = [(d, set(v)) for d, v in LabeledVector.transpose(*distance)]

            for d, v in distance:
                value = v.pop()
                try:
                    ret[d][0] = min(ret[d][0], value)
                    ret[d][1] = max(ret[d][1], value)
                except TypeError:
                    ret[d][0] = min(ret[d][0], 0)
                    ret[d][1] = max(ret[d][1], 0)

        ret = {d: Interval(d, m, M) for d, (m, M) in ret.items()}

        return ret

    @cached_property
    def _pivot_legal_shifts(self):
        """
        The max decrement and min increment along each Dimension such that the
        Group pivot does not go OOB.
        """
        c = self.pivot

        ret = defaultdict(lambda: (-np.inf, np.inf))
        for i, ofs in zip(c.indexeds, c.offsets, strict=True):
            f = i.function
            if f.is_RowWeight:
                # Defined at every row, so never out of bounds
                continue

            for l in ofs.labels:
                if isinstance(l, StencilDimension):
                    continue

                # `f`'s cumulative halo size along `l`
                hsize = sum(f._size_halo[l])

                # Any `ofs`'s shift due to non-[0,0] iteration space
                lower, upper = self._ispace.intervals[l].offsets

                ofs0, ofs1 = extrema(ofs[l])

                try:
                    # Assume `ofs[l]` is a number (typical case)
                    maxd = min(0, max(ret[l][0], -ofs0 - lower))
                    mini = max(0, min(ret[l][1], hsize - ofs1 - upper))

                    ret[l] = (maxd, mini)
                except TypeError:
                    # E.g., `ofs[d] = x_m - x + 5`
                    ret[l] = (0, 0)

        return ret


AliasKey = namedtuple('AliasKey', 'ispace intervals dtype guards properties')
Variant = namedtuple('Variant', 'schedule exprs')


class Alias:

    def __init__(self, pivot, aliaseds, intervals, distances, score,
                 read_intervals=None):
        self.pivot = pivot
        self.aliaseds = aliaseds
        self.intervals = intervals
        self.distances = distances
        self.score = score
        # Within `intervals`, those where the alias is read (see `lower_aliases`)
        self.read_intervals = intervals if read_intervals is None else read_intervals

    def __repr__(self):
        return f"Alias<<{self.pivot}>>"

    @property
    def free_symbols(self):
        return self.pivot.free_symbols

    @property
    def is_frame(self):
        """
        An Alias is said to be a "frame" if the `distances` of the `aliaseds`
        expressions from the `pivot` form a frame in the linear algebra sense.
        In essence, any two distances are either orthogonal or one is a multiple
        of the other by a scalar constant (i.e., a "redundant" vector w.r.t. a basis).
        """
        # NOTE: derivative => frame
        # but: frame NOT => derivative (e.g., `(1, 0, 1)`, `(0, 1, 0)`, `(2, 0, 2)` is
        # a frame, but clearly it doesn't stem from a derivative, at least not a classic
        # one. Unless perhaps one uses rotated derivatives -- but this is another story,
        # and our DSL doesn't support them yet)

        # NOTE: invariants are generally not frames. They could stem from nested
        # derivatives, thus having a non-centered access in multiple dimensions
        # E.g., `sqrt(delta[x + 5, y + 5, z + 4])` and `sqrt(delta[x + 5, y + 3, z + 4])`
        # with one possible pivot being `sqrt(delta[x + 4, y + 4, z + 4])`

        # NOTE: below is a sufficient but not necessary condition to be a frame. In
        # particular, it is a sufficient condition to be a derivative

        return all(len([e for e in i if e != 0]) <= 1 for i in self.distances)


class AliasList:

    def __init__(self, aliases=None):
        if aliases is None:
            self._list = []
        else:
            self._list = list(aliases._list)

    def __repr__(self):
        if self._list:
            return "AliasList<\n  {}\n>".format(",\n  ".join(str(i) for i in self._list))
        else:
            return "<>"

    def __len__(self):
        return self._list.__len__()

    def __iter__(self):
        yield from self._list

    def add(self, pivot, aliaseds, intervals, distances, score, read_intervals=None):
        assert len(aliaseds) == len(distances)
        self._list.append(Alias(pivot, aliaseds, intervals, distances, score,
                                read_intervals))

    def update(self, aliases):
        self._list.extend(aliases)

    def filter(self, key):
        for i in list(self._list):
            if not key(i):
                self._list.remove(i)

    @property
    def aliaseds(self):
        return flatten(i.aliaseds for i in self._list)

    @property
    def is_frame(self):
        """
        An AliasList is said to be a "frame" if all of its Aliases are frames.
        """
        return all(i.is_frame for i in self._list)


class ScheduledAlias(tuple, Reconstructable):

    __rkwargs__ = ('pivot', 'writeto', 'ispace', 'aliaseds', 'indicess', 'guards')

    def __new__(cls, pivot=None, writeto=None, ispace=None, aliaseds=None,
                indicess=None, guards=None):
        obj = super().__new__(cls, (pivot, writeto, ispace, aliaseds, indicess,
                                    guards))

        assert len(aliaseds) > 0
        assert len(aliaseds) == len(indicess)

        obj.pivot = pivot
        obj.writeto = writeto
        obj.ispace = ispace
        obj.aliaseds = aliaseds
        obj.indicess = indicess
        obj.guards = guards

        return obj

    def __repr__(self):
        return f"ScheduledAlias<<{self.pivot}>>"

    __str__ = __repr__

    @property
    def dimensions(self):
        return self.writeto.itdims

    @property
    def active_dims(self):
        """
        The active Dimensions used to populate the temporary.

        The write-to space may be relaxed for storage sizing, while the
        temporary still has to be indexed with the active iteration Dimension.
        """
        bdims = [d for d in self.ispace.itdims if d.is_Block]
        depth = max([d._depth for d in bdims], default=0)
        mapper = {d.root: d for d in bdims if d._depth == depth}

        mapper.update({d.root: d for d in self.ispace.itdims
                       if d.is_AbstractSub or d.is_Rows})

        return tuple(mapper.get(d.root, d) for d in self.writeto.itdims)


class Schedule(tuple):

    def __new__(cls, *items, dmapper=None, rmapper=None, is_frame=False):
        obj = super().__new__(cls, items)

        obj.dmapper = dmapper or {}
        obj.rmapper = rmapper or {}
        obj.is_frame = is_frame

        return obj

    def rebuild(self, *items, dmapper=None, rmapper=None, is_frame=False):
        return Schedule(
            *items,
            dmapper=dmapper or self.dmapper,
            rmapper=rmapper or self.rmapper,
            is_frame=is_frame or self.is_frame
        )

    @cached_property
    def cost(self):
        # Not just the sum for the individual items' cost! There might be
        # redundancies, which we factor out here...
        counter = generator()
        make = lambda _: Symbol(name=f'dummy{counter()}', dtype=np.float32)

        tot = 0
        for v in as_mapper(self, lambda i: i.ispace).values():
            exprs = [i.pivot for i in v]
            tot += estimate_cost(_cse(exprs, make), True)

        return tot


def make_rotations_table(d, v):
    """
    All possible rotations of `range(v+1)`.
    """
    m = np.array([[j-i if j > i else 0 for j in range(v+1)] for i in range(v+1)])
    m = (m - m.T)[::-1, :]

    # Shift the table so that the middle rotation is at the top
    m = np.roll(m, int(-np.floor(v/2)), axis=0)

    # Turn into a more compact representation as a list of Intervals
    m = [Interval(d, min(i), max(i)) for i in m]

    return m


def cit(ispace0, ispace1):
    """
    The Common IterationIntervals of two IterationSpaces.
    """
    found = []
    for it0, it1 in zip(ispace0.itintervals, ispace1.itintervals, strict=True):
        if it0 == it1:
            found.append(it0)
        else:
            break
    return tuple(found)


def split_coeff(expr):
    """
    Split potential derivative coefficients and arguments into two groups.
    """
    # TODO: Once we'll be able to keep Derivative intact down to this point,
    # we won't probably need this function anymore, because, in essence, what
    # this function is doing is reconstructing prematurely lowered information
    grids = {getattr(i.function, 'grid', None) for i in expr.free_symbols} - {None}
    if len(grids) != 1:
        return [], None
    grid = grids.pop()

    maybe_coeff = []
    others = []
    for a in expr.args:
        indexeds = [i for i in a.free_symbols if i.is_Indexed]
        if all(not set(grid.dimensions) <= set(i.function.dimensions) for i in indexeds):
            maybe_coeff.append(a)
        else:
            others.append(a)

    return maybe_coeff, others


def untranslatable(expr):
    """
    The unbound StencilDimensions of `expr` appearing outside of any Indexed,
    which translating `expr` into an alias would not shift. `retrieve_dimensions`
    does not look within Indexeds, so the intersection with `unbounded(expr)`
    leaves out those appearing only in Indexeds, which are translated.
    """
    return unbounded(expr) & retrieve_dimensions(expr, mode='unique')


def nredundants(ispace, expr):
    """
    The number of redundant Dimensions in `ispace` for `expr`. A Dimension is
    redundant if it defines an iteration space for `expr` while not appearing
    among its free symbols. Note that the converse isn't generally true: there
    could be a Dimension that does not appear in the free symbols while defining
    a non-redundant iteration space (e.g., a BlockDimension or a reduction).
    """
    iterated = {i.dim for i in ispace}
    used = {i for i in expr.free_symbols if i.is_Dimension}

    # "Short" dimensions won't count
    key0 = lambda d: d.is_Sub and d.local
    # StencilDimensions are like an inlined iteration space so they won't count
    key1 = lambda d: d.is_Stencil
    key = lambda d: key0(d) or key1(d)
    iterated = {d for d in iterated if not key(d)}
    used = {d for d in used if not key(d)}

    iterated = {d.root for d in iterated}
    used = {d.root for d in used}

    return len(iterated) - (len(used))


def wset(exprs):
    """
    Extract the working set out of a set of equations.
    """
    return {i.function for i in flatten([e.free_symbols for e in as_tuple(exprs)])
            if i.function.is_AbstractFunction}


def deindexify(expr):
    """
    Strip away Indexed and indices from an expression, turning them into Functions.
    This means that e.g. `deindexify(f[x+2]*3) == deindexify(f[x-4]*3) == f(x)*3`.
    This function returns a mapper that binds the de-indexified sub-expressions to
    the original counterparts.
    """
    return _deindexify(expr)[1]


@singledispatch
def _deindexify(expr):
    args = []
    mapper = defaultdict(list)
    for a in expr.args:
        arg, m = _deindexify(a)
        args.append(arg)
        for k, v in m.items():
            mapper[k].extend(v)

    rexpr = reuse_if_untouched(expr, args)
    if rexpr is not expr:
        mapper[rexpr] = [expr]

    return rexpr, mapper


@_deindexify.register(sympy.Number)
@_deindexify.register(sympy.Symbol)
@_deindexify.register(sympy.Function)
def _(expr):
    return expr, {}


@_deindexify.register(Indexed)
def _(expr):
    return expr.function, {}


class SubIterMapper(dict):

    def make(self, d):
        """
        Create a sub-iterator for the BlockDimension `d`.

        For example, in `r[xs][ys][z]`  both `xs` and `ys` must be initialized such
        that all accesses are within bounds. This requires traversing the hierarchy
        of BlockDimensions to set `xs` (`ys`) in a way that consecutive blocks access
        consecutive regions in `r` (e.g., trivially `xs=0` with `blocklevels=1`;
        `xs=x0_blk1-x0_blk0` with `blocklevels=2`; and so on).
        """
        if not d.is_Block:
            raise ValueError(f"Expected BlockDimension, got `{type(d)}`")

        try:
            return self[d]
        except KeyError:
            pass

        pd = d.parent

        if pd.parent.is_Block:  # noqa SIM108
            # A BlockDimension in between BlockDimensions
            m = d.symbolic_min - pd.symbolic_min
        else:
            m = 0

        name = f"{d.name}s"
        di = self[d] = IncrDimension(name, d, m, pd.symbolic_size, 1, pd.step)

        return di


def _waits(cluster, readers):
    """
    The syncs of `cluster`, a temporary of `readers`, with the WaitLocks of `readers`
    along its Dimensions.
    """
    dimensions = set(cluster.ispace.dimensions)
    waits = [{d: [s for s in v if isinstance(s, WaitLock)]}
             for c in readers for d, v in c.syncs.items() if d in dimensions]
    return normalize_syncs(cluster.syncs, *waits)
