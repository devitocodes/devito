from collections import Counter, defaultdict
from functools import cached_property
from itertools import combinations, groupby

from devito.finite_differences import IndexDerivative
from devito.ir.clusters import Cluster, ClusterGroup, Queue
from devito.ir.support import (
    InitArray, PrefetchUpdate, ReleaseLock, Scope, SyncArray, WaitLock, WithLock,
    null_ispace
)
from devito.symbolics import search
from devito.tools import (
    DAG, CacheInstances, as_tuple, flatten, frozendict, memoized_func, timed_pass
)

__all__ = ['fuse']


# No hazard: fusion may proceed.
NO_HAZARD = None
# Ordering hazard: preserve program order.
EDGE = 'edge'
# Output dependence not carried by the prefix: preserve program order, while
# fission along the prefix remains legal.
OUTPUT = 'output'
# Prefix anti-dependence: break the execution flow across the pair.
BREAK = 'break'


@memoized_func(scope='build')
def _fusion_hazards(scope0, scope1, prefix):
    """
    Classify the dependence hazard that would arise from fusing two scopes.
    """
    scope = Scope.from_scopes(scope0, scope1)
    if scope is None:
        return NO_HAZARD

    anti = False
    for i in scope.d_anti_gen():
        if i.cause & prefix:
            return BREAK
        anti = True

    if anti:
        return EDGE

    for i in scope.d_flow_gen():
        if not (i.cause & prefix):
            return EDGE

    # A carried output dependence takes precedence over any non-carried one
    causes = [i.cause for i in scope.d_output_gen()]
    if any(c & prefix for c in causes):
        return EDGE
    elif causes:
        return OUTPUT

    return NO_HAZARD


def _shares_invariant(c0, c1, d):
    """
    True if some storage not indexed by `d` is written by either Cluster and
    accessed by the other, False otherwise. Aliased storage (e.g., reused
    buffers) is assumed to share one Function object.
    """
    # Wild Clusters (e.g., HaloTouches) never share a loop; they still end up
    # within a unit spanning them
    if c0.is_wild or c1.is_wild:
        return False

    # E.g., `u(t, x)` is indexed by `time`, through the SteppingDimension `t`
    def invariant(functions):
        return {f for f in functions if not any(d in i._defines for i in f.dimensions)}

    accessed0 = set(c0.scope.writes) | set(c0.scope.reads)
    accessed1 = set(c1.scope.writes) | set(c1.scope.reads)

    return bool(invariant(c0.scope.writes) & accessed1 or
                invariant(c1.scope.writes) & accessed0)


class Keys(CacheInstances):

    """
    Provide different kind of keys for Clusters (ClusterGroups) to be used in
    topological reordering and fusion.
    """

    def __init__(self, c, fuse_tasks):
        self.c = c
        self.fuse_tasks = fuse_tasks

    @property
    def first(self):
        return self.c[0]

    @property
    def last(self):
        return self.c[-1]

    @cached_property
    def itintervals(self):
        return self.c.ispace.itintervals

    @cached_property
    def guards(self):
        return self.c.guards if any(self.c.guards) else None

    @cached_property
    def syncs(self):
        mapper = defaultdict(set)
        for d, v in self.c.syncs.items():
            for s in v:
                if isinstance(s, PrefetchUpdate):
                    continue
                elif isinstance(s, WaitLock) and not self.fuse_tasks:
                    # NOTE: A mix of Clusters w/ and w/o WaitLocks can safely
                    # be fused, as in the worst case scenario the WaitLocks
                    # get "hoisted" above the first Cluster in the sequence
                    continue
                elif isinstance(s, (InitArray, SyncArray, WaitLock, ReleaseLock)):
                    mapper[d].add(type(s))
                elif isinstance(s, WithLock) and self.fuse_tasks:
                    # NOTE: Different WithLocks aren't fused unless the user
                    # explicitly asks for it
                    mapper[d].add(type(s))
                else:
                    mapper[d].add(s)
            if d in mapper:
                mapper[d] = frozenset(mapper[d])
        return frozendict(mapper)

    @cached_property
    def strict(self):
        return (self.itintervals, self.guards, self.syncs)

    @cached_property
    def weak(self):
        c = self.c

        # Clusters representing HaloTouches should get merged, if possible
        weak = [c.is_halo_touch]

        # If there are writes to thread-shared object, make it part of the key.
        # This will promote fusion of non-adjacent Clusters writing to (some
        # form of) shared memory, which in turn will minimize the number of
        # necessary barriers. Same story for reads from thread-shared objects
        weak.extend([
            any(f._mem_shared for f in c.scope.writes),
            any(f._mem_shared for f in c.scope.reads)
        ])
        weak.append(c.properties.is_core_init())

        # Prefetchable Clusters should get merged, if possible
        weak.append(c.is_glb_load_to_mem_shared)

        # Promoting adjacency of IndexDerivatives will maximize their reuse
        weak.append(any(search(c.exprs, IndexDerivative)))

        # Promote adjacency of Clusters with same guard
        weak.append(c.guards)

        return tuple(weak)

    @cached_property
    def full(self):
        return self.strict + self.weak

    @cached_property
    def type(self):
        # `full` is necessary, not sufficient, for fusion (see `Cluster.from_clusters`),
        # e.g. the SubDimensions of different SubDomains compare equal there.
        # HaloTouches never fuse, so they don't type a ClusterGroup
        clusters = [c for c in flatten([self.c]) if not c.is_halo_touch] or [self.c]
        return (self.full, self.c.dtype, clusters[0].ispace.itdims,
                clusters[-1].ispace.itdims)


class Fusion(Queue):

    """
    Fuse Clusters with compatible IterationSpace.
    """

    _q_guards_in_key = True
    _q_syncs_in_key = True

    def __init__(self, toposort, options=None):
        options = options or {}

        self.toposort = toposort
        self.fuse_tasks = options.get('npthreads') is not None

        super().__init__()

    def process(self, clusters):
        cgroups = [ClusterGroup(c, c.ispace) for c in clusters]
        cgroups = self._process_fdta(cgroups, 1)
        clusters = ClusterGroup.concatenate(*cgroups)
        return clusters

    def callback(self, cgroups, prefix):
        # Toposort to maximize fusion
        if self.toposort:
            clusters = self._toposort(cgroups, prefix)
            if self.toposort == 'nofuse':
                return [clusters]
        else:
            clusters = ClusterGroup(cgroups)

        # Fusion
        key = lambda c: self._key(c).type
        processed = []
        for _, group in groupby(clusters, key=key):
            g = list(group)

            for maybe_fusible in self._apply_heuristics(g):
                try:
                    # Perform fusion
                    processed.append(Cluster.from_clusters(*maybe_fusible))
                except ValueError:
                    # We end up here if, for example, some Clusters have same
                    # iteration Dimensions but different (partial) orderings
                    processed.extend(maybe_fusible)

        # Maximize effectiveness of topo-sorting at next stage by only
        # grouping together Clusters characterized by data dependencies, output
        # dependences aside, which only impose an order, enforced at the next stage
        if self.toposort and prefix:
            dag = self._build_dag(processed, prefix, outputs=False)
            mapper = dag.connected_components(enumerated=True)
            groups = groupby(processed, key=mapper.get)
            return [ClusterGroup(tuple(g), prefix) for _, g in groups]
        else:
            return [ClusterGroup(processed, prefix)]

    def _key(self, c):
        return Keys(c, self.fuse_tasks)

    def _apply_heuristics(self, clusters):
        # We know at this point that `clusters` are potentially fusible since
        # they have same `_key`, but should we actually fuse them? In most cases
        # yes, but there are exceptions...

        # 1) Consider the following scenario with three Clusters:
        #  c0[no syncs]
        #  c1[WaitLock]
        #  c2[no syncs]
        # Then we return two groups [[c0], [c1, c2]] rather than a single group
        # [[c0, c1, c2]] because this way c0 can be computed without having to
        # wait on a lock for a longer period
        processed = []

        group = []
        flag = False  # True -> need to dump before creating a new group

        def dump():
            processed.append(tuple(group))
            group[:] = []

        for c in clusters:
            if any(isinstance(i, WaitLock) for i in flatten(c.syncs.values())):
                if flag:
                    dump()
                    flag = False
            else:
                flag = True
            group.append(c)
        dump()

        # 2) Don't group HaloTouch's
        groups, processed = processed, []
        for group in groups:
            for flag, minigroup in groupby(group, key=lambda c: c.is_wild):
                if flag:
                    processed.extend([(c,) for c in minigroup])
                else:
                    processed.append(tuple(minigroup))

        return processed

    def _toposort(self, cgroups, prefix):
        # If not enough ClusterGroups to do anything meaningful, don't waste time
        if len(cgroups) <= 2:
            return ClusterGroup(cgroups, prefix)

        # Are there any ClusterGroups that could potentially be topologically
        # reordered? If not, do not waste time
        counter = Counter(self._key(cg).type for cg in cgroups)
        if len(counter.most_common()) == 1 or \
           not any(v > 1 for it, v in counter.most_common()):
            return ClusterGroup(cgroups, prefix)

        dag = self._build_dag(cgroups, prefix)

        return ClusterGroup(self._typed_fusion(cgroups, dag, prefix), prefix)

    def _typed_fusion(self, cgroups, dag, prefix):
        """
        Order `cgroups` via ordered typed fusion [Kennedy & McKinley, 1993]. One type
        (see `Keys.type`) at a time, in order of first appearance, each ClusterGroup
        joins the first group of its type that it may fuse with, i.e. no fence or
        anti-dependence along `prefix` lies between them, and the contracted DAG stays
        acyclic. With more than one type per ClusterGroup (see `_types`), each pass
        merges whole groups of the previous one. Groups are then emitted
        contiguously, in topological order.

        Examples
        --------
        With `u0, v0` and `u1, v1` over a left and a right SubDomain, conservative
        WAWs `u0 -> u1`, `v0 -> v1`, and HaloTouches `h0, h1` for `v`:

            u0 u1 h0 v0 h1 v1    --->    h0 u0 v0 h1 u1 v1

        That is two loop nests, while the greedy choice of `u1` after `u0` gives four.
        """
        prefix = frozenset(i.dim for i in as_tuple(prefix))
        pos = {cg: n for n, cg in enumerate(cgroups)}

        # A group is identified by its head, i.e. its first member, as within a type
        # groups are visited in order
        head = {cg: cg for cg in cgroups}
        members = {cg: [cg] for cg in cgroups}

        def successors(g):
            return {head[i] for cg in members[g] for i in dag.downstream(cg)} - {g}

        # ponytail: DFS per candidate, incremental reachability if `cgroups` grows
        def indirect(src, dst):
            # Is there a path `src -> ... -> dst` through some other group?
            stack = list(successors(src) - {dst})
            seen = set(stack)
            while stack:
                g = stack.pop()
                if g is dst:
                    return True
                stack.extend(successors(g) - seen)
                seen.update(stack)
            return False

        def fusible(g, h):
            if not self._compatible(members[g], members[h]):
                return False

            # No fence or anti-dependence along `prefix` in between
            both = sorted(members[g] + members[h], key=pos.get)
            if any(i.scope.has_barrier
                   for i in cgroups[pos[both[0]]:pos[both[-1]]+1]):
                return False
            if any(_fusion_hazards(i.sync_scope, j.sync_scope, prefix) == BREAK
                   for i, j in combinations(both, 2)
                   if (i in members[g]) != (j in members[g])):
                return False

            # A direct edge only fixes the order of `g` and `h`, an indirect path
            # would make the contracted DAG cyclic
            return not (indirect(g, h) or indirect(h, g))

        # One pass per type, finest first, each merging the groups of the previous
        for key in self._types():
            # Wild ClusterGroups (e.g., HaloTouches) never fuse, so they get no type
            types = defaultdict(list)
            for g in list(members):
                if not g.is_wild:
                    types[key(g)].append(g)

            for nodes in types.values():
                groups = []
                for h in nodes:
                    g = next((g for g in groups if fusible(g, h)), None)
                    if g is None:
                        groups.append(h)
                    else:
                        for cg in members[h]:
                            head[cg] = g
                        members[g].extend(members.pop(h))

        # Ready wild groups go first, as they would otherwise split the loops shared
        # by the groups around them; then, stability
        def choose_element(queue, scheduled):
            g = min(queue, key=lambda g: (not g.is_wild, pos[g]))
            queue.remove(g)
            return g

        quotient = DAG(nodes=list(members),
                       edges=[(g, h) for g in members for h in successors(g)])
        return flatten(sorted(members[g], key=pos.get)
                       for g in quotient.topological_sort(choose_element))

    def _types(self):
        # The typing passes of `_typed_fusion`
        return (lambda cg: self._key(cg).type,)

    def _compatible(self, g, h):
        # The IterationSpaces may have been constrained to prevent fusion (e.g.,
        # of non-adjacent stencil Clusters); HaloTouches never fuse, so they don't
        # constrain it
        return all(c0.ispace.is_compatible(c1.ispace)
                   for c0 in flatten(g) if not c0.is_halo_touch
                   for c1 in flatten(h) if not c1.is_halo_touch)

    def _build_dag(self, cgroups, prefix, outputs=True):
        """
        A DAG representing the data dependences across the ClusterGroups within
        a given scope. With `outputs=False`, output dependences not carried by
        `prefix` are ignored, as they don't prevent fission.
        """
        prefix = frozenset(i.dim for i in as_tuple(prefix))

        dag = DAG(nodes=cgroups)
        for n, cg0 in enumerate(cgroups):
            # Track whether there is any fence between `cg0` and the current `cg1`.
            fenced = cg0.scope.has_barrier

            for n1, cg1 in enumerate(cgroups[n+1:], start=n+1):
                fenced = fenced or cg1.scope.has_barrier

                hazard = _fusion_hazards(cg0.sync_scope, cg1.sync_scope, prefix)
                if hazard == OUTPUT and not outputs:
                    hazard = NO_HAZARD
                if not (hazard or fenced):
                    continue

                # Anti-dependences along `prefix` break the execution flow
                # (intuitively, "the loop nests are to be kept separated")
                # * All ClusterGroups between `cg0` and `cg1` must precede `cg1`
                # * All ClusterGroups after `cg1` cannot precede `cg1`
                if hazard == BREAK:
                    for cg2 in cgroups[n:n1]:
                        dag.add_edge(cg2, cg1)
                    for cg2 in cgroups[n1+1:]:
                        dag.add_edge(cg1, cg2)
                    break
                elif fenced or hazard in (EDGE, OUTPUT):
                    # Any anti- and iaw-dependences impose that `cg1` follows `cg0`,
                    # i.e. preserve program order. Fences have the same effect
                    dag.add_edge(cg0, cg1)

        return dag


class Reorder(Fusion):

    """
    Reorder Clusters, outermost level first, such that those that may share a
    loop are contiguous before the next level is divided. Each level sees single
    Clusters rather than the groups fixed at inner levels, which `Fusion` with
    `toposort=True` reorders as indivisible units.
    """

    def __init__(self, options=None):
        super().__init__(True, options)

    def process(self, clusters):
        # `_process_fatd` applies `callback` from depth 1, i.e. not at the root
        return self._process_fatd(self.callback(clusters, null_ispace), 1)

    def callback(self, clusters, prefix):
        # Each unit may share the loop one level down
        depth = len(prefix) + 1
        cgroups = [ClusterGroup(u, u[0].ispace[:depth])
                   for u in self._units(clusters, depth)]
        if len(cgroups) <= 2:
            return clusters

        dag = self._build_dag(cgroups, prefix)

        return flatten(self._typed_fusion(cgroups, dag, prefix))

    def _units(self, clusters, depth):
        """
        Split `clusters` into indivisible units. Clusters sharing the loop one level
        down through storage that loop doesn't index (e.g., a contracted temporary
        `r[y]` within `x`) must keep sharing it, as `Scope` can't see that each
        iteration overwrites what the previous iteration read. Such a pair, and all
        Clusters in between, make one unit.
        """
        units = []
        for k, g in groupby(clusters, key=lambda c: self._make_key(c, depth)):
            g = list(g)

            # The last Cluster that each Cluster must stay with
            reach = list(range(len(g)))
            if len(k[0]) == depth:
                d = k[0][-1].dim
                # ponytail: all pairs per loop, per-Function spans if runs grow
                for i, j in combinations(range(len(g)), 2):
                    if _shares_invariant(g[i], g[j], d):
                        reach[i] = j

            unit, stop = [], -1
            for n, c in enumerate(g):
                unit.append(c)
                stop = max(stop, reach[n])
                if n == stop:
                    units.append(unit)
                    unit = []

        return units

    def _types(self):
        # Then, above a Cluster's innermost level, merge the groups that may
        # share a loop, e.g. `a[x, y]` and `c[x, z]` may share `x`
        def level(cg):
            key = self._key(cg)
            return key.full if len(cg.ispace) < len(cg[0].ispace) else key.type

        return (*super()._types(), level)

    def _compatible(self, g, h):
        # Unless the tasks are to be fused, Clusters handing over to asynchronous
        # tasks stay in program order, as gathering them would delay the tasks'
        # activation, e.g. two `WaitLock` copies `b0 = u; b1 = u` would move both
        # `ReleaseLock`s after `b1 = u`
        locks = (WaitLock, ReleaseLock, WithLock)
        if not self.fuse_tasks and \
           any(isinstance(s, locks)
               for c in flatten([g, h]) for s in flatten(c.syncs.values())):
            return False

        # Only the loops to be shared, i.e. those of the ClusterGroups
        n0 = len(g[0].ispace)
        n1 = len(h[0].ispace)
        return all(c0.ispace[:n0].is_compatible(c1.ispace[:n1])
                   for c0 in flatten(g) for c1 in flatten(h))


@timed_pass()
def fuse(clusters, toposort=False, options=None):
    """
    Clusters fusion.

    If `toposort=True`, then the Clusters are reordered to maximize the likelihood
    of fusion; the new ordering is computed such that all data dependencies are
    honored.

    If `toposort='maximal'`, then `toposort` is performed, iteratively, multiple
    times to actually maximize Clusters fusion. Hence, this is more aggressive than
    `toposort=True`.

    If `toposort='topdown'`, then the Clusters are reordered from the outermost
    level inwards, so that each level is divided after its reordering, and then
    fused. Unlike `toposort=True`, Clusters made adjacent at an outer level may
    then fuse at the inner ones too.
    """
    if toposort == 'topdown':
        clusters = Reorder(options).process(clusters)
        return Fusion(False, options).process(clusters)
    elif toposort != 'maximal':
        return Fusion(toposort, options).process(clusters)

    nxt = clusters
    while True:
        nxt = fuse(clusters, toposort='nofuse', options=options)
        if all(c0 is c1 for c0, c1 in zip(clusters, nxt, strict=True)):
            break
        clusters = nxt
    clusters = fuse(clusters, toposort=False, options=options)

    return clusters
