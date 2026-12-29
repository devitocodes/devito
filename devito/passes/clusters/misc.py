from itertools import combinations, groupby, product

from devito.ir.clusters import Queue, cluster_pass
from devito.ir.support import SEPARABLE, Scope
from devito.passes.clusters.utils import in_critical_region
from devito.symbolics import pow_to_mul, retrieve_indexed
from devito.tools import Stamp, flatten, timed_pass
from devito.types import Hyperplane

__all__ = ['Lift', 'fission', 'fission_writes', 'optimize_hyperplanes',
           'optimize_pows']


class Lift(Queue):

    """
    Remove invariant Dimensions from Clusters to avoid redundant computation.

    Notes
    -----
    This is analogous to the compiler transformation known as
    "loop-invariant code motion".
    """

    @timed_pass(name='lift')
    def process(self, elements):
        return super().process(elements)

    def callback(self, clusters, prefix):
        if not prefix:
            # No iteration space to be lifted from
            return clusters
        dim = prefix[-1].dim

        hope_invariant = dim._defines
        outer = set().union(*[i.dim._defines for i in prefix[:-1]])

        lifted = []
        processed = []
        for n, c in enumerate(clusters):
            # Storage-related dependences, such as those induced by reduction
            # increments, prevent lifting
            if any(dep.is_storage_related(dim) for dep in c.scope.d_all_gen()):
                processed.append(c)
                continue

            # Synchronization prevents lifting
            if any(c.syncs.get(d) for d in dim._defines) or \
               in_critical_region(c, clusters):
                processed.append(c)
                continue

            # Is `c` a real candidate -- is there at least one invariant Dimension?
            if any(d._defines & hope_invariant for d in c.exprs_dimensions):
                processed.append(c)
                continue

            impacted = set(processed) | set(clusters[n+1:])

            # None of the Functions appearing in a lifted Cluster can be written to
            if any(c.functions & set(i.scope.writes) for i in impacted):
                processed.append(c)
                continue

            # All of the inner Dimensions must appear in the write-to region
            # otherwise we would violate data dependencies. Consider
            #
            # 1)                2)                        3)
            # for i             for i                     for i
            #   for x             for x                     for x
            #     r = f(a[x])       for y                     for y
            #                         r[x] = f(a[x, y])         r[x, y] = f(a[x, y])
            #
            # In 1) and 2) lifting is infeasible; in 3) the statement can
            # be lifted outside the `i` loop as `r`'s write-to region contains
            # both `x` and `y`
            xed = {d._defines for d in c.exprs_dimensions if d not in outer}
            if not all(i & set(w.dimensions) for i, w in product(xed, c.scope.writes)):
                processed.append(c)
                continue

            # The contracted iteration and data spaces
            key = lambda d: d not in hope_invariant
            ispace = c.ispace.project(key)

            # Optimization: if not lifting from the innermost Dimension, we can
            # safely reset the `ispace` to expose potential fusion opportunities
            try:
                if c.ispace.innermost.dim not in hope_invariant:
                    ispace = ispace.reset()
            except IndexError:
                pass

            properties = c.properties.filter(key)

            # If `c` is made of scalar expressions within guards, then we must keep
            # it close to the adjacent Clusters for correctness
            if c.is_scalar and c.guards and ispace:
                processed.append(c.rebuild(ispace=ispace, properties=properties))
            else:
                lifted.append(c.rebuild(ispace=ispace, properties=properties))

        return lifted + processed


@cluster_pass(mode='all')
def optimize_pows(cluster, *args):
    """
    Convert integer powers into Muls, such as ``a**2 => a*a``.
    """
    return cluster.rebuild(exprs=pow_to_mul(cluster.exprs))


class Fission(Queue):

    """
    Implement Clusters fission. For more info refer to fission.__doc__.
    """

    def callback(self, clusters, prefix):
        if not prefix or len(clusters) == 1:
            return clusters

        d = prefix[-1].dim

        # Do not waste time if definitely illegal
        if any(c.properties.is_sequential(d) for c in clusters):
            return clusters

        # Do not waste time if definitely nothing to do
        if all(len(prefix) == len(c.ispace) for c in clusters):
            return clusters

        # Analyze and abort if fissioning would break a dependence
        scope = Scope(flatten(c.exprs for c in clusters))
        if any(d._defines & dep.cause or dep.is_reduce(d) or dep.is_local
               for dep in scope.d_all_gen()):
            return clusters

        processed = []
        for it, g in groupby(clusters, key=lambda c: self._key(c, prefix)):
            group = list(g)

            try:
                test0 = any(c.properties.is_sequential(it.dim) for c in group)
            except AttributeError:
                # `it` is None because `c`'s IterationSpace has no `d` Dimension
                test0 = True

            if test0:
                # Heuristic: no gain from fissioning if unable to ultimately
                # increase the number of collapsible iteration spaces, hence give up
                processed.extend(group)
            else:
                stamp = Stamp()
                for c in group:
                    ispace = c.ispace.lift(d, stamp)
                    processed.append(c.rebuild(ispace=ispace))

        return processed

    def _key(self, c, prefix):
        try:
            index = len(prefix)
            it = c.ispace[index]
            return it
        except IndexError:
            return None


@timed_pass()
def fission(clusters):
    """
    Clusters fission.

    Currently performed in the following cases:

        * Trade off data locality for parallelism, e.g.

          .. code-block::

            for x              for x
              for y1             for y1
                ..                 ..
              for y2     -->   for x
                ..               for y2
                                   ..
    """
    return Fission().process(clusters)


@timed_pass()
def fission_writes(clusters):
    """
    Split the Clusters writing more than one Function into one Cluster per group
    of Functions sharing scalar temporaries, each in an innermost loop of its own.

        for z                           for z
          r0 = ...                        r0 = ...
          a[z] = f(r0, ...)    -->        a[z] = f(r0, ...)
          b[z] = g(r0, ...)               b[z] = g(r0, ...)
          c[z] = h(...)                 for z
                                          c[z] = h(...)

    Fewer arrays are read in each loop, and nothing is computed twice. A Cluster is
    split only if no dependence runs between its groups, and if it writes no Array.

    Parameters
    ----------
    clusters : tuple of Clusters
        Input Clusters, subject of the pass.
    """
    return [i for c in clusters for i in _fission_writes(c)]


def _fission_writes(cluster):
    """`cluster` split by the groups of Functions it writes, if any."""
    if not cluster.ispace.itdims:
        return [cluster]

    exprs = cluster.exprs
    scalars = {e.lhs: e for e in exprs if e.lhs.is_Symbol}
    writes = [e for e in exprs if not e.lhs.is_Symbol]
    if any(e.lhs.function.is_Array for e in writes):
        return [cluster]
    functions = sorted({e.lhs.function for e in writes}, key=lambda f: f.name)
    if len(functions) < 2:
        return [cluster]

    # The expressions of each Function, with the scalar temporaries they read
    groups = [_with_scalars({e for e in writes if e.lhs.function is f}, scalars)
              for f in functions]

    # Two groups sharing a scalar temporary that reads an array one of them does
    # not read otherwise stay together. Each computes the other shared ones
    merged = True
    while merged:
        merged = False
        for g0, g1 in combinations(groups, 2):
            shared = g0 & g1
            if any(_reads([e]) - _reads(g - shared) for e in shared for g in (g0, g1)):
                groups = [g for g in groups if g not in (g0, g1)] + [g0 | g1]
                merged = True
                break
    if len(groups) < 2:
        return [cluster]

    # No dependence may run between the expressions of two different groups
    for dep in Scope(exprs).d_all_gen():
        source, sink = exprs[dep.source.timestamp], exprs[dep.sink.timestamp]
        if not any(source in g and sink in g for g in groups):
            return [cluster]

    innermost = cluster.ispace.itdims[-1]
    return [cluster.rebuild(exprs=[e for e in exprs if e in g],
                            ispace=cluster.ispace.lift(innermost, Stamp()))
            for g in groups]


def _with_scalars(exprs, scalars):
    """`exprs` with the scalar temporaries in `scalars` they read, in turn."""
    needed = set(exprs)
    queue = list(exprs)
    while queue:
        e = queue.pop()
        for i in e.rhs.free_symbols & set(scalars):
            if scalars[i] not in needed:
                needed.add(scalars[i])
                queue.append(scalars[i])
    return frozenset(needed)


def _reads(exprs):
    """The Functions and arrays `exprs` read."""
    return {i.function for e in exprs for i in retrieve_indexed(e.rhs)}


@timed_pass()
def optimize_hyperplanes(clusters):
    """
    At the moment this is just a dummy no-op pass that we only use
    for testing purposes.
    """
    for c in clusters:
        for k, v in c.properties.items():
            if isinstance(k, Hyperplane) and SEPARABLE in v:
                raise NotImplementedError

    return clusters
