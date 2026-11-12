from devito.ir import ClusterizedEq, Interval, IterationSpace
from devito.symbolics import uxreplace
from devito.tools import flatten, timed_pass
from devito.types import Eq, Inc, Symbol, Temp

__all__ = [
    'lower_local_scatter', 'lower_local_scatters', 'lower_local_sum', 'lower_local_sums'
]


@timed_pass()
def lower_local_sums(clusters, sregistry=None, **kwargs):
    """
    Lower LocalSums into private initializers and guarded accumulations.

    For example, using the interpolation's radius dimension and guard::

        i = CustomDimension('i', 0, 1, 2)
        ci = ConditionalDimension('i', i, indirect=True,
            condition=And(pos + i >= x_m, pos + i <= x_M))
        Eq(rcv[p], LocalSum(w[p, ci]*f[pos + ci], cdims=(ci,)))

    becomes the following computation at each sparse point `p` (pseudocode)::

        sum0 = 0
        for i in range(2):
            if x_m <= pos + i <= x_M:
                sum0 += w[p, i]*f[pos + i]
        rcv[p] = sum0

    The initializer and result stay outside the tap guard, so even a fully
    masked stencil assigns zero to `rcv[p]`.
    """
    processed = []
    for c in clusters:
        if not c.local_sums:
            processed.append(c)
            continue

        for e in c.exprs:
            subs = {}
            for reduction in e.local_sums:
                init, update, value = lower_local_sum(
                    c, uxreplace(reduction, subs), sregistry
                )
                processed.extend([init, update])
                subs[reduction] = value

            expr = uxreplace(e, subs)
            processed.append(c.rebuild(exprs=[expr]))

    return processed


def lower_local_sum(cluster, reduction, sregistry):
    """
    Construct the private initializer and guarded accumulation for one sum.
    """
    value = Temp(name=sregistry.make_name(prefix='sum'), dtype=reduction.dtype)

    expr = reduction.expr
    if reduction.weights is not None:
        expr = uxreplace(expr, {reduction.weights: reduction.weights.base})

    dims = reduction.dimensions
    inner = IterationSpace([Interval(d) for d in dims])
    ispace = IterationSpace.union(
        cluster.ispace, inner, relations=(cluster.ispace.itdims + dims,)
    )

    init = cluster.rebuild(exprs=[Eq(value, 0)])
    # Attach the interpolation's original guards to the accumulation only
    expr = ClusterizedEq(
        Inc(value, expr), ispace=ispace, conditionals=reduction.conditionals
    )

    properties = cluster.properties.sequentialize(dims)

    update = cluster.rebuild(exprs=expr, ispace=ispace, properties=properties)

    return init, update, value


@timed_pass()
def lower_local_scatters(clusters, sregistry=None, **kwargs):
    """
    Lower scatter annotations without changing the enclosing RHS.

    The indexed increment already carries the footprint's loops and guards.

    For example, injecting along a guarded radius dimension::

        i = CustomDimension('i', 0, 1, 2)
        ci = ConditionalDimension('i', i, indirect=True,
            condition=And(pos + i >= x_m, pos + i <= x_M))
        Inc(u[pos + ci], LocalScatter(w[p, ci]*src[p], dimensions=(p, i)))

    becomes the following computation in the existing loop nest (pseudocode)::

        for p in sparse_points:
            for i in range(2):
                if x_m <= pos + i <= x_M:
                    r0 = w[p, i]*src[p]
                    u[pos + i] += r0

    Both statements use the original iteration space and tap guard.
    """
    processed = []
    for c in clusters:
        if c.local_scatters:
            exprs = flatten(lower_local_scatter(e, sregistry) for e in c.exprs)
            c = c.rebuild(exprs=exprs)
        processed.append(c)

    return processed


def lower_local_scatter(eq, sregistry):
    """
    Materialize a scatter's contribution and indexed increment.
    """
    if not eq.local_scatters:
        return (eq,)

    # Resolve inner scatters first so each replacement is scatter-free.
    subs = {}
    for scatter in eq.local_scatters:
        subs[scatter] = uxreplace(scatter.expr, subs)

    rhs = uxreplace(eq.rhs, subs)
    value = Symbol(name=sregistry.make_name(), dtype=eq.dtype)
    return eq.func(value, rhs, operation=None), eq.func(rhs=value)
