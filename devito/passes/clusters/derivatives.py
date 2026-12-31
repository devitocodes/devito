from functools import singledispatch

import numpy as np
from sympy import S

from devito.finite_differences import IndexDerivative, Weights
from devito.ir import Backward, Forward, Interval, IterationSpace, Queue
from devito.passes.clusters.fusion import fuse
from devito.symbolics import (
    BasicWrapperMixin, ListInitializer, reuse_if_untouched, search, uxreplace
)
from devito.tools import dtype_len, extract_dtype, timed_pass
from devito.types import Eq, Inc, Indexed, Symbol, Temp

__all__ = ['lower_index_derivatives']


@timed_pass()
def lower_index_derivatives(clusters, mode=None, **kwargs):
    max_depth = _max_index_derivative_depth(clusters)
    clusters, weights, mapper = _lower_index_derivatives(clusters, **kwargs)

    if not weights:
        return clusters

    if mode != 'noop':
        for _ in range(max_depth):
            clusters = fuse(clusters, toposort='nofuse')
        clusters = fuse(clusters, toposort=False)

    # At this point we can detect redundancies induced by inner derivatives that
    # previously were just not detectable via e.g. plain CSE. For example, if
    # there were two IndexDerivatives such as `(p.dx + m.dx).dx` and `m.dx.dx`
    # then it's only after `_lower_index_derivatives` that they're detectable!
    # TODO: see https://github.com/devitocodes/devito/issues/2306
    clusters = CDE(mapper).process(clusters)

    return clusters


def _lower_index_derivatives(clusters, **kwargs):
    weights = {}
    # The weights by row, by their table and stencil point
    kwargs = {**kwargs, 'row_weights': {}}
    processed = []
    mapper = {}

    def dump(exprs, c):
        if exprs:
            processed.append(c.rebuild(exprs=exprs))
            exprs[:] = []

    for c in clusters:
        exprs = []
        for e in c.exprs:
            # Reuse a mutable output only for a bare derivative. In r = u.dx + 1
            # the addition would overwrite a derivative that CDE may share.
            reusable = set()
            if (isinstance(e.rhs, IndexDerivative) and e.lhs.is_Symbol
                    and e.operation is None and not e.lhs.is_const):
                reusable.add(e.lhs)

            expr, v = _core(e, c, c.ispace, weights, reusable, mapper, **kwargs)

            if v:
                dump(exprs, c)
                processed.extend(v)

            # Reusing the output as the accumulator leaves a redundant r = r
            if e.lhs is not expr.rhs:
                exprs.append(expr)

        dump(exprs, c)

    return processed, weights, mapper


@singledispatch
def _core(expr, c, ispace, weights, reusables, mapper, **kwargs):
    """
    Recursively carry out the core of `lower_index_derivatives` based
    on single-dispatch.
    """
    args = []
    processed = []
    for a in expr.args:
        e, clusters = _core(a, c, ispace, weights, reusables, mapper, **kwargs)
        args.append(e)
        processed.extend(clusters)

    expr = reuse_if_untouched(expr, args)

    return expr, processed


@_core.register(Symbol)
@_core.register(BasicWrapperMixin)
def _(expr, c, ispace, weights, reusables, mapper, **kwargs):
    return expr, []


@_core.register(Indexed)
def _(expr, c, ispace, weights, reusables, mapper, **kwargs):
    sregistry = kwargs['sregistry']

    if expr.function.is_RowWeight:
        return _named_row_weight(expr, kwargs['row_weights'], sregistry), []
    if not isinstance(expr.function, Weights):
        return expr, []

    subs_user = kwargs['subs']

    # FP16 and FP32 derivatives can both use (-1/h_x, 1/h_x). Keying on
    # values alone would let the first derivative choose the dtype for both.
    w0 = expr.function
    key = (w0.dtype, w0.weights)
    try:
        w = weights[key]
    except KeyError:
        name = sregistry.make_name(prefix='w')
        initvalue = tuple(i.subs(subs_user) for i in w0.weights)
        w = weights[key] = w0._rebuild(name=name, initvalue=initvalue)

    rebuilt = expr._subs(w0.indexed, w.indexed)

    return rebuilt, []


def _named_row_weight(expr, row_weights, sregistry):
    """
    `expr`, reading a `RowWeight`, reading that of the same weights and stencil
    point as any other, under a name of the Operator.
    """
    w0 = expr.function
    key = (w0.weights, w0.tap, w0.dimensions, w0.dtype)
    try:
        w = row_weights[key]
    except KeyError:
        w = row_weights[key] = w0._rebuild(name=sregistry.make_name(prefix='rw'))
    return expr._subs(w0.indexed, w.indexed)


@_core.register(IndexDerivative)
def _(expr, c, ispace, weights, reusables, mapper, **kwargs):
    sregistry = kwargs['sregistry']

    known = set(deriv_schedule_registry) | set(deriv_unroll_registry)
    if not known.issuperset(expr.properties):
        raise ValueError("Unknown derivative lowering property")

    cbk0 = _select_callback(expr.properties, deriv_schedule_registry,
                            _lower_index_derivative_base)
    cbk1 = _select_callback(expr.properties, deriv_unroll_registry,
                            _lower_index_derivative_base_unroll)

    # Lower the IndexDerivative
    init, ideriv = cbk0(expr)

    # Create the concrete Weights array, or reuse an already existing one
    # if possible
    w, _ = _core(ideriv.weights, c, ispace, weights, reusables, mapper, **kwargs)

    # Replace the abstract Weights array with the concrete one
    subs = {ideriv.weights.base: w.base}
    init = uxreplace(init, subs)
    ideriv = uxreplace(ideriv, subs)

    # The IterationSpace in which the IndexDerivative will be computed
    dims = ideriv.dimensions

    intervals = [Interval(d) for d in dims]
    directions = {d: Backward if d.backward else Forward for d in dims}
    ispace0 = IterationSpace(intervals, directions=directions)

    # Minimize the amount of integer arithmetic to calculate the various index
    # access functions by enforcing start at 0, e.g. `r0[x + i0 + 2] -> r0[x + i0]`
    base = ideriv.base
    for d in dims:
        ispace0 = ispace0.translate(d, -d._min)
        base = base.subs(d, d + d._min)
    ideriv = ideriv._subs(ideriv.base, base)

    # Should the IndexDerivative be unrolled?
    init, expr, ispace0 = cbk1(init, ideriv, ispace0)

    # The full IterationSpace
    extra = (ispace.itdims + ispace0.itdims,)
    ispace1 = IterationSpace.union(ispace, ispace0, relations=extra)

    # The temporary that will hold the result of the IndexDerivative computation
    # NOTE: created before recursing so that we ultimately get a sound ordering
    dtype = ideriv.dtype
    s = next((s for s in reusables if np.can_cast(s.dtype, dtype)), None)
    if s is None:
        name = sregistry.make_name(prefix='r')
        s = Temp(name=name, dtype=dtype)
    else:
        reusables.remove(s)

    # Go inside `expr` and recursively lower any nested IndexDerivatives
    expr, processed = _core(expr, c, ispace1, weights, reusables, mapper, **kwargs)

    # Finally inject the lowered IndexDerivative
    if init is not None:
        # Broadcast scalar initializers; folded centre terms may already be vectors
        if (n := dtype_len(dtype)) > 1 and dtype_len(extract_dtype(init)) == 1:
            init = ListInitializer(*([init]*n))
        expr0 = Eq(s, init)
        processed.insert(0, c.rebuild(exprs=expr0, ispace=ispace))

        expr1 = Inc(s, expr)
        processed.append(c.rebuild(exprs=expr1, ispace=ispace1))
    else:
        expr1 = Eq(s, expr)
        processed.append(c.rebuild(exprs=expr1, ispace=ispace1))

    # Track the lowered IndexDerivative for subsequent optimization by the caller
    mapper.setdefault(expr, []).append(s)

    return s, processed


def _lower_index_derivative_base(ideriv):
    return S.Zero, ideriv


def _lower_index_derivative_base_unroll(init, ideriv, ispace):
    return init, ideriv.expr, ispace


def _select_callback(properties, registry, default):
    found = properties.intersection(registry)
    if len(found) > 1:
        raise ValueError("Incompatible derivative lowering properties")
    elif found:
        return registry[next(iter(found))]
    else:
        return default


deriv_schedule_registry = {}


deriv_unroll_registry = {}


class CDE(Queue):

    """
    Common derivative elimination.
    """

    _q_guards_in_key = True
    _q_syncs_in_key = True

    def __init__(self, mapper):
        super().__init__()

        self.mapper = {k: v for k, v in mapper.items() if len(v) > 1}

    def process(self, clusters):
        return self._process_fdta(clusters, 1, subs0={}, seen=set())

    def callback(self, clusters, prefix, subs0=None, seen=None):
        subs = {}
        processed = []
        for c in clusters:
            if c in seen:
                processed.append(c)
                continue

            exprs = []
            for e in c.exprs:
                k, v = e.args

                if k in subs0:
                    continue

                try:
                    subs0[k] = subs[v]
                    continue
                except KeyError:
                    pass

                if v in self.mapper:
                    subs[v] = k
                    exprs.append(e)
                else:
                    exprs.append(uxreplace(e, {**subs0, **subs}))

            if exprs:
                processed.append(c.rebuild(exprs=exprs))

        seen.update(processed)

        return processed


# *** Utils


def _max_index_derivative_depth(clusters):
    max_depth = 0

    for c in clusters:
        for i in search(c.exprs, IndexDerivative):
            max_depth = max(max_depth, i.depth)

    return max_depth
