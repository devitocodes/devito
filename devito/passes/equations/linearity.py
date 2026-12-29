from collections import Counter
from contextlib import suppress
from functools import singledispatch
from itertools import product
from operator import attrgetter

import sympy

from devito.finite_differences.curvilinear import physical_grid
from devito.finite_differences.interpolation import index, position
from devito.symbolics import reuse_if_untouched
from devito.tools import as_mapper, flatten, split, timed_pass

__all__ = ['collect_derivatives']


@timed_pass()
def collect_derivatives(expressions, options=None, **kwargs):
    """
    Exploit linearity of finite-differences to collect `Derivative`'s of
    same type. This may help CIRE creating fewer temporaries while catching
    larger redundant sub-expressions.
    """
    deriv_collect = options['deriv-collect']
    if not deriv_collect:
        return expressions

    return _collect_derivatives(expressions)


def _collect_derivatives(expressions):
    """
    Carry out the bulk of the work for `collect_derivatives`.
    """
    processed = []
    for e in expressions:
        # Track type and number of nested Derivatives
        mapper = inspect(e)

        # E.g., 0.2*u.dx -> (0.2*u).dx
        e1 = aggregate_coeffs(e, mapper)

        # E.g., (0.2*u).dx + (0.3*v).dx -> (0.2*u + 0.3*v).dx
        e2 = factorize_derivatives(e1)
        if e2 == e1:
            # No luck, stick to `e` to preserve e.g. the original
            # coefficient factorization
            processed.append(e)
        else:
            processed.append(e2)

    return processed


# subpass: inspect

@singledispatch
def inspect(expr):
    mapper = {}
    counter = Counter()
    for a in expr.args:
        m = inspect(a)
        mapper.update(m)

        with suppress(KeyError):
            counter.update(m[a])

    mapper[expr] = counter

    return mapper


@inspect.register(sympy.Number)
@inspect.register(sympy.Symbol)
@inspect.register(sympy.Function)
def _(expr):
    return {}


@inspect.register(sympy.Derivative)
def _(expr):
    mapper = inspect(expr.expr)

    # Nested derivatives would reset the counting
    mapper[expr] = Counter([expr._metadata])

    return mapper


# subpass: aggregate_coeffs

# Note: in the recursion handlers below, `nn_derivs` stands for non-nested derivatives
# Its purpose is that of tracking *all* derivatives within a Derivative-induced scope
# For example, in `(...).dx`, the `.dx` derivative defines a new scope, and, in the
# `(...)` recursion handler, `nn_derivs` will carry information about all non-nested
# derivatives at any depth *inside* `(...)`


@singledispatch
def aggregate_coeffs(expr, mapper, nn_derivs=None):
    nn_derivs = nn_derivs or mapper.get(expr)

    args = [aggregate_coeffs(a, mapper, nn_derivs) for a in expr.args]
    expr = reuse_if_untouched(expr, args, evaluate=True)

    return expr


@aggregate_coeffs.register(sympy.Number)
@aggregate_coeffs.register(sympy.Symbol)
@aggregate_coeffs.register(sympy.Function)
def _(expr, mapper, nn_derivs=None):
    return expr


@aggregate_coeffs.register(sympy.Derivative)
def _(expr, mapper, nn_derivs=None):
    # Opens up a new derivative scope, so do not propagate `nn_derivs`
    args = [aggregate_coeffs(expr.expr, mapper)]
    expr = reuse_if_untouched(expr, args)

    return expr


@aggregate_coeffs.register(sympy.Mul)
def _(expr, mapper, nn_derivs=None):
    nn_derivs = nn_derivs or mapper.get(expr)

    args = [aggregate_coeffs(a, mapper, nn_derivs) for a in expr.args]
    expr = reuse_if_untouched(expr, args)

    # Separate arguments containing derivatives from those which do not
    hope_coeffs = []
    with_derivs = []
    for a in args:
        if isinstance(a, sympy.Derivative):
            with_derivs.append((a, [a], []))
        else:
            derivs, others = split(a.args, lambda i: isinstance(i, sympy.Derivative))
            if a.is_Add and derivs:
                with_derivs.append((a, derivs, others))
            else:
                hope_coeffs.append(a)

    # E.g., non-linear term, expansion won't help (in fact, it would only
    # cause an increase in operation count), so we skip
    if len(with_derivs) > 1:
        return expr

    # Cannot factorize derivatives with symbolic coefficients since
    # they may have different coefficient values at evaluation
    if any(d._uses_symbolic_coefficients for w in with_derivs for d in w[1]):
        return expr

    try:
        with_deriv, derivs, others = with_derivs.pop(0)
    except IndexError:
        # No derivatives found, give up
        return expr

    # Aggregating the potential coefficient won't help if, in the current scope
    # at least one derivative type does not appear more than once. In fact, aggregation
    # might even have a detrimental effect due to increasing the operation count by
    # expanding Muls), so we rather give if that's the case
    if not any(nn_derivs[i._metadata] > 1 for i in derivs):
        return expr

    # Is the potential coefficient really a coefficient?
    csymbols = set().union(*[i.free_symbols for i in hope_coeffs])
    cdims = [i._defines for i in csymbols if i.is_Dimension]
    ddims = [_moved_dimensions(i) for i in derivs]
    if any(i & j for i, j in product(cdims, ddims)):
        return expr

    # Redundancies unlikely to pop up along the time dimension
    if any(d.is_Time for d in flatten(ddims)):
        return expr

    if len(derivs) == 1 and with_deriv is derivs[0]:
        expr = with_deriv._rebuild(expr=expr.func(*hope_coeffs, with_deriv.expr))
    else:
        others = [expr.func(*hope_coeffs, a) for a in others]
        derivs = [a._rebuild(expr=expr.func(*hope_coeffs, a.expr)) for a in derivs]
        expr = with_deriv.func(*(derivs + others))

    return expr


def _moved_dimensions(deriv):
    """
    The Dimensions along which `deriv` moves its argument: those it differentiates,
    those of its `x0`, e.g. interpolating it there, and those they stand for, e.g.
    `x` for `xi`. By the chain rule on a CurvilinearGrid, that is all of them.
    """
    dims = {*deriv.dims, *deriv.x0}
    grid = physical_grid(deriv)
    if grid is not None:
        dims.update(grid.dimensions, grid.computational_dimensions)
    return set().union(*[d._defines for d in dims])


# subpass: collect_derivatives

@singledispatch
def factorize_derivatives(expr):
    args = [factorize_derivatives(a) for a in expr.args]
    expr = reuse_if_untouched(expr, args)

    return expr


@factorize_derivatives.register(sympy.Number)
@factorize_derivatives.register(sympy.Symbol)
@factorize_derivatives.register(sympy.Function)
def _(expr):
    return expr


@factorize_derivatives.register(sympy.Derivative)
def _(expr):
    args = [factorize_derivatives(expr.expr)]
    expr = reuse_if_untouched(expr, args)

    return expr


@factorize_derivatives.register(sympy.Add)
def _(expr):
    args = [factorize_derivatives(a) for a in expr.args]

    derivs, others = split(args, lambda a: isinstance(a, sympy.Derivative))
    if not derivs:
        return reuse_if_untouched(expr, args)

    # Cannot factorize derivatives with symbolic coefficients since
    # they may have different coefficient values at evaluation
    if any(d._uses_symbolic_coefficients for d in derivs):
        return reuse_if_untouched(expr, args)

    # Map by type of derivative
    # Note: `D0(a) + D1(b) == D(a + b)` <=> `D0` and `D1` are the same type of
    # derivative, with `a` and `b` at the same points and evaluated at the same
    # points, however `a` and `b` are indexed
    mapper = as_mapper(derivs, attrgetter('_metadata'))
    if len(mapper) == len(derivs):
        return expr

    args = list(others)
    for v in mapper.values():
        args.extend(_collected(v, expr.func))
    expr = expr.func(*args)

    return expr


def _collected(derivs, func):
    """
    The `derivs` of the same type as one derivative of the sum of their arguments,
    with the `x0` of that sum, or as they are if it would not write where they do.
    """
    c = derivs[0]
    summed = func(*[i.expr for i in derivs])
    if all(i.x0 == c.x0 for i in derivs):
        return [c._rebuild(expr=summed)]
    x0 = {d: c._evaluated(d) - position(summed, d) + index(summed, d) for d in c.x0}
    collected = c._rebuild(expr=summed, x0=x0)
    if any(position(collected, d) != position(c, d) for d in c._moved):
        return list(derivs)
    return [collected]
