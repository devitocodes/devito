from functools import singledispatch

import sympy

from devito.symbolics import reuse_if_untouched
from devito.tools import timed_pass

__all__ = ['cancel_reciprocals']


@timed_pass()
def cancel_reciprocals(expressions, **kwargs):
    """
    Distribute the reciprocal `1/f` of a Function over a sum whose terms carry `f`,
    so that it cancels with them, if that takes no more operations.

        (J*a + b)/J  -->  a + b/J
    """
    return [_cancel(e) for e in expressions]


@singledispatch
def _cancel(expr):
    args = [_cancel(a) for a in expr.args]
    return reuse_if_untouched(expr, args)


@_cancel.register(sympy.Number)
@_cancel.register(sympy.Symbol)
@_cancel.register(sympy.Function)
def _(expr):
    return expr


@_cancel.register(sympy.Derivative)
def _(expr):
    return reuse_if_untouched(expr, [_cancel(expr.expr)])


@_cancel.register(sympy.Mul)
def _(expr):
    args = [_cancel(a) for a in expr.args]
    expr = reuse_if_untouched(expr, args)
    if not expr.is_Mul:
        return expr

    sums = [a for a in expr.args if a.is_Add]
    if len(sums) != 1:
        return expr
    total, = sums

    for reciprocal in [a for a in expr.args if _is_reciprocal(a)]:
        terms = total.args
        carrying = sum(_carries(t, reciprocal.base) for t in terms)
        # The products it saves, one out of the sum and one per carrying term, and
        # those it takes, one per other term
        if not carrying or len(terms) - carrying > 1 + carrying:
            continue
        others = [a for a in expr.args if a is not total and a is not reciprocal]
        total = total.func(*[t*reciprocal for t in terms])
        expr = expr.func(*others, total)
        if not (expr.is_Mul and total.is_Add):
            return expr

    return expr


def _is_reciprocal(expr):
    """True if `expr` is the reciprocal of a Function."""
    return expr.is_Pow and expr.exp == -1 and \
        getattr(expr.base, 'is_AbstractFunction', False)


def _carries(term, function):
    """True if `term` is `function`, or a product of it."""
    return term == function or (term.is_Mul and function in term.args)
