"""Symbolic linearization of Devito finite-difference expressions."""

from functools import cache

import sympy

from . import elementary
from .derivative import Derivative
from .differentiable import EvalDerivative, IndexDerivative, diffify

__all__ = ['directional_derivative']


_ELEMENTARY_FUNCTIONS = {
    cls.__sympy_class__: cls
    for cls in vars(elementary).values()
    if isinstance(cls, type) and getattr(cls, '__sympy_class__', None) is not None
}


def directional_derivative(expression, field, direction):
    """Return the symbolic variation of `expression` along `direction`.

    This is the coefficient of epsilon in
    `expression(field + epsilon * direction)`. The two Functions must share
    a grid, layout, and discretization. Pointwise expressions follow the
    chain rule, and unevaluated finite-difference operators with fixed
    coefficients act on the variation of their operand.

    For example, the variation of `u * u.dx` is `v * u.dx + u * v.dx`.
    The returned expression can be used in an Eq or passed to a tensor
    backend. Finite differences are discretized when that expression is
    evaluated.
    """
    from devito.types.basic import Indexed
    from devito.types.dense import Function

    if not isinstance(field, Function) or not isinstance(direction, Function):
        raise TypeError('Expected Devito Functions for field and direction')
    field, direction = field.function, direction.function
    if (field.grid is not direction.grid or field.dimensions != direction.dimensions
            or field.shape != direction.shape or field.staggered != direction.staggered
            or field.space_order != direction.space_order
            or field.time_order != direction.time_order
            or field.interp_order != direction.interp_order
            or field.coefficients != direction.coefficients):
        raise ValueError('Field and direction must share a layout and discretization')

    @cache
    def visit(node):
        if isinstance(node, Function):
            if node.function == field:
                return direction._rebuild(*node.args)
            return sympy.S.Zero
        if isinstance(node, (Indexed, EvalDerivative, IndexDerivative)):
            raise ValueError('Pass an unevaluated Devito expression')
        if isinstance(node, Derivative):
            if node.weights is not None or node._ppsubs:
                raise NotImplementedError(
                    'Directional derivatives require default weights and no substitutions'
                )
            tangent = visit(node.expr)
            return node._rebuild(expr=tangent) if tangent != 0 else tangent

        tangents = tuple(visit(arg) for arg in node.args)
        if all(tangent == 0 for tangent in tangents):
            return sympy.S.Zero

        # Use SymPy for the local chain rule with independent scalar arguments.
        # Devito Functions and finite-difference Derivatives remain intact.
        local = getattr(node, '__sympy_class__', node.func)
        variables = tuple(sympy.Dummy() for _ in node.args)
        scalar = local(*variables)
        restore = dict(zip(variables, node.args, strict=True))
        terms = []
        for variable, tangent in zip(variables, tangents, strict=True):
            if tangent != 0:
                partial = scalar.diff(variable)
                if partial.has(sympy.Derivative):
                    raise NotImplementedError(f'Cannot differentiate {node.func}')
                partial = partial.replace(
                    lambda e: type(e) in _ELEMENTARY_FUNCTIONS,
                    lambda e: _ELEMENTARY_FUNCTIONS[type(e)](*e.args)
                )
                terms.append(diffify(partial.xreplace(restore)) * tangent)
        return diffify(sympy.Add(*terms))

    return visit(sympy.sympify(expression))
