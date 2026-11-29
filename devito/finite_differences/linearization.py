"""Symbolic linearization of Devito finite-difference expressions."""

from functools import cache

import numpy as np
import sympy

from . import elementary
from .derivative import Derivative
from .differentiable import Add, EvalDerivative, IndexDerivative, diffify

__all__ = ['adjoint_derivative', 'directional_derivative']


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

        active = (tangent != 0 for tangent in tangents)
        return Add(*(partial * tangents[i] for i, partial in _partials(node, active)))

    return visit(sympy.sympify(expression))


def _partials(node, active):
    """Differentiate a single pointwise operation by its scalar arguments."""
    local = getattr(node, '__sympy_class__', node.func)
    variables = tuple(sympy.Dummy() for _ in node.args)
    scalar = local(*variables)
    restore = dict(zip(variables, node.args, strict=True))
    for i, (variable, enabled) in enumerate(zip(variables, active, strict=True)):
        if enabled:
            partial = scalar.diff(variable)
            if partial.has(sympy.Derivative):
                raise NotImplementedError(f'Cannot differentiate {node.func}')
            partial = partial.replace(
                lambda e: type(e) in _ELEMENTARY_FUNCTIONS,
                lambda e: _ELEMENTARY_FUNCTIONS[type(e)](*e.args)
            )
            if partial != 0:
                yield i, diffify(partial.xreplace(restore))


def adjoint_derivative(expression, field, seed):
    """Return the real discrete Jacobian transpose applied to a cotangent.

    The expression and seed live on the same full, unstaggered grid. The
    inner product sums grid points, with zero extension outside the domain.
    The differentiated field is read at its reference indices. In a
    first-order update `u.forward = expression`, pass the cotangent at the
    output time level as the seed and assign the result at the input level.
    The caller supplies zero halos wide enough for the transposed stencil.

    Pointwise operations propagate the cotangent by multiplication by their
    local partials. Spatial derivatives propagate it through the transposed
    stencil before continuing through their operand.
    """
    from devito.types.basic import Indexed
    from devito.types.dense import Function

    if not isinstance(field, Function) or field is not field.function:
        raise TypeError('Expected a Devito Function at its reference indices')
    if field.grid is None or not field.staggered.on_node:
        raise ValueError('Expected a Function on an unstaggered grid')
    if np.dtype(field.dtype).kind != 'f':
        raise TypeError('Expected a real floating-point Function')
    if (not isinstance(seed, Function) or seed.grid is not field.grid
            or seed.dimensions != field.dimensions or not seed.staggered.on_node
            or seed.dtype != field.dtype):
        raise ValueError('Expected a cotangent Function with the input grid and dtype')

    @cache
    def depends(node):
        if isinstance(node, Function):
            if (node.grid is not field.grid or not node.staggered.on_node
                    or node.dtype != field.dtype or node.coefficients != 'taylor'):
                raise NotImplementedError(
                    'Adjoint requires one unstaggered grid, dtype and Taylor weights'
                )
            if node.function == field and node != field:
                raise NotImplementedError('Adjoint of a shifted input requires bounds')
            return node == field
        if isinstance(node, (Indexed, EvalDerivative, IndexDerivative)):
            raise ValueError('Pass an unevaluated Devito expression')
        if isinstance(node, Derivative):
            if (node.weights is not None or node._ppsubs or node.x0
                    or node.method != 'FD' or node.subdomain is not None
                    or node.halo == 0 or any(d.is_Time for d in node.dims)):
                raise NotImplementedError(
                    'Adjoint requires unshifted spatial FD stencils'
                )
            return depends(node.expr)
        return any(tuple(depends(arg) for arg in node.args))

    def reverse(node, cotangent):
        if node == field:
            return cotangent
        if isinstance(node, Derivative):
            # Apply this stencil's transpose before reversing its operand.
            # For an already transposed stencil, .T restores the forward stencil.
            return reverse(node.expr, node.T._rebuild(expr=cotangent))
        active = tuple(depends(arg) for arg in node.args)
        return Add(*(reverse(node.args[i], partial * cotangent)
                     for i, partial in _partials(node, active)))

    expression = sympy.sympify(expression)
    return reverse(expression, seed) if depends(expression) else sympy.S.Zero
