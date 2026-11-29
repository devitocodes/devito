from functools import singledispatch

import numpy as np
import sympy

from devito.finite_differences import elementary
from devito.finite_differences.derivative import Derivative
from devito.finite_differences.differentiable import (
    Add, EvalDerivative, IndexDerivative, Mul, diffify
)
from devito.symbolics import (
    retrieve_derivatives, retrieve_functions, retrieve_indexed, search
)
from devito.types.dense import Function, TimeFunction
from devito.types.dimension import Dimension
from devito.types.equation import Eq

__all__ = ['adjoint_derivative', 'adjoint_time_step', 'directional_derivative']


def directional_derivative(expression, field, direction):
    """
    Apply the symbolic Jacobian of `expr` with respect to `field` to `direction`.

    The two Functions must have matching layouts and discretizations. A
    shifted read of the field uses the same shift of the direction. The
    result retains unevaluated finite differences.
    """
    if not isinstance(field, Function) or not isinstance(direction, Function):
        raise TypeError('Expected Devito Functions for field and direction')

    field, direction = field.function, direction.function
    properties = ('dimensions', 'shape', 'staggered', 'space_order',
                  'time_order', 'interp_order', 'coefficients')
    if field.grid is not direction.grid or any(
        getattr(field, p) != getattr(direction, p) for p in properties
    ):
        raise ValueError('Field and direction must share a layout and discretization')

    expr = _validate_expression(expression)
    return _tangent(expr, field, direction)


def adjoint_derivative(expression, field, seed):
    """
    Apply the real discrete Jacobian transpose of `expr` to `seed`.

    Use a full, unstaggered grid, with zero halos wide enough for the
    stencils. The field is read at its reference indices. For an update
    `u.forward = expr`, use the seed at the output time level and assign
    the result at the input time level.
    """
    return _adjoint_derivative(expression, field, seed)


def adjoint_time_step(eq, adjoint):
    """
    Transpose an explicit, time-invariant linear update `Eq(u.forward, rhs)`.

    The adjoint at the loop time corresponds to the forward update's output
    level. The returned equation writes `adjoint.backward` and includes
    contributions from all forward time lags. Run it backwards with zero
    terminal data for a source-to-receiver map. Add receiver injection and
    source sampling as separate sparse operations.

    The update must cover the full spatial domain. Its wavefield may read
    several time levels, but spatial reads must be at reference indices
    except for offsets introduced by finite-difference operators.
    """
    if type(eq) is not Eq or not isinstance(eq.lhs, TimeFunction):
        raise TypeError('Expected an explicit TimeFunction update')
    if not isinstance(adjoint, TimeFunction) or adjoint is not adjoint.function:
        raise TypeError('Expected an adjoint TimeFunction at its reference indices')

    field = eq.lhs.function
    if adjoint == field or adjoint.time_order != field.time_order:
        raise ValueError('Use a distinct adjoint with matching time order')
    if field.grid is None or adjoint.grid is not field.grid:
        raise ValueError('Expected forward and adjoint fields on the same grid')
    if eq.lhs != field.forward:
        raise ValueError('Expected an update of the forward time level')
    if eq.subdomain is not None and eq.subdomain.dimensions != field.grid.dimensions:
        raise NotImplementedError('Expected a full-domain time update')

    if eq._implicit_dims or eq.substitutions is not None or eq.interp_mode is not None:
        raise NotImplementedError('Time update equation overrides are unsupported')

    operands = search(eq.rhs, (Function, Dimension), visit='bfs_first_hit')
    if any(isinstance(i, Dimension) and i.is_Time for i in operands):
        raise NotImplementedError('Expected a time-invariant linear update')

    reads = retrieve_functions(eq.rhs)
    if any(f.function == adjoint for f in reads):
        raise ValueError('The adjoint field already occurs in the forward update')

    terms = []
    for access in dict.fromkeys(f for f in reads if f.function == field):
        if access.indices[1:] != field.indices[1:]:
            raise NotImplementedError('Expected reference spatial indices')
        lag = (field.indices[0] - access.indices[0])/field.time_dim.spacing
        if not lag.is_Integer or lag < 0 or lag >= field.time_order:
            raise NotImplementedError('Expected a fixed time lag within the buffer')
        shift = field.indices[0] - access.indices[0]
        seed = adjoint._rebuild(adjoint.indices[0] + shift, *adjoint.indices[1:])
        term = _adjoint_derivative(eq.rhs, access, seed, time_levels=True)
        if any(f.is_TimeDependent and f.function != adjoint
               for f in retrieve_functions(term, mode='unique')):
            raise NotImplementedError('Expected a time-invariant linear update')
        terms.append(term)

    return Eq(adjoint.backward, Add(*terms), subdomain=eq.subdomain)


def _adjoint_derivative(expression, field, seed, *, time_levels=False):
    if (not isinstance(field, Function)
            or (not time_levels and field is not field.function)):
        raise TypeError('Expected a Devito Function at its reference indices')
    if field.grid is None or not field.staggered.on_node:
        raise ValueError('Expected a Function on an unstaggered grid')
    if np.dtype(field.dtype).kind != 'f':
        raise TypeError('Expected a real floating-point Function')
    if (not isinstance(seed, Function) or seed.grid is not field.grid
            or seed.dimensions != field.dimensions or not seed.staggered.on_node
            or seed.dtype != field.dtype):
        raise ValueError('Expected a cotangent Function with the input grid and dtype')

    expr = _validate_expression(expression, time_levels=time_levels)
    for f in retrieve_functions(expr, mode='unique'):
        if (not isinstance(f, Function) or f.grid is not field.grid
                or not f.staggered.on_node or f.dtype != field.dtype
                or f.coefficients != 'taylor'):
            raise NotImplementedError(
                'Adjoint requires one unstaggered grid, dtype and Taylor weights'
            )
        if (f.function == field.function and f != field
                and (not time_levels or f.indices[1:] != field.indices[1:])):
            raise NotImplementedError('Adjoint of a shifted input requires bounds')

    for d in retrieve_derivatives(expr, mode='unique'):
        if (d.x0 or d.method != 'FD' or d.subdomain is not None
                or d.halo == 0 or any(i.is_Time for i in d.dims)):
            raise NotImplementedError('Adjoint requires unshifted spatial FD stencils')

    return _cotangent(expr, field, seed)


def _validate_expression(expr, *, time_levels=False):
    expr = sympy.sympify(expr)
    # solve() expands the time derivatives to isolate the forward level.
    evaluated_types = (IndexDerivative,)
    if not time_levels:
        evaluated_types += (EvalDerivative,)
    evaluated = search(expr, lambda e: isinstance(e, evaluated_types))
    if evaluated or retrieve_indexed(expr):
        raise ValueError('Pass an unevaluated Devito expression')

    for d in retrieve_derivatives(expr, mode='unique'):
        if d.weights is not None or d._ppsubs:
            raise NotImplementedError('Expected default weights and no substitutions')
    return expr


@singledispatch
def _tangent(expr, field, direction):
    args = []
    for i, operand in enumerate(expr.args):
        tangent = _tangent(operand, field, direction)
        if tangent != 0:
            args.append(_partial(expr, i)*tangent)
    return Add(*args)


@_tangent.register(Function)
def _(expr, field, direction):
    if expr.function != field:
        return sympy.S.Zero
    return direction._rebuild(*expr.args)


@_tangent.register(Derivative)
def _(expr, field, direction):
    tangent = _tangent(expr.expr, field, direction)
    return expr._rebuild(expr=tangent) if tangent != 0 else tangent


@singledispatch
def _cotangent(expr, field, seed):
    if seed == 0:
        return sympy.S.Zero

    args = []
    for i, operand in enumerate(expr.args):
        if operand.has(field):
            args.append(_cotangent(operand, field, _partial(expr, i)*seed))
    return Add(*args)


@_cotangent.register(Function)
def _(expr, field, seed):
    return seed if expr == field else sympy.S.Zero


@_cotangent.register(Derivative)
def _(expr, field, seed):
    if not expr.expr.has(field) or seed == 0:
        return sympy.S.Zero
    return _cotangent(expr.expr, field, expr.T._rebuild(expr=seed))


@singledispatch
def _partial(expr, i):
    # Devito's diff builds a finite difference. Use SymPy for this
    # scalar operation and substitute the original operands back in.
    op = getattr(expr, '__sympy_class__', expr.func)
    args = tuple(sympy.Dummy() for _ in expr.args)
    partial = op(*args).diff(args[i])
    if partial.has(sympy.Derivative):
        raise NotImplementedError(f'Cannot differentiate {expr.func}')

    partial = partial.replace(lambda e: e.is_Function, _restore_elementary)
    return diffify(partial.xreplace(dict(zip(args, expr.args, strict=True))))


def _restore_elementary(expr):
    cls = getattr(elementary, expr.func.__name__, None)
    if getattr(cls, '__sympy_class__', None) is expr.func:
        return cls(*expr.args)
    return expr


@_partial.register(sympy.Add)
def _(expr, i):
    return sympy.S.One


@_partial.register(sympy.Mul)
def _(expr, i):
    return Mul(*(expr.args[:i] + expr.args[i+1:]))
