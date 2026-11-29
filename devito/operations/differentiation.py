from functools import singledispatch

import numpy as np
import sympy

from devito.finite_differences import elementary
from devito.finite_differences.derivative import Derivative
from devito.finite_differences.differentiable import (
    Add, EvalDerivative, IndexDerivative, Mul, diffify
)
from devito.operations.interpolators import Injection, Interpolation
from devito.symbolics import (
    retrieve_derivatives, retrieve_functions, retrieve_indexed, search, uxreplace
)
from devito.tools import as_tuple
from devito.types.dense import DiscreteFunction, Function, TimeFunction
from devito.types.dimension import Dimension
from devito.types.equation import Eq, Inc
from devito.types.sparse import SparseTimeFunction

__all__ = [
    'adjoint_derivative', 'adjoint_propagator', 'adjoint_time_step', 'diff',
    'directional_derivative'
]


def diff(operator, parameter, *, direction=None):
    """
    Build an Operator that evaluates a forward map and its directional derivative.

    The input Operator can contain explicit dense assignments and increments,
    coupled time updates, and sparse injections and interpolations. Pass a
    stationary model Function, or a pointwise reparameterization of one
    such Function, as `parameter`. For instance, the acoustic model's
    squared slowness is `1/vp**2`.

    The returned Operator accepts the perturbation through its
    `perturbation` Function and writes the sparse tangents listed in
    `derivative_outputs`. Dense tangents are listed in `tangent_fields`.
    Initialize the wavefield tangent to zero for
    initial conditions independent of the parameter. If overriding receiver
    coordinates at runtime, supply matching coordinates for the corresponding
    tangent receiver.
    """
    from devito.operator import Operator

    if not isinstance(operator, Operator) or not hasattr(operator, '_source_expressions'):
        raise TypeError('Expected a live Devito Operator with its original equations')

    operations = operator._source_expressions
    written = dict.fromkeys(f.function for op in operations for f in _outputs(op))
    names = {f.name for f in operator.input} | {f.name for f in written}

    parameter = sympy.sympify(parameter)
    fields = retrieve_functions(parameter, mode='unique')
    if len(fields) != 1 or retrieve_derivatives(parameter) or retrieve_indexed(parameter):
        raise NotImplementedError('Expected a pointwise parameter of one dense Function')
    field, = fields
    if (not isinstance(field, Function) or field.is_TimeDependent
            or field is not field.function or field.grid is None
            or not field.staggered.on_node):
        raise NotImplementedError('Expected a stationary parameter on a grid')
    if field in written:
        raise ValueError('The differentiated parameter must be an input')

    if direction is None:
        direction = field._rebuild(name=_tangent_name(field, names), initializer=None)
    elif not isinstance(direction, Function) or direction.name in names:
        raise ValueError('Expected a perturbation Function with a distinct name')
    if (direction is not direction.function
            or direction.grid is not field.grid
            or direction.dimensions != field.dimensions
            or direction.shape != field.shape or direction.dtype != field.dtype
            or not direction.staggered.on_node):
        raise ValueError('Expected a perturbation matching the parameter layout')
    names.add(direction.name)

    slope = _tangent(parameter, {field: sympy.S.One})
    if slope == 0:
        raise ValueError('Parameter must vary with the underlying field')

    tangents = {f: f._rebuild(name=_tangent_name(f, names), initializer=None)
                for f in written}
    directions = {**tangents, field: direction/slope}
    equations = []
    for operation in operations:
        equations.extend(_differentiate(operation, directions))

    options = dict(operator._source_options, name=f'{operator.name}Tangent')
    result = Operator(equations, **options)
    result.perturbation = direction
    result.derivative_outputs = {
        f: tangent for f, tangent in tangents.items() if f.is_SparseFunction
    }
    result.tangent_fields = {
        f: tangent for f, tangent in tangents.items() if not f.is_SparseFunction
    }
    return result


def _tangent_name(field, names):
    name = f'd_{field.name}'
    while name in names:
        name = f'_{name}'
    names.add(name)
    return name


@singledispatch
def _outputs(operation):
    raise NotImplementedError(f'Cannot differentiate {type(operation).__name__}')


@_outputs.register(Eq)
def _(operation):
    if type(operation) not in (Eq, Inc) or not isinstance(operation.lhs, Function):
        raise NotImplementedError('Expected a dense assignment or increment')
    return (operation.lhs,)


@_outputs.register(Injection)
def _(operation):
    return as_tuple(operation.field)


@_outputs.register(Interpolation)
def _(operation):
    return (operation.interpolator.sfunction,)


@singledispatch
def _differentiate(operation, directions):
    raise NotImplementedError(f'Cannot differentiate {type(operation).__name__}')


@_differentiate.register(Eq)
def _(operation, directions):
    lhs = operation.lhs
    rhs = _validate_expression(operation.rhs, time_levels=True)
    tangent = operation._rebuild(_tangent(lhs, directions), _tangent(rhs, directions))
    reads = [f for f in retrieve_functions(rhs, mode='unique')
             if f.function == lhs.function]
    if isinstance(lhs, TimeFunction):
        reads = [f for f in reads if _same_time_slot(lhs, f)]
    if not reads:
        return operation, tangent

    # A pointwise overwrite needs the old primal value in its tangent.
    # Emit the tangent first so both RHSs observe the original cell.
    if (any(f != lhs for f in reads)
            or any(d.expr.has(lhs) for d in retrieve_derivatives(rhs, mode='unique'))):
        raise NotImplementedError('An overlapping stencil update requires saved inputs')
    return tangent, operation


def _same_time_slot(lhs, rhs):
    shift = (lhs.indices[0] - rhs.indices[0])/lhs.time_dim.spacing
    if lhs._time_buffering and shift.is_Integer:
        return int(shift) % lhs._time_size == 0
    return shift == 0


@_differentiate.register(Injection)
def _(operation, directions):
    fields = as_tuple(operation.field)
    exprs = tuple(map(sympy.sympify, as_tuple(operation.expr)))
    if any(expr.has(f) for expr in exprs for f in fields):
        raise NotImplementedError('An in-place injection requires preserving its input')
    rhs = tuple(_tangent(_validate_expression(expr, time_levels=True), directions)
                for expr in exprs)
    if operation.increment and all(expr == 0 for expr in rhs):
        return (operation,)
    lhs = tuple(_tangent(f, directions) for f in fields)
    return operation, operation._rebuild(field=lhs, expr=rhs)


@_differentiate.register(Interpolation)
def _(operation, directions):
    output = directions[operation.interpolator.sfunction]
    rhs = _tangent(_validate_expression(operation.expr, time_levels=True), directions)
    return operation, operation._rebuild(expr=rhs, interpolator=output.interpolator)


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
    return _tangent(expr, {field: direction})


def adjoint_derivative(expression, field, seed):
    """
    Apply the real discrete Jacobian transpose of `expr` to `seed`.

    Use a full, unstaggered grid, with zero halos wide enough for the
    stencils. The field is read at its reference indices. For an update
    `u.forward = expr`, use the seed at the output time level and assign
    the result at the input time level.
    """
    return _adjoint_derivative(expression, field, seed)


def adjoint_propagator(equations, adjoint, sparse_map):
    """
    Transpose a linear time step and its sparse inputs and outputs.

    Pass the forward update first, followed by weighted injections into
    its output time level and weighted interpolations from its current
    time level. Map each forward sparse symbol to its cotangent symbol,
    with matching coordinates and interpolation weights. Input cotangents
    are written by the returned expressions, and output cotangents are read.
    Run over the forward time bounds with zero terminal wavefield.
    """
    step, *operations = equations
    reverse = [adjoint_time_step(step, adjoint)]
    seen = set()
    adjoint_symbols = set()
    for operation in reversed(operations):
        if not isinstance(operation, (Injection, Interpolation)):
            raise NotImplementedError('Expected sparse operations after the time step')

        sparse = operation.interpolator.sfunction
        if sparse in seen:
            raise NotImplementedError('Expected one operation per sparse symbol')
        seen.add(sparse)

        cotangent = sparse_map[sparse]
        if cotangent in adjoint_symbols:
            raise ValueError('Expected a distinct cotangent for each sparse symbol')
        adjoint_symbols.add(cotangent)
        if (not isinstance(sparse, SparseTimeFunction)
                or not isinstance(cotangent, SparseTimeFunction)
                or sparse.grid is not cotangent.grid or sparse.shape != cotangent.shape
                or sparse.dtype != cotangent.dtype or sparse.r != cotangent.r
                or type(sparse.interpolator) is not type(cotangent.interpolator)):
            raise ValueError('Expected a matching sparse cotangent layout')
        if operation.implicit_dims:
            raise NotImplementedError('Sparse operation time and dimension overrides')

        reverse.append(_transpose_sparse(operation, step.lhs, adjoint, cotangent))
    return reverse


@singledispatch
def _transpose_sparse(operation, output, adjoint, cotangent):
    raise NotImplementedError(f'Cannot transpose {type(operation).__name__}')


@_transpose_sparse.register(Injection)
def _(operation, output, adjoint, cotangent):
    if operation.field != output or not operation.increment:
        raise NotImplementedError('Expected additive injection into the updated field')

    weight = _sparse_weight(operation.expr, operation.interpolator.sfunction)
    # At this loop index adjoint is the cotangent of the updated field.
    return cotangent.interpolate(expr=weight*adjoint)


@_transpose_sparse.register(Interpolation)
def _(operation, output, adjoint, cotangent):
    if operation.increment or operation.self_subs:
        raise NotImplementedError('Expected interpolation without shifts or increments')

    weight = _sparse_weight(operation.expr, output.function)
    return cotangent.inject(field=adjoint.backward, expr=weight*cotangent)


def _sparse_weight(expr, operand):
    weight, term = expr.as_independent(operand, as_Add=False)
    if term != operand or retrieve_derivatives(weight) or retrieve_indexed(weight):
        raise NotImplementedError('Expected a pointwise weighted sparse operation')
    if any(not isinstance(f, Function) or f.is_TimeDependent
           for f in retrieve_functions(weight, mode='unique')):
        raise NotImplementedError('Sparse weights must be time-independent dense fields')
    return weight


def adjoint_time_step(eq, adjoint):
    """
    Transpose explicit, time-invariant linear updates of `u.forward`.

    Pass a single equation and adjoint Function, or an ordered sequence of
    equations and a mapping from forward to adjoint Functions.

    The adjoint at the loop time corresponds to the forward update's output
    level. The returned equation writes `adjoint.backward` and includes
    contributions from all forward time lags. Run it backwards with zero
    terminal data for a source-to-receiver map. Add receiver injection and
    source sampling as separate sparse operations.

    The update must cover the full spatial domain. Its wavefield may read
    several time levels, but spatial reads must be at reference indices
    except for offsets introduced by finite-difference operators.
    """
    if isinstance(eq, Eq):
        if not isinstance(eq.lhs, TimeFunction):
            raise TypeError('Expected an explicit TimeFunction update')
        result, = _adjoint_time_steps((eq,), {eq.lhs.function: adjoint})
        return result
    return _adjoint_time_steps(tuple(eq), adjoint)


def _adjoint_time_steps(equations, adjoints):
    domains = {}
    reads = {}
    for eq in equations:
        field = _validate_time_step(eq, adjoints)
        if field in domains:
            raise NotImplementedError('Expected one update for each time field')
        domains[field] = eq.subdomain
        reads[field] = retrieve_functions(eq.rhs, mode='unique')

    if domains.keys() != adjoints.keys():
        raise ValueError('Expected one adjoint field for each forward update')

    seeds = dict(adjoints)
    equations_by_field = {eq.lhs.function: eq for eq in equations}
    stages = _reverse_same_step_reads(equations_by_field, reads, seeds)
    terms = {field: [] for field in adjoints}
    for field, eq in equations_by_field.items():
        for access in reads[field]:
            input_field = access.function
            if input_field in adjoints and access != input_field.forward:
                terms[input_field].append(
                    _time_pullback(eq.rhs, access, seeds[field],
                                   adjoints[input_field].time_order)
                )

    return stages + [Eq(adj.backward, Add(*terms[f]), subdomain=domains[f])
                     for f, adj in adjoints.items()]


def _reverse_same_step_reads(equations, reads, seeds):
    # A forward value written by an earlier equation lives on the grid
    # domain. Materialize its cotangent there before transposing its update;
    # inlining through a stencil would lose the intervening zero halo.
    earlier = set()
    consumers = {f: [] for f in equations}
    for field in equations:
        for access in reads[field]:
            source = access.function
            if source in equations and access == source.forward:
                if source not in earlier:
                    raise NotImplementedError('Write each new time level before use')
                consumers[source].append(field)
        earlier.add(field)

    names = {f.name for f in seeds.values()}
    names.update(f.name for functions in reads.values() for f in functions)
    stages = []
    for field in reversed(equations):
        if not consumers[field]:
            continue
        seed = seeds[field]
        stage = seed._rebuild(name=_tangent_name(seed, names), initializer=None)
        terms = [_adjoint_derivative(equations[f].rhs, field.forward, seeds[f],
                                     time_levels=True) for f in consumers[field]]
        if any(f.is_TimeDependent and f.function not in seeds.values()
               for f in retrieve_functions(terms, mode='unique')):
            raise NotImplementedError('Expected a time-invariant linear update')
        stages.append(Eq(stage, seed + Add(*terms),
                         subdomain=equations[field].subdomain))
        seeds[field] = stage
    return stages


def _validate_time_step(eq, adjoints):
    if type(eq) is not Eq or not isinstance(eq.lhs, TimeFunction):
        raise TypeError('Expected an explicit TimeFunction update')

    field = eq.lhs.function
    adjoint = adjoints[field]
    if not isinstance(adjoint, TimeFunction) or adjoint is not adjoint.function:
        raise TypeError('Expected an adjoint TimeFunction at its reference indices')
    if (adjoint in adjoints or adjoint.time_order != field.time_order
            or list(adjoints.values()).count(adjoint) != 1):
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

    if any(f.function in adjoints.values() for f in retrieve_functions(eq.rhs)):
        raise ValueError('An adjoint field already occurs in the forward update')
    return field


def _time_pullback(rhs, access, adjoint, time_order):
    field = access.function
    if access.indices[1:] != field.indices[1:]:
        raise NotImplementedError('Expected reference spatial indices')
    shift = field.indices[0] - access.indices[0]
    lag = shift/field.time_dim.spacing
    if not lag.is_Integer or lag < 0 or lag >= time_order or lag >= adjoint.time_order:
        raise NotImplementedError('Expected a fixed time lag within the buffer')
    seed = adjoint._rebuild(adjoint.indices[0] + shift, *adjoint.indices[1:])
    term = _adjoint_derivative(rhs, access, seed, time_levels=True)
    if any(f.is_TimeDependent and f.function != adjoint
           for f in retrieve_functions(term, mode='unique')):
        raise NotImplementedError('Expected a time-invariant linear update')
    return term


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
        if d._ppsubs:
            raise NotImplementedError('Finite-difference substitutions are unsupported')
        weights = d.weights
        if weights is not None and (
            not isinstance(weights, (tuple, list))
            or any(not w.is_Number or not w.is_real for w in map(sympy.sympify, weights))
        ):
            raise NotImplementedError('Expected fixed real stencil weights')
    return expr


@singledispatch
def _tangent(expr, directions):
    args = []
    for i, operand in enumerate(expr.args):
        tangent = _tangent(operand, directions)
        if tangent != 0:
            args.append(_partial(expr, i)*tangent)
    return Add(*args)


@_tangent.register(DiscreteFunction)
def _(expr, directions):
    field = expr.function
    direction = directions.get(field, sympy.S.Zero)
    if expr == field or direction == 0:
        return direction
    if isinstance(direction, DiscreteFunction):
        return direction._rebuild(*expr.args)

    # A reparameterized perturbation is a pointwise expression. Shift
    # all of its inputs together when the primal reads a neighbouring cell.
    return uxreplace(direction, dict(zip(field.indices, expr.indices, strict=True)))


@_tangent.register(Derivative)
def _(expr, directions):
    tangent = _tangent(expr.expr, directions)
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
