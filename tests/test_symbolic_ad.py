import numpy as np
import pytest
from sympy import simplify

from devito import (
    Derivative, Eq, Function, Grid, Operator, TimeFunction, adjoint_derivative, cos,
    directional_derivative, left, right, sin
)


def test_symbolic_directional_derivative():
    grid = Grid(shape=(7, 8))
    u = TimeFunction(name='u', grid=grid, space_order=4)
    v = TimeFunction(name='v', grid=grid, space_order=4)
    primal = (u*u).dx(side=left, fd_order=3)
    tangent = directional_derivative(primal, u, v)

    assert isinstance(tangent, Derivative)
    assert tangent.side == primal.side
    assert tangent.fd_order == primal.fd_order
    assert simplify(tangent.expr - 2*u*v) == 0
    assert directional_derivative(sin(u)*u.dy, u, v) == cos(u)*v*u.dy + sin(u)*v.dy


def test_directional_derivative_operator():
    grid = Grid(shape=(7, 8))
    u = Function(name='u', grid=grid, space_order=2, dtype=np.float64)
    v = Function(name='v', grid=grid, space_order=2, dtype=np.float64)
    out = Function(name='out', grid=grid, space_order=0, dtype=np.float64)
    expression = (u**2).dx
    apply = Operator(Eq(out, expression))
    apply_tangent = Operator(Eq(out, directional_derivative(expression, u, v)))
    rng = np.random.default_rng(11)
    state, direction = rng.standard_normal((2, *grid.shape))
    v.data[:] = direction

    epsilon = 1e-5
    u.data[:] = state + epsilon * direction
    apply()
    plus = out.data.copy()
    u.data[:] = state - epsilon * direction
    apply()
    minus = out.data.copy()

    u.data[:] = state
    apply_tangent()
    np.testing.assert_allclose(out.data, (plus - minus) / (2 * epsilon),
                               rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('kind', ['pointwise', 'derivative', 'transpose', 'composition'])
def test_symbolic_adjoint_dot_product(kind):
    grid = Grid(shape=(13, 11), extent=(12., 10.))
    kwargs = {'grid': grid, 'space_order': 4, 'dtype': np.float64}
    u, v, w, jv, jtw = (Function(name=name, **kwargs)
                        for name in ('u', 'v', 'w', 'jv', 'jtw'))
    rng = np.random.default_rng(42)
    for f in (u, v, w):
        f.data[:] = rng.normal(size=grid.shape)

    if kind == 'pointwise':
        expression = u**2 + sin(u)
    elif kind == 'derivative':
        expression = u.dx(side=left)
    elif kind == 'transpose':
        expression = u.dx(side=left).T
    else:
        expression = (sin(u)*u.dx(side=left)).dy(side=right).T

    reverse = adjoint_derivative(expression, u, w)
    Operator(Eq(jtw, reverse)).apply()
    Operator(Eq(jv, directional_derivative(expression, u, v))).apply()
    np.testing.assert_allclose(np.vdot(jv.data, w.data), np.vdot(v.data, jtw.data),
                               rtol=1e-12, atol=1e-12)

    if kind == 'transpose':
        Operator(Eq(jv, w.dx(side=left))).apply()
        np.testing.assert_allclose(jtw.data, jv.data, rtol=1e-12, atol=1e-12)

    primal = Operator(Eq(jv, expression))
    epsilon = 1e-5
    u.data[:] += epsilon*v.data
    primal.apply()
    plus = jv.data.copy()
    u.data[:] -= 2*epsilon*v.data
    primal.apply()
    minus = jv.data.copy()
    np.testing.assert_allclose(np.vdot((plus - minus)/(2*epsilon), w.data),
                               np.vdot(v.data, jtw.data), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('transpose_x,transpose_y', [
    (False, False), (True, False), (False, True), (True, True)
])
def test_symbolic_adjoint_matches_discrete_matrix(transpose_x, transpose_y):
    grid = Grid(shape=(5, 6), extent=(4., 5.))
    kwargs = {'grid': grid, 'space_order': 4, 'dtype': np.float64}
    u, a, w, out, adjoint_out = (Function(name=name, **kwargs)
                                 for name in ('u', 'a', 'w', 'out', 'adjoint_out'))
    rng = np.random.default_rng(11)
    a.data[:] = rng.uniform(.2, 1., size=grid.shape)
    dx = u.dx(side=left)
    dx = dx.T if transpose_x else dx
    dy = (a*dx).dy(side=right)
    expression = dy.T if transpose_y else dy

    # Sample the compiled primal map on every basis vector, including edges.
    # This reference uses neither symbolic AD nor Devito's transpose to build
    # the expected adjoint.
    primal = Operator(Eq(out, expression))
    adjoint = Operator(Eq(adjoint_out, adjoint_derivative(expression, u, w)))
    matrix = np.empty((u.data.size, u.data.size))
    actual = np.empty_like(matrix)
    for column, index in enumerate(np.ndindex(grid.shape)):
        u.data[index] = 1
        primal.apply()
        matrix[:, column] = out.data.ravel()
        u.data[index] = 0

        w.data[index] = 1
        adjoint.apply()
        actual[:, column] = adjoint_out.data.ravel()
        w.data[index] = 0

    assert not np.allclose(matrix, matrix.T)
    np.testing.assert_allclose(actual, matrix.T, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('nonlinear', [False, True])
def test_symbolic_adjoint_time_stepping_operator(nonlinear):
    grid = Grid(shape=(17, 13), extent=(16., 12.))
    steps = 6
    state = TimeFunction(name='state', grid=grid, space_order=4, save=steps + 1,
                         dtype=np.float64)
    seed = TimeFunction(name='seed', grid=grid, space_order=4, save=steps + 1,
                        dtype=np.float64)
    a = Function(name='a', grid=grid, space_order=4, dtype=np.float64)
    rng = np.random.default_rng(5)
    initial = rng.normal(size=grid.shape)
    terminal = rng.normal(size=grid.shape)
    a.data[:] = rng.uniform(0., .2, size=grid.shape)
    state.data[0] = initial
    seed.data[steps] = terminal

    slope = state.dx(side=left).T
    update = state + a*(sin(slope) if nonlinear else slope)
    forward = Operator(Eq(state.forward, update))
    backward = Operator(Eq(seed, adjoint_derivative(update, state, seed.forward)))
    forward.apply(time_m=0, time_M=steps - 1)
    backward.apply(time_m=0, time_M=steps - 1)

    if not nonlinear:
        np.testing.assert_allclose(np.vdot(state.data[steps], terminal),
                                   np.vdot(initial, seed.data[0]), rtol=1e-12, atol=1e-12)

    direction = rng.normal(size=grid.shape)
    epsilon = 1e-5
    state.data[0] = initial + epsilon*direction
    forward.apply(time_m=0, time_M=steps - 1)
    plus = state.data[steps].copy()
    state.data[0] = initial - epsilon*direction
    forward.apply(time_m=0, time_M=steps - 1)
    minus = state.data[steps].copy()

    np.testing.assert_allclose(np.vdot((plus - minus)/(2*epsilon), terminal),
                               np.vdot(direction, seed.data[0]), rtol=1e-8, atol=1e-8)
