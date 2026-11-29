import numpy as np
import pytest
from sympy import simplify

from devito import (
    CELL, Derivative, Eq, Function, Grid, Inc, Operator, SparseTimeFunction, TimeFunction,
    adjoint_derivative, adjoint_propagator, adjoint_time_step, diff,
    directional_derivative, exp, left, right, sin
)


def forward_difference(n):
    """Unit-spacing forward difference with a zero right ghost cell."""
    return np.eye(n, k=1) - np.eye(n)


def operator_matrix(operator, source, target):
    """Sample a linear Operator on each grid basis vector."""
    matrix = np.empty((target.data.size, source.data.size))
    for column, index in enumerate(np.ndindex(source.shape)):
        source.data[index] = 1
        operator.apply()
        matrix[:, column] = target.data.ravel()
        source.data[index] = 0
    return matrix


def test_tangent_preserves_stencil():
    grid = Grid(shape=(7, 8))
    u = Function(name='u', grid=grid, space_order=4)
    du = Function(name='du', grid=grid, space_order=4)
    expression = (u**2).dx(side=left, fd_order=3).T

    tangent = directional_derivative(expression, u, du)

    assert isinstance(tangent, Derivative)
    assert tangent.side == expression.side
    assert tangent.fd_order == expression.fd_order
    assert tangent.transpose == expression.transpose
    assert simplify(tangent.expr - 2*u*du) == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('wrt', ['u', 'a'])
def test_pointwise_chain_and_product_rules(dtype, wrt):
    grid = Grid(shape=(7,))
    u = Function(name='u', grid=grid, dtype=dtype)
    a = Function(name='a', grid=grid, dtype=dtype)
    du = Function(name='du', grid=grid, dtype=dtype)
    seed = Function(name='seed', grid=grid, dtype=dtype)
    tangent = Function(name='tangent', grid=grid, dtype=dtype)
    adjoint = Function(name='adjoint', grid=grid, dtype=dtype)
    u.data[:] = np.linspace(.4, 1.3, 7)
    a.data[:] = np.linspace(-.2, .7, 7)
    du.data[:] = np.linspace(.8, -.1, 7)
    seed.data[:] = np.linspace(-1.5, 1., 7)

    expression = a*exp(sin(u)) + u**-2
    if wrt == 'u':
        field = u
        derivative = a.data*np.exp(np.sin(u.data))*np.cos(u.data) - 2/u.data**3
    else:
        field = a
        derivative = np.exp(np.sin(u.data))

    Operator(Eq(tangent, directional_derivative(expression, field, du))).apply()
    Operator(Eq(adjoint, adjoint_derivative(expression, field, seed))).apply()

    np.testing.assert_allclose(tangent.data, derivative*du.data, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(adjoint.data, derivative*seed.data, rtol=2e-6, atol=1e-7)
    assert directional_derivative(a**2, u, du) == 0
    assert adjoint_derivative(a**2, u, seed) == 0


@pytest.mark.parametrize('transpose', [False, True], ids=['forward', 'transposed'])
def test_stencil_adjoint_at_domain_edges(transpose):
    grid = Grid(shape=(7,), extent=(6.,))
    kwargs = {'grid': grid, 'space_order': 2, 'dtype': np.float64}
    u = Function(name='u', **kwargs)
    seed = Function(name='seed', **kwargs)
    result = Function(name='result', **kwargs)
    seed.data[:] = np.arange(1., 8.)

    expression = u.dx.T if transpose else u.dx
    matrix = forward_difference(7)
    expected = matrix if transpose else matrix.T

    Operator(Eq(result, adjoint_derivative(expression, u, seed))).apply()

    np.testing.assert_allclose(result.data, expected @ seed.data, atol=1e-12)


def test_nonlinear_stencil_against_discrete_jacobian():
    grid = Grid(shape=(7,), extent=(6.,))
    kwargs = {'grid': grid, 'space_order': 2, 'dtype': np.float64}
    u = Function(name='u', **kwargs)
    du = Function(name='du', **kwargs)
    seed = Function(name='seed', **kwargs)
    tangent = Function(name='tangent', **kwargs)
    adjoint = Function(name='adjoint', **kwargs)
    rng = np.random.default_rng(42)
    u.data[:] = rng.normal(size=7)
    du.data[:] = rng.normal(size=7)
    seed.data[:] = rng.normal(size=7)

    # F(u) = D(u²) + sin(u) Dᵀu.
    expression = (u**2).dx + sin(u)*u.dx.T
    d = forward_difference(7)
    jacobian = (d @ np.diag(2*u.data)
                + np.diag(np.cos(u.data)*(d.T @ u.data))
                + np.diag(np.sin(u.data)) @ d.T)

    Operator(Eq(tangent, directional_derivative(expression, u, du))).apply()
    Operator(Eq(adjoint, adjoint_derivative(expression, u, seed))).apply()

    np.testing.assert_allclose(tangent.data, jacobian @ du.data, atol=1e-12)
    np.testing.assert_allclose(adjoint.data, jacobian.T @ seed.data, atol=1e-12)
    np.testing.assert_allclose(np.vdot(tangent.data, seed.data),
                               np.vdot(du.data, adjoint.data), atol=1e-12)


@pytest.mark.parametrize('transpose', [False, True], ids=['forward', 'transposed'])
def test_cross_derivative_on_3d_grid(transpose):
    shape = (4, 5, 6)
    grid = Grid(shape=shape, extent=(3., 4., 5.))
    kwargs = {'grid': grid, 'space_order': 2, 'dtype': np.float64}
    u = Function(name='u', **kwargs)
    seed = Function(name='seed', **kwargs)
    out = Function(name='out', **kwargs)
    seed.data[:] = np.random.default_rng(7).normal(size=shape)

    expression = u.dxdz.T if transpose else u.dxdz
    dx, dz = forward_difference(shape[0]), forward_difference(shape[2])
    matrix = np.kron(np.kron(dx, np.eye(shape[1])), dz)
    expected = matrix if transpose else matrix.T

    Operator(Eq(out, adjoint_derivative(expression, u, seed))).apply()

    np.testing.assert_allclose(out.data.ravel(), expected @ seed.data.ravel(), atol=1e-12)


@pytest.mark.parametrize('opt', ['noop', 'advanced'])
@pytest.mark.parametrize('transpose_x,transpose_y', [
    (False, False), (True, False), (False, True), (True, True)
], ids=['dx-dy', 'dxT-dy', 'dx-dyT', 'dxT-dyT'])
def test_composed_stencils_reverse_order(opt, transpose_x, transpose_y):
    grid = Grid(shape=(5, 6), extent=(4., 5.))
    kwargs = {'grid': grid, 'space_order': 4, 'dtype': np.float64}
    u = Function(name='u', **kwargs)
    coefficient = Function(name='coefficient', **kwargs)
    seed = Function(name='seed', **kwargs)
    out = Function(name='out', **kwargs)
    coefficient.data[:] = np.random.default_rng(11).uniform(.2, 1., size=grid.shape)

    inner = u.dx(side=left)
    if transpose_x:
        inner = inner.T
    expression = (coefficient*inner).dy(side=right)
    if transpose_y:
        expression = expression.T

    forward = Operator(Eq(out, expression), opt=opt)
    reverse = Operator(Eq(out, adjoint_derivative(expression, u, seed)), opt=opt)
    matrix = operator_matrix(forward, u, out)
    adjoint = operator_matrix(reverse, seed, out)

    assert not np.allclose(matrix, matrix.T)
    np.testing.assert_allclose(adjoint, matrix.T, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('steps', [1, 6])
@pytest.mark.parametrize('nonlinear', [False, True], ids=['linear', 'nonlinear'])
def test_adjoint_trajectory(steps, nonlinear):
    grid = Grid(shape=(9,), extent=(8.,))
    kwargs = {'grid': grid, 'space_order': 2, 'dtype': np.float64}
    u = TimeFunction(name='u', save=steps + 1, **kwargs)
    seed = TimeFunction(name='seed', save=steps + 1, **kwargs)
    a = Function(name='a', **kwargs)
    a.data[:] = np.linspace(.05, .2, 9)
    u.data[0] = np.linspace(-.7, 1.1, 9)
    seed.data[steps] = np.linspace(1., -.5, 9)

    slope = u.dx.T
    update = u + a*(sin(slope) if nonlinear else slope)
    forward = Operator(Eq(u.forward, update))
    reverse = Operator(Eq(seed, adjoint_derivative(update, u, seed.forward)))

    # Build the forward trajectory and each step Jacobian independently.
    d_transpose = forward_difference(9).T
    states = np.empty_like(u.data)
    states[0] = u.data[0]
    jacobians = []
    for step in range(steps):
        slope = d_transpose @ states[step]
        increment = np.sin(slope) if nonlinear else slope
        sensitivity = a.data*np.cos(slope) if nonlinear else a.data
        states[step + 1] = states[step] + a.data*increment
        jacobians.append(np.eye(9) + np.diag(sensitivity) @ d_transpose)

    expected = np.empty_like(seed.data)
    expected[steps] = seed.data[steps]
    for step in reversed(range(steps)):
        expected[step] = jacobians[step].T @ expected[step + 1]

    forward.apply(time_m=0, time_M=steps - 1)
    reverse.apply(time_m=0, time_M=steps - 1)

    np.testing.assert_allclose(u.data, states, atol=1e-12)
    np.testing.assert_allclose(seed.data, expected, atol=1e-12)


def test_adjoint_rejects_shifted_input():
    grid = Grid(shape=(7,))
    u = TimeFunction(name='u', grid=grid)
    seed = TimeFunction(name='seed', grid=grid)

    with pytest.raises(NotImplementedError, match='shifted input'):
        adjoint_derivative(u.forward + u.dx.T, u, seed)


def test_adjoint_rejects_staggered_field():
    grid = Grid(shape=(7,))
    u = Function(name='u', grid=grid, staggered=CELL)
    seed = Function(name='seed', grid=grid)

    with pytest.raises(ValueError, match='unstaggered grid'):
        adjoint_derivative(u.dx, u, seed)


@pytest.mark.parametrize('kind', ['nonlinear', 'time-dependent'])
def test_adjoint_time_step_requires_stationary_linear_update(kind):
    grid = Grid(shape=(7,))
    u = TimeFunction(name='u', grid=grid, time_order=2, space_order=2)
    adjoint = TimeFunction(name='adjoint', grid=grid, time_order=2, space_order=2)
    rhs = u**2 if kind == 'nonlinear' else grid.stepping_dim*u

    with pytest.raises(NotImplementedError, match='time-invariant linear update'):
        adjoint_time_step(Eq(u.forward, rhs - u.backward), adjoint)


def test_adjoint_propagator_transposes_weighted_sparse_operations():
    grid = Grid(shape=(11, 13), extent=(10., 12.), dtype=np.float64)
    nt = 9
    u = TimeFunction(name='u', grid=grid, time_order=2, space_order=2)
    adjoint = TimeFunction(name='adjoint', grid=grid, time_order=2, space_order=2)
    scale = Function(name='scale', grid=grid, space_order=2)
    scale.data[:] = np.linspace(.1, .6, 11)[:, None]

    source_coords = [(3.25, 5.5), (5.5, 8.25)]
    receiver_coords = [(4.75, 6.5), (6.25, 7.75)]

    def sparse(name, coordinates):
        return SparseTimeFunction(name=name, grid=grid, nt=nt,
                                  npoint=len(coordinates), coordinates=coordinates)

    source = sparse('source', source_coords)
    gradient = sparse('gradient', source_coords)
    shot = sparse('shot', receiver_coords)
    shot_scaled = sparse('shot_scaled', receiver_coords)
    seed = sparse('seed', receiver_coords)
    seed_scaled = sparse('seed_scaled', receiver_coords)
    rng = np.random.default_rng(8)
    for samples in (source, seed, seed_scaled):
        samples.data[:] = rng.normal(size=samples.shape)

    equations = [Eq(u.forward, 1.2*u - .4*u.backward + .1*u.dx.T),
                 source.inject(field=u.forward, expr=scale*source),
                 shot.interpolate(expr=u), shot_scaled.interpolate(expr=-2*scale*u)]
    cotangents = {source: gradient, shot: seed, shot_scaled: seed_scaled}
    reverse = adjoint_propagator(equations, adjoint, cotangents)

    bounds = {'time_m': 1, 'time_M': nt - 2}
    Operator(equations).apply(**bounds)
    Operator(reverse).apply(**bounds)

    data_dot = np.vdot(shot.data, seed.data) + np.vdot(shot_scaled.data, seed_scaled.data)
    np.testing.assert_allclose(data_dot, np.vdot(source.data, gradient.data),
                               rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('kernel', ['OT2', 'OT4'])
@pytest.mark.parametrize('shape,interpolation', [
    ((23, 27), 'linear'),
    ((15, 17, 19), 'sinc'),
], ids=['2d-linear', '3d-sinc'])
@pytest.mark.parametrize('offset', [0., 2.5], ids=['on-grid', 'off-grid'])
def test_iso_acoustic_source_to_receiver_adjoint(kernel, shape, interpolation, offset):
    from examples.seismic.acoustic import acoustic_setup
    from examples.seismic.acoustic.operators import AdjointOperator

    space_order = 4
    solver = acoustic_setup(shape=shape, spacing=(10.,)*len(shape), nbl=8,
                            tn=200., space_order=space_order, kernel=kernel,
                            dtype=np.float64, interpolation=interpolation)
    model, geometry = solver.model, solver.geometry
    source = geometry.new_src(name='src', src_type=None)
    shot = geometry.new_rec(name='rec')
    residual = geometry.new_rec(name='residual')
    gradient = geometry.new_src(name='srca', src_type=None)
    for point_source in (source, gradient):
        point_source.coordinates.data[:] = geometry.src_positions + offset
    for receiver in (shot, residual):
        receiver.coordinates.data[:] = geometry.rec_positions + offset

    rng = np.random.default_rng(33)
    source.data[:] = rng.normal(size=source.shape)
    residual.data[:] = rng.normal(size=residual.shape)

    solver.forward(src=source, rec=shot)

    reverse = AdjointOperator(model, geometry, space_order=space_order, kernel=kernel,
                              symbolic=True)
    reverse.apply(rec=residual, srca=gradient, dt=solver.dt)

    np.testing.assert_allclose(np.vdot(shot.data, residual.data),
                               np.vdot(source.data, gradient.data),
                               rtol=1e-10, atol=1e-10)

    # The hand-written adjoint agrees for the native acquisition geometry.
    # For fractional coordinates, check the transpose of the forward map.
    if offset == 0:
        reference = geometry.new_src(name='reference', src_type=None)
        solver.adjoint(rec=residual, srca=reference)
        np.testing.assert_allclose(gradient.data, reference.data, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize('kernel', ['OT2', 'OT4'])
def test_diff_acoustic_operator_wrt_squared_slowness(kernel):
    from examples.seismic.acoustic import acoustic_setup

    solver = acoustic_setup(shape=(21, 25), spacing=(10., 10.), nbl=8,
                            tn=160., space_order=4, kernel=kernel, dtype=np.float64)
    model, geometry = solver.model, solver.geometry
    source = geometry.new_src(name='src', src_type=None)
    rng = np.random.default_rng(17)
    source.data[:] = rng.normal(size=source.shape)

    dm = Function(name='dm', grid=model.grid, dtype=np.float64, space_order=4)
    dm.data[8:-8, 8:-8] = rng.normal(size=model.shape)
    forward = solver.op_fwd(False)
    if kernel == 'OT2':
        differentiated = diff(forward, model.m)
        differentiated.perturbation.data[:] = dm.data
    else:
        differentiated = diff(forward, model.m, direction=dm)
    receiver_tangent, = differentiated.derivative_outputs.values()
    dt = solver.dt
    differentiated.apply(src=source, dt=dt)

    velocity = model.vp.data.copy()
    slowness = 1 / velocity**2
    epsilon = 2e-6
    model.vp.data[:] = (slowness + epsilon*dm.data)**-.5
    plus = solver.forward(src=source, dt=dt)[0].data.copy()
    model.vp.data[:] = (slowness - epsilon*dm.data)**-.5
    minus = solver.forward(src=source, dt=dt)[0].data.copy()
    model.vp.data[:] = velocity

    finite_difference = (plus - minus) / (2*epsilon)
    assert np.linalg.norm(finite_difference) > 0
    np.testing.assert_allclose(receiver_tangent.data, finite_difference,
                               rtol=1e-5, atol=1e-6)


def test_diff_coupled_wavefields():
    grid = Grid(shape=(7,), dtype=np.float64)
    u = TimeFunction(name='u', grid=grid, save=6)
    v = TimeFunction(name='v', grid=grid, save=6)
    a = Function(name='a', grid=grid)
    a.data[:] = np.linspace(.1, .2, 7)
    initial = np.linspace(-.3, .7, 7)
    u.data[0] = initial

    forward = Operator([Eq(v.forward, v + a*u),
                        Eq(u.forward, u + sin(v.forward))])
    tangent = diff(forward, a)
    tangent.perturbation.data[:] = np.linspace(.1, .5, 7)
    tangent.apply(time_m=0, time_M=4)

    def run(coefficient):
        rows = np.zeros((2, 6, 7))
        u_values, v_values = rows
        u_values[0] = initial
        for n in range(5):
            v_values[n + 1] = v_values[n] + coefficient*u_values[n]
            u_values[n + 1] = u_values[n] + np.sin(v_values[n + 1])
        return rows

    perturbation = 1e-6*tangent.perturbation.data
    expected = (run(a.data + perturbation) - run(a.data - perturbation))/2e-6
    for field, values in zip((u, v), expected, strict=True):
        np.testing.assert_allclose(tangent.tangent_fields[field].data, values,
                                   rtol=1e-8, atol=1e-8)


def test_diff_shifted_parameter_through_assignment_and_increment():
    grid = Grid(shape=(7,), extent=(6.,), dtype=np.float64)
    x, = grid.dimensions
    a = Function(name='a', grid=grid, space_order=2)
    b = Function(name='b', grid=grid, space_order=2)
    a.data[:] = np.linspace(.4, .8, 7)

    shifted = a.subs(x, x + x.spacing)
    forward = Operator([Eq(b, shifted), Inc(b, a)])
    tangent = diff(forward, a**2)
    tangent.perturbation.data[:] = np.linspace(.2, .5, 7)
    tangent.apply(x_M=5)

    da = tangent.perturbation.data/(2*a.data)
    np.testing.assert_allclose(tangent.tangent_fields[b].data[:6], da[:-1] + da[1:])


def test_fixed_stencil_weights():
    grid = Grid(shape=(7,), extent=(6.,), dtype=np.float64)
    u = Function(name='u', grid=grid, space_order=4)
    seed = Function(name='seed', grid=grid, space_order=4)
    out = Function(name='out', grid=grid, space_order=4)
    seed.data[:] = np.linspace(.3, 1.2, 7)
    weights = (1, -2, 3, 4, -5)
    expression = u.dx(weights=weights)
    matrix = sum(w*np.eye(7, k=i) for i, w in enumerate(weights, start=-2))

    Operator(Eq(out, directional_derivative(expression, u, seed))).apply()
    np.testing.assert_allclose(out.data, matrix @ seed.data, atol=1e-12)
    Operator(Eq(out, adjoint_derivative(expression, u, seed))).apply()
    np.testing.assert_allclose(out.data, matrix.T @ seed.data, atol=1e-12)


def test_diff_in_place_pointwise_updates():
    grid = Grid(shape=(7,), dtype=np.float64)
    a = Function(name='a', grid=grid)
    b = Function(name='b', grid=grid)
    a.data[:] = np.linspace(.2, .9, 7)
    forward = Operator([Eq(b, a**2), Eq(b, sin(b)), Inc(b, a*b)])
    tangent = diff(forward, a)
    tangent.perturbation.data[:] = np.linspace(-.2, .5, 7)
    tangent.apply()

    expected = (np.sin(a.data**2) + (1 + a.data)*np.cos(a.data**2)*2*a.data)
    np.testing.assert_allclose(tangent.tangent_fields[b].data,
                               expected*tangent.perturbation.data, atol=1e-12)


@pytest.mark.parametrize('stencil', [False, True], ids=['pointwise', 'stencil'])
def test_adjoint_of_coupled_time_updates(stencil):
    grid = Grid(shape=(9,), extent=(8.,), dtype=np.float64)
    kwargs = {'grid': grid, 'space_order': 2, 'time_order': 1, 'save': 7}
    u = TimeFunction(name='u', **kwargs)
    v = TimeFunction(name='v', **kwargs)
    u_adj = TimeFunction(name='u_adj', **kwargs)
    v_adj = TimeFunction(name='v_adj', **kwargs)
    a = Function(name='a', grid=grid)
    a.data[:] = np.linspace(.1, .3, 9)
    rng = np.random.default_rng(5)
    u.data[1], v.data[1], u_adj.data[5], v_adj.data[5] = rng.normal(size=(4, 9))

    coupling = v.forward.dx.T if stencil else v.forward
    updates = [Eq(v.forward, .8*v + a*u.dx),
               Eq(u.forward, u + .2*coupling - .1*v.dx.T)]
    reverse = adjoint_time_step(updates, {u: u_adj, v: v_adj})
    Operator(updates).apply(time_m=1, time_M=5)
    Operator(reverse).apply(time_m=1, time_M=5)

    output_dot = np.vdot(u.data[6], u_adj.data[5]) + np.vdot(v.data[6], v_adj.data[5])
    input_dot = np.vdot(u.data[1], u_adj.data[0]) + np.vdot(v.data[1], v_adj.data[0])
    np.testing.assert_allclose(input_dot, output_dot, rtol=1e-12, atol=1e-12)
