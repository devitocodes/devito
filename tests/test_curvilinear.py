"""
Tests of the CurvilinearGrid: its maps, derivatives, transposes, SparseFunctions
and resampling.
"""

import pickle
from contextlib import nullcontext
from itertools import product
from unittest import mock

import numpy as np
import pytest

from devito import (
    CurvilinearGrid, CurvilinearMap, Derivative, Dimension, Eq, Function, Grid, Inc,
    MeshMap, Operator, SparseFunction, SubDomain, SubDomainSet, TerrainFollowing,
    TimeFunction, resample, sin
)
from devito.finite_differences.interpolation import position
from devito.finite_differences.weights import RowWeights
from devito.ir.iet import Expression, FindNodes, retrieve_iteration_tree
from devito.mpi import MPI
from devito.symbolics import retrieve_indexed
from devito.types.dimension import MultiSubDimension
from devito.types.grid import MappedGrid

EXTENT = (1000., 800.)

# The wavenumbers of the analytic field `wave`
KX, KZ = 2*np.pi/400., 2*np.pi/500.


def sine_surface(x):
    """The depth of a sinusoidal surface 60 m high, positive down."""
    return 20. + 60.*np.sin(2*np.pi*x/1000.)


def sine_grid(n, order=8, dtype=np.float64, **kwargs):
    """A 2D CurvilinearGrid with `n` points per side, under `sine_surface`."""
    return CurvilinearGrid(shape=(n, n), extent=EXTENT, dtype=dtype,
                           mapping=TerrainFollowing(sine_surface, order=order), **kwargs)


def layer_grid(n, depth=300., order=8, **kwargs):
    """A 2D CurvilinearGrid under `sine_surface`, its rows flat below `depth`."""
    return CurvilinearGrid(shape=(n, n), extent=EXTENT, dtype=np.float64,
                           mapping=TerrainFollowing(sine_surface, depth=depth,
                                                    order=order), **kwargs)


def hill_surface(x, y):
    """The depth of a smooth 3D surface 40 m high, positive down."""
    return 40.*np.sin(2*np.pi*x/1000.)*np.cos(2*np.pi*y/1000.)


def hill_grid(n, order=4):
    """A 3D CurvilinearGrid with `n` points per side, under `hill_surface`."""
    return CurvilinearGrid(shape=(n, n, n), extent=(1000., 1000., 800.),
                           dtype=np.float64,
                           mapping=TerrainFollowing(hill_surface, order=order))


def wave(x, z):
    """An analytic field of the physical coordinates."""
    return np.sin(KX*x)*np.cos(KZ*z)


def wave_dx(x, z):
    return KX*np.cos(KX*x)*np.cos(KZ*z)


def wave_dy(x, z):
    return -KZ*np.sin(KX*x)*np.sin(KZ*z)


def wave_dx2(x, z):
    return -KX**2*wave(x, z)


def wave_dy2(x, z):
    return -KZ**2*wave(x, z)


def wave_dxdy(x, z):
    return -KX*KZ*np.cos(KX*x)*np.sin(KZ*z)


def wave_laplace(x, z):
    return -(KX**2 + KZ**2)*wave(x, z)


# The exact derivatives of `wave`, keyed by the name of the derivative
DERIVATIVES = {'dx': wave_dx, 'dy': wave_dy, 'dx2': wave_dx2, 'dy2': wave_dy2,
               'dxdy': wave_dxdy, 'laplace': wave_laplace}


def physical(grid, staggered=()):
    """The physical coordinates of the domain points of `grid`."""
    vectors = [float(o) + float(h)*(np.arange(n) + (.5 if d in staggered else 0.))
               for d, o, h, n in zip(grid.dimensions, grid.origin, grid.spacing,
                                     grid.shape, strict=True)]
    computational = np.meshgrid(*vectors, indexing='ij')
    points = np.stack([c.ravel() for c in computational], axis=1)
    return [p.reshape(grid.shape) for p in grid.to_physical(points).T]


def field(name, grid, staggered=(), values=wave):
    """A Function set to `values`, a function of the physical coordinates."""
    f = Function(name=name, grid=grid, space_order=8, staggered=staggered or None)
    f.data[:] = values(*physical(grid, staggered))
    return f


def plane(name, grid, staggered=(), space_order=8):
    """A Function linear in the physical coordinates, `0.7 x - 1.3 z`."""
    f = Function(name=name, grid=grid, space_order=space_order, dtype=np.float64,
                 staggered=staggered or None)
    xs, zs = physical(grid, staggered)
    f.data[:] = 0.7*xs - 1.3*zs
    return f


# Boundary rows of a derivative from the nodes to the half points: the first takes
# the derivative at the boundary, half a cell above its point
BOUNDARY_ROWS = RowWeights([-1., 1., 0.], start=[[-1.5, 2., -.5]])


def random_field(name, grid, seed, staggered=None, space_order=8):
    """A Function of random values on the whole domain."""
    f = Function(name=name, grid=grid, space_order=space_order, staggered=staggered)
    f.data[:] = np.random.default_rng(seed).uniform(-1, 1, f.shape)
    return f


def weighted(f, g):
    """
    Return `sum(J f g)`, the inner product weighted by the Jacobian at the
    points of `f`.
    """
    grid = f.grid
    location = {d: f.indices_ref[d] for d in grid.dimensions}
    j = Function(name=f'j_{f.name}', grid=grid, space_order=8, staggered=f.staggered)
    Operator(Eq(j, grid.jacobian_at(location))).apply()
    return np.sum(np.asarray(j.data)*np.asarray(f.data)*np.asarray(g.data))


def dot_test(forward, back, w, u):
    """The relative error of the dot test of `forward` and `back`."""
    fu = Function(name='fu', grid=w.grid, space_order=8, staggered=w.staggered)
    tw = Function(name='tw', grid=w.grid, space_order=8, staggered=u.staggered)
    Operator([Eq(fu, forward), Eq(tw, back)]).apply()
    lhs, rhs = weighted(fu, w), weighted(tw, u)
    return abs(lhs - rhs)/abs(lhs)


def term_values(term):
    """Return the values of a metric term, which is a Function or a number."""
    return np.asarray(term.data) if term.is_Function else float(term)


def order_of(errors):
    """The order of convergence of `errors` at n = 41 and 81."""
    return np.log2(errors[0]/errors[1])


class Top(SubDomain):
    """The first row of the grid."""

    name = 'top'

    def define(self, dimensions):
        x, y = dimensions
        return {x: x, y: ('left', 1)}


class Rows(SubDomain):
    """All rows of the grid except 15 at each end of the vertical Dimension."""

    name = 'rows'

    def define(self, dimensions):
        x, y = dimensions
        return {x: x, y: ('middle', 15, 15)}


class Middle(SubDomain):
    """The grid without its 10 outer nodes along each Dimension."""

    name = 'middle'

    def define(self, dimensions):
        return {d: ('middle', 10, 10) for d in dimensions}


class Folded(CurvilinearMap):
    """A map that turns cells inside out, `z = -eta`."""

    def forward(self, grid, computational):
        return -computational[1]


class TestMaps:

    def test_terrain_following(self):
        """The surface is the row at depth 0, and the bottom row stays flat."""
        x = np.linspace(0., 1000., 11)
        elevation = 50.*np.exp(-((x - 500.)/200.)**2)
        grid = CurvilinearGrid(shape=(11, 21), extent=(1000., 1000.),
                               mapping=TerrainFollowing(-elevation))
        assert np.allclose(grid.coordinates[-1].data[:, 0], -elevation)
        assert np.allclose(grid.coordinates[-1].data[:, -1], 1000.)
        assert np.allclose(grid.coordinates[0].data[:, 0], x)

    def test_terrain_following_layer(self):
        """Over a layer, the rows flatten to those of the grid, shifted down."""
        grid = layer_grid(41)
        z = np.asarray(grid.coordinates[-1].data)
        assert np.allclose(z[:, 0], sine_surface(grid.coordinates[0].data[:, 0]))
        # Below the layer, each row is flat, at its computational depth plus the
        # middle of the surface
        rows = np.arange(41)*float(grid.spacing[-1]) >= 300.
        assert np.allclose(z[:, rows], 20.*np.arange(41)[rows] + 20.)
        assert not np.allclose(np.ptp(z[:, ~rows], axis=0), 0)

        # Or to the given reference
        grid = CurvilinearGrid(shape=(41, 41), extent=EXTENT, dtype=np.float64,
                               mapping=TerrainFollowing(sine_surface, depth=300.,
                                                        reference=100.))
        assert np.allclose(grid.coordinates[-1].data[:, -1], 900.)

        with pytest.raises(ValueError, match='positive depth'):
            TerrainFollowing(sine_surface, depth=0.)

    def test_curved_rows(self):
        """
        The geometric terms vary on the `curved_rows` first rows only: the rows of the
        layer and those whose differences of the map read them.
        """
        grid = layer_grid(41)
        h = float(grid.spacing[-1])
        # The last half point within the layer, then the reach of the differences
        last = int(np.flatnonzero(np.arange(41)*h + h/2 < 300.)[-1])
        assert grid.curved_rows == last + grid.mapping.order + 1

        xi, eta = grid.computational_dimensions
        x, y = grid.dimensions
        for location in ({}, {x: x + x.spacing/2}, {y: y + y.spacing/2}):
            for term in grid.laplacian_coefficients_at(location).values():
                if term.is_Number:
                    continue
                values = np.asarray(term.function.data)
                assert np.ptp(values[:, grid.curved_rows:]) < 1e-10
                assert np.ptp(values[:, :grid.curved_rows]) > 1e-10

        assert sine_grid(21).curved_rows == 21
        flat = CurvilinearGrid(shape=(21, 21), extent=EXTENT,
                               mapping=TerrainFollowing(np.zeros(21)))
        assert flat.curved_rows == 0

    def test_constant_rows(self):
        """The geometric terms are constants from `curved_rows` on, as are copies."""
        grid = layer_grid(41)
        y = grid.dimensions[-1]
        jacobian = grid.jacobian
        dim, first, value = grid.constant_rows(jacobian)
        assert dim is y and first == grid.curved_rows
        assert np.allclose(jacobian.data[:, first:], float(value))

        # A copy changed above the curved rows, but not one changed below them
        copy = grid.copy_term(jacobian, 'jacobian_copy')
        copy.data[:, 0] = 2
        assert grid.constant_rows(copy)[1:] == (first, value)
        copy.data[:, -1] = 2
        assert grid.constant_rows(copy) is None

        # Nor other Functions, or the terms of a map bent down to the last row
        assert grid.constant_rows(Function(name='f', grid=grid)) is None
        assert sine_grid(21).constant_rows(sine_grid(21).jacobian) is None
        with pytest.raises(ValueError, match='geometric'):
            grid.copy_term(Function(name='g', grid=grid), 'g_copy')

    @pytest.mark.parametrize('expand', [True, False])
    def test_constant_rows_operator(self, expand):
        """Below the curved rows, an Operator reads the constants of the terms."""
        grid = layer_grid(41)
        xi, eta = grid.computational_dimensions
        y = grid.dimensions[-1]
        u = Function(name='u', grid=grid, space_order=8)
        u.data[:] = np.random.default_rng(0).random(u.shape)
        coefficients = grid.laplacian_coefficients_at({y: y + y.spacing/2})
        expr = (coefficients[(eta, eta)]*u.diff(eta)).diff(eta)/grid.jacobian + \
            (grid.laplacian_coefficients_at({})[(xi, eta)]*u.diff(xi)).diff(eta)

        v = Function(name='v', grid=grid, space_order=8)
        op = Operator(Eq(v, expr), opt=('advanced', {'expand': expand}))
        op()
        with mock.patch.object(CurvilinearGrid, 'constant_rows', return_value=None):
            w = Function(name='w', grid=grid, space_order=8)
            Operator(Eq(w, expr.subs(v, w)), opt=('advanced', {'expand': expand}))()

        assert np.allclose(v.data, w.data, rtol=1e-12, atol=1e-12)
        # The rows above read the geometric terms, those below only constants
        reads = [any(grid.constant_rows(i.function) for i in retrieve_indexed(e.expr))
                 for e in FindNodes(Expression).visit(op) if e.write is v]
        assert reads == [True, False]

    def test_constant_rows_multisubdomain(self):
        """
        Over a MultiSubDomain, the invariants of the ranges of rows are computed over
        all the rows, as those of the MultiSubDomain are.
        """
        grid = layer_grid(41)
        f = Function(name='f', grid=grid, space_order=8)
        f.data[:] = np.random.default_rng(1).random(f.shape)

        class Box(SubDomainSet):
            name = 'box'

        bounds = (np.array([2]), np.array([2]), np.array([3]), np.array([3]))
        box = Box(N=1, bounds=bounds, grid=grid)
        results = []
        for constant in (True, False):
            u = TimeFunction(name='u', grid=grid, space_order=8)
            u.data[:] = 1
            eq = Eq(u.forward, u + sin(f)*grid.jacobian*u.dy, subdomain=box)
            terms = nullcontext() if constant else \
                mock.patch.object(CurvilinearGrid, 'constant_rows', return_value=None)
            with terms:
                op = Operator(eq)
            op(time_M=3)
            results.append(np.array(u.data))
            if constant:
                hoisted = [t for t in retrieve_iteration_tree(op) if any(
                    e.write.is_Array for e in FindNodes(Expression).visit(t))]
                assert hoisted and not any(isinstance(d, MultiSubDimension)
                                           for t in hoisted for i in t
                                           for d in i.dim._defines)
        assert np.allclose(*results, rtol=1e-12)

    def test_constant_rows_buffering(self):
        """A buffered Function read over the ranges of rows is buffered over all."""
        grid = layer_grid(41)
        usave = TimeFunction(name='usave', grid=grid, space_order=8, save=4)
        v = Function(name='v', grid=grid, space_order=8)
        eqs = [Eq(usave.forward, usave + 1), Eq(v, v + usave*grid.jacobian)]

        Operator(eqs, opt='buffering')(time_M=2)

        # Each step adds `usave` at that step, 0, 1 and 2
        expected = 3*np.array(grid.jacobian.data)
        assert np.allclose(v.data, expected, rtol=1e-12)

    def test_constant_metrics(self):
        """
        Constant geometric terms are exact numbers. On a flat map, all of them
        are.
        """
        grid = sine_grid(21)
        x, y = grid.dimensions
        xi, eta = grid.computational_dimensions
        assert grid.metrics[(x, xi)] == 1 and grid.metrics[(y, xi)] == 0
        assert grid.metrics[(x, eta)].is_Function and grid.metrics[(y, eta)].is_Function

        flat = CurvilinearGrid(shape=(21, 21), extent=EXTENT,
                               mapping=TerrainFollowing(np.zeros(21)))
        assert flat.metrics == {
            (a, c): int(a is c.parent) for a in flat.dimensions
            for c in flat.computational_dimensions
        }
        assert flat.jacobian == 1
        assert set(flat.curvatures_at({}).values()) == {0}
        assert set(flat.normal_ratios_at({}).values()) == {0}

    def test_metrics(self):
        """The metric terms converge to the closed form of the map."""
        errors = []
        for n in (41, 81):
            grid = sine_grid(n)
            x, y = grid.dimensions
            eta_dim = grid.computational_dimensions[1]
            xs, _ = physical(grid)
            eta = np.meshgrid(*[float(h)*np.arange(s)
                                for h, s in zip(grid.spacing, grid.shape, strict=True)],
                              indexing='ij')[1]
            bottom = EXTENT[1]
            slope = 2*np.pi/1000.*60.*np.cos(2*np.pi*xs/1000.)
            height = bottom - sine_surface(xs)
            exact = {(y, eta_dim): bottom/height,
                     (x, eta_dim): slope*(eta - bottom)/height}
            errors.append(max(np.abs(grid.metrics[k].data - v).max()
                              for k, v in exact.items()))
        assert order_of(errors) > 6

    def test_names(self):
        """The geometric Functions of a grid have names of their own."""
        grid, other = sine_grid(21), sine_grid(21)
        jacobian = Function(name='jacobian', grid=grid, space_order=8)
        jacobian.data[:] = 1
        u = random_field('u', grid, 1)
        out = Function(name='out', grid=grid, space_order=8)
        ref = Function(name='ref', grid=grid, space_order=8)
        Operator([Eq(out, jacobian*u.dx), Eq(ref, u.dx)]).apply()
        assert np.allclose(out.data, ref.data, rtol=0, atol=0)
        assert grid.jacobian.name != other.jacobian.name
        assert grid.jacobian.name != 'jacobian'

    @pytest.mark.parametrize('staggered', [False, True])
    def test_normal_ratios(self, staggered):
        """The normal ratios match the metric terms, in the halo too."""
        grid = sine_grid(21)
        x, y = grid.dimensions
        location = {x: x + x.spacing/2, y: y + y.spacing/2} if staggered else {}
        stagger = (x, y) if staggered else None
        ratio = Function(name='ratio', grid=grid, space_order=4, staggered=stagger)
        eta = grid.computational_dimensions[1]
        metrics = grid.metrics_at(location)
        n_y, n_x = metrics[(y, eta)], metrics[(x, eta)]
        Operator(Eq(ratio, grid.normal_ratios_at(location)[x])).apply()
        stored = grid.normal_ratios_at(location)[x].function
        assert np.allclose(ratio.data, np.asarray(n_x.function.data) /
                           np.asarray(n_y.function.data), rtol=1e-12, atol=1e-14)
        assert np.abs(stored.data).max() > 0
        # In the halo, the values of the map past the edges of the grid
        n_x, n_y = (np.asarray(n.function.data_with_halo) for n in (n_x, n_y))
        assert np.all(n_y != 0)
        assert np.allclose(stored.data_with_halo, n_x/n_y, rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize('staggered', [False, True])
    def test_cofactors(self, staggered):
        """The cofactors are the metric terms times the Jacobian."""
        grid = sine_grid(21)
        x, y = grid.dimensions
        location = {x: x + x.spacing/2} if staggered else {}
        metrics, cofactors = grid.metrics_at(location), grid.cofactors_at(location)
        jacobian = term_values(grid.jacobian_at(location))
        xi, eta = grid.computational_dimensions
        assert cofactors[(x, eta)].is_Function
        # A terrain-following map has `J d eta/d z = 1`
        assert cofactors[(y, eta)] == 1
        # Where the metric term is a number, the cofactor reuses the Jacobian
        assert cofactors[(x, xi)] == grid.jacobian_at(location)
        assert cofactors[(y, xi)] == 0
        for k in ((x, eta), (y, eta)):
            assert np.allclose(term_values(cofactors[k]),
                               jacobian*term_values(metrics[k]), rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize('staggered', [False, True])
    def test_laplacian_coefficients(self, staggered):
        """The coefficients of the Laplacian are `J` times the products of metrics."""
        grid = sine_grid(21)
        x, y = grid.dimensions
        location = {x: x + x.spacing/2} if staggered else {}
        metrics = grid.metrics_at(location)
        coefficients = grid.laplacian_coefficients_at(location)
        jacobian = term_values(grid.jacobian_at(location))
        for j, k in product(grid.computational_dimensions, repeat=2):
            expected = jacobian*sum(term_values(metrics[(d, j)]) *
                                    term_values(metrics[(d, k)]) for d in grid.dimensions)
            assert np.allclose(term_values(coefficients[(j, k)]), expected,
                               rtol=1e-12, atol=1e-12)

    def test_transpose_cofactors(self):
        """A transpose reads each metric term times the Jacobian as one Function."""
        grid = sine_grid(21)
        w = random_field('w', grid, 1)
        functions = {f.function for f in w.dx.T.evaluate.atoms(Function)} - {w}
        assert {f.name.split('_')[0] for f in functions} == {'jacobian', 'jeta'}

    def test_metrics_3d(self):
        """In 3D, the lateral metric term converges to the closed form."""
        errors = []
        for n in (11, 21):
            grid = hill_grid(n, order=4)
            x = grid.dimensions[0]
            zeta_dim = grid.computational_dimensions[2]
            xs, ys, _ = physical(grid)
            zeta = np.meshgrid(*[float(h)*np.arange(s)
                                 for h, s in zip(grid.spacing, grid.shape, strict=True)],
                               indexing='ij')[2]
            k = 2*np.pi/1000.
            slope = 40.*k*np.cos(k*xs)*np.cos(k*ys)
            height = 800. - hill_surface(xs, ys)
            exact = slope*(zeta - 800.)/height
            errors.append(np.abs(grid.metrics[(x, zeta_dim)].data - exact).max())
        assert np.log2(errors[0]/errors[1]) > 3.5

    def test_mesh_map(self):
        """A MeshMap of the node depths of a map gives the same metric terms."""
        grid = sine_grid(41)
        mesh = CurvilinearGrid(shape=(41, 41), extent=EXTENT, dtype=np.float64,
                               mapping=MeshMap(np.asarray(grid.coordinates[-1].data)))
        for k, v in grid.metrics.items():
            assert np.allclose(term_values(mesh.metrics[k]), term_values(v), atol=1e-9)

    def test_mesh_map_padding(self):
        """A MeshMap with padding places the mesh after the padding nodes."""
        grid = sine_grid(41)
        depth = np.asarray(grid.coordinates[-1].data)[5:-5, 3:]
        mesh = CurvilinearGrid(shape=(41, 41), extent=EXTENT, dtype=np.float64,
                               mapping=MeshMap(depth, padding=(5, 3)))
        for a, b in zip(mesh.coordinates, grid.coordinates, strict=True):
            assert np.allclose(a.data[5:-5, 3:], b.data[5:-5, 3:])

    def test_mesh_map_padding_flat(self):
        """A MeshMap keeps the edge depths of the mesh across its lateral padding."""
        grid = sine_grid(41)
        depth = np.asarray(grid.coordinates[-1].data)[5:-5, 3:]
        mesh = CurvilinearGrid(shape=(41, 41), extent=EXTENT, dtype=np.float64,
                               mapping=MeshMap(depth, padding=(5, 3)))
        z = mesh.coordinates[-1].data
        assert np.allclose(z[:5, 3:], depth[:1]) and np.allclose(z[-5:, 3:], depth[-1:])

    def test_to_computational(self):
        """`to_computational` inverts `to_physical` exactly on a TerrainFollowing map."""
        grid = sine_grid(41)
        points = np.random.default_rng(1).uniform(50., 750., (20, 2))
        assert np.allclose(grid.to_computational(grid.to_physical(points)), points,
                           rtol=0, atol=1e-8)

    def test_to_computational_mesh(self):
        """`to_computational` inverts `to_physical` on a MeshMap with bent rows."""
        grid = sine_grid(41)
        mesh = CurvilinearGrid(shape=(41, 41), extent=EXTENT, dtype=np.float64,
                               mapping=MeshMap(np.asarray(grid.coordinates[-1].data)))
        nodes = np.stack([c.ravel() for c in np.meshgrid(
            *[float(h)*np.arange(n) for h, n in zip(mesh.spacing, mesh.shape,
                                                    strict=True)],
            indexing='ij')], axis=1)
        assert np.allclose(mesh.to_computational(mesh.to_physical(nodes)), nodes,
                           rtol=0, atol=1e-8)
        points = np.random.default_rng(1).uniform(50., 750., (20, 2))
        assert np.allclose(mesh.to_computational(mesh.to_physical(points)), points,
                           rtol=0, atol=1e-8)

    def test_outside(self):
        """A point below the grid is placed below its last row."""
        grid = sine_grid(21)
        point = grid.to_computational([[500., 900.]])
        assert point[0, 1] > EXTENT[1]

    def test_singular(self):
        """A map that turns cells inside out has no metric terms."""
        grid = CurvilinearGrid(shape=(11, 11), extent=(100., 100.), mapping=Folded())
        with pytest.raises(ValueError, match='inside out'):
            grid.metrics  # noqa: B018

    def test_invalid(self):
        """A map that cannot place the nodes of a grid is refused."""
        with pytest.raises(TypeError):
            CurvilinearGrid(shape=(11, 11), mapping=None)
        with pytest.raises(ValueError, match='lateral'):
            CurvilinearGrid(shape=(11,), mapping=TerrainFollowing(np.zeros(1)))
        with pytest.raises(ValueError, match='shape'):
            CurvilinearGrid(shape=(11, 11), mapping=TerrainFollowing(np.zeros(5)))
        with pytest.raises(ValueError, match='even'):
            TerrainFollowing(np.zeros(11), order=3)

    def test_min_spacing(self):
        """A flat map has the cell of unequal spacings, and a hill makes it smaller."""
        flat = CurvilinearGrid(shape=(21, 21), extent=EXTENT,
                               mapping=TerrainFollowing(np.zeros(21)))
        hx, hz = Grid(shape=(21, 21), extent=EXTENT).spacing
        assert np.isclose(flat.min_spacing, np.sqrt(2/(1/hx**2 + 1/hz**2)))
        assert sine_grid(21).min_spacing < flat.min_spacing

    def test_cell_spacing_sheared(self):
        """Rows sheared by a slope `p` have the cell of the trace of the metric tensor."""
        p = 1.5
        x, eta = np.meshgrid(*(np.linspace(0., e, 21) for e in EXTENT), indexing='ij')
        grid = CurvilinearGrid(shape=(21, 21), extent=EXTENT, dtype=np.float64,
                               mapping=MeshMap(eta + p*x))
        hx, hz = grid.spacing
        expected = np.sqrt(2/(1/hx**2 + (1 + p**2)/hz**2))
        assert np.allclose(grid.cell_spacing, expected, rtol=1e-8)

    def test_metric_norms(self):
        """`metric_norms` are the norms of the rows of the metric terms."""
        grid = sine_grid(21)
        x, z = grid.dimensions
        xi, eta = grid.computational_dimensions
        lateral, vertical = grid.metric_norms
        assert lateral == 1
        expected = np.hypot(grid.metrics[(x, eta)].data, grid.metrics[(z, eta)].data)
        assert np.allclose(vertical.data, expected, rtol=1e-12)
        assert Grid(shape=(5, 5)).metric_norms == (1, 1)

    def test_override(self):
        """The spacing and the origin cannot be overridden at run time."""
        grid = sine_grid(11)
        u = Function(name='u', grid=grid, space_order=4)
        op = Operator(Eq(u, u + 1))
        x, _ = grid.dimensions
        op.apply(**{x.spacing.name: grid.spacing[0]})
        with pytest.raises(ValueError, match='override'):
            op.apply(**{x.spacing.name: 2*grid.spacing[0]})

    def test_halo(self):
        """The geometric Functions have the halo of the grid, the order of the map."""
        default, deep = sine_grid(21, order=4), sine_grid(21, order=4, halo=8)
        assert default.halo == 4 and deep.halo == 8
        x, z = deep.dimensions
        xi, eta = deep.computational_dimensions
        for grid in (default, deep):
            metric = grid.metrics[(x, eta)]
            assert metric.space_order == 4
            assert metric.halo == ((grid.halo, grid.halo),)*2
        assert np.allclose(deep.metrics[(x, eta)].data, default.metrics[(x, eta)].data)
        assert pickle.loads(pickle.dumps(deep)).halo == 8
        with pytest.raises(ValueError, match='halo'):
            sine_grid(21, order=4, halo=2)

    def test_pickle(self):
        """A pickled grid rebuilds its geometry from its map."""
        grid = sine_grid(21)
        copy = pickle.loads(pickle.dumps(grid))
        key = (grid.dimensions[0], grid.computational_dimensions[1])
        copied = (copy.dimensions[0], copy.computational_dimensions[1])
        assert np.allclose(copy.metrics[copied].data, grid.metrics[key].data)


class TestDerivatives:

    @pytest.mark.parametrize('name', sorted(DERIVATIVES))
    def test_convergence(self, name):
        """Physical derivatives at the nodes converge at the order of the stencils."""
        errors = []
        for n in (41, 81):
            grid = sine_grid(n)
            u = field('u', grid)
            out = Function(name='out', grid=grid, space_order=8)
            Operator(Eq(out, getattr(u, name))).apply()
            exact = DERIVATIVES[name](*physical(grid))
            errors.append(np.abs(out.data - exact)[10:-10, 10:-10].max())
        assert order_of(errors) > 5.5

    @pytest.mark.parametrize('name', ['dx', 'dy'])
    def test_staggered_convergence(self, name):
        """A derivative from the nodes to the half points converges at its order."""
        errors = []
        for n in (41, 81):
            grid = sine_grid(n)
            dim = grid.dimensions[name == 'dy']
            u = field('u', grid)
            out = Function(name='out', grid=grid, space_order=8, staggered=dim)
            Operator(Eq(out, getattr(u, name)(x0=dim + dim.spacing/2))).apply()
            exact = DERIVATIVES[name](*physical(grid, (dim,)))
            errors.append(np.abs(out.data - exact)[10:-10, 10:-10].max())
        assert order_of(errors) > 5.5

    def test_compact_second_derivative(self):
        """A mixed second derivative has a compact stencil."""
        grid = sine_grid(21)
        x, y = grid.dimensions
        u = Function(name='u', grid=grid, space_order=8)
        reads = [a for a in u.dxdy.evaluate.atoms(Function) if a.function is u]
        for d in (x, y):
            assert max(abs((a.indices[d] - d)/d.spacing) for a in reads) == 4

    def test_staggered_pair(self):
        """
        The pair `u.dx(x0=x + h_x/2).dx(x0=x - h_x/2)` converges to the second
        derivative.
        """
        errors = []
        for n in (41, 81):
            grid = sine_grid(n)
            x = grid.dimensions[0]
            u = field('u', grid)
            out = Function(name='out', grid=grid, space_order=8)
            pair = u.dx(x0=x + x.spacing/2).dx(x0=x - x.spacing/2)
            Operator(Eq(out, pair)).apply()
            exact = DERIVATIVES['dx2'](*physical(grid))
            errors.append(np.abs(out.data - exact)[10:-10, 10:-10].max())
        assert order_of(errors) > 5.5

    def test_computational_position(self):
        """
        A derivative along a computational Dimension moves its values along the
        Dimension it stands for, forward and transposed.
        """
        grid = sine_grid(21)
        y = grid.dimensions[1]
        eta = grid.computational_dimensions[1]
        u = Function(name='u', grid=grid, space_order=8)
        half = y + y.spacing/2
        assert position(u.diff(eta, x0=eta + eta.spacing/2), y) == half
        assert position(u.diff(eta, x0=eta - eta.spacing/2).T, y) == half

    def test_computational(self):
        """
        A derivative along a computational Dimension is the derivative of a
        Grid.
        """
        grid = sine_grid(21)
        _, eta = grid.computational_dimensions
        cartesian = Grid(shape=(21, 21), extent=EXTENT, dtype=np.float64)
        u, v = (Function(name=n, grid=g, space_order=8)
                for n, g in (('u', grid), ('v', cartesian)))
        u.data[:] = v.data[:] = np.random.default_rng(1).uniform(size=(21, 21))
        out, ref = (Function(name=n, grid=g, space_order=8)
                    for n, g in (('out', grid), ('ref', cartesian)))
        Operator([Eq(out, u.diff(eta)), Eq(ref, v.dy)]).apply()
        assert np.allclose(out.data, ref.data, rtol=0, atol=1e-12)

    def test_flat_is_cartesian(self):
        """On a flat map, the derivatives are the same as on a Grid."""
        flat = CurvilinearGrid(shape=(11, 11), extent=(100., 100.),
                               mapping=TerrainFollowing(np.zeros(11)))
        cartesian = Grid(shape=(11, 11), extent=(100., 100.), dimensions=flat.dimensions)
        x, y = flat.dimensions
        u, v = (Function(name='u', grid=g, space_order=4, staggered=x)
                for g in (flat, cartesian))
        half = {x: x + x.spacing/2, y: y + y.spacing/2}
        for a, b in [(u.dx, v.dx), (u.dx2, v.dx2), (u.dxdy, v.dxdy),
                     (u.laplace, v.laplace), (u.dx(x0={x: x}), v.dx(x0={x: x})),
                     (u.dy(x0={x: x, y: y + y.spacing/2}),
                      v.dy(x0={x: x, y: y + y.spacing/2})),
                     (u.dx(x0={x: x}).T, v.dx(x0={x: x}).T), (u.dy2.T, v.dy2.T),
                     ((u.dx(x0=half)*u.dy(x0=half)).dx,
                      (v.dx(x0=half)*v.dy(x0=half)).dx)]:
            assert str(a.evaluate) == str(b.evaluate)

    @pytest.mark.parametrize('case', ['dx', 'dy', 'dx2', 'dy2', 'dxdy', 'nested',
                                      'half', 'interpolation', 'across', 'across y'])
    def test_transpose(self, case):
        """`.T` is the adjoint in the inner product weighted by the Jacobian."""
        grid = sine_grid(41)
        x, y = grid.dimensions
        hx, hy = x.spacing, y.spacing
        u, w = random_field('u', grid, 1), random_field('w', grid, 2)
        vx = random_field('vx', grid, 3, staggered=x)
        uy = random_field('uy', grid, 4, staggered=y)
        vxy = random_field('vxy', grid, 5, staggered=(x, y))
        forward, back, ww, uu = {
            'dx': (u.dx, w.dx.T, w, u),
            'dy': (u.dy, w.dy.T, w, u),
            'dx2': (u.dx2, w.dx2.T, w, u),
            'dy2': (u.dy2, w.dy2.T, w, u),
            'dxdy': (u.dxdy, w.dxdy.T, w, u),
            'nested': (u.dx.dy, w.dy.T.dx.T, w, u),
            'half': (u.dx(x0={x: x + hx/2}), vx.dx(x0={x: x}).T, vx, u),
            'interpolation': (u.diff((x, 0), x0={x: x + hx/2}),
                              vx.diff((x, 0), x0={x: x}).T, vx, u),
            'across': (uy.dx(x0={x: x + hx/2}), vxy.dx(x0={x: x}).T, vxy, uy),
            'across y': (vx.dy(x0={y: y + hy/2}), vxy.dy(x0={y: y}).T, vxy, vx),
        }[case]
        assert dot_test(forward, back, ww, uu) < 1e-12

    def test_transpose_held(self):
        """The transpose of a flux derivative is exact."""
        grid = sine_grid(41)
        x = grid.dimensions[0]
        b, u = random_field('b', grid, 1), random_field('u', grid, 2)
        forward = (b*u.dx(x0={x: x + x.spacing/2})).dx(x0={x: x - x.spacing/2})
        q = random_field('q', grid, 4)
        back = (b*q.dx(x0={x: x - x.spacing/2}).T).dx(x0={x: x + x.spacing/2}).T
        assert dot_test(forward, back, q, u) < 1e-12

    def test_fd_indices(self):
        """One-sided `fd_indices` on the first row converge at their order."""
        errors = []
        for n in (41, 81):
            grid = sine_grid(n)
            _, eta = grid.computational_dimensions
            u = field('u', grid)
            out = Function(name='out', grid=grid, space_order=8)
            top = Top(grid=grid)
            Operator(Eq(out, u.dx(fd_indices={eta: (0, 1, 2)}), subdomain=top)).apply()
            exact = DERIVATIVES['dx'](*physical(grid))[:, 0]
            errors.append(np.abs(out.data[10:-10, 0] - exact[10:-10]).max())
        assert order_of(errors) > 1.8

    def test_derivative_of_interpolation(self):
        """
        A derivative of an interpolation is that of a Function holding it, its `x0`
        read from where the interpolation is indexed along its Dimension and from
        where it is along the other.
        """
        grid = sine_grid(41)
        x, y = grid.dimensions
        hx = x.spacing
        s = random_field('s', grid, 0, staggered=(x, y))
        held = Function(name='held', grid=grid, space_order=8)
        interpolation = Derivative(s, (x, 0), (y, 0), x0={x: x, y: y}, fd_order=(2, 2))
        out, expected = (Function(name=n, grid=grid, space_order=8, staggered=x)
                         for n in ('out', 'expected'))
        Operator(Eq(held, interpolation))()
        Operator([Eq(out, interpolation.dx(x0={x: x + hx, y: y})),
                  Eq(expected, held.dx(x0={x: x + hx/2, y: y}))])()
        inner = (slice(10, -10), slice(10, -10))
        assert np.allclose(out.data[inner], expected.data[inner], rtol=0, atol=1e-10)

    def test_weights_cross_term(self):
        """Weights given for `eta` apply to the `eta` term of `u.dx`."""
        grid = sine_grid(21)
        _, eta = grid.computational_dimensions
        u = field('u', grid)
        top = Top(grid=grid)
        outs = [Function(name=f'out{k}', grid=grid, space_order=8) for k in range(3)]
        derivatives = [u.dx(fd_indices={eta: (0, 1, 2)}, weights=w)
                       for w in (None, {eta: (-1.5, 2., -.5)}, {eta: (-1., 1., 0.)})]
        Operator([Eq(o, d, subdomain=top)
                  for o, d in zip(outs, derivatives, strict=True)]).apply()
        taylor, given, first = (o.data[10:-10, 0] for o in outs)
        assert np.allclose(given, taylor, rtol=1e-6)
        assert not np.allclose(first, taylor, rtol=1e-2)

    def test_weights_interpolated(self):
        """A transposed derivative with weights cannot also interpolate."""
        grid = sine_grid(21)
        x, y = grid.dimensions
        u = Function(name='u', grid=grid, space_order=4)
        derivative = u.dy(x0={x: x + x.spacing/2, y: y + y.spacing/2}, weights=(-1, 1))
        with pytest.raises(NotImplementedError, match='weights'):
            derivative.T.evaluate  # noqa: B018

    def test_weights_split(self):
        """A derivative split into lower orders cannot keep its weights."""
        grid = sine_grid(21)
        x, _ = grid.dimensions
        u = Function(name='u', grid=grid, space_order=4)
        derivative = u.diff(x, 3, weights=(-.5, 1, 0, -1, .5))
        with pytest.raises(NotImplementedError, match='weights'):
            derivative.evaluate  # noqa: B018

    def test_subdomain_function(self):
        """
        A Function on a SubDomain gets the same physical derivative as on the
        whole grid.
        """
        grid = sine_grid(41)
        middle = Middle(grid=grid)
        u = field('u', grid)
        a = Function(name='a', grid=middle, space_order=8)
        a.data[:] = np.asarray(u.data)[10:-10, 10:-10]
        out = Function(name='out', grid=middle, space_order=8)
        ref = Function(name='ref', grid=grid, space_order=8)
        Operator([Eq(out, a.dx), Eq(ref, u.dx)]).apply()
        assert np.allclose(out.data[4:-4, 4:-4], ref.data[14:-14, 14:-14],
                           rtol=0, atol=1e-12)

    def test_halo_zero(self):
        """With `halo=0`, the argument is zero outside the SubDomain."""
        grid = sine_grid(41)
        x, y = grid.dimensions
        rows = Rows(grid=grid)
        g = random_field('g', grid, 1, staggered=x)
        g_zero = Function(name='g_zero', grid=grid, space_order=8, staggered=x)
        g_zero.data[:, 15:-15] = g.data[:, 15:-15]
        out, ref = (Function(name=n, grid=grid, space_order=8) for n in ('out', 'ref'))
        Operator([Eq(out, g.dx(x0={x: x}, halo=0), subdomain=rows),
                  Eq(ref, g_zero.dx(x0={x: x}))]).apply()
        assert np.linalg.norm(ref.data) > 0
        assert np.allclose(out.data, ref.data, rtol=0, atol=1e-12)

    @pytest.mark.parametrize('staggered', [(), ('x',), ('y',), ('x', 'y')])
    @pytest.mark.parametrize('along', ['x', 'y'])
    def test_halo_zero_transpose(self, staggered, along):
        """`.T` with `halo=0` is the adjoint on a SubDomain of rows."""
        grid = sine_grid(41)
        dims = {d.name: d for d in grid.dimensions}
        dim = dims[along]
        source = tuple(dims[d] for d in staggered)
        target = tuple(sorted(set(source) ^ {dim}, key=grid.dimensions.index))
        rows = Rows(grid=grid)
        u = random_field('u', grid, 1, staggered=source or None)
        a = random_field('a', grid, 2, staggered=target or None)
        fu = Function(name='fu', grid=grid, space_order=8, staggered=target or None)
        ta = Function(name='ta', grid=grid, space_order=8, staggered=source or None)
        to = dim + dim.spacing/2 if dim in target else dim
        Operator([Eq(fu, u.diff(dim, x0={dim: to}), subdomain=rows),
                  Inc(ta, a.diff(dim, x0={dim: 2*dim - u.indices_ref[dim]}, halo=0).T,
                      subdomain=rows)]).apply()
        lhs, rhs = weighted(fu, a), weighted(ta, u)
        assert abs(lhs - rhs) < 1e-12*abs(lhs)

    def test_rsfd(self):
        """A rotated staggered derivative converges; its transpose is refused."""
        errors = []
        for n in (41, 81):
            grid = sine_grid(n)
            x, y = grid.dimensions
            u = field('u', grid)
            centers = {x: x + x.spacing/2, y: y + y.spacing/2}
            out = Function(name='out', grid=grid, space_order=8, staggered=(x, y))
            Operator(Eq(out, u.dx(method='RSFD', x0=centers))).apply()
            exact = wave_dx(*physical(grid, (x, y)))
            errors.append(np.abs(out.data - exact)[10:-10, 10:-10].max())
        assert order_of(errors) > 5.5
        with pytest.raises(NotImplementedError, match='rotated'):
            u.dx(method='RSFD', x0=centers).T.evaluate  # noqa: B018

    def test_sum(self):
        """A sum of Functions at different points is differentiated term by term."""
        grid = sine_grid(41)
        x, y = grid.dimensions
        u, w = field('u', grid), field('w', grid, staggered=(x,))
        whole, parts = (Function(name=n, grid=grid, space_order=8) for n in 'ab')
        Operator([Eq(whole, (u + w).dy(x0={x: x})),
                  Eq(parts, u.dy(x0={x: x}) + w.dy(x0={x: x}))]).apply()
        assert np.allclose(whole.data, parts.data, rtol=0, atol=1e-12)

    def test_3d(self):
        """In 3D, the Laplacian converges and the transposes are exact."""
        errors = []
        for n in (11, 21):
            grid = hill_grid(n, order=4)
            u = Function(name='u', grid=grid, space_order=4)
            xs, ys, zs = physical(grid)
            u.data[:] = np.sin(KX*xs)*np.cos(KX*ys)*np.cos(KZ*zs)
            out = Function(name='out', grid=grid, space_order=4)
            Operator(Eq(out, u.laplace)).apply()
            exact = -(2*KX**2 + KZ**2)*np.asarray(u.data)
            errors.append(np.abs(out.data - exact)[4:-4, 4:-4, 4:-4].max())
        assert np.log2(errors[0]/errors[1]) > 3.5

        grid = hill_grid(13, order=4)
        u = random_field('u', grid, 1, space_order=4)
        w = random_field('w', grid, 2, space_order=4)
        for forward, back in [(u.dx + u.dz, w.dx.T + w.dz.T),
                              (u.dx2 + u.dz2, w.dx2.T + w.dz2.T),
                              (u.dxdz + u.dydz, w.dxdz.T + w.dydz.T)]:
            assert dot_test(forward, back, w, u) < 1e-12

    @pytest.mark.parametrize('case', ['physical', 'computational'])
    def test_collect_varying_coefficient(self, case):
        """A coefficient that varies along the chain rule stays out of the derivative."""
        grid = CurvilinearGrid(shape=(17, 17), extent=(16., 16.), dtype=np.float64,
                               mapping=TerrainFollowing(lambda x: .1*x))
        x, y = grid.dimensions
        eta = grid.computational_dimensions[-1]
        kwargs = {'grid': grid, 'space_order': 2, 'dtype': np.float64}
        f, g, r = (Function(name=n, **kwargs) for n in 'fgr')
        f.data[:] = g.data[:] = 1.
        if case == 'physical':
            a = Function(name='a', dimensions=(y,), shape=(17,), **kwargs)
            expr = a*f.dx + a*g.dx
        else:
            a = Function(name='a', **kwargs)
            expr = a*f.diff(eta) + a*g.diff(eta)
        a.data[:] = np.arange(17.)
        Operator(Eq(r, expr)).apply()
        assert np.abs(r.data[2:-2, 2:-2]).max() < 1e-12

    def test_transpose_row_weights(self):
        """A transpose with row weights along two Dimensions is that of each in turn."""
        grid = CurvilinearGrid(shape=(9, 9), extent=(8., 8.), dtype=np.float64,
                               mapping=TerrainFollowing(lambda x: .1*x))
        x, y = grid.dimensions
        xi, eta = grid.computational_dimensions
        rng = np.random.default_rng(0)
        weights = {}
        for d, c in zip((x, y), (xi, eta), strict=True):
            weights[c] = Function(name=f'w{d.name}', grid=grid, shape=(9, 2),
                                  dimensions=(d, Dimension(name=f'k{d.name}')),
                                  space_order=4, dtype=np.float64)
            weights[c].data[:] = rng.random((9, 2))
        points = {xi: (-.5, .5), eta: (-.5, .5)}
        kwargs = {'grid': grid, 'space_order': 4, 'dtype': np.float64}
        s = Function(name='s', staggered=(x, y), **kwargs)
        t = Function(name='t', staggered=y, **kwargs)
        both, split = Function(name='both', **kwargs), Function(name='split', **kwargs)
        s.data[:] = rng.random((9, 9))

        # Interpolated from the half points to the nodes, along both or one at a time
        eqs = [Eq(both, s.diff((xi, 0), (eta, 0), x0={xi: x, eta: y}, fd_order=(2, 2),
                               weights=weights, fd_indices=points).T),
               Eq(t, s.diff((xi, 0), x0={xi: x}, fd_order=(2,), weights={xi: weights[xi]},
                            fd_indices={xi: points[xi]}).T),
               Eq(split, t.diff((eta, 0), x0={eta: y}, fd_order=(2,),
                                weights={eta: weights[eta]},
                                fd_indices={eta: points[eta]}).T)]
        Operator(eqs).apply()
        assert np.abs(both.data - split.data).max() < 1e-12

    @pytest.mark.parametrize('space_order', [2, 4, 8])
    @pytest.mark.parametrize('case', ['node', 'to half', 'from half', 'across'])
    @pytest.mark.parametrize('along', ['x', 'y'])
    def test_linear_exact(self, space_order, case, along):
        """A field linear in the physical coordinates has an exact derivative."""
        grid = sine_grid(41)
        x, y = grid.dimensions
        dim = {'x': x, 'y': y}[along]
        other = y if dim is x else x
        half = dim + dim.spacing/2
        source, target, x0 = {'node': ((), (), {dim: dim}),
                              'to half': ((), (dim,), {dim: half}),
                              'from half': ((dim,), (), {dim: dim}),
                              'across': ((other,), (dim, other), {dim: half})}[case]
        u = plane('u', grid, source, space_order)
        out = Function(name='out', grid=grid, space_order=space_order,
                       staggered=target or None, dtype=np.float64)
        Operator(Eq(out, u.diff(dim, x0=x0))).apply()
        inner = (slice(space_order, -space_order),)*2
        exact = .7 if dim is x else -1.3
        assert np.abs(out.data[inner] - exact).max() < 1e-10

    @pytest.mark.parametrize('along', ['x', 'y'])
    def test_linear_exact_boundary_rows(self, along):
        """With weights by row, a linear field has an exact derivative on every row."""
        grid = sine_grid(41)
        x, y = grid.dimensions
        _, eta = grid.computational_dimensions
        u = plane('u', grid)
        out = Function(name='out', grid=grid, space_order=8, staggered=y,
                       dtype=np.float64)
        dim = {'x': x, 'y': y}[along]
        derivative = u.diff(dim, x0={dim: dim, y: y + y.spacing/2},
                            weights={eta: BOUNDARY_ROWS},
                            fd_indices={eta: (-.5, .5, 1.5)})
        Operator(Eq(out, derivative)).apply()
        exact = .7 if dim is x else -1.3
        assert np.abs(out.data[8:-8, :-2] - exact).max() < 1e-10

    def test_transpose_boundary_rows(self):
        """The transpose of a derivative with weights by row is its adjoint."""
        grid = sine_grid(41)
        y = grid.dimensions[1]
        _, eta = grid.computational_dimensions
        u = random_field('u', grid, 1)
        w = random_field('w', grid, 2, staggered=y)
        settings = {'weights': {eta: BOUNDARY_ROWS}, 'fd_indices': {eta: (-.5, .5, 1.5)}}
        forward = u.dy(x0={y: y + y.spacing/2}, **settings)
        back = w.dy(x0={y: y}, **settings).T
        assert dot_test(forward, back, w, u) < 1e-12


class TestSparse:

    def test_interpolation(self):
        """
        Interpolation is exact for a field linear in the computational
        coordinates.
        """
        grid = sine_grid(41)
        xi, eta = np.meshgrid(*[float(h)*np.arange(n) for h, n in
                                zip(grid.spacing, grid.shape, strict=True)],
                              indexing='ij')
        f = Function(name='f', grid=grid, space_order=8)
        f.data[:] = 2*xi - 3*eta + 1
        points = np.random.default_rng(3).uniform(100., 700., (10, 2))
        s = SparseFunction(name='s', grid=grid, npoint=10, coordinates=points)
        Operator(s.interpolate(expr=f)).apply()
        computational = grid.to_computational(points)
        exact = 2*computational[:, 0] - 3*computational[:, 1] + 1
        assert np.allclose(s.data, exact, rtol=0, atol=1e-10)

    def test_injection(self):
        """Injection is the transpose of interpolation, weighted by the Jacobian."""
        grid = sine_grid(41)
        u = random_field('u', grid, 1)
        v = Function(name='v', grid=grid, space_order=8)
        points = np.random.default_rng(3).uniform(200., 600., (10, 2))
        s, r = (SparseFunction(name=n, grid=grid, npoint=10, coordinates=points)
                for n in 'sr')
        r.data[:] = np.random.default_rng(4).standard_normal(10)
        Operator(s.interpolate(expr=u) + r.inject(field=v, expr=r)).apply()
        assert np.isclose(np.dot(s.data, r.data), weighted(v, u), rtol=1e-12)


def cartesian_linear(grid, staggered=False, comm=None):
    """A Cartesian Function over `grid`, linear in the physical coordinates."""
    cartesian = Grid(shape=(41, 61), extent=(1000., 1200.), origin=(0., -200.),
                     dtype=np.float64, comm=comm or grid.comm)
    x, _ = cartesian.dimensions
    c = Function(name='c', grid=cartesian, space_order=0,
                 staggered=x if staggered else None)
    xc, zc = np.meshgrid(*[np.linspace(o, o + e, n) for o, e, n in
                           zip(cartesian.origin, cartesian.extent, cartesian.shape,
                               strict=True)], indexing='ij')
    c.data[:] = 2*(xc + .5*cartesian.spacing[0]*staggered) - zc
    return c


class TestResample:

    @pytest.mark.parametrize('staggered', [False, True])
    def test_linear(self, staggered):
        """`resample` is exact for a field linear in the physical coordinates."""
        grid = sine_grid(21)
        f = Function(name='f', grid=grid, space_order=0)
        c = cartesian_linear(grid, staggered)
        resample(f, c)
        xs, zs = physical(grid)
        covered = xs >= .5*c.grid.spacing[0]*staggered
        assert np.allclose(f.data[covered], (2*xs - zs)[covered], rtol=0, atol=1e-10)

    def test_staggered(self):
        """A staggered Function is resampled at its own points."""
        grid = sine_grid(21)
        x = grid.dimensions[0]
        f = Function(name='f', grid=grid, space_order=0, staggered=x)
        resample(f, cartesian_linear(grid))
        xs, zs = physical(grid, (x,))
        assert np.allclose(f.data[:-1], (2*xs - zs)[:-1], rtol=0, atol=1e-10)
        assert np.allclose(f.data[-1], 2*1000. - zs[-1], rtol=0, atol=1e-10)

    def test_mapped_grid(self):
        """A MappedGrid steps in time with its parent."""
        grid = sine_grid(11)
        mapped = MappedGrid(grid, Grid(shape=(5, 7), extent=(100., 100.)))
        assert mapped.parent is grid
        assert mapped.time_dim is grid.time_dim
        assert mapped.stepping_dim is grid.stepping_dim

    def test_subdomain(self):
        """A Function on a SubDomain is refused."""
        grid = sine_grid(41)
        f = Function(name='f', grid=Middle(grid=grid), space_order=0)
        with pytest.raises(ValueError, match='SubDomain'):
            resample(f, cartesian_linear(grid))

    def test_bounds(self):
        """Resampling a sharp interface stays within the values of the field."""
        grid = sine_grid(21)
        c = cartesian_linear(grid)
        zc = np.meshgrid(*[np.linspace(o, o + e, n) for o, e, n in
                           zip(c.grid.origin, c.grid.extent, c.grid.shape, strict=True)],
                         indexing='ij')[1]
        c.data[:] = np.where(zc > 300., 3., 1.5)
        f = Function(name='f', grid=grid, space_order=0)
        resample(f, c)
        assert f.data.min() == 1.5 and f.data.max() == 3.


class TestMPI:

    @pytest.mark.parallel(mode=[2, 4])
    def test_geometry(self, mode):
        """Each rank has the geometry of the serial grid."""
        grid = sine_grid(41)
        serial = sine_grid(41, comm=MPI.COMM_SELF)
        gathered = grid.metrics[(grid.dimensions[0], grid.computational_dimensions[1])]
        gathered = gathered.data_gather()
        reference = serial.metrics[(serial.dimensions[0],
                                    serial.computational_dimensions[1])]
        if gathered is not None:
            assert np.allclose(gathered, reference.data)
        assert np.isclose(grid.min_spacing, serial.min_spacing)

    @pytest.mark.parallel(mode=[2, 4])
    def test_boundary_rows(self, mode):
        """The metric terms of weights by row are those of the serial grid."""
        outs = []
        for comm in (MPI.COMM_WORLD, MPI.COMM_SELF):
            grid = sine_grid(41, comm=comm)
            x, y = grid.dimensions
            _, eta = grid.computational_dimensions
            u = plane('u', grid)
            out = Function(name='out', grid=grid, space_order=8, staggered=y,
                           dtype=np.float64)
            Operator(Eq(out, u.dx(x0={x: x, y: y + y.spacing/2},
                                  weights={eta: BOUNDARY_ROWS},
                                  fd_indices={eta: (-.5, .5, 1.5)}))).apply()
            outs.append(out)
        gathered = outs[0].data_gather()
        if gathered is not None:
            assert np.allclose(gathered, outs[1].data, rtol=0, atol=1e-12)

    @pytest.mark.parallel(mode=[2, 4])
    def test_curved_rows(self, mode):
        """Each rank has the curved rows and the flat terms of the serial grid."""
        grid, serial = layer_grid(41), layer_grid(41, comm=MPI.COMM_SELF)
        assert grid.curved_rows == serial.curved_rows
        y = grid.dimensions[-1]
        terms = [g.laplacian_coefficients_at({y: y + y.spacing/2})
                 for g in (grid, serial)]
        assert [grid.constant_rows(t.function)[1:] for t in terms[0].values()] == \
            [serial.constant_rows(t.function)[1:] for t in terms[1].values()]

    @pytest.mark.parallel(mode=[2, 4])
    def test_laplace(self, mode):
        """The Laplacian under MPI matches the serial one."""
        results = []
        for kwargs in ({}, {'comm': MPI.COMM_SELF}):
            grid = sine_grid(41, **kwargs)
            u = field('u', grid)
            out = Function(name='out', grid=grid, space_order=8)
            Operator(Eq(out, u.laplace)).apply()
            results.append(out.data_gather())
        if results[0] is not None:
            assert np.allclose(results[0], results[1], rtol=0, atol=1e-12)

    @pytest.mark.parallel(mode=[2, 4])
    def test_resample(self, mode):
        """Under MPI, `resample` gives the serial result."""
        serial = sine_grid(21, comm=MPI.COMM_SELF)
        reference = Function(name='f', grid=serial, space_order=0)
        resample(reference, cartesian_linear(serial))

        grid = sine_grid(21)
        for comm in (grid.comm, MPI.COMM_SELF):
            f = Function(name='f', grid=grid, space_order=0)
            resample(f, cartesian_linear(grid, comm=comm))
            gathered = f.data_gather()
            if gathered is not None:
                assert np.allclose(gathered, reference.data, rtol=0, atol=1e-12)

    @pytest.mark.parallel(mode=4)
    def test_resample_other_ranks(self, mode):
        """`resample` refuses a Cartesian field distributed over other ranks."""
        grid = sine_grid(21)
        half = MPI.COMM_WORLD.Split(MPI.COMM_WORLD.rank // 2)
        f = Function(name='f', grid=grid, space_order=0)
        with pytest.raises(ValueError, match='other ranks'):
            resample(f, cartesian_linear(grid, comm=half))

    @pytest.mark.parallel(mode=[2, 4])
    def test_sparse(self, mode):
        """Interpolation and injection under MPI match the serial ones."""
        results = []
        points = np.random.default_rng(3).uniform(100., 700., (10, 2))
        for comm in (MPI.COMM_WORLD, MPI.COMM_SELF):
            grid = sine_grid(41, comm=comm)
            u = field('u', grid)
            v = Function(name='v', grid=grid, space_order=8)
            s, r = (SparseFunction(name=n, grid=grid, npoint=10, coordinates=points)
                    for n in 'sr')
            r.data[:] = np.arange(10.)
            Operator(s.interpolate(expr=u) + r.inject(field=v, expr=r)).apply()
            results.append((s.data_gather(), v.data_gather()))
        if results[0][1] is not None:
            for parallel, serial in zip(*results, strict=True):
                assert np.allclose(parallel, serial, rtol=1e-12, atol=1e-12)

    @pytest.mark.parallel(mode=[2, 4])
    def test_mesh_map(self, mode):
        """A MeshMap gives each rank the metric terms of the serial grid."""
        depth = np.asarray(sine_grid(41, comm=MPI.COMM_SELF).coordinates[-1].data)
        results = []
        for comm in (MPI.COMM_WORLD, MPI.COMM_SELF):
            grid = CurvilinearGrid(shape=(41, 41), extent=EXTENT, dtype=np.float64,
                                   mapping=MeshMap(depth), comm=comm)
            key = (grid.dimensions[0], grid.computational_dimensions[1])
            results.append(grid.metrics[key].data_gather())
        if results[0] is not None:
            assert np.allclose(results[0], results[1], rtol=0, atol=1e-12)
