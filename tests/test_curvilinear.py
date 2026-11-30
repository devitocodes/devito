"""
Tests of the CurvilinearGrid: its maps.
"""

import pickle

import numpy as np
import pytest

from devito import (
    CurvilinearGrid, CurvilinearMap, Eq, Function, Grid, MeshMap, Operator,
    TerrainFollowing
)
from devito.mpi import MPI

EXTENT = (1000., 800.)


def sine_surface(x):
    """The depth of a sinusoidal surface 60 m high, positive down."""
    return 20. + 60.*np.sin(2*np.pi*x/1000.)


def sine_grid(n, order=8, dtype=np.float64, **kwargs):
    """A 2D CurvilinearGrid with `n` points per side, under `sine_surface`."""
    return CurvilinearGrid(shape=(n, n), extent=EXTENT, dtype=dtype,
                           mapping=TerrainFollowing(sine_surface, order=order), **kwargs)


def hill_surface(x, y):
    """The depth of a smooth 3D surface 40 m high, positive down."""
    return 40.*np.sin(2*np.pi*x/1000.)*np.cos(2*np.pi*y/1000.)


def hill_grid(n, order=4):
    """A 3D CurvilinearGrid with `n` points per side, under `hill_surface`."""
    return CurvilinearGrid(shape=(n, n, n), extent=(1000., 1000., 800.),
                           dtype=np.float64,
                           mapping=TerrainFollowing(hill_surface, order=order))


def physical(grid, staggered=()):
    """The physical coordinates of the domain points of `grid`."""
    vectors = [float(o) + float(h)*(np.arange(n) + (.5 if d in staggered else 0.))
               for d, o, h, n in zip(grid.dimensions, grid.origin, grid.spacing,
                                     grid.shape, strict=True)]
    computational = np.meshgrid(*vectors, indexing='ij')
    points = np.stack([c.ravel() for c in computational], axis=1)
    return [p.reshape(grid.shape) for p in grid.to_physical(points).T]


def random_field(name, grid, seed, staggered=None, space_order=8):
    """A Function of random values on the whole domain."""
    f = Function(name=name, grid=grid, space_order=space_order, staggered=staggered)
    f.data[:] = np.random.default_rng(seed).uniform(-1, 1, f.shape)
    return f


def term_values(term):
    """Return the values of a metric term, which is a Function or a number."""
    return np.asarray(term.data) if term.is_Function else float(term)


def order_of(errors):
    """The order of convergence of `errors` at n = 41 and 81."""
    return np.log2(errors[0]/errors[1])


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
        """The normal ratios match the metric terms, and are 0 in the halo."""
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
        assert not np.any(stored.data_with_halo[:stored.halo[0][0]])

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
        """A flat map has the smallest cell of a Grid, and a hill makes it smaller."""
        flat = CurvilinearGrid(shape=(21, 21), extent=EXTENT,
                               mapping=TerrainFollowing(np.zeros(21)))
        cartesian = Grid(shape=(21, 21), extent=EXTENT)
        assert np.isclose(flat.min_spacing, cartesian.min_spacing)
        assert sine_grid(21).min_spacing < flat.min_spacing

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

    def test_pickle(self):
        """A pickled grid rebuilds its geometry from its map."""
        grid = sine_grid(21)
        copy = pickle.loads(pickle.dumps(grid))
        key = (grid.dimensions[0], grid.computational_dimensions[1])
        copied = (copy.dimensions[0], copy.computational_dimensions[1])
        assert np.allclose(copy.metrics[copied].data, grid.metrics[key].data)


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
