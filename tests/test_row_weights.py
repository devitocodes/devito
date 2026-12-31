import re

import numpy as np
import pytest

from devito import Derivative, Eq, Function, Grid, Inc, Operator, SubDomain, TimeFunction
from devito.finite_differences import RowWeights

OFFSETS = (-2, -1, 0, 1, 2)
STAGGERED = (-1.5, -0.5, 0.5, 1.5)


def table(interior, nstart, nend=0, seed=0):
    """Weights by row: the interior, but for `nstart` and `nend` random edge rows."""
    rng = np.random.default_rng(seed)
    start, end = (rng.standard_normal((n, len(interior))) if n else None
                  for n in (nstart, nend))
    return RowWeights(interior, start=start, end=end)


def full(weights, nrows):
    """The weights of each of `nrows` rows."""
    return np.array([[weights.weight(row, k) if row < len(weights.start) else
                      weights.weight(nrows - 1 - row, k, from_end=True)
                      for k in range(weights.ntaps)] for row in range(nrows)])


def matrix(weights, offsets, positions=0):
    """The derivative of `weights` as a matrix over the rows, zero past them."""
    nrows = len(weights)
    m = np.zeros((nrows, nrows))
    for row in range(nrows):
        for k, o in enumerate(offsets):
            point = int(row + positions + o)
            if 0 <= point < nrows:
                m[row, point] = weights[row, k]
    return m


class TestRowWeights:

    def test_weight(self):
        weights = table([1/12, -2/3, 0, 2/3, -1/12], 3, 2)

        assert weights.interior == (1/12, -2/3, 0, 2/3, -1/12)
        assert weights.weight(1, 2) == weights.start[1, 2]
        assert weights.weight(0, 1, from_end=True) == weights.end[-1, 1]
        # Past the tables, the interior, and outside the Dimension, zero
        assert weights.weight(3, 1) == -2/3
        assert weights.weight(-4, 0) == 0
        assert weights.weight(-1, 0, from_end=True) == 0

    def test_invalid(self):
        with pytest.raises(ValueError):
            RowWeights([1, 2], start=[[1, 2, 3]])
        with pytest.raises(ValueError):
            RowWeights([1, np.nan])
        with pytest.raises(ValueError):
            RowWeights([1, 2], end=[[np.inf, 0]])

        grid = Grid((8,))
        x, = grid.dimensions
        u = Function(name='u', grid=grid, space_order=2)
        f = TimeFunction(name='f', grid=grid, space_order=2)
        weights = RowWeights([-0.5, 0, 0.5])
        with pytest.raises(ValueError):
            u.dx(weights={x: weights}, fd_indices={x: (-1, 1)}).evaluate  # noqa: B018
        with pytest.raises(ValueError):
            derivative = f.dt(weights={f.time_dim: weights}, fd_indices=(-1, 0, 1))
            derivative.evaluate  # noqa: B018

    def test_without_dict(self):
        """Given alone, the weights by row are those of the Dimension."""
        grid = Grid((8,), extent=(7.,))
        x, = grid.dimensions
        u, v, q = (Function(name=n, grid=grid, space_order=2) for n in 'uvq')
        u.data[:] = np.random.default_rng(15).standard_normal(8)
        weights = RowWeights([-0.5, 0, 0.5], start=[[0, -1, 1]])

        Operator([Eq(v, u.dx(weights=weights, fd_indices=(-1, 0, 1))),
                  Eq(q, u.dx(weights={x: weights}, fd_indices=(-1, 0, 1)))])()

        assert np.all(v.data == q.data)
        assert v.data[0] == u.data[1] - u.data[0]

    def test_without_dict_mixed(self):
        """Given alone, weights by row are refused along several Dimensions."""
        grid = Grid((7, 9))
        x, y = grid.dimensions
        u = Function(name='u', grid=grid, space_order=2)
        weights = RowWeights([-0.5, 0, 0.5], start=[[0, -1, 1]])
        points = (-1, 0, 1)

        with pytest.raises(ValueError, match='per Dimension'):
            Derivative(u, x, y, weights=weights, fd_indices={x: points, y: points})

    @pytest.mark.parametrize('transposed', [False, True])
    def test_derivative(self, transposed):
        n = 16
        grid = Grid((6, n), extent=(5., n - 1.))
        _, y = grid.dimensions
        weights = table([1/12, -2/3, 0, 2/3, -1/12], 4)
        u = Function(name='u', grid=grid, space_order=4)
        v = Function(name='v', grid=grid, space_order=4)
        u.data[:] = np.random.default_rng(1).standard_normal(u.shape)

        d = u.dy(weights={y: weights}, fd_indices={y: OFFSETS})
        op = Operator(Eq(v, d.T if transposed else d))
        op()

        m = matrix(full(weights, n), OFFSETS)/grid.spacing[1]
        expected = u.data @ (m if transposed else m.T)
        # Every row but those reading the halo, the matrix having none
        assert np.allclose(v.data[:, :n-4], expected[:, :n-4], rtol=1e-5, atol=1e-4)

        # The closure rows take loops of their own, without the zero weights
        assert str(op).count('io_y') > 0
        assert '+ 0' not in str(op)

    def test_subdomain(self):
        """Over a SubDomain, the rows are still those of the Grid."""
        n = 16
        grid = Grid((6, n), extent=(5., n - 1.))
        x, y = grid.dimensions

        class Below(SubDomain):
            name = 'below'

            def define(self, dimensions):
                return {x: x, y: ('middle', 2, 4)}

        below = Below(grid=grid)
        weights = table([1/12, -2/3, 0, 2/3, -1/12], 5)
        u = Function(name='u', grid=grid, space_order=4)
        v = Function(name='v', grid=grid, space_order=4)
        u.data[:] = np.random.default_rng(5).standard_normal(u.shape)

        d = u.dy(weights={y: weights}, fd_indices={y: OFFSETS})
        Operator(Eq(v, d, subdomain=below))()

        expected = u.data @ (matrix(full(weights, n), OFFSETS)/grid.spacing[1]).T
        assert np.allclose(v.data[:, 2:n-4], expected[:, 2:n-4], rtol=1e-5, atol=1e-4)
        assert np.all(v.data[:, :2] == 0)

    def test_staggered(self):
        n = 16
        grid = Grid((4, n), extent=(3., n - 1.))
        _, y = grid.dimensions
        weights = table([1/24, -9/8, 9/8, -1/24], 4, seed=2)
        u = Function(name='u', grid=grid, space_order=4)
        q = Function(name='q', grid=grid, space_order=4, staggered=y)
        v = Function(name='v', grid=grid, space_order=4)
        u.data[:] = np.random.default_rng(3).standard_normal(u.shape)
        q.data[:] = np.random.default_rng(4).standard_normal(q.shape)
        kwargs = {'weights': {y: weights}, 'fd_indices': {y: STAGGERED}}

        Operator([Eq(q, u.diff(y, x0={y: y + y.spacing/2}, **kwargs)),
                  Eq(v, q.diff(y, x0={y: y}, **kwargs).T)])()

        m = matrix(full(weights, n), STAGGERED, positions=0.5)/grid.spacing[1]
        expected = u.data @ m.T
        assert np.allclose(q.data, expected, rtol=1e-5, atol=1e-4)
        assert np.allclose(v.data, q.data @ m, rtol=1e-5, atol=1e-4)

    def test_nested(self):
        """The nested derivatives share their temporaries over all the rows."""
        n = 32
        grid = Grid((n, n, n))
        x, _, z = grid.dimensions
        weights = table([1/12, -2/3, 0, 2/3, -1/12], 3)
        u = TimeFunction(name='u', grid=grid, space_order=4)
        a = Function(name='a', grid=grid, space_order=4)
        b = Function(name='b', grid=grid, space_order=4)
        kwargs = {'weights': {z: weights}, 'fd_indices': {z: OFFSETS}}

        inner = (a*u.dx).dz(**kwargs)
        op = Operator(Eq(u.forward, (b*inner).dz(**kwargs) + (b*inner).dx))

        # The temporaries of the plain stencils, and a loop per range of rows
        plain = Operator(Eq(u.forward, (b*(a*u.dx).dz).dz + (b*(a*u.dx).dz).dx))
        arrays = [i for i in op.parameters if i.is_Array]
        assert len(arrays) == len([i for i in plain.parameters if i.is_Array])
        assert str(op).count('for (int z') > str(plain).count('for (int z')

    @pytest.mark.parametrize('transposed', [False, True])
    def test_both_ends(self, transposed):
        """The rows back from the last point take the `end` weights."""
        n = 20
        grid = Grid((4, n), extent=(3., n - 1.))
        _, y = grid.dimensions
        u = Function(name='u', grid=grid, space_order=4)
        v = Function(name='v', grid=grid, space_order=4)
        u.data[:] = np.random.default_rng(6).standard_normal(u.shape)
        u.data[:, :2] = u.data[:, -2:] = 0
        weights = table([1/12, -2/3, 0, 2/3, -1/12], 3, 4, seed=7)

        d = u.dy(weights={y: weights}, fd_indices={y: OFFSETS})
        op = Operator(Eq(v, d.T if transposed else d))
        op()

        m = matrix(full(weights, n), OFFSETS)/grid.spacing[1]
        expected = u.data @ (m if transposed else m.T)
        assert np.allclose(v.data[:, 2:-2], expected[:, 2:-2], rtol=1e-5, atol=1e-4)
        # The rows back from the last point, from the offset of the rank from it
        assert 'ie_y' in str(op)

    def test_distinct_tables(self):
        """Two tables in one Operator keep their own weights."""
        n = 16
        grid = Grid((4, n), extent=(3., n - 1.))
        _, y = grid.dimensions
        u = Function(name='u', grid=grid, space_order=4)
        v = Function(name='v', grid=grid, space_order=4)
        u.data[:] = np.random.default_rng(8).standard_normal(u.shape)
        first = table([1/12, -2/3, 0, 2/3, -1/12], 3, seed=9)
        second = table([1/12, -2/3, 0, 2/3, -1/12], 3, seed=10)

        Operator(Eq(v, u.dy(weights={y: first}, fd_indices={y: OFFSETS}) +
                    u.dy(weights={y: second}, fd_indices={y: OFFSETS})))()

        m = (matrix(full(first, n), OFFSETS) +
             matrix(full(second, n), OFFSETS))/grid.spacing[1]
        expected = u.data @ m.T
        assert np.allclose(v.data[:, :n-4], expected[:, :n-4], rtol=1e-5, atol=1e-4)

    @pytest.mark.parallel(mode=2)
    def test_mpi(self, mode):
        """The rows are global: each rank runs those it holds."""
        n = 16
        grid = Grid((4, n), extent=(3., n - 1.), topology=(1, 2))
        _, y = grid.dimensions
        weights = table([1/12, -2/3, 0, 2/3, -1/12], 4, 3)
        u = Function(name='u', grid=grid, space_order=4)
        v = Function(name='v', grid=grid, space_order=4)
        values = np.arange(4*n, dtype=np.float64).reshape(4, n)**2 % 7
        values[:, :2] = values[:, -2:] = 0
        u.data[:] = values

        Operator(Eq(v, u.dy(weights={y: weights}, fd_indices={y: OFFSETS})))()

        m = matrix(full(weights, n), OFFSETS)/grid.spacing[1]
        full_v = values @ m.T
        local = v.data_gather()
        if grid.distributor.myrank == 0:
            assert np.allclose(local[:, 2:-2], full_v[:, 2:-2], rtol=1e-5, atol=1e-4)


CENTERED = [1/12, -2/3, 0, 2/3, -1/12]
START = [[0, 0, -3/2, 2, -1/2], [0, -1/2, 0, 1/2, 0], [0, -1, 0, 1, 0]]
END = [[0, -2, 0, 2, 0], [0, -1/2, 0, 1/2, 0], [1/2, -2, 3/2, 0, 0]]


def edges(n):
    """The matrix of `CENTERED` with the `START` and `END` rows, over `n` points."""
    return matrix(full(RowWeights(CENTERED, start=START, end=END), n), OFFSETS)


class TestRowWeightsOperators:

    def test_end_twice(self):
        """Two loop nests reading `end` tables share the offset of the rank."""
        grid = Grid((16,), extent=(15.,), dtype=np.float64)
        x, = grid.dimensions
        u, v, q = (Function(name=n, grid=grid, space_order=4) for n in 'uvq')
        u.data[:] = np.random.default_rng(11).standard_normal(16)
        kwargs = {'weights': {x: RowWeights(CENTERED, start=START, end=END)},
                  'fd_indices': {x: OFFSETS}}

        op = Operator([Eq(v, u.dx(**kwargs)), Eq(q, v.dx(**kwargs))])
        op()

        assert [p.name for p in op.parameters].count('ie_x') == 1
        m = edges(16)
        assert np.allclose(q.data, m @ m @ u.data.data, rtol=1e-12, atol=1e-12)

    def test_digits(self):
        """The weights reach the code as the float64 numbers of the tables."""
        grid = Grid((12,), extent=(11.,), dtype=np.float64)
        x, = grid.dimensions
        u, v = (Function(name=n, grid=grid, space_order=4) for n in 'uv')
        weights = RowWeights([-1/3, 0, 1/3], start=[[0, -1/7, 1/7]])

        op = Operator(Eq(v, Derivative(u, (x, 1), weights={x: weights},
                                       fd_indices={x: (-1, 0, 1)})), opt='noop')

        printed = {float(i) for i in re.findall(r'\d\.\d+e[+-]?\d+', str(op.ccode))}
        assert printed == {1/3, 1/7}

    def test_transpose_expression(self):
        """The transpose of an expression is the transposed matrix on every row."""
        n = 16
        grid = Grid((n,), extent=(n - 1.,), dtype=np.float64)
        x, = grid.dimensions
        u, c, v = (Function(name=n, grid=grid, space_order=4) for n in 'ucv')
        u.data[:] = np.cos(0.4*np.arange(n)) + 2
        c.data[:] = 1 + np.random.default_rng(12).random(n)
        kwargs = {'weights': {x: RowWeights(CENTERED, start=START, end=END)},
                  'fd_indices': {x: OFFSETS}}

        Operator(Eq(v, (c*u.dx(**kwargs)).dx(**kwargs).T), opt='noop')()

        m = edges(n)
        expected = m.T @ (c.data.data*(m @ u.data.data))
        assert np.allclose(v.data, expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize('n', [6, 8, 9, 10])
    def test_short(self, n):
        """On few points, the ranges around the tables meet."""
        grid = Grid((n,), extent=(n - 1.,), dtype=np.float64)
        x, = grid.dimensions
        u, c, v = (Function(name=n, grid=grid, space_order=4) for n in 'ucv')
        u.data[:] = np.random.default_rng(n).standard_normal(n)
        c.data[:] = 1 + np.random.default_rng(n + 1).random(n)
        kwargs = {'weights': {x: RowWeights(CENTERED, start=START, end=END)},
                  'fd_indices': {x: OFFSETS}}
        m = edges(n)

        Operator(Inc(v, u.dx(**kwargs)), opt='noop')()
        assert np.allclose(v.data, m @ u.data.data, rtol=1e-12, atol=1e-12)

        Operator(Eq(v, u.dx(**kwargs).T), opt='noop')()
        assert np.allclose(v.data, m.T @ u.data.data, rtol=1e-12, atol=1e-12)

        Operator(Eq(v, (c*u.dx(**kwargs)).dx(**kwargs)), opt='noop')()
        expected = m @ (c.data.data*(m @ u.data.data))
        assert np.allclose(v.data, expected, rtol=1e-12, atol=1e-12)

    def test_overlap(self):
        """Tables of more rows than the Dimension has points are an error."""
        grid = Grid((5,))
        x, = grid.dimensions
        u, v = (Function(name=n, grid=grid, space_order=4) for n in 'uv')
        kwargs = {'weights': {x: RowWeights(CENTERED, start=START, end=END)},
                  'fd_indices': {x: OFFSETS}}

        with pytest.raises(ValueError):
            Operator(Eq(v, u.dx(**kwargs)))

    @pytest.mark.parametrize('opt', ['noop', 'advanced'])
    @pytest.mark.parametrize('language', ['C', 'openmp'])
    def test_dimensions(self, opt, language):
        """Rows along several Dimensions, in one expression or fused ones."""
        shape = (12, 14, 16)
        grid = Grid(shape, extent=tuple(s - 1. for s in shape), dtype=np.float64)
        u, c, a, b = (Function(name=n, grid=grid, space_order=4) for n in 'ucab')
        rng = np.random.default_rng(13)
        u.data[:] = rng.standard_normal(shape)
        c.data[:] = 1 + rng.random(shape)
        weights = RowWeights(CENTERED, start=START, end=END)
        terms = [(c*u.diff(d, weights={d: weights}, fd_indices={d: OFFSETS}))
                 .diff(d, weights={d: weights}, fd_indices={d: OFFSETS}).T
                 for d in grid.dimensions[:2]]

        Operator([Eq(a, terms[0] + terms[1]), Eq(b, terms[1])], opt=opt,
                 language=language)()

        expected = []
        for axis, size in enumerate(shape[:2]):
            m = edges(size)
            inner = c.data.data*np.moveaxis(np.tensordot(m, u.data.data, (1, axis)), 0,
                                            axis)
            expected.append(np.moveaxis(np.tensordot(m.T, inner, (1, axis)), 0, axis))
        assert np.allclose(b.data, expected[1], rtol=1e-12, atol=1e-12)
        assert np.allclose(a.data, expected[0] + expected[1], rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize('axis', [0, 1, 2])
    def test_blocked(self, axis):
        """Along a blocked Dimension, the ranges are those of the loop in the blocks."""
        shape = (24, 24, 24)
        grid = Grid(shape, extent=(23., 23., 23.), dtype=np.float64)
        d = grid.dimensions[axis]
        u = TimeFunction(name='u', grid=grid, space_order=4)
        u.data[0] = np.random.default_rng(14).standard_normal(shape)
        weights = RowWeights(CENTERED, start=START, end=END)

        derivative = u.diff(d, weights={d: weights}, fd_indices={d: OFFSETS})
        op = Operator(Eq(u.forward, u + 0.1*derivative),
                      opt=('advanced', {'blockinner': True}), language='openmp')
        op(time_M=0)

        assert 'x0_blk0' in str(op)
        expected = np.moveaxis(np.tensordot(edges(24), u.data[0], (1, axis)), 0, axis)
        assert np.allclose(u.data[1], u.data[0] + 0.1*expected, rtol=1e-12,
                           atol=1e-12)

    @pytest.mark.parametrize('transposed', [False, True])
    def test_bounds(self, transposed):
        """The rows are those of the grid, however far the iteration goes."""
        grid = Grid((16,), extent=(15.,), dtype=np.float64)
        x, = grid.dimensions
        u, v = (Function(name=n, grid=grid, space_order=4) for n in 'uv')
        u.data[:] = np.random.default_rng(15).standard_normal(16)
        derivative = u.dx(weights={x: RowWeights(CENTERED, start=START, end=END)},
                          fd_indices={x: OFFSETS})
        m = edges(16).T if transposed else edges(16)

        op = Operator(Eq(v, derivative.T if transposed else derivative))
        op(x_m=3, x_M=11)

        assert np.allclose(v.data[3:12], (m @ u.data.data)[3:12], rtol=1e-12,
                           atol=1e-12)

    @pytest.mark.parametrize('side', [('left', 7), ('right', 7), ('middle', 2, 5)])
    def test_subdomain_sides(self, side):
        """On a SubDomain from either end, the rows are those of the grid."""

        class Part(SubDomain):
            name = 'part'

            def define(self, dimensions):
                return {dimensions[0]: side}

        grid = Grid((16,), extent=(15.,), dtype=np.float64)
        x, = grid.dimensions
        part = Part(grid=grid)
        u, v = (Function(name=n, grid=grid, space_order=4) for n in 'uv')
        u.data[:] = np.random.default_rng(16).standard_normal(16)
        derivative = u.dx(weights={x: RowWeights(CENTERED, start=START, end=END)},
                          fd_indices={x: OFFSETS})

        Operator(Eq(v, derivative, subdomain=part))()

        inside = {'left': slice(0, 7), 'right': slice(9, 16), 'middle': slice(2, 11)}
        rows = inside[side[0]]
        assert np.allclose(v.data[rows], (edges(16) @ u.data.data)[rows], rtol=1e-12,
                           atol=1e-12)
