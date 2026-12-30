from math import floor

import numpy as np
import pytest
from sympy import sin, tan

from conftest import assert_structure, opts_tiling
from devito import (
    Border, Buffer, ConditionalDimension, Constant, Derivative, Eq, Function, Grid, Inc,
    Lt, Operator, SparseFunction, SparseTimeFunction, SubDimension, SubDomain,
    SubDomainSet, TensorFunction, TimeFunction, VectorFunction, solve, switchconfig
)
from devito.exceptions import InvalidArgument
from devito.ir import (
    Expression, FindNodes, FindSymbols, FindWithin, Iteration, SymbolRegistry,
    retrieve_iteration_tree
)
from devito.mpi.routines import HaloUpdateCall
from devito.tools import timed_region


class TestSubDomains:
    """
    Class for testing SubDomains
    """

    def test_subdomain_dim(self):
        """
        Test that all dimensions including ones used as an expression
        are replaced by the subdimension dimensions.
        """
        class sd0(SubDomain):
            name = 'd0'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 1, 6), y: ('middle', 1, 1)}

        grid = Grid(shape=(10, 10))
        s_d0 = sd0(grid=grid)
        x, y = grid.dimensions
        x1, y1 = s_d0.dimensions
        f = Function(name='f', grid=grid, dtype=np.int32)

        eq0 = Eq(f, x*f+y, subdomain=s_d0)
        with timed_region('x'):
            # _lower_exprs expects a SymbolRegistry, so create one
            expr = Operator._lower_exprs([eq0], options={},
                                         sregistry=SymbolRegistry())[0]
        assert str(expr.rhs) == 'iy + io_y + (ix + io_x)*f[ix + 1, iy + 1]'

    def test_function_dim_value(self):
        """
        Test that the SubDimensions of a SubDomain, of a Function on it and of a
        SubDomainSet are also global indices when used as an expression.
        """
        class sd0(SubDomain):
            name = 'd0'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 1, 6), y: ('middle', 1, 1)}

        class sds0(SubDomainSet):
            name = 'sds0'

        grid = Grid(shape=(10, 10))
        s_d0 = sd0(grid=grid)
        bounds = (np.array([1, 2]), np.array([3, 1]), np.array([1, 1]), np.array([1, 1]))
        s_ds0 = sds0(N=2, bounds=bounds, grid=grid)
        f = Function(name='f', grid=s_d0, dtype=np.int32)
        g = Function(name='g', grid=grid, dtype=np.int32)

        eqs = [Eq(g, f.dimensions[0]*f, subdomain=s_d0),
               Eq(g, s_d0.dimensions[0], subdomain=s_d0),
               Eq(g, s_ds0.dimensions[0], subdomain=s_ds0)]
        with timed_region('x'):
            exprs = Operator._lower_exprs(eqs, options={}, sregistry=SymbolRegistry())
        assert all('ix + io_x' in str(i.rhs) for i in exprs)

    def test_multiple_middle(self):
        """
        Test Operator with two basic 'middle' subdomains defined.
        """
        class sd0(SubDomain):
            name = 'd0'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 1, 6), y: ('middle', 1, 1)}

        class sd1(SubDomain):
            name = 'd1'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 6, 1), y: ('middle', 1, 1)}

        grid = Grid(shape=(10, 10))
        s_d0 = sd0(grid=grid)
        s_d1 = sd1(grid=grid)

        f = Function(name='f', grid=grid, dtype=np.int32)

        eq0 = Eq(f, f+1, subdomain=s_d0)
        eq1 = Eq(f, f+2, subdomain=s_d1)

        Operator([eq0, eq1])()

        expected = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                             [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                             [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 2, 2, 2, 2, 2, 2, 2, 2, 0],
                             [0, 2, 2, 2, 2, 2, 2, 2, 2, 0],
                             [0, 2, 2, 2, 2, 2, 2, 2, 2, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32)
        assert((np.array(f.data) == expected).all())

    def test_shape(self):
        class sd0(SubDomain):
            name = 'd0'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 1, 6), y: ('middle', 1, 1)}

        class sd1(SubDomain):
            name = 'd1'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('right', 4), y: ('left', 2)}

        class sd2(SubDomain):
            name = 'd2'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('left', 3), y: ('middle', 1, 2)}

        grid = Grid(shape=(10, 10))
        s_d0 = sd0(grid=grid)
        s_d1 = sd1(grid=grid)
        s_d2 = sd2(grid=grid)

        assert grid.subdomains['domain'].shape == (10, 10)
        assert grid.subdomains['interior'].shape == (8, 8)

        assert s_d0.shape == (3, 8)
        assert s_d1.shape == (4, 2)
        assert s_d2.shape == (3, 7)

    @pytest.mark.parametrize('legacy', [False, True])
    @pytest.mark.parametrize('size', [15, 16, 17])
    @pytest.mark.parametrize('spec', [('left', 16), ('middle', 8, 8), ('right', 16)])
    def test_partition_thickness(self, legacy, size, spec):
        class Region(SubDomain):
            name = 'region'

            def define(self, dimensions):
                x, = dimensions
                return {x: spec}

        def make_region():
            if legacy:
                return Grid(shape=(size,), subdomains=(Region(),)).subdomains['region']
            return Region(grid=Grid(shape=(size,)))

        if size < 16:
            with pytest.raises(ValueError, match='thickness'):
                make_region()
        else:
            expected = size - 16 if spec[0] == 'middle' else 16
            assert make_region().shape == (expected,)

    @pytest.mark.parametrize('legacy', [False, True])
    @pytest.mark.parametrize('separated', [None, False, True])
    def test_separated(self, legacy, separated):
        class Region(SubDomain):
            name = 'region'

            def define(self, dimensions):
                x, y, z = dimensions
                return {x: ('left', 4), y: ('middle', 1, 1), z: ('right', 4)}

        if separated is not None:
            Region.separated = separated
        if legacy:
            region = Region()
            Grid(shape=(7, 7, 7), subdomains=(region,))
        else:
            region = Region(grid=Grid(shape=(7, 7, 7)))

        separated = separated is True
        assert region.separated is separated
        assert all(d.separated is separated for d in region.dimensions)
        assert all(t.separated is separated for d in region.dimensions
                   for t in d.thickness)

    @pytest.mark.parametrize('separated', [False, True])
    def test_definitions(self, separated):

        class sd0(SubDomain):
            name = 'sd0'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2),
                        y: SubDimension.right('iy', y, 10, separated=not separated)}

        sd0.separated = separated

        class sd1(SubDomain):
            name = 'sd1'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: ('left', 10)}

        class sd2(SubDomain):
            name = 'sd2'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: y}

        class sd3(SubDomain):
            name = 'sd3'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: ('middle', 0, 0)}

        grid = Grid(shape=(10, 10), extent=(10, 10))
        sd_def0 = sd0(grid=grid)
        sd_def1 = sd1(grid=grid)
        sd_def2 = sd2(grid=grid)
        sd_def3 = sd3(grid=grid)
        assert sd_def0.dimensions[0].separated is separated
        assert sd_def0.dimensions[1].separated is not separated
        u0 = Function(name='u0', grid=grid)
        u1 = Function(name='u1', grid=grid)
        u2 = Function(name='u2', grid=grid)
        u3 = Function(name='u3', grid=grid)
        eq0 = Eq(u0, u0+1, subdomain=sd_def0)
        eq1 = Eq(u1, u1+1, subdomain=sd_def1)
        eq2 = Eq(u2, u2+1, subdomain=sd_def2)
        eq3 = Eq(u3, u3+1, subdomain=sd_def3)
        Operator([eq0, eq1, eq2, eq3])()

        assert u0.data.all() == u1.data.all() == u2.data.all() == u3.data.all()

    sd_specs = [('middle', 1, 7), ('middle', 2, 3), ('middle', 7, 1),
                ('middle', 5, 5), ('right', 3), ('right', 7), ('left', 3),
                ('left', 7)]

    @pytest.mark.parametrize('spec', sd_specs)
    @pytest.mark.parallel(mode=[2, 3])
    def test_subdomains_mpi(self, spec, mode):

        class sd0(SubDomain):
            name = 'd0'

            def __init__(self, spec, grid=None):
                self.spec = spec
                super().__init__(grid=grid)

            def define(self, dimensions):
                x = dimensions[0]
                return {x: self.spec}

        grid = Grid(shape=(11,), extent=(10.,))
        s_d0 = sd0(spec, grid=grid)
        x = grid.dimensions[0]
        xd0 = s_d0.dimensions[0]
        f = Function(name='f', grid=grid)

        Operator(Eq(f, f+1, subdomain=s_d0))()

        # Sets ones on a global array according to the subdomains specified
        # then slices this according to the indices on this rank and compares
        # to the operator output.
        check = np.zeros(grid.shape)

        mM_map = {x.symbolic_min: 0, x.symbolic_max: grid.shape[0]-1}
        t_map = {tkn: tkn.value for tkn in xd0.thickness if tkn.value is not None}
        start = int(xd0.symbolic_min.subs({**mM_map, **t_map}))
        stop = int(xd0.symbolic_max.subs({**mM_map, **t_map})+1)

        check[slice(start, stop)] = 1

        assert np.all(check[grid.distributor.glb_slices[x]] == f.data)

    def test_legacy_api(self):
        class sd0(SubDomain):
            name = 'd0'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 1, 6), y: ('middle', 1, 1)}

        s_d0 = sd0()
        grid = Grid(shape=(10, 10), subdomains=(s_d0,))
        x, y = grid.dimensions
        x1, y1 = s_d0.dimensions
        f = Function(name='f', grid=grid, dtype=np.int32)

        eq0 = Eq(f, x*f+y, subdomain=grid.subdomains['d0'])
        with timed_region('x'):
            # _lower_exprs expects a SymbolRegistry, so create one
            expr = Operator._lower_exprs([eq0], options={},
                                         sregistry=SymbolRegistry())[0]
        assert str(expr.rhs) == 'iy + io_y + (ix + io_x)*f[ix + 1, iy + 1]'

    @pytest.mark.parallel(mode=2)
    def test_halo_subdomain(self, mode):
        """
        Test halo lowering with temporary dimensions and shifted subdomain access.
        """
        space_order = 8

        class Interface(SubDomain):
            name = 'interface'

            def define(self, dimensions):
                x, y, z = dimensions
                return {
                    x: ('middle', 0, 0),
                    y: ('middle', 0, 0),
                    z: ('middle', space_order//2, 0)
                }

        grid = Grid(shape=(9, 9, 9), subdomains=(Interface(),))
        x, y, z = grid.dimensions
        time = grid.stepping_dim
        u = TimeFunction(name='u', grid=grid, time_order=1,
                         space_order=space_order, save=Buffer(1),
                         is_transient=False)

        equation = Eq(u[time + 1, x, y, z - space_order//2],
                      u.dxdy + u.dydz +
                      u[time + 1, x, y, z - space_order//2],
                      subdomain=grid.subdomains['interface'])

        op = Operator([equation])

        assert_structure(op, ['t', 'txyz', 'txyz'], 'txyzyz')

    @pytest.mark.parametrize('size', [7, 8, 9])
    def test_overlapping(self, size):
        grid = Grid(shape=(7, 5))
        left = ReducedDomain(('left', 4), ('middle', 1, 1), grid=grid)
        right = ReducedDomain(('right', 4), None, grid=grid)

        f = Function(name='f', grid=grid)

        eqs = [Eq(f, f + 1, subdomain=left), Eq(f, 2*f + 2, subdomain=right)]

        op = Operator(eqs, name='overlapping_subdomains')
        op.apply()

        expected = np.zeros(grid.shape)
        expected[:4, 1:-1] += 1
        expected[3:, :] = 2*expected[3:, :] + 2
        assert np.array_equal(f.data, expected)

        # Reuse the dummy-grid Operator with overlapping, touching or disjoint sides
        runtime_grid = Grid(shape=(size, 5))
        g = Function(name='g', grid=runtime_grid)
        op.apply(f=g)

        expected = np.zeros(runtime_grid.shape)
        expected[:4, 1:-1] += 1
        expected[-4:, :] = 2*expected[-4:, :] + 2
        assert np.array_equal(g.data, expected)


class TestSubDomainScheduling:
    """Tests scheduling across different SubDomains."""

    @pytest.mark.parametrize('order', [
        (0, 1, 2, 3, 4, 5),
        (3, 4, 5, 0, 1, 2),
        (0, 3, 1, 4, 2, 5),
        (0, 1, 2, 5, 4, 3),
    ], ids=['v-first', 'w-first', 'region-major', 'opposite'])
    def test_topofusion_per_region(self, order):
        """Fuse both field updates into one loop nest per separated region."""
        class Region(ReducedDomain):
            separated = True

        grid = Grid(shape=(16, 16), extent=(15., 15.))
        regions = [Region(spec, None, grid=grid)
                   for spec in [('middle', 4, 4), ('left', 4), ('right', 4)]]
        v, w = [TimeFunction(name=i, grid=grid, space_order=2) for i in 'vw']
        p = Function(name='p', grid=grid, space_order=2)
        eqs = [Eq(f.forward, f + deriv, subdomain=r)
               for f, deriv in ((v, p.dx), (w, p.dy)) for r in regions]
        op = Operator([eqs[i] for i in order], name='region_fusion',
                      opt=('advanced', {'openmp': False}))

        trees = retrieve_iteration_tree(op)
        assert len(trees) == len(regions)
        for tree in trees:
            writes = {e.write for e in FindNodes(Expression).visit(tree.inner)}
            assert {v, w} <= writes

        x, y = np.indices(p.data_with_halo.shape, dtype=grid.dtype)
        p.data_with_halo[:] = x + 2*y
        op.apply(time_M=1)
        assert np.all(v.data[0] == 2)
        assert np.all(w.data[0] == 4)

    @pytest.fixture
    def slab_operator(self):
        class Region(ReducedDomain):
            separated = True

        grid = Grid(shape=(32, 32), extent=(31., 31.))
        slab = Region(('left', 16), None, grid=grid)
        core = Region(('middle', 16, 4), ('middle', 4, 4), grid=grid)
        v, w = [Function(name=i, grid=grid, space_order=4) for i in 'vw']
        p = TimeFunction(name='p', grid=grid, space_order=4, time_order=2)
        phi = TimeFunction(name='phi', grid=slab, space_order=4)
        eqs = [Eq(v, p, subdomain=slab),
               Eq(p.forward, 2*p - p.backward + v.dx, subdomain=core),
               Eq(phi, phi + w.dy, subdomain=slab)]
        opts = {'openmp': False, 'dist-drop-unwritten': False}
        return Operator(eqs, opt=('advanced', opts)), v, w, p, phi

    _slab_modes = [pytest.param(None, id='serial'),
                   pytest.param(4, marks=pytest.mark.parallel, id='basic')]

    @pytest.mark.parametrize('mode', _slab_modes)
    def test_independent_slab_fusion(self, mode, slab_operator):
        """Fuse v and phi on the slab before updating p in the core."""
        op, v, _, p, phi = slab_operator
        slab, core = retrieve_iteration_tree(op, mode='superset')
        assert {e.write for e in FindNodes(Expression).visit(slab.inner)} == {v, phi}
        assert {e.write for e in FindNodes(Expression).visit(core.inner)} == {p}

    @pytest.mark.parallel(mode=4)
    def test_independent_slab_halos(self, mode, slab_operator):
        """Exchange w before the slab and the newly written v before the core."""
        op, v, w, _, phi = slab_operator
        hw, hv = FindNodes(HaloUpdateCall).visit(op)
        assert (hw.arguments[0], hv.arguments[0]) == (w, v)
        slab = FindWithin(Expression, hw, hv).visit(op)
        assert {e.write for e in slab} == {v, phi}

    @pytest.mark.parametrize('mode', _slab_modes)
    def test_slab_halo_values(self, mode, slab_operator):
        """Check both derivatives across the rank boundaries."""
        op, _, w, p, phi = slab_operator
        p.data[:] = 12
        np.asarray(w.data)[:] = w.grid.distributor.glb_numb[1]
        op.apply(time_m=1, time_M=1)

        # w = y has unit slope. The step in v adds -7 and 1 to the first two core rows.
        assert np.allclose(phi.data[1, :, 2:-2], 1)
        assert np.allclose(p.data[2, 16:17, 4:-4], 5)
        assert np.allclose(p.data[2, 17:18, 4:-4], 13)

    @pytest.mark.parametrize('mode', _slab_modes)
    def test_defer_slab_producer(self, mode):
        """Keep w ready until it can share the slab loop with phi."""
        class Region(ReducedDomain):
            separated = True

        grid = Grid(shape=(32, 32), extent=(31., 31.), dtype=np.float64)
        slab = Region(('right', 8), None, grid=grid)
        core = Region(('middle', 8, 8), ('middle', 8, 8), grid=grid)
        v, w = [Function(name=n, grid=grid, space_order=4) for n in ('v', 'w')]
        p, phi = [TimeFunction(name=n, grid=grid, space_order=4) for n in ('p', 'phi')]
        eqs = [Eq(w, p.dy, subdomain=slab),
               Eq(v, p.dx, subdomain=core),
               Eq(phi, phi + v.dy, subdomain=slab),
               Eq(p.forward, w.dy + phi, subdomain=slab)]
        op = Operator(eqs, name='defer_slab_producer',
                      opt=('advanced', {'openmp': False}))

        trees = retrieve_iteration_tree(op, mode='superset')
        assert [{e.write for e in FindNodes(Expression).visit(t.inner)}
                for t in trees] == [{v}, {w, phi}, {p}]

        # Away from the y boundaries, w = 2*y and phi = 1, so p.forward = 3
        y = grid.distributor.glb_numb[1]
        np.asarray(p.data)[0] = y**2
        np.asarray(v.data)[:] = y
        op.apply(time_M=0)
        assert np.allclose(p.data[1, -8:, 4:-4], 3)

    @pytest.mark.parametrize('so, nloops', [(4, 2), (16, 3)])
    def test_slab_stencil_fusion(self, so, nloops):
        """Keep the slab updates together when CIRE extracts the stencil argument."""
        class Region(ReducedDomain):
            separated = True

        grid = Grid(shape=(48, 48), extent=(47., 47.), dtype=np.float64)
        slab = Region(('right', 10), None, grid=grid)
        core = Region(('middle', 10, 10), ('middle', 10, 10), grid=grid)
        a, v, w = [Function(name=i, grid=grid, space_order=so) for i in 'avw']
        p, phi = [TimeFunction(name=i, grid=grid, space_order=so) for i in ('p', 'phi')]
        eqs = [Eq(w, p, subdomain=slab),
               Eq(v, p.dx, subdomain=core),
               Eq(phi, (a*v).dy, subdomain=slab),
               Eq(p.forward, 1, subdomain=slab)]
        op = Operator(eqs, name='slab_stencil_fusion',
                      opt=('advanced', {'openmp': False}))

        trees = [t for t in retrieve_iteration_tree(op) if t[0].dim.is_Time]
        writes = [set(FindSymbols('writes').visit(t.inner)) for t in trees]
        assert len(writes) == nloops
        assert writes[0] == {v}
        assert writes[-1] == {w, phi, p}

        a.data[:] = 2
        v.data[:] = np.arange(grid.shape[1])
        p.data[0] = 3
        op(time_M=0)
        assert np.all(w.data[-10:] == 3)
        assert np.all(p.data[1, -10:] == 1)
        assert np.allclose(phi.data[0, -10:, 8:-8], 2)

    def test_slab_derivative_fusion(self):
        """Schedule phi first so the two halo=0 increments share a loop nest."""
        class Slab(ReducedDomain):
            separated = True

        grid = Grid(shape=(41, 41), extent=(40., 40.))
        _, y = grid.dimensions
        slab = Slab(('left', 10), None, grid=grid)
        a, b, u = [Function(name=i, grid=grid, space_order=4) for i in 'abu']
        phi = Function(name='phi', grid=slab, space_order=4)
        eqs = [Inc(a, u.dx(halo=0), subdomain=slab),
               Eq(phi, phi + u, subdomain=slab),
               Inc(b, (u + phi).dx(halo=0), subdomain=slab)]
        op = Operator(eqs, opt=('advanced', {'openmp': False}))

        # Only the field updates loop over y. The stencil masks depend on x alone.
        first, second = [i for i in FindNodes(Iteration).visit(op) if i.dim is y]
        assert phi in FindSymbols('writes').visit(first)
        assert {a, b} <= set(FindSymbols('writes').visit(second))

        u.data[:] = np.arange(grid.shape[0])[:, None]
        op()
        assert np.allclose(a.data[2:8], 1)
        assert np.allclose(b.data, 2*a.data)

    def test_topofusion_preserves_fission(self):
        """
        Ensure topofusion does not merge a stencil producer and consumer after
        orthogonal SubDomains kept them apart during initial scheduling.
        """

        class Slab(SubDomain):

            def __init__(self, axis, side, **kwargs):
                self.name = f'{kwargs["grid"].dimensions[axis].name}_{side}'
                self.axis = axis
                self.side = side
                super().__init__(**kwargs)

            def define(self, dimensions):
                return {
                    d: (self.side, 8) if i == self.axis else d
                    for i, d in enumerate(dimensions)
                }

        grid = Grid(shape=(16, 16), extent=(15., 15.))
        slabs = [Slab(axis, 'left', grid=grid) for axis in (0, 1)]

        src = Function(name='src', grid=grid)
        src.data[:] = np.arange(src.data.size, dtype=grid.dtype).reshape(
            src.data.shape
        )

        producer_eqs = []
        consumer_eqs = []
        reference_eqs = []
        states = []

        for axis, slab in zip((0, 1), slabs, strict=True):
            d = grid.dimensions[axis]
            u = TimeFunction(name=f'u_{d.name}', grid=grid,
                             space_order=2, time_order=1)
            v = TimeFunction(name=f'v_{d.name}', grid=grid,
                             space_order=2, time_order=1)
            u_ref = u.func(name=f'u_{d.name}_ref')
            v_ref = v.func(name=f'v_{d.name}_ref')
            du = getattr(u, f'd{d.name}')
            du_ref = getattr(u_ref, f'd{d.name}')

            producer_eqs.append(Eq(u, u.backward + src + 1, subdomain=slab))
            consumer_eqs.append(Eq(v, v.backward + du, subdomain=slab))
            reference_eqs.extend([
                Eq(u_ref, u_ref.backward + src + 1, subdomain=slab),
                Eq(v_ref, v_ref.backward + du_ref, subdomain=slab)
            ])
            states.append((v, v_ref))

        op = Operator(producer_eqs + consumer_eqs,
                      opt=('topofuse', {'openmp': False}))
        reference = Operator(reference_eqs, opt=('noop', {'openmp': False}))

        # Each consumer reads neighboring values of its newly written producer,
        # requiring a producer and a consumer loop for each slab.
        assert len(retrieve_iteration_tree(reference)) == 2 * len(slabs)
        assert len(retrieve_iteration_tree(op)) == 2 * len(slabs)

        reference(time_M=1)
        op(time_M=1)

        for v, v_ref in states:
            np.testing.assert_allclose(v.data, v_ref.data)

    def test_tiled_temporary_scope(self):
        """A temporary contracted over x must be consumed in the same x loop."""
        grid = Grid(shape=(24, 24, 24), extent=(23., 23., 23.), dtype=np.float64)
        left = ReducedDomain(None, None, ('left', 4), name='left', grid=grid)
        core = ReducedDomain(None, None, ('middle', 4, 4), name='core', grid=grid)
        a = Function(name='a', grid=grid, space_order=16)
        u, v = [TimeFunction(name=i, grid=grid, space_order=16) for i in 'uv']

        eqs = [Eq(u.forward, v.dx, subdomain=left),
               Eq(u.forward, (a*v).dy, subdomain=core)]
        opt = ('topofuse', 'blocking', 'cire-sops', 'topofuse', 'openmp',
               {'min-storage': True, 'openmp': True})
        op = Operator(eqs, name='tiled_temporary_scope', opt=opt)
        assert any(i.is_Array and i.ndim == 2 for i in FindSymbols('writes').visit(op))

        # The derivative of (x + 1)*y on each interior plane is x + 1.
        a.data[:] = np.arange(grid.shape[0])[:, None, None] + 1
        v.data[0] = np.arange(grid.shape[1])[:, None]
        op(time_M=0)
        assert np.allclose(u.data[1, :, 8:-8, 4:-4], a.data[:, 8:-8, 4:-4])


class TestMultiSubDomain:

    @pytest.mark.parametrize('opt', opts_tiling)
    def test_iterate_NDomains(self, opt):
        """
        Test that a set of subdomains are iterated upon correctly.
        """

        n_domains = 10

        class Inner(SubDomainSet):
            name = 'inner'

        bounds_xm = np.zeros((n_domains,), dtype=np.int32)
        bounds_xM = np.zeros((n_domains,), dtype=np.int32)
        bounds_ym = np.zeros((n_domains,), dtype=np.int32)
        bounds_yM = np.zeros((n_domains,), dtype=np.int32)

        for j in range(0, n_domains):
            bounds_xm[j] = j
            bounds_xM[j] = n_domains-1-j
            bounds_ym[j] = floor(j/2)
            bounds_yM[j] = floor(j/2)

        bounds = (bounds_xm, bounds_xM, bounds_ym, bounds_yM)

        grid = Grid(extent=(10, 10), shape=(10, 10))
        inner_sd = Inner(N=n_domains, bounds=bounds, grid=grid)

        f = TimeFunction(name='f', grid=grid, dtype=np.int32)
        f.data[:] = 0

        stencil = Eq(f.forward, solve(Eq(f.dt, 1), f.forward),
                     subdomain=inner_sd)

        op = Operator(stencil, opt=opt)
        op(time_m=0, time_M=9, dt=1)
        result = f.data[0]

        expected = np.zeros((10, 10), dtype=np.int32)
        for j in range(0, n_domains):
            expected[j, bounds_ym[j]:n_domains-bounds_yM[j]] = 10

        assert((np.array(result) == expected).all())

    def test_multi_eq(self):
        """
        Test SubDomainSet functionality when multiple equations are
        present.
        """

        Nx = 10
        Ny = Nx
        n_domains = 2

        class MySubdomains(SubDomainSet):
            name = 'mydomains'

        bounds_xm = np.array([1, Nx/2+1], dtype=np.int32)
        bounds_xM = np.array([Nx/2+1, 1], dtype=np.int32)
        bounds_ym = 1
        bounds_yM = 1
        bounds = (bounds_xm, bounds_xM, bounds_ym, bounds_yM)
        grid = Grid(extent=(Nx, Ny), shape=(Nx, Ny))
        my_sd = MySubdomains(N=n_domains, bounds=bounds, grid=grid)

        assert(my_sd.shape == ((3, 8), (3, 8)))

        f = Function(name='f', grid=grid, dtype=np.int32)
        g = Function(name='g', grid=grid, dtype=np.int32)
        h = Function(name='h', grid=grid, dtype=np.int32)

        eq1 = Eq(f, f+1, subdomain=my_sd)
        eq2 = Eq(g, g+1)
        eq3 = Eq(h, h+2, subdomain=my_sd)

        op = Operator([eq1, eq2, eq3])
        op.apply()

        expected1 = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                              [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                              [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                              [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                              [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                              [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                              [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                              [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                              [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32)
        expected2 = np.full((10, 10), 1, dtype=np.int32)
        expected3 = 2*expected1

        assert((np.array(f.data) == expected1).all())
        assert((np.array(g.data) == expected2).all())
        assert((np.array(h.data) == expected3).all())

        # Also make sure the Functions carrying the subdomain bounds are
        # unique -- see issue #1474
        exprs = FindNodes(Expression).visit(op)
        reads = set().union(*[e.reads for e in exprs])
        assert len(reads) == 4  # f, g, h, mydomains

    def test_multi_eq_split(self):
        """
        Test cases where two loops over the same SubDomainSet will be
        separated by another loop.
        """
        # Note: a bug was found where this would cause SubDomainSet
        # bounds expressions not to be generated in the second loop over
        # the SubDomainSet
        class MSD(SubDomainSet):
            name = 'msd'

        grid = Grid(shape=(11, 11))
        msd = MSD(N=1, bounds=(1, 1, 1, 1), grid=grid)

        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid)

        eq0 = Eq(f, 1, subdomain=msd)
        eq1 = Eq(f, g)  # Dependency needed to fix equation order
        eq2 = Eq(g, 1, subdomain=msd)

        op = Operator([eq0, eq1, eq2])

        # Ensure the loop structure is correct
        # Note the two 'n0' correspond to the thickness definitions
        assert_structure(op,
                         ['n0', 'n0xy', 'xy', 'n0', 'n0xy'],
                         'n0xyxyn0xy')

    def test_multi_sets(self):
        """
        Check functionality for when multiple subdomain sets are present.
        """

        Nx = 10
        Ny = Nx
        n_domains = 2

        class MySubdomains1(SubDomainSet):
            name = 'mydomains1'

        class MySubdomains2(SubDomainSet):
            name = 'mydomains2'

        bounds_xm = np.array([1, Nx/2+1], dtype=np.int32)
        bounds_xM = np.array([Nx/2+1, 1], dtype=np.int32)
        bounds_ym = 1
        bounds_yM = int(Ny/2+1)
        bounds1 = (bounds_xm, bounds_xM, bounds_ym, bounds_yM)

        bounds_xm = np.array([1, Nx/2+1], dtype=np.int32)
        bounds_xM = np.array([Nx/2+1, 1], dtype=np.int32)
        bounds_ym = int(Ny/2+1)
        bounds_yM = 1
        bounds2 = (bounds_xm, bounds_xM, bounds_ym, bounds_yM)

        grid = Grid(extent=(Nx, Ny), shape=(Nx, Ny))
        my_sd1 = MySubdomains1(N=n_domains, bounds=bounds1, grid=grid)
        my_sd2 = MySubdomains2(N=n_domains, bounds=bounds2, grid=grid)

        f = Function(name='f', grid=grid, dtype=np.int32)
        g = Function(name='g', grid=grid, dtype=np.int32)

        eq1 = Eq(f, f+1, subdomain=my_sd1)
        eq2 = Eq(g, g+2, subdomain=my_sd2)

        op = Operator([eq1, eq2])
        op.apply()

        expected = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 1, 1, 1, 0, 0, 2, 2, 2, 0],
                             [0, 1, 1, 1, 0, 0, 2, 2, 2, 0],
                             [0, 1, 1, 1, 0, 0, 2, 2, 2, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 1, 1, 1, 0, 0, 2, 2, 2, 0],
                             [0, 1, 1, 1, 0, 0, 2, 2, 2, 0],
                             [0, 1, 1, 1, 0, 0, 2, 2, 2, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32)

        assert((np.array(f.data[:]+g.data[:]) == expected).all())

    @pytest.mark.parallel(mode=[(4, 'basic'), (4, 'overlap')])
    def test_subdomainset_mpi(self, mode):

        n_domains = 5

        class Inner(SubDomainSet):
            name = 'inner'

        bounds_xm = np.zeros((n_domains,), dtype=np.int32)
        bounds_xM = np.zeros((n_domains,), dtype=np.int32)
        bounds_ym = np.zeros((n_domains,), dtype=np.int32)
        bounds_yM = np.zeros((n_domains,), dtype=np.int32)

        for j in range(0, n_domains):
            bounds_xm[j] = j
            bounds_xM[j] = j
            bounds_ym[j] = j
            bounds_yM[j] = 2*n_domains-1-j

        bounds = (bounds_xm, bounds_xM, bounds_ym, bounds_yM)

        grid = Grid(extent=(10, 10), shape=(10, 10))
        inner_sd = Inner(N=n_domains, bounds=bounds, grid=grid)

        assert(inner_sd.shape == ((10, 1), (8, 1), (6, 1),
                                  (4, 1), (2, 1)))

        f = TimeFunction(name='f', grid=grid, dtype=np.int32)
        f.data[:] = 0

        stencil = Eq(f.forward, solve(Eq(f.dt, 1), f.forward),
                     subdomain=inner_sd)

        op = Operator(stencil)
        op(time_m=0, time_M=9, dt=1)
        result = f.data[0]

        fex = Function(name='fex', grid=grid)
        expected = np.zeros((10, 10), dtype=np.int32)
        for j in range(0, n_domains):
            expected[j, j:10-j] = 10
        fex.data[:] = np.transpose(expected)

        assert((np.array(result) == np.array(fex.data[:])).all())

    def test_multi_sets_eq(self):
        """
        Check functionality for when multiple subdomain sets are present, each
        with multiple equations.
        """

        Nx = 10
        Ny = Nx
        n_domains = 2

        class MySubdomains1(SubDomainSet):
            name = 'mydomains1'

        class MySubdomains2(SubDomainSet):
            name = 'mydomains2'

        bounds_xm = np.array([1, Nx/2+1], dtype=np.int32)
        bounds_xM = np.array([Nx/2+1, 1], dtype=np.int32)
        bounds_ym = 1
        bounds_yM = int(Ny/2+1)
        bounds1 = (bounds_xm, bounds_xM, bounds_ym, bounds_yM)

        bounds_xm = np.array([1, Nx/2+1], dtype=np.int32)
        bounds_xM = np.array([Nx/2+1, 1], dtype=np.int32)
        bounds_ym = int(Ny/2+1)
        bounds_yM = 1
        bounds2 = (bounds_xm, bounds_xM, bounds_ym, bounds_yM)

        grid = Grid(extent=(Nx, Ny), shape=(Nx, Ny))
        my_sd1 = MySubdomains1(N=n_domains, bounds=bounds1, grid=grid)
        my_sd2 = MySubdomains2(N=n_domains, bounds=bounds2, grid=grid)

        f = Function(name='f', grid=grid, dtype=np.int32)
        g = Function(name='g', grid=grid, dtype=np.int32)

        eq1 = Eq(f, f+2, subdomain=my_sd1)
        eq2 = Eq(g, g+2, subdomain=my_sd2)
        eq3 = Eq(f, f-1, subdomain=my_sd1)
        eq4 = Eq(g, g+1, subdomain=my_sd2)

        op = Operator([eq1, eq2, eq3, eq4])
        op.apply()

        expected = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 1, 1, 1, 0, 0, 3, 3, 3, 0],
                             [0, 1, 1, 1, 0, 0, 3, 3, 3, 0],
                             [0, 1, 1, 1, 0, 0, 3, 3, 3, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 1, 1, 1, 0, 0, 3, 3, 3, 0],
                             [0, 1, 1, 1, 0, 0, 3, 3, 3, 0],
                             [0, 1, 1, 1, 0, 0, 3, 3, 3, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32)

        assert((np.array(f.data[:]+g.data[:]) == expected).all())

    def test_issue_1761(self):
        """
        MFE for issue #1761.
        """

        class DummySubdomains(SubDomainSet):
            name = 'dummydomain'

        grid = Grid(shape=(10, 10))
        dummy = DummySubdomains(N=1, bounds=(1, 1, 1, 1), grid=grid)

        f = TimeFunction(name='f', grid=grid)
        g = TimeFunction(name='g', grid=grid)
        theta = Function(name='theta', grid=grid)
        phi = Function(name='phi', grid=grid)

        eqns = [Eq(f.forward, f*sin(phi), subdomain=dummy),
                Eq(g.forward, g*sin(theta), subdomain=dummy)]

        op = Operator(eqns)

        # Make sure it jit-compiles
        _ = op.cfunction

        assert_structure(op, ['x,y', 't,n0', 't,n0,x,y'], 'x,y,t,n0,x,y')

    def test_issue_1761_b(self):
        """
        Follow-up issue emerged after patching #1761. The thicknesses assignments
        were missing before the third equation.

        Further improvements have enabled fusing the third equation with the first
        one, since this is perfectly legal (just like what happens without
        MultiSubDomains in the way).
        """

        class DummySubdomains(SubDomainSet):
            name = 'dummydomain'

        class DummySubdomains2(SubDomainSet):
            name = 'dummydomain2'

        grid = Grid(shape=(10, 10))
        dummy = DummySubdomains(N=1, bounds=(1, 1, 1, 1), grid=grid)
        dummy2 = DummySubdomains2(N=1, bounds=(1, 1, 1, 1), grid=grid)

        f = TimeFunction(name='f', grid=grid)
        g = TimeFunction(name='g', grid=grid)
        theta = Function(name='theta', grid=grid)
        phi = Function(name='phi', grid=grid)

        eqns = [Eq(f.forward, f*sin(phi), subdomain=dummy),
                Eq(g.forward, g*sin(theta), subdomain=dummy2),
                Eq(f.forward, f*tan(phi), subdomain=dummy)]

        op = Operator(eqns)

        # Make sure it jit-compiles
        _ = op.cfunction

        assert_structure(op,
                         ['x,y', 't,n0', 't,n0,x,y', 't,n1', 't,n1,x,y'],
                         'x,y,t,n0,x,y,n1,x,y')

    def test_issue_1761_c(self):
        """
        Follow-up of test test_issue_1761_b. Now there's a data dependence
        between eq0 and eq1, hence they can't be fused.
        """

        class DummySubdomains(SubDomainSet):
            name = 'dummydomain'

        class DummySubdomains2(SubDomainSet):
            name = 'dummydomain2'

        grid = Grid(shape=(10, 10))
        dummy = DummySubdomains(N=1, bounds=(1, 1, 1, 1), grid=grid)
        dummy2 = DummySubdomains2(N=1, bounds=(1, 1, 1, 1), grid=grid)

        f = TimeFunction(name='f', grid=grid)
        g = TimeFunction(name='g', grid=grid)
        theta = Function(name='theta', grid=grid)
        phi = Function(name='phi', grid=grid)

        eqns = [Eq(f.forward, f*sin(phi), subdomain=dummy),
                Eq(g.forward, g*sin(theta) + f.forward.dx,
                   subdomain=dummy2),
                Eq(f.forward, f*tan(phi), subdomain=dummy)]

        op = Operator(eqns)

        # Make sure it jit-compiles
        _ = op.cfunction

        assert_structure(op, ['x,y', 't,n0', 't,n0,x,y',
                              't,n1', 't,n1,x,y', 't,n0', 't,n0,x,y'],
                         'x,y,t,n0,x,y,n1,x,y,n0,x,y')

    def test_issue_1761_d(self):
        """
        Follow-up of test test_issue_1761_b. CIRE creates an equation, and the
        creation of the implicit equations needs to be such that no redundant
        thickness assignments are generated.
        """

        class Dummy(SubDomainSet):
            name = 'dummy'

        grid = Grid(shape=(10, 10))
        dummy = Dummy(N=1, bounds=(1, 1, 1, 1), grid=grid)

        f = TimeFunction(name='f', grid=grid, space_order=4)

        eqn = Eq(f.forward, f.dx.dx + 1, subdomain=dummy)

        op = Operator(eqn)

        # Make sure it jit-compiles
        _ = op.cfunction

        assert_structure(op, ['t,n0', 't,n0,x,y', 't,n0,x,y'],
                         't,n0,x,y,x,y')

    def test_guarding(self):

        class Dummy(SubDomainSet):
            name = 'dummy'

        grid = Grid(shape=(10, 10))
        dummy = Dummy(N=1, bounds=(1, 1, 1, 1), grid=grid)
        time = grid.time_dim

        c = Constant(name='c')
        cond_a = ConditionalDimension(name='cond_a', parent=time, condition=c < 1.)
        cond_b = ConditionalDimension(name='cond_b', parent=time, condition=c >= 1.)

        f = TimeFunction(name='f', grid=grid)
        g = TimeFunction(name='g', grid=grid)

        eqns = [Eq(f.forward, f + 1., subdomain=dummy, implicit_dims=[cond_a]),
                Eq(g.forward, g + 1., subdomain=dummy, implicit_dims=[cond_b])]

        op = Operator(eqns)

        # Make sure it jit-compiles
        _ = op.cfunction

        assert_structure(op, ['t', 't,n0', 't,n0,x,y', 't,n0', 't,n0,x,y'],
                         't,n0,x,y,n0,x,y')

    def test_3D(self):

        class Dummy(SubDomainSet):
            name = 'dummy'

        grid = Grid(shape=(10, 10, 10))
        dummy = Dummy(N=0, bounds=[(), (), (), (), (), ()], grid=grid)

        f = TimeFunction(name='f', grid=grid)

        eqn = Eq(f.forward, f.dx + 1, subdomain=dummy)

        op = Operator(eqn)

        # Make sure it jit-compiles
        _ = op.cfunction

        assert_structure(op, ['t,n0', 't,n0,x0_blk0,y0_blk0,x,y,z'],
                         't,n0,x0_blk0,y0_blk0,x,y,z')

        # Drag a rebuilt MultiSubDimension out of the operator
        dims = {d.name: d for d in FindSymbols('dimensions').visit(op)}
        xi = [d for d in dims['x']._defines if d.is_MultiSub]
        assert len(xi) == 1  # Sanity check
        xi = xi.pop()
        # Check that the correct number of thickness expressions are generated
        sdsexprs = [i.expr for i in FindNodes(Expression).visit(op)
                    if i.expr.rhs.is_Indexed
                    and i.expr.rhs.function is xi.functions]
        # The thickness expressions Eq(x_ltkn0, dummy[n0][0]), ...
        # should be scheduled once per dimension
        assert len(sdsexprs) == 6

    def test_sequential_implicit(self):
        """
        Make sure the implicit dimensions of the MultiSubDomain define a sequential
        iteration space. This is for performance and potentially for correctness too
        (e.g., canonical openmp loops forbid subiterators, which could potentially be
        required by a MultiSubDomain).
        """

        class Dummy(SubDomainSet):
            name = 'dummy'

        grid = Grid(shape=(10, 10, 10))
        dummy = Dummy(N=0, bounds=[(), (), (), (), (), ()], grid=grid)

        f = TimeFunction(name='f', grid=grid, save=10)

        eqn = Eq(f, 1., subdomain=dummy)

        op = Operator(eqn)

        iterations = FindNodes(Iteration).visit(op)
        time, n, x, y, z = iterations
        assert time.is_Sequential
        assert n.is_Sequential
        assert x.is_Parallel
        assert y.is_Parallel
        assert z.is_Parallel

    def test_subdomainset_w_sparse(self):
        grid = Grid(shape=(11, 11))
        f = Function(name='f', grid=grid)
        s = SparseFunction(name='s', grid=grid, npoint=1)

        border = SubDomainSet(N=1, bounds=(2, 2, 2, 2), grid=grid)
        op = Operator([Eq(f, 0, subdomain=border)] + s.inject(f, expr=1))

        # There was an issue where a clash between auxiliary dimension
        # names used for SparseFunction and SubDomainSet resulted in
        # cryptic errors when applying the operator
        op()

        check = np.zeros((11, 11))
        check[0, 0] = 1
        assert np.all(np.isclose(f.data, check))


class TestBorder:
    # Note: This class is partially covered by doctests
    def test_exceptions(self):
        """Test exceptions are raised for malformed specifications"""
        grid = Grid(shape=(5,))

        with pytest.raises(ValueError):
            _ = Border(grid, (1, 1))

        with pytest.raises(ValueError):
            _ = Border(grid, ((1, 1, 1),))

    @pytest.mark.parametrize('corners', ['nooverlap', 'overlap', 'nocorners'])
    def test_uneven_border(self, corners):
        """Test border specifications which vary by dimension"""
        shape = (6, 8)
        grid = Grid(shape=shape)

        border = Border(grid, (1, (2, 1)), corners=corners)

        f = Function(name='f', grid=grid, dtype=np.int32)

        eq = Eq(f, f+1, subdomain=border)

        Operator(eq)()

        check = np.ones(shape)
        check[1:-1, 2:-1] = 0

        if corners == 'nocorners':
            check[0, :2] = 0
            check[-1, :2] = 0
            check[0, -1] = 0
            check[-1, -1] = 0
        elif corners == 'overlap':
            check[0, :2] = 2
            check[-1, :2] = 2
            check[0, -1] = 2
            check[-1, -1] = 2

        assert np.all(f.data == check)

    @pytest.mark.parametrize('corners', ['nooverlap', 'overlap', 'nocorners'])
    def test_one_sided_border(self, corners):
        """Test borders where a particular side is specified"""
        shape = (6, 8)
        grid = Grid(shape=shape)
        x, y = grid.dimensions

        border = Border(grid, 1, dims={x: 'left', y: 'right'}, corners=corners)

        f = Function(name='f', grid=grid, dtype=np.int32)

        eq = Eq(f, f+1, subdomain=border)

        Operator(eq)()

        check = np.zeros(shape)
        check[0, :] = 1
        check[:, -1] = 1

        if corners == 'overlap':
            check[0, -1] = 2
        elif corners == 'nocorners':
            check[0, 0] = 0
            check[0, -1] = 0
            check[-1, -1] = 0

        assert np.all(f.data == check)

    @pytest.mark.parametrize('corners', ['nooverlap', 'overlap', 'nocorners'])
    def test_inset(self, corners):
        shape = (6, 8)
        grid = Grid(shape=shape)
        x, y = grid.dimensions

        border0 = Border(grid, 1, inset=1, name='border0', corners=corners)
        border1 = Border(grid, 1, inset=(1, 2), name='border1', corners=corners)
        border2 = Border(grid, 1, inset=((1, 2), (3, 0)), name='border2', corners=corners)
        border3 = Border(grid, 1, dims={x: 'left', y: 'right'}, inset=1, name='border3',
                         corners=corners)

        f0 = Function(name='f0', grid=grid, dtype=np.int32)
        f1 = Function(name='f1', grid=grid, dtype=np.int32)
        f2 = Function(name='f2', grid=grid, dtype=np.int32)
        f3 = Function(name='f3', grid=grid, dtype=np.int32)

        eq0 = Eq(f0, f0+1, subdomain=border0)
        eq1 = Eq(f1, f1+1, subdomain=border1)
        eq2 = Eq(f2, f2+1, subdomain=border2)
        eq3 = Eq(f3, f3+1, subdomain=border3)

        Operator([eq0, eq1, eq2, eq3])()

        chk0, chk1, chk2, chk3 = [np.zeros(shape, dtype=np.int32) for _ in range(4)]

        if corners == 'nooverlap':
            chk0[1, 1:-1] = 1
            chk0[-2, 1:-1] = 1
            chk0[1:-1, 1] = 1
            chk0[1:-1, -2] = 1

            chk1[1, 2:-2] = 1
            chk1[-2, 2:-2] = 1
            chk1[1:-1, 2] = 1
            chk1[1:-1, -3] = 1

            chk2[1, 3:] = 1
            chk2[-3, 3:] = 1
            chk2[1:-2, 3] = 1
            chk2[1:-2, -1] = 1

            chk3[1, 1:-1] = 1
            chk3[1:-1, -2] = 1
        elif corners == 'overlap':
            chk0[1, 1:-1] += 1
            chk0[-2, 1:-1] += 1
            chk0[1:-1, 1] += 1
            chk0[1:-1, -2] += 1

            chk1[1, 2:-2] += 1
            chk1[-2, 2:-2] += 1
            chk1[1:-1, 2] += 1
            chk1[1:-1, -3] += 1

            chk2[1, 3:] += 1
            chk2[-3, 3:] += 1
            chk2[1:-2, 3] += 1
            chk2[1:-2, -1] += 1

            chk3[1, 1:-1] += 1
            chk3[1:-1, -2] += 1
        else:
            chk0[1, 2:-2] = 1
            chk0[-2, 2:-2] = 1
            chk0[2:-2, 1] = 1
            chk0[2:-2, -2] = 1

            chk1[1, 3:-3] = 1
            chk1[-2, 3:-3] = 1
            chk1[2:-2, 2] = 1
            chk1[2:-2, -3] = 1

            chk2[1, 4:-1] = 1
            chk2[-3, 4:-1] = 1
            chk2[2:-3, 3] = 1
            chk2[2:-3, -1] = 1

            chk3[1, 2:-2] = 1
            chk3[2:-2, -2] = 1

        assert np.all(f0.data == chk0)
        assert np.all(f1.data == chk1)
        assert np.all(f2.data == chk2)
        assert np.all(f3.data == chk3)

    @pytest.mark.parametrize('inset', [0, 1])
    @pytest.mark.parametrize('corners', ['nooverlap', 'overlap'])
    def test_border_3d(self, inset, corners):
        """Test the functionality of the Border class in higher dimensions"""
        grid = Grid(shape=(5, 5, 5))
        border = Border(grid, 1, inset=inset, corners=corners)
        f = Function(name='f', grid=grid, dtype=np.int32)
        Operator(Eq(f, f+1, subdomain=border))()

        if inset == 0:
            if corners == 'overlap':
                check = np.zeros((5, 5, 5))
                check[0, :, :] += 1
                check[:, 0, :] += 1
                check[:, :, 0] += 1
                check[-1, :, :] += 1
                check[:, -1, :] += 1
                check[:, :, -1] += 1
            else:
                check = np.ones((5, 5, 5))
                check[1:-1, 1:-1, 1:-1] = 0

        elif inset == 1:
            check = np.zeros((5, 5, 5))
            if corners == 'overlap':
                check[1, 1:-1, 1:-1] += 1
                check[1:-1, 1, 1:-1] += 1
                check[1:-1, 1:-1, 1] += 1
                check[-2, 1:-1, 1:-1] += 1
                check[1:-1, -2, 1:-1] += 1
                check[1:-1, 1:-1, -2] += 1
            else:
                check[1:-1, 1:-1, 1:-1] = 1
                check[2:-2, 2:-2, 2:-2] = 0

        assert np.all(f.data == check)

    @pytest.mark.parallel(mode=[2, 4])
    def test_mpi(self, mode):
        shape = (7, 7)
        grid = Grid(shape=shape)

        border = Border(grid, 2)
        f = Function(name='f', grid=grid, dtype=np.int32)
        Operator(Eq(f, f+1, subdomain=border))()

        check = np.full(shape, 1, dtype=np.int32)
        check[2:-2, 2:-2] = 0

        data = f.data_gather()
        if grid.distributor.myrank == 0:
            assert np.all(data == check)


class TestSubDomain_w_condition:

    def test_condition_w_subdomain_v0(self):

        shape = (10, )
        grid = Grid(shape=shape)
        x, = grid.dimensions

        class Middle(SubDomain):
            name = 'middle'

            def define(self, dimensions):
                return {x: ('middle', 2, 4)}

        my_grid = Grid(shape=shape)
        mid = Middle(grid=grid)

        f = Function(name='f', grid=my_grid)

        sdf = Function(name='sdf', grid=my_grid)
        sdf.data[5:] = 1

        condition = Lt(sdf[mid.dimensions[0]], 1)

        ci = ConditionalDimension(name='ci', condition=condition,
                                  parent=mid.dimensions[0])

        op = Operator(Eq(f, f + 10, implicit_dims=ci, subdomain=mid))
        op.apply()

        assert_structure(op, ['x'], 'x')

    def test_condition_w_subdomain_v1(self):

        class Middle(SubDomain):
            name = 'middle'

            def define(self, dimensions):
                x, y = dimensions
                return {x: x, y: ('middle', 2, 4)}

        my_grid = Grid(shape=(10, 10))
        mid = Middle(grid=my_grid)

        sdf = Function(name='sdf', grid=my_grid)
        sdf.data[:, 5:] = 1
        sdf.data[2:6, 3:5] = 1

        x1, y1 = mid.dimensions

        condition = Lt(sdf[x1, y1], 1)
        ci = ConditionalDimension(name='ci', condition=condition, parent=y1)

        f = Function(name='f', grid=my_grid)
        op = Operator(Eq(f, f + 10, implicit_dims=ci,
                      subdomain=mid))

        op.apply()

        assert_structure(op, ['xy'], 'xy')

    def test_condition_w_subdomain_v2(self):

        class Middle(SubDomain):
            name = 'middle'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 4), y: ('middle', 2, 4)}

        my_grid = Grid(shape=(10, 10))
        mid = Middle(grid=my_grid)

        sdf = Function(name='sdf', grid=my_grid)
        sdf.data[2:4, 5:] = 1
        sdf.data[2:6, 3:5] = 1

        x1, y1 = mid.dimensions

        condition = Lt(sdf[x1, y1], 1)
        ci = ConditionalDimension(name='ci', condition=condition, parent=y1)

        f = Function(name='f', grid=my_grid)
        op = Operator(Eq(f, f + 10, implicit_dims=ci,
                      subdomain=mid))

        op.apply()

        assert_structure(op, ['xy'], 'xy')


class TestRenaming:
    """
    Class for testing renaming of SubDimensions and MultiSubDimensions
    during compilation.
    """

    def test_subdimension_name_determinism(self):
        """
        Ensure that names allocated during compilation are deterministic in their
        ordering.
        """
        # Create two subdomains, two multisubdomains, then interleave them
        # across multiple equations

        class SD0(SubDomain):
            name = 'sd'

            def define(self, dimensions):
                x, y = dimensions
                return {x: x, y: ('right', 2)}

        class SD1(SubDomain):
            name = 'sd'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 1, 2), y: ('left', 2)}

        class MSD0(SubDomainSet):
            name = 'msd'

        class MSD1(SubDomainSet):
            name = 'msd'

        grid = Grid(shape=(11, 11))
        sd0 = SD0(grid=grid)
        sd1 = SD1(grid=grid)
        msd0 = MSD0(N=1, bounds=(1, 1, 1, 1), grid=grid)
        msd1 = MSD1(N=1, bounds=(1, 1, 1, 1), grid=grid)

        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid)
        h = Function(name='h', grid=grid)

        eq0 = Eq(f, 1, subdomain=sd0)
        eq1 = Eq(g, f+1, subdomain=msd0)
        eq2 = Eq(h, f+g, subdomain=sd0)
        eq3 = Eq(g, h, subdomain=sd1)
        eq4 = Eq(f, f+1, subdomain=sd1)
        eq5 = Eq(f, h+1, subdomain=msd1)
        eq6 = Eq(f, g+1, subdomain=sd0)
        eq7 = Eq(g, 1, subdomain=msd1)
        eq8 = Eq(g, 1, subdomain=msd0)

        op = Operator([eq0, eq1, eq2, eq3, eq4, eq5, eq6, eq7, eq8])
        assert_structure(op, ['xy', 'n0', 'n0xy', 'xy', 'xy',
                              'n1', 'n1xy', 'xy', 'n1', 'n1xy',
                              'n0', 'n0xy'],
                         'xyn0xyxyxyn1xyxyn1xyn0xy')


class ReducedDomain(SubDomain):
    name = 'reduced'

    def __init__(self, *specs, **kwargs):
        self.specs = specs
        super().__init__(**kwargs)

    def define(self, dimensions):
        return {d: d if spec is None else spec
                for d, spec in zip(dimensions, self.specs, strict=True)}


class TestSubDomainFunctions:
    """Tests for functions defined on SubDomains"""

    _subdomain_specs = [('left', 3), ('right', 3), ('middle', 2, 3), None]

    @pytest.mark.parametrize('x', _subdomain_specs)
    @pytest.mark.parametrize('y', _subdomain_specs)
    @pytest.mark.parametrize('so', [2, 4])
    @pytest.mark.parametrize('functype', ['s', 'v', 't'])
    def test_function_data_shape(self, x, y, so, functype):
        """
        Check that defining a Function on a subset of a Grid results in arrays
        of the correct shape being allocated.
        """
        grid = Grid(shape=(11, 11), extent=(10., 10.))
        reduced_domain = ReducedDomain(x, y, grid=grid)
        if functype == 's':  # Scalar
            f = Function(name='f', grid=reduced_domain, space_order=so)
        elif functype == 'v':  # Vector
            f = VectorFunction(name='f', grid=reduced_domain, space_order=so)[0]
        else:  # Tensor
            f = TensorFunction(name='f', grid=reduced_domain, space_order=so)[0, 0]

        # Get thicknesses on each side
        def get_thickness(spec, shape):
            if spec is None:
                return 0, 0
            elif spec[0] == 'left':
                return 0, shape - spec[1]
            elif spec[0] == 'middle':
                return spec[1], spec[2]
            else:  # right
                return shape - spec[1], 0

        x_ltkn, x_rtkn = get_thickness(x, grid.shape[0])
        y_ltkn, y_rtkn = get_thickness(y, grid.shape[1])

        shape = (grid.shape[0] - x_ltkn - x_rtkn,
                 grid.shape[1] - y_ltkn - y_rtkn)

        assert f.dimensions == reduced_domain.dimensions
        assert f.data.shape == shape
        assert f.data_with_halo.shape == tuple(i+2*so for i in f.data.shape)
        assert f._distributor.shape == reduced_domain.shape
        for d in grid.dimensions:
            assert all([i == so for i in f._size_inhalo[d]])
            assert all([i == so for i in f._size_outhalo[d]])

    def test_slicing(self):
        """
        Test that slicing data for a Function defined on a SubDomain behaves
        as expected.
        """
        grid = Grid(shape=(10, 10), extent=(9., 9.))
        reduced_domain = ReducedDomain(('middle', 3, 1), ('right', 7), grid=grid)

        # 3 Functions for clarity and to minimise overlap
        f0 = Function(name='f0', grid=reduced_domain)
        f1 = Function(name='f1', grid=reduced_domain)
        f2 = Function(name='f2', grid=reduced_domain)

        # Check slicing
        f0.data[:] = 1
        f0.data[2:4, 1:-1] = 2
        f0.data[3:-2, 2:-3] = 3
        f0.data[-5:-3, -3:-2] = 4

        # Check slicing without ends and modulo slices
        f1.data[::2] = 1
        f1.data[::-2] = 2
        f1.data[2:] = 3
        f1.data[-2:] = 4

        # Check indexing of individual points
        f2.data[4, 2] = 5
        f2.data[0, 0] = 6
        f2.data[1, 1] = 7
        f2.data[0, -2] = 8
        f2.data[-2, 2] = 9

        check0 = np.full(f0.shape, 1.)
        check1 = np.zeros(f1.shape)
        check2 = np.zeros(f2.shape)

        check0[2:4, 1:-1] = 2
        check0[3:-2, 2:-3] = 3
        check0[-5:-3, -3:-2] = 4

        check1[::2] = 1
        check1[::-2] = 2
        check1[2:] = 3
        check1[-2:] = 4

        check2[4, 2] = 5
        check2[0, 0] = 6
        check2[1, 1] = 7
        check2[0, -2] = 8
        check2[-2, 2] = 9

        assert np.all(f0.data == check0)
        assert np.all(f1.data == check1)
        assert np.all(f2.data == check2)

    @pytest.mark.parametrize('x', _subdomain_specs)
    @pytest.mark.parametrize('y', _subdomain_specs)
    def test_basic_function(self, x, y):
        """
        Test a trivial operator with a single Function
        """

        grid = Grid(shape=(10, 10), extent=(9., 9.))
        reduced_domain = ReducedDomain(x, y, grid=grid)

        f = Function(name='f', grid=reduced_domain)
        eq = Eq(f, f+1)

        assert(f.shape == reduced_domain.shape)

        Operator(eq)()

        assert(np.all(f.data[:] == 1))

    def test_indices(self):
        """
        Test that indices when iterating over a Function defined on a
        SubDomain are aligned with the global indices
        """
        grid = Grid(shape=(10, 10), extent=(9., 9.))
        reduced_domain = ReducedDomain(('middle', 2, 3),
                                       ('right', 6),
                                       grid=grid)
        x, y = reduced_domain.dimensions
        f = Function(name='f', grid=reduced_domain)
        eq = Eq(f, x*y)

        Operator(eq)()

        check = np.array([[0., 0., 0., 0., 0., 0., 0., 0.],
                          [0., 8., 10., 12., 14., 16., 18., 0.],
                          [0., 12., 15., 18., 21., 24., 27., 0.],
                          [0., 16., 20., 24., 28., 32., 36., 0.],
                          [0., 20., 25., 30., 35., 40., 45., 0.],
                          [0., 24., 30., 36., 42., 48., 54., 0.],
                          [0., 0., 0., 0., 0., 0., 0., 0.]])
        assert np.all(f.data_with_halo == check)

    def test_mixed_functions(self):
        """
        Test with some Functions on a `SubDomain` and some not.
        """

        class Middle(SubDomain):

            name = 'middle'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: ('middle', 3, 1)}

        grid = Grid(shape=(10, 10), extent=(9., 9.))
        mid = Middle(grid=grid)

        f = Function(name='f', grid=mid)
        g = Function(name='g', grid=grid)
        h = Function(name='h', grid=grid)

        assert(f.shape == mid.shape)
        assert(g.shape == grid.shape)

        eq0 = Eq(f, g+f+1, subdomain=mid)
        eq1 = Eq(g, 2*f, subdomain=mid)
        eq2 = Eq(f, g+1, subdomain=mid)
        eq3 = Eq(h, g+1)

        op = Operator([eq0, eq1, eq2, eq3])

        assert_structure(op, ['x,y', 'x,y'], 'x,y,x,y')

        op()

        assert(np.all(f.data[:] == 3))
        assert(np.all(g.data[2:-2, 3:-1] == 2))

        h_check = np.full(grid.shape, 1)
        h_check[2:-2, 3:-1] = 3
        assert(np.all(h.data == h_check))

    def test_multiple_functions(self):
        """
        Test that multiple Functions defined on different SubDomains can be included
        in a single operator.
        """
        grid = Grid(shape=(10, 10), extent=(9., 9.))
        sd0 = ReducedDomain(('middle', 2, 3),
                            ('right', 6),
                            grid=grid)
        sd1 = ReducedDomain(('middle', 4, 1),
                            ('left', 3),
                            grid=grid)

        f = Function(name='f', grid=sd0)
        g = Function(name='g', grid=sd1)

        eq_f = Eq(f, f+1, subdomain=sd0)
        eq_g = Eq(g, g+1, subdomain=sd1)

        op = Operator([eq_f, eq_g])
        op()

        assert(np.all(f.data[:] == 1))
        assert(np.all(g.data[:] == 1))

    def test_smaller_iteration(self):
        """
        Test iteration over Function on SubDomain, where the iteration domain is
        smaller than that on which the Function is defined.
        """
        grid = Grid(shape=(10, 10), extent=(9., 9.))
        sd0 = ReducedDomain(('middle', 1, 2),
                            ('right', 7),
                            grid=grid)
        sd1 = ReducedDomain(('middle', 3, 3),
                            ('right', 5),
                            grid=grid)

        f = Function(name='f', grid=sd0, dtype=np.int32)
        eq_f = Eq(f, f+1, subdomain=sd1)

        op = Operator(eq_f)
        op()

        check = np.array([[0, 0, 0, 0, 0, 0, 0],
                          [0, 0, 0, 0, 0, 0, 0],
                          [0, 0, 1, 1, 1, 1, 1],
                          [0, 0, 1, 1, 1, 1, 1],
                          [0, 0, 1, 1, 1, 1, 1],
                          [0, 0, 1, 1, 1, 1, 1],
                          [0, 0, 0, 0, 0, 0, 0]])

        assert np.all(f.data == check)

    # TODO: Add a test to check that defining a function on one subdomain and iterating
    # over a larger one gets caught or at least handled sensibly
    # TODO: Add a test to check that two Functions on SubDomains can be added over the
    # intersection of their SubDomains
    # TODO: Add a test to check that offsets are consistent with rebuilt subdimensions

    @pytest.mark.parametrize('s_o', [2, 4, 6])
    def test_derivatives(self, s_o):
        """Test that derivatives are correctly evaluated."""

        class Middle(SubDomain):

            name = 'middle'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: ('middle', 3, 1)}

        grid = Grid(shape=(10, 10), extent=(9., 9.))
        mid = Middle(grid=grid)

        f = Function(name='f', grid=mid, space_order=s_o)
        g = Function(name='g', grid=grid, space_order=s_o)

        fdx = Function(name='fdx', grid=mid)
        gdx = Function(name='gdx', grid=grid)

        fdy = Function(name='fdy', grid=mid)
        gdy = Function(name='gdy', grid=grid)

        msh_x, msh_y = np.meshgrid(np.arange(2, 8), np.arange(3, 9), indexing='ij')

        # One wavelength
        lam = 9./(2*np.pi)
        field = np.sin(lam*msh_x) + 0.4*np.sin(2*lam*msh_y) \
            + 0.2*np.sin(3*lam*msh_x + 2*lam*msh_y)

        f.data[:] = field
        g.data[2:-2, 3:-1] = field

        eq0 = Eq(fdx, f.dx, subdomain=mid)
        eq1 = Eq(fdy, f.dy, subdomain=mid)
        eq2 = Eq(gdx, g.dx, subdomain=mid)
        eq3 = Eq(gdy, g.dy, subdomain=mid)

        op = Operator([eq0, eq1, eq2, eq3])
        op()

        assert np.all(np.isclose(fdx.data[:], gdx.data[2:-2, 3:-1]))
        assert np.all(np.isclose(fdy.data[:], gdy.data[2:-2, 3:-1]))

    @pytest.mark.parametrize('s_o', [2, 4])
    @pytest.mark.parametrize('axis', [0, 1])
    def test_derivatives_staggered(self, s_o, axis):
        """
        Derivatives of Functions on SubDomains can be evaluated at points staggered
        along the derivative Dimension
        """

        class Middle(SubDomain):

            name = 'middle'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: ('middle', 3, 1)}

        grid = Grid(shape=(10, 10), extent=(9., 9.))
        d = grid.dimensions[axis]
        mid = Middle(grid=grid)

        f = Function(name='f', grid=mid, space_order=s_o)
        g = Function(name='g', grid=grid, space_order=s_o)
        fd, gd = (Function(name=i, grid=grid, staggered=d) for i in ('fd', 'gd'))

        f.data[:] = np.random.default_rng(0).random(f.shape)
        g.data[2:-2, 3:-1] = f.data

        Operator([Eq(fd, Derivative(f, d), subdomain=mid),
                  Eq(gd, Derivative(g, d), subdomain=mid)])()

        # Same stencil, so bitwise identical
        assert np.any(fd.data != 0)
        assert np.all(fd.data == gd.data)

    def test_operator_shortcuts(self):
        """
        Test that shortcuts for Laplacian, divergence, etc all work with Functions
        on SubDomains.
        """

        class Middle(SubDomain):

            name = 'middle'

            def define(self, dimensions):
                x, y, z = dimensions
                return {x: ('middle', 2, 2), y: ('middle', 3, 1), z: ('middle', 1, 3)}

        grid = Grid(shape=(10, 10, 10), extent=(9., 9., 9.))
        mid = Middle(grid=grid)

        f = Function(name='f', grid=mid, space_order=2)
        g = VectorFunction(name='g', grid=mid, space_order=2)
        h = TensorFunction(name='h', grid=mid, space_order=2)

        # Check these shortcuts work
        _ = f.laplacian()
        _ = f.grad()
        _ = f.div()
        _ = f.biharmonic()

        _ = g.laplacian()
        _ = g.grad()
        _ = g.div()
        _ = g.curl()

        _ = h.laplacian()
        _ = h.div()

    def test_unspecified_subdomain(self):
        """
        Test that Eq infers iteration over a valid SubDomain if none is supplied.
        """
        grid = Grid(shape=(10, 10))
        sd0 = ReducedDomain(('middle', 1, 2),
                            ('right', 7),
                            grid=grid)

        f = Function(name='f', grid=sd0, dtype=np.int32)
        g = Function(name='g', grid=grid, dtype=np.int32)

        f.data[:] = 1

        op = Operator(Eq(g, f))
        op()

        check = np.zeros((10, 10), dtype=np.int32)
        check[1:-2, -7:] = 1

        assert np.all(g.data == check)

    @pytest.mark.xfail(reason="Functions defined on multiple SubDomains without"
                       " specifying subdomain should be raise an error")
    def test_multiple_unspecified_subdomain(self):
        """
        Test that an error is raised if Functions on SubDomains are mixed within an Eq
        without specifying an iteration SubDomain.
        """
        grid = Grid(shape=(10, 10))
        sd0 = ReducedDomain(('middle', 1, 2),
                            ('right', 7),
                            grid=grid)
        sd1 = ReducedDomain(('middle', 3, 3),
                            ('right', 5),
                            grid=grid)

        f = Function(name='f', grid=sd0, dtype=np.int32)
        g = Function(name='g', grid=sd1, dtype=np.int32)

        op = Operator(Eq(g, f))
        op()


class TestSubDomainFunctionsParallel:
    """Tests for functions defined on SubDomains with MPI"""
    # Note that some of the 'left' and 'right' SubDomains here are swapped
    # with 'middle' as they are local by default and so cannot be decomposed
    # across MPI ranks. Also more options here as there is a need to check
    # that empty MPI ranks don't cause issues
    _mpi_subdomain_specs = [('left', 3), ('middle', 0, 5),
                            ('right', 3), ('middle', 5, 0),
                            ('middle', 2, 3), ('middle', 1, 7),
                            None]

    # FIXME: MPI "full" throws errors in many tests with Functions-on-SubDomains

    # TODO: Test 3 and 4 ranks
    @pytest.mark.parametrize('x', _mpi_subdomain_specs)
    @pytest.mark.parametrize('y', _mpi_subdomain_specs)
    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'diag')])
    def test_function_data_shape_mpi(self, x, y, mode):
        """
        Check that defining a Function on a subset of a Grid results in arrays
        of the correct shape being allocated when decomposed with MPI.
        """
        grid = Grid(shape=(11, 11), extent=(10., 10.))
        reduced_domain = ReducedDomain(x, y, grid=grid)
        f = Function(name='f', grid=reduced_domain, space_order=2)

        g = Function(name='g', grid=grid, space_order=2)
        eq = Eq(g, g+1, subdomain=reduced_domain)
        Operator(eq)()

        slices = tuple(grid.distributor.glb_slices[dim]
                       for dim in grid.dimensions)

        assert np.count_nonzero(g.data) == f.data.size

        shape = []
        for i, s in zip(f._distributor.subdomain_interval, slices, strict=True):
            if i is None:
                shape.append(s.stop - s.start)
            else:
                shape.append(max(0, 1 + min(s.stop-1, i.end) - max(s.start, i.start)))
        shape = tuple(shape)

        assert f.data.shape == shape
        assert f._distributor.parent.glb_shape == grid.shape
        assert f._distributor.glb_shape == reduced_domain.shape

    @pytest.mark.parametrize('x', _mpi_subdomain_specs)
    @pytest.mark.parametrize('y', _mpi_subdomain_specs)
    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'diag')])
    def test_basic_function_mpi(self, x, y, mode):
        """
        Test a trivial operator with a single Function
        """
        grid = Grid(shape=(11, 11), extent=(10., 10.))
        reduced_domain = ReducedDomain(x, y, grid=grid)

        f = Function(name='f', grid=reduced_domain)
        eq = Eq(f, f+1)

        Operator(eq)()

        assert(np.all(f.data == 1))

    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'diag')])
    def test_mixed_functions_mpi(self, mode):
        """
        Check that mixing Functions on SubDomains with regular Functions behaves
        correctly with MPI.
        """

        class Middle(SubDomain):

            name = 'middle'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: ('middle', 3, 1)}

        grid = Grid(shape=(10, 10), extent=(9., 9.))
        mid = Middle(grid=grid)

        f = Function(name='f', grid=mid)
        g = Function(name='g', grid=grid)
        h = Function(name='h', grid=grid)
        i = Function(name='i', grid=mid)

        eq0 = Eq(f, g+f+1, subdomain=mid)
        eq1 = Eq(g, 2*f, subdomain=mid)
        eq2 = Eq(f, g+1, subdomain=mid)
        eq3 = Eq(h, g+1)
        eq4 = Eq(i, h+1, subdomain=mid)

        op = Operator([eq0, eq1, eq2, eq3, eq4])

        op()

        slices = tuple(grid._distributor.glb_slices[d]
                       for d in grid.dimensions)

        f_check = np.full(f.shape, 3, dtype=float)
        g_check = np.zeros(g.shape_global, dtype=float)
        g_check[2:-2, 3:-1] = 2
        h_check = np.full(h.shape_global, 1, dtype=float)
        h_check[2:-2, 3:-1] = 3
        i_check = np.full(i.shape, 4)

        assert np.all(f.data == f_check)
        assert np.all(g.data == g_check[slices])
        assert np.all(h.data == h_check[slices])
        assert np.all(i.data == i_check)

    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'diag'), (2, 'diag2')])
    @pytest.mark.parametrize('time_dependent', [False, True])
    def test_halo_empty_neighbor_mpi(self, mode, time_dependent):
        """
        Check that halo exchanges of Functions on SubDomains skip neighboring
        ranks holding none of the SubDomain, also alongside Grid Functions.
        The time-dependent case exercises the halo exchanges built within the
        time loop.
        """
        grid = Grid(shape=(11, 11), extent=(10., 10.), topology=(2, 1))
        # Only held by rank 0
        reduced_domain = ReducedDomain(('middle', 0, 7), None, grid=grid)

        if time_dependent:
            f = TimeFunction(name='f', grid=reduced_domain, space_order=2)
            g = TimeFunction(name='g', grid=grid, space_order=2)
        else:
            f = Function(name='f', grid=reduced_domain, space_order=2)
            g = Function(name='g', grid=grid, space_order=2)
        fx = Function(name='fx', grid=grid)
        gx = Function(name='gx', grid=grid)

        # Sentinel, as nothing should be exchanged into the halo of `f`
        f.data_with_halo[:] = -1

        if time_dependent:
            eqns = [Eq(f.forward, 1), Eq(g.forward, 1),
                    Eq(fx, f.forward.dx, subdomain=reduced_domain),
                    Eq(gx, g.forward.dx)]
            # Two timesteps, so that both time buffers are written
            Operator(eqns).apply(time_M=1)
        else:
            Operator([Eq(f, 1), Eq(g, 1),
                      Eq(fx, f.dx, subdomain=reduced_domain), Eq(gx, g.dx)]).apply()

        assert (np.count_nonzero(f.data_with_halo == -1) ==
                f.data_with_halo.size - f.data.size)
        assert np.all(gx.data[1:-1] == 0)

    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'diag'), (2, 'diag2'), (2, 'full')])
    def test_halo_empty_neighbor_timeloop_mpi(self, mode):
        """
        Exercise the empty-neighbor case with halo exchanges inside the time loop.
        """
        grid = Grid(shape=(11, 11), extent=(10., 10.), topology=(2, 1))
        # Only held by rank 0
        reduced_domain = ReducedDomain(('middle', 0, 7), None, grid=grid)

        u = TimeFunction(name='u', grid=reduced_domain, space_order=2)
        v = TimeFunction(name='v', grid=grid, space_order=2)

        # Sentinel, as nothing should be exchanged into the halo of `u`
        u.data_with_halo[:] = -1

        Operator([Eq(u.forward, u.dx + 1, subdomain=reduced_domain),
                  Eq(v.forward, v.dx + 1)]).apply(time_M=1)

        # Rank-local view, as distributed Data rejects boolean masks
        data = np.asarray(u.data_with_halo)
        halo = np.ones(data.shape, dtype=bool)
        halo[u._mask_domain] = False
        assert np.all(data[halo] == -1)

    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'diag2'), (2, 'full')])
    def test_halo_empty_rank_mpi(self, mode):
        """
        Check that a Function on a SubDomain has the same halo on a rank holding
        none of the SubDomain, so that a stencil access to it doesn't shrink the
        iteration bounds of the whole Operator there. An injection, with a point
        on that rank outside the SubDomain, only writes the point within it.
        """
        grid = Grid(shape=(11, 11), extent=(10., 10.), topology=(2, 1))
        # Only held by rank 0
        reduced_domain = ReducedDomain(('middle', 0, 7), None, grid=grid)

        f = Function(name='f', grid=reduced_domain, space_order=2)
        g = Function(name='g', grid=reduced_domain)
        h = Function(name='h', grid=grid)
        src = SparseFunction(name='src', grid=grid, npoint=2)
        src.coordinates.data[:] = np.array([[1., 5.], [8., 5.]])
        src.data[:] = 1.

        Operator([Eq(g, f.dy, subdomain=reduced_domain), Eq(h, 1)]
                 + src.inject(field=f, expr=src)).apply()

        # Collective, so that no rank waits on one that failed
        comm = grid.distributor.comm
        assert comm.allreduce(np.count_nonzero(h.data != 1)) == 0
        halos = comm.allgather(tuple(tuple(i) for i in f._size_halo))
        assert all(i == halos[0] for i in halos)
        assert comm.allreduce(np.count_nonzero(f.data_with_halo)) == 1
        assert comm.allreduce(np.sum(f.data)) == 1
        if comm.rank == 1:
            assert f.data_with_halo.size == 0

    def set_indices(data):
        """
        Set up individual indices for indexing/slicing check.
        """
        data[4, 2] = 1
        data[0, 0] = 2
        data[1, 1] = 3
        data[0, -2] = 4
        data[-2, 2] = 5

    def set_open_slices(data):
        """
        Set up open-ended slices for indexing/slicing check.
        """
        data[2:] = 1
        data[-2:] = 2

    def set_closed_slices(data):
        """
        Set up closed slices for indexing/slicing check.
        """
        data[:] = 1
        data[2:4, 1:-1] = 2
        data[3:-2, 2:-3] = 3
        data[-5:-3, -3:-2] = 4

    def set_modulo_slices(data):
        """
        Set up modulo slices for indexing/slices check.
        """
        # TODO: Assignment with negative modulo indexing currently doesn't work for
        # Functions defined on Grids or SubDomains. The two commented-out lines in
        # this function should be reinstated when this is fixed.
        data[::2, ::2] = 1
        # data[-2::-3] = 2
        # data[::-2] = 3
        data[:, ::3] = 4
        data[1::3] = 5

    _mpi_subdomain_specs_x = [('middle', 3, 1), None]
    _mpi_subdomain_specs_y = [('right', 7), ('middle', 2, 1), ('left', 7), None]

    @pytest.mark.parametrize('setter', [set_indices, set_open_slices,
                                        set_closed_slices, set_modulo_slices])
    @pytest.mark.parametrize('x', _mpi_subdomain_specs_x)
    @pytest.mark.parametrize('y', _mpi_subdomain_specs_y)
    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'diag')])
    def test_indexing_mpi(self, setter, x, y, mode):
        """
        Check that indexing into the Data of a Function defined on a SubDomain
        behaves as expected.
        """
        grid = Grid(shape=(10, 10), extent=(9., 9.))
        reduced_domain = ReducedDomain(x, y, grid=grid)

        f = Function(name='f', grid=reduced_domain)

        # Set the points
        setter(f.data)

        check = np.zeros(reduced_domain.shape)
        setter(check)

        # Can't gather inside the assert as it hangs due to the if condition
        data = f.data_gather()

        if f._distributor.myrank == 0:
            assert np.all(data == check)
        else:
            # Size zero array of None, so can't check "is None"
            # But check equal to None works, even though this is discouraged
            assert data == None  # noqa

    @pytest.mark.parametrize('s_o', [2, 4, 6])
    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'diag')])
    def test_derivatives(self, s_o, mode):
        """Test that derivatives are correctly evaluated."""

        class Middle(SubDomain):

            name = 'middle'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: ('middle', 3, 1)}

        grid = Grid(shape=(10, 10), extent=(9., 9.))
        mid = Middle(grid=grid)

        f = Function(name='f', grid=mid, space_order=s_o)
        g = Function(name='g', grid=grid, space_order=s_o)

        fdx = Function(name='fdx', grid=mid)
        gdx = Function(name='gdx', grid=grid)

        fdy = Function(name='fdy', grid=mid)
        gdy = Function(name='gdy', grid=grid)

        msh_x, msh_y = np.meshgrid(np.arange(2, 8), np.arange(3, 9), indexing='ij')

        # One wavelength
        lam = 9./(2*np.pi)
        field = np.sin(lam*msh_x) + 0.4*np.sin(2*lam*msh_y) \
            + 0.2*np.sin(3*lam*msh_x + 2*lam*msh_y)

        f.data[:] = field
        g.data[2:-2, 3:-1] = field

        eq0 = Eq(fdx, f.dx, subdomain=mid)
        eq1 = Eq(fdy, f.dy, subdomain=mid)
        eq2 = Eq(gdx, g.dx, subdomain=mid)
        eq3 = Eq(gdy, g.dy, subdomain=mid)

        op = Operator([eq0, eq1, eq2, eq3])
        op()

        assert np.all(np.isclose(fdx.data[:], gdx.data[2:-2, 3:-1]))
        assert np.all(np.isclose(fdy.data[:], gdy.data[2:-2, 3:-1]))

    @pytest.mark.parametrize('injection, norm', [(True, 15.834376),
                                                 (False, 1.0238341)])
    @pytest.mark.parallel(mode=[1, 2, 4])
    def test_diffusion(self, injection, norm, mode):
        """
        Test that a diffusion operator using Functions on SubDomains produces
        the same result as one on a Grid.
        """
        class Middle(SubDomain):

            name = 'middle'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: ('middle', 2, 2)}

        dt = 0.1

        grid = Grid(shape=(14, 14), extent=(13., 13.))
        mid = Middle(grid=grid)

        f = TimeFunction(name='f', grid=mid, space_order=4)
        g = TimeFunction(name='g', grid=grid, space_order=4)

        pdef = f.dt - f.laplace
        pdeg = g.dt - g.laplace

        eqf = Eq(f.forward, solve(pdef, f.forward), subdomain=mid)
        eqg = Eq(g.forward, solve(pdeg, g.forward), subdomain=mid)

        if injection:
            srcf = SparseTimeFunction(name='srcf', grid=grid, npoint=1, nt=10)
            srcg = SparseTimeFunction(name='srcg', grid=grid, npoint=1, nt=10)

            srcf.coordinates.data[:] = 6.5
            srcg.coordinates.data[:] = 6.5

            srcf.data[:, 0] = np.arange(10)
            srcg.data[:, 0] = np.arange(10)

            sf = srcf.inject(field=f.forward, expr=srcf)
            sg = srcg.inject(field=g.forward, expr=srcg)

            Operator([eqf] + sf)(dt=dt)
            Operator([eqg] + sg)(dt=dt)
        else:
            f.data[:, 4:-4, 4:-4] = 1
            g.data[:, 6:-6, 6:-6] = 1

            Operator(eqf)(t_M=10, dt=dt)
            Operator(eqg)(t_M=10, dt=dt)

        fdata = f.data_gather()
        gdata = g.data_gather()

        if grid.distributor.myrank == 0:
            assert np.all(np.isclose(fdata[:], gdata[:, 2:-2, 2:-2]))
            assert np.isclose(np.linalg.norm(fdata[:]), norm)

    def test_mixed_domain_fd_staggered(self):
        grid = Grid(shape=(20, 20, 20))
        x = grid.dimensions[0]

        class SD1(SubDomain):
            name = 'sd1'

            def define(self, dimensions):
                x, y, z = dimensions
                return {x: ('left', 2), y: y, z: z}

        sd1 = SD1(grid=grid)
        f = TimeFunction(name='f', grid=grid, time_order=1, space_order=2)
        g = TimeFunction(name='g', grid=sd1, time_order=1, space_order=2,
                         staggered=(x,))

        eq = Eq(g, g + f.dx)
        eqe = eq.evaluate
        x0 = x + x.spacing/2
        assert eqe.rhs == g + f.dx(x0=x0).evaluate._subs(x, g.dimensions[1])


class TestSubDomainArguments:

    @staticmethod
    def _make_operator(left_shift=0, right_shift=0, grid=None, middle=False,
                       thickness=(8, 8)):
        grid = grid or Grid(shape=(8, 32))
        y = grid.dimensions[-1]

        left, right = thickness
        yl = SubDimension.left('yl', y, left, separated=True)
        yr = SubDimension.right('yr', y, right, separated=True)
        if middle:
            yl = yr = SubDimension.middle('ym', y, left, right, separated=True)

        u = TimeFunction(name='u', grid=grid, space_order=8)
        v = TimeFunction(name='v', grid=grid, space_order=8)

        eqs = [
            Eq(u.forward.subs(y, y + left_shift), 1).subs(y, yl),
            Eq(v.forward, u.forward.subs(y, y + right_shift) + 1).subs(y, yr)
        ]

        op = Operator(eqs, name='subdomain_arguments')

        return op, (u, v)

    @pytest.mark.parametrize('middle', [False, True])
    @pytest.mark.parametrize('left_shift,right_shift', [
        (0, 0), (0, -4), (2, -4)
    ])
    @pytest.mark.parametrize('margin', [-1, 0, 1])
    @pytest.mark.parametrize('override', ['function', 'thickness'])
    def test_stencil_gap(self, middle, left_shift, right_shift, margin, override):
        op, (u, v) = self._make_operator(left_shift, right_shift, middle=middle)

        size = 16 + 8 + margin
        if override == 'function':
            grid = Grid(shape=(8, size))

            kwargs = {f.name: TimeFunction(name=f'runtime_{f.name}', grid=grid,
                                           space_order=8) for f in (u, v)}
        else:
            dl, = [d for d in op.dimensions if d.is_Sub and not d.is_right]
            kwargs = {dl.ltkn.name: 32 - 8 - 8 - margin}

        if override == 'thickness':
            with pytest.raises(InvalidArgument,
                               match='Cannot override SubDimension thickness'):
                op.arguments(time_M=0, **kwargs)
        elif not middle and margin < 0:
            with pytest.raises(InvalidArgument, match='gap of at least 8'):
                op.arguments(time_M=0, **kwargs)
        else:
            op.arguments(time_M=0, **kwargs)

    @pytest.mark.parametrize('middle', [False, True])
    @pytest.mark.parametrize('space_order', [4, 8, 12])
    @pytest.mark.parametrize('margin', [-1, 0, 1])
    def test_runtime_space_order(self, middle, space_order, margin):
        """The compiled order constrains the gap, not the runtime override's order."""
        op, fields = self._make_operator(middle=middle)

        required = 8
        grid = Grid(shape=(8, 16 + required + margin))

        kwargs = {f.name: TimeFunction(name=f'runtime_{f.name}', grid=grid,
                                       space_order=space_order) for f in fields}

        if not middle and margin < 0:
            with pytest.raises(InvalidArgument, match='gap of at least 8'):
                op.arguments(time_M=0, **kwargs)
        else:
            op.arguments(time_M=0, **kwargs)

    @pytest.mark.parametrize('side', ['left', 'right'])
    def test_empty_subdimension(self, side):
        grid = Grid(shape=(8, 8))

        thickness = (0, 8) if side == 'left' else (8, 0)
        op, _ = self._make_operator(right_shift=-4, thickness=thickness, grid=grid)

        # One left/right SubDimension fills the domain; the other is empty
        op.arguments(time_M=0)

    def test_before_autotuning(self):
        grid = Grid(shape=(8, 15))

        op, fields = self._make_operator(right_shift=-4, grid=grid)

        with pytest.raises(InvalidArgument, match='combined thickness'):
            op.arguments(time_M=0, autotune=True)

        assert 'autotuning' not in op._state

        grid = Grid(shape=(8, 24))

        kwargs = {f.name: TimeFunction(name=f'runtime_{f.name}', grid=grid,
                                       space_order=8) for f in fields}

        op.arguments(time_M=0, autotune=True, **kwargs)

        assert len(op._state['autotuning']) == 1

    @pytest.mark.parametrize('left', [15, 16, 17, 25])
    @pytest.mark.parallel(mode=[(2, 'basic')])
    def test_distributed_middle(self, left, mode):
        grid = Grid(shape=(16, 32), topology=(1, 2))

        op, _ = self._make_operator(grid=grid, middle=True, thickness=(left, 0))

        # Empty local middles and global middles smaller than space_order are valid
        op.arguments(time_M=0)

    @pytest.mark.parallel(mode=[(2, 'basic')])
    def test_collective_rejection(self, mode):
        grid = Grid(shape=(32, 24), topology=(2, 1))

        right = 9 if grid.distributor.myrank == 0 else 8
        op, _ = self._make_operator(right_shift=-4, grid=grid, thickness=(8, right))

        # Only rank 0 leaves an insufficient global stencil gap
        with pytest.raises(InvalidArgument, match='combined thickness'):
            op.arguments(time_M=0)

    def test_function_on_subdomain(self):
        class Interior(SubDomain):

            def define(self, dimensions):
                x, y = dimensions
                return {x: x, y: ('middle', 8, 8)}

        grid = Grid(shape=(16, 32))

        f = Function(name='f', grid=Interior(grid=grid), space_order=8)
        original = f.dimensions[-1]

        eq = Eq(f, f + 1)

        op = Operator(eq, name='subdomain_function_arguments')

        concrete, = [d for d in op.dimensions if d.is_Sub]

        # Function validation visits `original`; Operator validation visits `concrete`
        assert original not in op.dimensions

        args = op.arguments()

        assert original.ltkn.name not in args
        assert concrete.ltkn.name in args

        with pytest.raises(InvalidArgument, match='Cannot override bounds'):
            op.arguments(y_M=22)

        with pytest.raises(InvalidArgument,
                           match='Cannot override SubDimension thickness'):
            op.arguments(**{concrete.ltkn.name: 17})

    def test_stale_function(self):
        """A Function on a SubDomain of a smaller Grid is rejected"""
        class Interior(SubDomain):

            def define(self, dimensions):
                x, y = dimensions
                return {x: x, y: ('middle', 8, 8)}

        def build(shape):
            grid = Grid(shape=shape)
            u = TimeFunction(name='u', grid=grid)
            f = Function(name='f', grid=Interior(grid=grid))
            f.data[:] = 1
            return u, f

        u0, f0 = build((16, 32))
        u1, f1 = build((16, 48))

        op = Operator(Eq(u0.forward, u0 + f0, subdomain=f0.grid),
                      name='stale_function')

        with pytest.raises(InvalidArgument, match='`f`'):
            op.apply(time_M=0, u=u1)
        assert np.all(u1.data == 0)

        op.apply(time_M=0, u=u1, f=f1)
        assert np.all(u1.data[1, :, 8:-8] == 1)
        assert np.all(u1.data[1, :, :8] == 0)
        assert np.all(u1.data[1, :, -8:] == 0)

    def test_thickness_overrides(self):
        grid = Grid(shape=(32,))
        x, = grid.dimensions
        xi = SubDimension.left('xi', x, 4)

        f = Function(name='f', grid=grid, space_order=0)

        eq = Eq(f[xi], 1)

        op = Operator(eq, name='thickness_overrides')

        d, = [d for d in op.dimensions if d.is_Sub]

        with pytest.raises(InvalidArgument,
                           match='Cannot override SubDimension thickness'):
            op.apply(**{d.ltkn.name: 2})

        assert np.all(f.data == 0)

    def test_bound_overrides(self):
        op, fields = self._make_operator()

        for name, value in [('y_m', 1), ('y_M', 30), ('y', 30)]:
            with pytest.raises(InvalidArgument, match='Cannot override bounds'):
                op.apply(time_M=0, **{name: value})

        assert all(np.all(f.data == 0) for f in fields)

        # Bounds along axes without SubDimensions remain overridable
        op.arguments(time_M=0, x_m=1, x_M=6)

    @pytest.mark.parallel(mode=[(2, 'basic')])
    def test_collective_bound_rejection(self, mode):
        grid = Grid(shape=(8, 32), topology=(1, 2))

        op, _ = self._make_operator(grid=grid)

        kwargs = {'y_M': 30} if grid.distributor.myrank == 0 else {}

        # One rank supplies an override; all ranks must reject it
        with pytest.raises(InvalidArgument, match='Cannot override bounds'):
            op.arguments(time_M=0, **kwargs)

    @pytest.mark.parallel(mode=[(2, 'basic')])
    def test_collective_thickness_rejection(self, mode):
        grid = Grid(shape=(32,))
        x, = grid.dimensions
        xi = SubDimension.middle('xi', x, 4, 4)

        f = Function(name='f', grid=grid, space_order=0)

        eq = Eq(f[xi], 1)

        op = Operator(eq, name='collective_thickness_rejection')

        d, = [d for d in op.dimensions if d.is_Sub]
        t = d.ltkn

        # MPI clips the declared thicknesses without any explicit overrides
        args = op.arguments()
        assert set(grid.distributor.comm.allgather(args[t.name])) == {0, 4}

        # Only rank 0 supplies an override; all ranks must reject it
        kwargs = {t.name: 4} if grid.distributor.myrank == 0 else {}
        with pytest.raises(InvalidArgument,
                           match='Cannot override SubDimension thickness'):
            op.arguments(**kwargs)

    def test_left_right_partition(self):
        op, fields = self._make_operator()

        for size in (23, 24):
            grid = Grid(shape=(8, size))

            kwargs = {f.name: TimeFunction(name=f'runtime_{f.name}', grid=grid,
                                           space_order=8) for f in fields}

            if size < 24:
                with pytest.raises(InvalidArgument, match='combined thickness'):
                    op.arguments(time_M=0, **kwargs)
            else:
                op.arguments(time_M=0, **kwargs)

    def test_largest_left_right_thickness(self):
        grid = Grid(shape=(32,))
        x, = grid.dimensions
        xl0 = SubDimension.left('xl0', x, 2, separated=True)
        xl1 = SubDimension.left('xl1', x, 8, separated=True)
        xr0 = SubDimension.right('xr0', x, 4, separated=True)
        xr1 = SubDimension.right('xr1', x, 25, separated=True)
        xm = SubDimension.middle('xm', x, 8, 8, separated=True)

        f = Function(name='f', grid=grid, space_order=0)

        eqs = [Eq(f[d], 1) for d in (xl0, xl1, xr0, xr1, xm)]

        op = Operator(eqs, name='largest_left_right_thickness')

        # A valid middle SubDimension says nothing about the much larger right one
        with pytest.raises(InvalidArgument, match='combined thickness 33'):
            op.arguments()

    def test_left_right_pairing(self):
        grid = Grid(shape=(10, 10))
        x, y = grid.dimensions
        xl = SubDimension.left('xl', x, 8, separated=True)
        yr = SubDimension.right('yr', y, 8, separated=True)
        xm0 = SubDimension.middle('xm0', x, 0, 8, separated=True)
        xm1 = SubDimension.middle('xm1', x, 8, 0, separated=True)

        f = Function(name='f', grid=grid, space_order=0)

        eqs = [Eq(f[xl, yr], 1), Eq(f[xm0, y], 2), Eq(f[xm1, y], 3)]

        op = Operator(eqs, name='left_right_pairing')

        # Do not pair different axes or include a middle's excluded thicknesses
        op.arguments()

    @pytest.mark.parametrize('side', ['left', 'right'])
    def test_left_right_overlap(self, side):
        grid = Grid(shape=(10,))
        x, = grid.dimensions
        xl = SubDimension.left('xl', x, 6, separated=side != 'left')
        xr = SubDimension.right('xr', x, 6, separated=side != 'right')

        f = Function(name='f', grid=grid, space_order=0)

        eqs = [Eq(f[xl], 1), Eq(f[xr], 2)]

        op = Operator(eqs, name='left_right_overlap')

        op.apply()

        assert np.all(f.data[:4] == 1)
        assert np.all(f.data[4:] == 2)

    def test_stencil_gap_axes(self):
        grid = Grid(shape=(20, 32))
        x, y = grid.dimensions
        xl = SubDimension.left('xl', x, 8, separated=True)
        xr = SubDimension.right('xr', x, 8, separated=True)

        f = Function(name='f', grid=grid, dimensions=(x,), shape=(20,), space_order=4)
        g = Function(name='g', grid=grid, dimensions=(y,), shape=(32,), space_order=8)

        eqs = [Eq(f[xl], 1), Eq(f[xr], 2), Eq(g, g + 1)]

        op = Operator(eqs, name='stencil_gap_axes')

        # The higher-order Function on y must not enlarge the required x gap
        op.apply()

        assert np.all(f.data[:8] == 1)
        assert np.all(f.data[-8:] == 2)

    @pytest.mark.parametrize('space_order', [4, 8])
    def test_stencil_gap_functions_on_subdomains(self, space_order):
        class Boundary(ReducedDomain):
            separated = True

        grid = Grid(shape=(8, 20))
        left = Boundary(None, ('left', 8), grid=grid)
        right = Boundary(None, ('right', 8), grid=grid)

        f = Function(name='f', grid=left, space_order=space_order)
        g = Function(name='g', grid=right, space_order=space_order)

        eqs = [Eq(f, 1), Eq(g, 2)]

        op = Operator(eqs, name='stencil_gap_functions_on_subdomains')

        # The SubDimension axes must contribute their Functions' stencil order
        if space_order > 4:
            with pytest.raises(InvalidArgument, match='gap of at least 8'):
                op.arguments()
        else:
            op.apply()

            assert np.all(f.data == 1)
            assert np.all(g.data == 2)

    @pytest.mark.parallel(mode=[(2, 'basic')])
    def test_distributed_left_right(self, mode):
        grid = Grid(shape=(8, 32), topology=(1, 2))

        op, fields = self._make_operator(grid=grid, thickness=(12, 12))

        # Left/right SubDimensions fit globally, although their sum exceeds a rank's size
        op.arguments(time_M=0)

        grid = Grid(shape=(8, 23), topology=(1, 2))

        kwargs = {f.name: TimeFunction(name=f'runtime_{f.name}', grid=grid,
                                       space_order=8) for f in fields}

        with pytest.raises(InvalidArgument, match='combined thickness 24'):
            op.arguments(time_M=0, **kwargs)

    @pytest.mark.parallel(mode=[1, 2])
    def test_grid_dtype_override(self, mode):
        grid = Grid(shape=(32,), dtype=np.float64)
        x, = grid.dimensions
        xl = SubDimension.left('xl', x, 8, separated=True)
        xr = SubDimension.right('xr', x, 8, separated=True)

        f = Function(name='f', grid=grid, dtype=np.float32, space_order=8)

        eqs = [Eq(f[xl], 1), Eq(f[xr], 2)]

        op = Operator(eqs, name='subdomain_grid_dtype_override')

        for size in (23, 24):
            grid = Grid(shape=(size,), dtype=np.float32)

            g = Function(name='g', grid=grid, space_order=8)

            # The runtime Grid has a different x symbol, but the same argument names
            assert grid.dimensions[0] != x
            assert f.dtype == g.dtype == np.float32
            if size < 24:
                with pytest.raises(InvalidArgument, match='gap of at least 8'):
                    op.arguments(f=g)
            else:
                op.apply(f=g)

                assert np.all(g.data[:8] == 1)
                assert np.all(g.data[8:-8] == 0)
                assert np.all(g.data[-8:] == 2)

    @pytest.mark.parallel(mode=[(2, 'overlap2')])
    @pytest.mark.parametrize('bounds', [{}, {'x_m': 2, 'x_M': 29}])
    def test_region_arguments(self, mode, bounds):
        """Packed regions preserve localized thicknesses and their validation."""
        class CoreY(SubDomain):
            name = 'core_y'

            def define(self, dimensions):
                x, y = dimensions
                return {x: x, y: ('middle', 2, 3)}

        grid = Grid(shape=(32, 64), extent=(31., 63.), topology=(1, 2))
        region = CoreY(grid=grid)

        u = TimeFunction(name='u', grid=grid, space_order=4)

        eq = Eq(u.forward, u + .01*u.laplace + .125, subdomain=region)
        op = Operator(eq, name='SubDomainRegionArguments',
                      opt=('advanced', {'blockinner': True}))

        compute = op._func_table['compute0'].root
        assert compute.region.fields == ['y_m', 'y_M', 'y_ltkn0', 'y_rtkn0']

        with pytest.raises(InvalidArgument, match='Cannot override SubDimension'):
            op.arguments(y_ltkn0=4)

        args = op.arguments(time_M=3, **bounds)
        records = args[compute.region.name]

        # CORE, neighbor-facing OWNED and empty physical-face OWNED.
        expected = ([(0, 27, 2, 0), (28, 31, 0, 0), (0, -1, 2, 0)],
                    [(4, 31, 0, 3), (0, 3, 0, 0), (32, 31, 0, 3)])
        rank = grid.distributor.myrank
        assert [(r.y_m, r.y_M, r.y_ltkn0, r.y_rtkn0) for r in records] == expected[rank]

        v = u.func(name='v')
        with switchconfig(mpi='basic'):
            reference = Operator(eq)
        reference.apply(u=v, time_M=3, **bounds)
        op.apply(time_M=3, **bounds)
        np.testing.assert_allclose(u.data._local, v.data._local, rtol=1.e-6, atol=1.e-7)
