import numpy as np
import pytest

from conftest import assert_blocking, opts_device_tiling, skipif
from devito import (
    ConditionalDimension, Eq, Function, Grid, Max, Operator, SparseTimeFunction,
    SubDomain, TimeFunction, norm, solve, switchconfig
)
from devito.data import LEFT
from devito.exceptions import InvalidOperator
from devito.ir.iet import (
    BusyWaitCall, Conditional, FindNodes, FindSymbols, Iteration, MapNodes, TimedList,
    retrieve_iteration_tree
)
from devito.operator.profiling import TimeLoopTimer
from devito.types import ArrayMapped
from examples.seismic import Receiver, RickerSource, TimeAxis

pytestmark = skipif(['nodevice'], whole_module=True)


class TestCodeGeneration:

    def test_basic(self):
        grid = Grid(shape=(3, 3, 3))

        u = TimeFunction(name='u', grid=grid)

        op = Operator(Eq(u.forward, u + 1), platform='nvidiaX', language='openacc')

        trees = retrieve_iteration_tree(op)
        assert len(trees) == 1

        assert trees[0][1].pragmas[0].ccode.value ==\
            'acc parallel loop collapse(3) present(u)'
        assert op.body.maps[0].ccode.value ==\
            ('acc enter data copyin(u[0:u_vec->size[0]]'
             '[0:u_vec->size[1]][0:u_vec->size[2]][0:u_vec->size[3]])')
        assert op.body.unmaps[0].ccode.value ==\
            ('acc exit data copyout(u[0:u_vec->size[0]]'
             '[0:u_vec->size[1]][0:u_vec->size[2]][0:u_vec->size[3]])')
        assert op.body.unmaps[1].ccode.value ==\
            ('acc exit data delete(u[0:u_vec->size[0]]'
             '[0:u_vec->size[1]][0:u_vec->size[2]][0:u_vec->size[3]]) if(devicerm)')

        # Currently, advanced-fsg mode == advanced mode
        op1 = Operator(Eq(u.forward, u + 1), platform='nvidiaX', language='openacc',
                       opt='advanced-fsg')
        assert str(op) == str(op1)

    def test_basic_customop(self):
        grid = Grid(shape=(3, 3, 3))

        u = TimeFunction(name='u', grid=grid)

        op = Operator(Eq(u.forward, u + 1),
                      platform='nvidiaX', language='openacc', opt='openacc')

        trees = retrieve_iteration_tree(op)
        assert len(trees) == 1

        assert trees[0][1].pragmas[0].ccode.value ==\
            'acc parallel loop collapse(3) present(u)'

        try:
            Operator(Eq(u.forward, u + 1),
                     platform='nvidiaX', language='openacc', opt='openmp')
        except InvalidOperator:
            assert True
        except Exception as e:
            raise AssertionError('Assert False') from e

    @pytest.mark.parametrize('opt', opts_device_tiling)
    def test_blocking(self, opt):
        grid = Grid(shape=(3, 3, 3))

        u = TimeFunction(name='u', grid=grid)

        op = Operator(Eq(u.forward, u.dx + 1),
                      platform='nvidiaX', language='openacc', opt=opt)

        trees = retrieve_iteration_tree(op)
        assert len(trees) == 1
        tree = trees[0]
        assert len(tree) == 7
        assert all(i.dim.is_Block for i in tree[1:7])

        assert op.parameters[4] is tree[1].step
        assert op.parameters[7] is tree[2].step
        assert op.parameters[10] is tree[3].step

        assert tree[1].pragmas[0].ccode.value ==\
            'acc parallel loop collapse(3) present(u)'

    @pytest.mark.parametrize('par_tile', [True, (32, 4), (32, 4, 4), (32, 4, 4, 8)])
    def test_tile_insteadof_collapse(self, par_tile):
        grid = Grid(shape=(3, 3, 3))
        t = grid.stepping_dim
        x, y, z = grid.dimensions

        u = TimeFunction(name='u', grid=grid)
        src = SparseTimeFunction(name="src", grid=grid, nt=3, npoint=1)

        eqns = [Eq(u.forward, u + 1,),
                Eq(u[t+1, 0, y, z], u[t, 0, y, z] + 1.)]
        eqns += src.inject(field=u.forward, expr=src)

        op = Operator(eqns, platform='nvidiaX', language='openacc',
                      opt=('advanced', {'par-tile': par_tile}))

        trees = retrieve_iteration_tree(op)
        stile = (32, 4, 4, 4) if par_tile != (32, 4, 4, 8) else (32, 4, 4, 8)
        assert len(trees) == 4

        assert trees[0][1].pragmas[0].ccode.value ==\
            'acc parallel loop tile(32,4,4) present(u)'
        assert trees[1][1].pragmas[0].ccode.value ==\
            'acc parallel loop tile(32,4) present(u)'
        strtile = ','.join([str(i) for i in stile])
        pres = 'src,src_gp,src_wx,src_wy,src_wz,u'
        assert trees[3][1].pragmas[0].ccode.value ==\
            f'acc parallel loop tile({strtile}) present({pres})'

    @pytest.mark.parametrize('par_tile', [((32, 4, 4), (8, 8)), ((32, 4), (8, 8)),
                                          ((32, 4, 4), (8, 8, 8)),
                                          ((32, 4, 4), (8, 8), None)])
    def test_multiple_tile_sizes(self, par_tile):
        grid = Grid(shape=(3, 3, 3))
        t = grid.stepping_dim
        x, y, z = grid.dimensions

        u = TimeFunction(name='u', grid=grid)
        src = SparseTimeFunction(name="src", grid=grid, nt=3, npoint=1)

        eqns = [Eq(u.forward, u + 1,),
                Eq(u[t+1, 0, y, z], u[t, 0, y, z] + 1.)]
        eqns += src.inject(field=u.forward, expr=src)

        op = Operator(eqns, platform='nvidiaX', language='openacc',
                      opt=('advanced', {'par-tile': par_tile}))

        trees = retrieve_iteration_tree(op)
        assert len(trees) == 4

        assert trees[0][1].pragmas[0].ccode.value ==\
            'acc parallel loop tile(32,4,4) present(u)'
        assert trees[1][1].pragmas[0].ccode.value ==\
            'acc parallel loop tile(8,8) present(u)'
        sclause = 'collapse(4)' if par_tile[-1] is None else 'tile(8,8,8,8)'
        assert trees[3][1].pragmas[0].ccode.value ==\
            f'acc parallel loop {sclause} present(src,src_gp,src_wx,src_wy,src_wz,u)'

    def test_short_multi_tile_keeps_outer_dim_on_device(self):
        """
        A short multi `par-tile` leaves the outermost Dimension unblocked.
        Its full loop must stay inside the OpenACC region.
        """
        grid = Grid(shape=(8, 8, 8))

        u = TimeFunction(name="u", grid=grid, space_order=4)
        v = TimeFunction(name="v", grid=grid, space_order=4)

        eqns = [Eq(u.forward, u.dx),
                Eq(v.forward, u.forward.dx)]

        # The second entry is 2D, while the nest it lands on is 3D
        par_tile = ((32, 4, 4), (16, 4))

        op = Operator(eqns, platform='nvidiaX', language='openacc',
                      opt=(
                          'advanced',
                          {'par-tile': par_tile, 'blocklevels': 1, 'blockinner': True}))

        bns, _ = assert_blocking(op, {'x0_blk0', 'y1_blk0'})

        trees = retrieve_iteration_tree(op)
        assert len(trees) == 2
        assert all(tree[0].dim is grid.time_dim for tree in trees)
        assert trees[0][1].pragmas[0].ccode.value ==\
            'acc parallel loop tile(32,4,4) present(u)'

        x = grid.dimensions[0]
        assert trees[1][1].dim is x
        assert trees[1][1].limits == (x.symbolic_min, x.symbolic_max, 1)
        assert trees[1][1].pragmas[0].ccode.value ==\
            'acc parallel loop tile(16,4,4) present(u,v)'

        expected = ((4, 4, 32), (4, 16))
        for root, v in zip(bns.values(), expected, strict=True):
            iters = FindNodes(Iteration).visit(root)
            iters = [i for i in iters if i.dim.is_Block and i.dim._depth == 1]
            assert len(iters) == len(v)
            assert all(i.step == j for i, j in zip(iters, v, strict=True))

    @pytest.mark.parametrize('shifted', [False, True])
    def test_short_multi_tile_time_update(self, shifted):
        grid = Grid(shape=(8, 8, 8))
        t = grid.stepping_dim
        x, y, z = grid.dimensions
        u = TimeFunction(name='u', grid=grid)

        source = u[t, x + 1, y, z] if shifted else u
        op = Operator(Eq(u.forward, source + 1), name='short_tile_time_update',
                      platform='nvidiaX', language='openacc',
                      opt=('advanced', {'par-tile': ((16, 4), (8, 8)),
                                        'blocklevels': 1, 'blockinner': True,
                                        'blockrelax': 'device-aware'}))

        root = 'y0_blk0' if shifted else 'x0_blk0'
        bns, _ = assert_blocking(op, {root})
        iters = FindNodes(Iteration).visit(bns[root])
        steps = [i.step for i in iters if i.dim.is_Block and i.dim._depth == 1]
        assert steps == ([4, 16] if shifted else [4, 4, 16])

        tree, = retrieve_iteration_tree(op)
        assert tree[0].dim is grid.time_dim
        if shifted:
            assert tree[1].dim is x
            assert tree[1].limits == (x.symbolic_min, x.symbolic_max, 1)
        else:
            assert all(i.dim.is_Block for i in tree[1:])
        assert tree[1].pragmas[0].ccode.value ==\
            'acc parallel loop tile(16,4,4) present(u)'

    def test_multi_tile_blocking_structure(self):
        grid = Grid(shape=(8, 8, 8))

        u = TimeFunction(name="u", grid=grid, space_order=4)
        v = TimeFunction(name="v", grid=grid, space_order=4)

        eqns = [Eq(u.forward, u.dx),
                Eq(v.forward, u.forward.dx)]

        par_tile = ((32, 4, 4), (16, 4, 4))
        expected = ((4, 4, 32), (4, 4, 16))

        op = Operator(eqns, platform='nvidiaX', language='openacc',
                      opt=(
                          'advanced',
                          {'par-tile': par_tile, 'blocklevels': 1, 'blockinner': True}))

        bns, _ = assert_blocking(op, {'x0_blk0', 'x1_blk0'})
        assert len(bns) == len(expected)
        assert bns['x0_blk0'].pragmas[0].ccode.value ==\
            'acc parallel loop tile(32,4,4) present(u)'
        assert bns['x1_blk0'].pragmas[0].ccode.value ==\
            'acc parallel loop tile(16,4,4) present(u,v)'
        for root, v in zip(bns.values(), expected, strict=True):
            iters = FindNodes(Iteration).visit(root)
            iters = [i for i in iters if i.dim.is_Block and i.dim._depth == 1]
            assert len(iters) == len(v)
            assert all(i.step == j for i, j in zip(iters, v, strict=True))

    def test_std_max(self):
        grid = Grid(shape=(3, 3, 3))
        x, y, z = grid.dimensions

        u = Function(name='u', grid=grid)

        op = Operator(Eq(u, Max(1.2 * x / y, 2.3 * y / x)),
                      platform='nvidiaX', language='openacc')

        assert '<algorithm>' in str(op)

    def test_guard_subdomain_bounds(self):
        """
        A tiled nest with bounds offset by SubDomain thicknesses is skipped when
        a trip count isn't positive, such as in an empty MPI overlap region.
        A plain domain nest needs no such guard.
        """
        class Middle(SubDomain):
            name = 'middle'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 2, 2), y: y}

        grid = Grid(shape=(11, 11))
        middle = Middle(grid=grid)

        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid)

        op = Operator([Eq(f, 1), Eq(g, 1, subdomain=middle)],
                      platform='nvidiaX', language='openacc',
                      opt=('advanced', {'par-tile': (32, 4)}))

        conds = [i for i in FindNodes(Conditional).visit(op)
                 if FindNodes(Iteration).visit(i)]
        assert len(conds) == 1
        guarded = FindNodes(Iteration).visit(conds[0].then_body)
        assert guarded[0].pragmas[0].ccode.value.startswith('acc parallel loop tile')
        assert {i.function for i in FindSymbols('indexeds').visit(conds[0])} == {g}
        assert {i.name for i in conds[0].condition.free_symbols} & \
            {'x_ltkn0', 'x_rtkn0'}

        op.apply()

        assert np.all(f.data == 1)
        assert np.all(g.data[2:-2] == 1)
        assert np.all(g.data[:2] == 0) and np.all(g.data[-2:] == 0)

    @pytest.mark.parametrize('profiling', ['advanced1', 'advanced2'])
    @pytest.mark.parametrize('npthreads', [None, 1])
    def test_wait_timing(self, profiling, npthreads):
        grid = Grid(shape=(4, 4))
        u = TimeFunction(name='u', grid=grid)
        ts = ConditionalDimension(name='ts', parent=grid.time_dim, factor=2)
        usave = TimeFunction(name='usave', grid=grid, save=3, time_dim=ts)

        with switchconfig(profiling=profiling):
            op = Operator([Eq(u.forward, u + 1), Eq(usave, u)],
                          platform='nvidiaX', language='openacc',
                          opt=('buffering', 'tasking', 'orchestrate',
                               {'npthreads': npthreads}))

        timed_calls = MapNodes(TimedList, BusyWaitCall, mode='immediate').visit(op)
        waits = {c.name: timer for timer, calls in timed_calls.items() for c in calls}
        assert set(waits) == {'wait_lock0', 'release_lock0', 'activate0', 'shutdown0'}
        assert all(t is not None and t.name.startswith('busywait')
                   for t in waits.values())

        # Waits outside a compute section must have their own top-level timer.
        standalone = {name for name, timer in waits.items()
                      if timer.name in op._profiler._sections}
        expected = {'shutdown0', 'activate0'} if npthreads else {'shutdown0'}
        assert standalone == expected

        # Time the call sites; helper and worker bodies must stay uninstrumented.
        for name in [*waits, 'copy_to_host0']:
            assert not FindNodes(TimedList).visit(op._func_table[name].root)


class TestOperator:

    def test_op_apply(self):
        grid = Grid(shape=(3, 3, 3))

        u = TimeFunction(name='u', grid=grid, dtype=np.int32)

        op = Operator(Eq(u.forward, u + 1))

        # Make sure we've indeed generated OpenACC code
        assert 'acc parallel' in str(op)

        time_steps = 1000
        op.apply(time_M=time_steps)

        assert np.all(np.array(u.data[0, :, :, :]) == time_steps)

    def iso_acoustic(self, opt):
        shape = (101, 101)
        extent = (1000, 1000)
        origin = (0., 0.)

        v = np.empty(shape, dtype=np.float32)
        v[:, :51] = 1.5
        v[:, 51:] = 2.5

        grid = Grid(shape=shape, extent=extent, origin=origin)

        t0 = 0.
        tn = 1000.
        dt = 1.6
        time_range = TimeAxis(start=t0, stop=tn, step=dt)

        f0 = 0.010
        src = RickerSource(name='src', grid=grid, f0=f0,
                           npoint=1, time_range=time_range)

        domain_size = np.array(extent)

        src.coordinates.data[0, :] = domain_size*.5
        src.coordinates.data[0, -1] = 20.

        rec = Receiver(name='rec', grid=grid, npoint=101, time_range=time_range)
        rec.coordinates.data[:, 0] = np.linspace(0, domain_size[0], num=101)
        rec.coordinates.data[:, 1] = 20.

        u = TimeFunction(name="u", grid=grid, time_order=2, space_order=2)
        m = Function(name='m', grid=grid)
        m.data[:] = 1./(v*v)

        pde = m * u.dt2 - u.laplace
        stencil = Eq(u.forward, solve(pde, u.forward))

        src_term = src.inject(field=u.forward, expr=src * dt**2 / m)
        rec_term = rec.interpolate(expr=u.forward)

        op = Operator([stencil] + src_term + rec_term, opt=opt, language='openacc')

        # Make sure we've indeed generated OpenACC code
        assert 'acc parallel' in str(op)

        op(time=time_range.num-1, dt=dt)

        assert np.isclose(norm(rec), 490.56, atol=1e-2, rtol=0)

    @pytest.mark.parametrize('opt', [
        'advanced',
        ('advanced', {'blocklevels': 1, 'linearize': True}),
    ])
    def test_iso_acoustic(self, opt):
        TestOperator().iso_acoustic(opt)

    @pytest.mark.parametrize('profiling', ['advanced1', 'advanced2'])
    def test_wait_timing(self, profiling):
        grid = Grid(shape=(4, 4))
        u = TimeFunction(name='u', grid=grid)
        ts = ConditionalDimension(name='ts', parent=grid.time_dim, factor=2)
        usave = TimeFunction(name='usave', grid=grid, save=3, time_dim=ts)

        with switchconfig(profiling=profiling):
            op = Operator([Eq(u.forward, u + 1), Eq(usave, u)],
                          platform='nvidiaX', language='openacc',
                          opt=('buffering', 'tasking', 'orchestrate'))

        # Propagate, then run an empty loop to check timer reset.
        timer = next(p for p in op.parameters if isinstance(p, TimeLoopTimer))
        for time_m, time_M in [(0, 4), (1, 0)]:
            summary = op.apply(time_m=time_m, time_M=time_M)

            assert np.all(u.data == np.array([4, 5])[:, None, None])
            assert np.all(usave.data == np.array([0, 2, 4])[:, None, None])

            # Only shutdown is a top-level wait; nested waits are included already.
            reported_waits = [k for k in summary if k.name.startswith('busywait')]
            assert len(reported_waits) == 1
            assert summary.globals_nosetup_all.time == max(timer.total, 1e-6)

    @pytest.mark.parametrize('shape', [(20, 20), (8, 8, 8)])
    def test_streaming_tiled(self, shape):
        """An atomic wait must not leave part of a tiled snapshot unread."""
        nt = 5
        grid = Grid(shape=shape)
        usave = TimeFunction(name='usave', grid=grid, save=nt)
        u = TimeFunction(name='u', grid=grid, save=nt)

        for i in range(nt):
            usave.data[i] = i + 1

        op = Operator(Eq(u, usave), platform='nvidiaX', language='openacc',
                      opt=('buffering', 'streaming', 'orchestrate',
                           {'gpu-fit': u, 'par-tile': True, 'linearize': True}))
        op.apply(time_M=nt-1)

        assert np.array_equal(u.data, usave.data)

    def test_mapped_zero_init(self):
        """Initialize mapped device storage even when allocations are reused."""
        class ZeroMappedArray(ArrayMapped):
            _is_zero_init = True

        grid = Grid(shape=(32, 32))
        dirty = [Function(name=f'dirty{i}', grid=grid, space_order=0)
                 for i in range(4)]
        warm = Operator([Eq(f, 13 + i) for i, f in enumerate(dirty)],
                        platform='nvidiaX', language='openacc', name='DirtyDevice')

        a = ZeroMappedArray(name='a', dimensions=grid.dimensions, dtype=grid.dtype,
                            space='mapped')
        output = Function(name='output', grid=grid, space_order=0)
        op = Operator(Eq(output, a.indexify()), platform='nvidiaX', language='openacc',
                      name='ReadZeroMapped')
        assert 'acc enter data copyin(a[' in str(op)

        warm.apply()
        op.apply()
        assert np.all(output.data == 0)


class TestMPI:

    @pytest.mark.parallel(mode=2)
    def test_basic(self, mode):
        grid = Grid(shape=(6, 6))
        x, y = grid.dimensions
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid, space_order=2)
        u.data[:] = 1.

        expr = u[t, x, y-1] + u[t, x-1, y] + u[t, x, y] + u[t, x, y+1] + u[t, x+1, y]
        op = Operator(Eq(u.forward, expr), platform='nvidiaX', language='openacc')

        # Make sure we've indeed generated OpenACC+MPI code
        assert 'acc parallel' in str(op)
        assert len(op._func_table) == 5

        op(time_M=1)

        glb_pos_map = grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x]:
            assert np.all(u.data[0] == [[11., 16., 17., 17., 16., 11.],
                                        [16., 23., 24., 24., 23., 16.],
                                        [17., 24., 25., 25., 24., 17.]])
        else:
            assert np.all(u.data[0] == [[17., 24., 25., 25., 24., 17.],
                                        [16., 23., 24., 24., 23., 16.],
                                        [11., 16., 17., 17., 16., 11.]])

    @pytest.mark.parallel(mode=2)
    def test_iso_ac(self, mode):
        TestOperator().iso_acoustic(opt='advanced')

    @skipif('noacc')
    @pytest.mark.parametrize('par_tile', [False, (4, 4)])
    @pytest.mark.parallel(mode=2)
    def test_empty_subdomain(self, par_tile, mode):
        """Empty MPI owners must skip regions with unmapped subdomain storage."""
        class Boundary(SubDomain):
            name = 'boundary'
            separated = True

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('left', 12), y: y}

        grid = Grid(shape=(32, 16), topology=(2, 1))
        boundary = Boundary(grid=grid)
        state = Function(name='state', grid=boundary, space_order=0)
        state.data.fill(1)
        u = TimeFunction(name='u', grid=grid, space_order=0)

        eqs = [Eq(u.forward, u + 1),
               Eq(state, state + 1, subdomain=boundary,
                  implicit_dims=[grid.time_dim])]
        op = Operator(eqs, opt=('advanced', {'par-tile': par_tile}))
        op.apply(time_M=1)

        assert np.all(state.data == 3)
        assert np.all(u.data[0] == 2)
