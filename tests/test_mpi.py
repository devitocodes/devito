import ctypes
import pickle
from functools import cached_property

import numpy as np
import pytest

from conftest import _R, assert_blocking, assert_structure, body0
from devito import (
    NODE, Buffer, ConditionalDimension, Constant, CustomDimension, DefaultDimension,
    Dimension, Eq, Function, Grid, Inc, Ne, Operator, PrecomputedSparseFunction,
    SparseFunction, SparseTimeFunction, SubDimension, SubDomain, SubGrid,
    TensorTimeFunction, TimeFunction, VectorTimeFunction, configuration, diag, div,
    generic_derivative, grad, inner, norm, solve, switchconfig
)
from devito.arch.compiler import OneapiCompiler
from devito.data.allocators import PosixAllocator
from devito.data import LEFT, RIGHT
from devito.exceptions import InvalidArgument, mpi_raise
from devito.ir import Cluster, Interval, IterationSpace
from devito.ir.clusters.algorithms import check_halo_writes
from devito.ir.equations import LoweredEq, lower_exprs
from devito.ir.iet import (
    Call, Conditional, DummyExpr, FindNodes, FindSymbols, FindWithin, HaloSpot, Iteration,
    Switch, retrieve_iteration_tree
)
from devito.ir.support.space import Backward, Forward
from devito.mpi import MPI
from devito.mpi.distributed import INT_MAX, CustomTopology
from devito.mpi.halo_scheme import HaloScheme
from devito.mpi.routines import (
    ComputeCall, ComputeFunction, HaloUpdateCall, HaloUpdateList, HaloWaitCall, MPICall,
    MPIRegion
)
from devito.operator.operator import ArgumentsMap
from devito.passes.iet.mpi import _semantical_eq_loc_indices, _sink_halospots
from devito.tools import Bunch
from devito.types import Bundle
from devito.types.dimension import ModuloDimension, RankOffset
from examples.seismic.acoustic import acoustic_setup


class TestMPIUtils:

    @pytest.mark.parametrize('comm', [None, MPI.COMM_NULL], ids=['none', 'null'])
    @pytest.mark.parametrize('error', [None, '', 'invalid argument'])
    @pytest.mark.parametrize('exception', [ValueError, InvalidArgument])
    def test_raise_serial(self, comm, error, exception):
        if error is None:
            mpi_raise(error, exception, comm=comm)
        else:
            with pytest.raises(exception, match=f'^{error}$'):
                mpi_raise(error, exception, comm=comm)

    @pytest.mark.parametrize('failing_ranks', [(), (0,), (1,), (0, 1)])
    @pytest.mark.parallel(mode=[(2, 'basic')])
    def test_raise_collective(self, failing_ranks, mode):
        grid = Grid(shape=(16, 16))
        rank = grid.distributor.myrank
        error = f'rank {rank}' if rank in failing_ranks else None

        if failing_ranks:
            with pytest.raises(InvalidArgument, match=f'^rank {failing_ranks[0]}$'):
                mpi_raise(error, InvalidArgument, comm=grid.comm)
        else:
            mpi_raise(error, InvalidArgument, comm=grid.comm)


class TestDistributor:

    @pytest.mark.parallel(mode=[2, 4])
    def test_partitioning(self, mode):
        grid = Grid(shape=(15, 15))
        f = Function(name='f', grid=grid)

        distributor = grid.distributor
        expected = {  # nprocs -> [(rank0 shape), (rank1 shape), ...]
            2: [(8, 15), (7, 15)],
            4: [(8, 8), (8, 7), (7, 8), (7, 7)]
        }
        assert f.shape == expected[distributor.nprocs][distributor.myrank]
        assert f.size_global == 225
        assert distributor.nprocs_local == distributor.nprocs

    @pytest.mark.parallel(mode=[2, 4])
    def test_partitioning_fewer_dims(self, mode):
        """Test domain decomposition for Functions defined over a strict subset
        of grid-decomposed dimensions."""
        size_x, size_y = 16, 16
        grid = Grid(shape=(size_x, size_y))
        x, y = grid.dimensions

        # A function with fewer dimensions that in `grid`
        f = Function(name='f', grid=grid, dimensions=(x,), shape=(size_x,))

        distributor = grid.distributor
        expected = {  # nprocs -> [(rank0 shape), (rank1 shape), ...]
            2: [(8,), (8,)],
            4: [(8,), (8,), (8,), (8,)]
        }
        assert f.shape == expected[distributor.nprocs][distributor.myrank]

    @pytest.mark.parallel(mode=[2, 4])
    def test_partitioning_fewer_dims_timefunc(self, mode):
        """Test domain decomposition for Functions defined over a strict subset
        of grid-decomposed dimensions."""
        size_x, size_y = 16, 16
        grid = Grid(shape=(size_x, size_y))
        x, y = grid.dimensions

        # A function with fewer dimensions that in `grid`
        f = TimeFunction(
            name='f',
            grid=grid,
            dimensions=(grid.time_dim, x,),
            shape=(10, size_x,),
        )

        distributor = grid.distributor
        expected = {  # nprocs -> [(rank0 shape), (rank1 shape), ...]
            2: [(8,), (8,)],
            4: [(8,), (8,), (8,), (8,)]
        }
        assert len(f.shape) == 2
        assert f.shape[0] == 10
        assert f.shape[1:] == expected[distributor.nprocs][distributor.myrank]

    @pytest.mark.parallel(mode=9)
    def test_neighborhood_horizontal_2d(self, mode):
        grid = Grid(shape=(3, 3))
        x, y = grid.dimensions

        distributor = grid.distributor
        # Rank map:
        # ---------------y
        # | 0 | 1 | 2 |
        # -------------
        # | 3 | 4 | 5 |
        # -------------
        # | 6 | 7 | 8 |
        # -------------
        # |
        # x
        PN = MPI.PROC_NULL
        expected = {
            0: {x: {LEFT: PN, RIGHT: 3}, y: {LEFT: PN, RIGHT: 1}},
            1: {x: {LEFT: PN, RIGHT: 4}, y: {LEFT: 0, RIGHT: 2}},
            2: {x: {LEFT: PN, RIGHT: 5}, y: {LEFT: 1, RIGHT: PN}},
            3: {x: {LEFT: 0, RIGHT: 6}, y: {LEFT: PN, RIGHT: 4}},
            4: {x: {LEFT: 1, RIGHT: 7}, y: {LEFT: 3, RIGHT: 5}},
            5: {x: {LEFT: 2, RIGHT: 8}, y: {LEFT: 4, RIGHT: PN}},
            6: {x: {LEFT: 3, RIGHT: PN}, y: {LEFT: PN, RIGHT: 7}},
            7: {x: {LEFT: 4, RIGHT: PN}, y: {LEFT: 6, RIGHT: 8}},
            8: {x: {LEFT: 5, RIGHT: PN}, y: {LEFT: 7, RIGHT: PN}},
        }
        assert expected[distributor.myrank][x] == distributor.neighborhood[x]
        assert expected[distributor.myrank][y] == distributor.neighborhood[y]

    @pytest.mark.parallel(mode=9)
    def test_neighborhood_diagonal_2d(self, mode):
        grid = Grid(shape=(3, 3))
        x, y = grid.dimensions

        distributor = grid.distributor
        # Rank map:
        # ---------------y
        # | 0 | 1 | 2 |
        # -------------
        # | 3 | 4 | 5 |
        # -------------
        # | 6 | 7 | 8 |
        # -------------
        # |
        # x
        PN = MPI.PROC_NULL
        expected = {
            0: {(LEFT, LEFT): PN, (LEFT, RIGHT): PN, (RIGHT, LEFT): PN, (RIGHT, RIGHT): 4},  # noqa
            1: {(LEFT, LEFT): PN, (LEFT, RIGHT): PN, (RIGHT, LEFT): 3, (RIGHT, RIGHT): 5},
            2: {(LEFT, LEFT): PN, (LEFT, RIGHT): PN, (RIGHT, LEFT): 4, (RIGHT, RIGHT): PN},  # noqa
            3: {(LEFT, LEFT): PN, (LEFT, RIGHT): 1, (RIGHT, LEFT): PN, (RIGHT, RIGHT): 7},
            4: {(LEFT, LEFT): 0, (LEFT, RIGHT): 2, (RIGHT, LEFT): 6, (RIGHT, RIGHT): 8},
            5: {(LEFT, LEFT): 1, (LEFT, RIGHT): PN, (RIGHT, LEFT): 7, (RIGHT, RIGHT): PN},
            6: {(LEFT, LEFT): PN, (LEFT, RIGHT): 4, (RIGHT, LEFT): PN, (RIGHT, RIGHT): PN},  # noqa
            7: {(LEFT, LEFT): 3, (LEFT, RIGHT): 5, (RIGHT, LEFT): PN, (RIGHT, RIGHT): PN},
            8: {(LEFT, LEFT): 4, (LEFT, RIGHT): PN, (RIGHT, LEFT): PN, (RIGHT, RIGHT): PN}  # noqa
        }
        assert all(expected[distributor.myrank][i] == distributor.neighborhood[i]
                   for i in [(LEFT, LEFT), (LEFT, RIGHT), (RIGHT, LEFT), (RIGHT, RIGHT)])

    @pytest.mark.parallel(mode=[2, 4])
    def test_ctypes_neighborhood(self, mode):
        grid = Grid(shape=(4, 4))
        distributor = grid.distributor

        PN = MPI.PROC_NULL
        attrs = ['ll', 'lc', 'lr', 'cl', 'cc', 'cr', 'rl', 'rc', 'rr']
        expected = {  # nprocs -> [(rank0 xleft xright ...), (rank1 xleft ...), ...]
            2: [(PN, PN, PN, PN, 0, PN, PN, 1, PN),
                (PN, 0, PN, PN, 1, PN, PN, PN, PN)],
            4: [(PN, PN, PN, PN, 0, 1, PN, 2, 3),
                (PN, PN, PN, 0, 1, PN, 2, 3, PN),
                (PN, 0, 1, PN, 2, 3, PN, PN, PN),
                (0, 1, PN, 2, 3, PN, PN, PN, PN)]
        }

        mapper = dict(zip(
            attrs, expected[distributor.nprocs][distributor.myrank], strict=True
        ))
        obj = distributor._obj_neighborhood
        value = obj._arg_defaults(distributor.narrowest)[obj.name]
        assert all(getattr(value._obj, k) == v for k, v in mapper.items())

        # The narrowest rank along a decomposed Dimension, none past the others
        mapper = {2: {'nx': 2, 'ny': INT_MAX}, 4: {'nx': 2, 'ny': 2}}
        assert all(getattr(value._obj, k) == v
                   for k, v in mapper[distributor.nprocs].items())

    @pytest.mark.parallel(mode=[4])
    def test_custom_topology(self, mode):
        grid = Grid(shape=(15, 15))
        f = Function(name='f', grid=grid)

        # Default topology, computed by Devito
        distributor = grid.distributor
        assert distributor.topology == (2, 2)
        expected = [(8, 8), (8, 7), (7, 8), (7, 7)]
        assert f.shape == expected[distributor.myrank]
        assert f.size_global == 225

        # Now with a custom topology
        grid2 = Grid(shape=(15, 15), topology=(4, 1))
        f2 = Function(name='f', grid=grid2)

        distributor = grid2.distributor
        assert distributor.topology == (4, 1)
        expected = [(4, 15), (4, 15), (4, 15), (3, 15)]
        assert f2.shape == expected[distributor.myrank]
        assert f2.size_global == f.size_global

    @pytest.mark.parametrize('comm_size, topology, dist_topology', [
        (2, (1, '*'), (1, 2)),
        (2, ('*', '*'), (2, 1)),
        (1, (1, '*', '*'), (1, 1, 1)),
        (2, (1, '*', '*'), (1, 2, 1)),
        (2, (2, '*', '*'), (2, 1, 1)),
        (3, (1, '*', '*'), (1, 3, 1)),
        (3, ('*', '*', 1), (3, 1, 1)),
        (4, (2, '*', '*'), (2, 2, 1)),
        (4, ('*', '*', 2), (2, 1, 2)),
        (6, ('*', '*', 1), (3, 2, 1)),
        (6, (1, '*', '*'), (1, 3, 2)),
        (6, ('*', '*', '*'), (3, 2, 1)),
        (12, ('*', '*', '*'), (3, 2, 2)),
        (12, ('*', 3, '*'), (2, 3, 2)),
        (18, ('*', '*', '*'), (3, 3, 2)),
        (18, ('*', '*', 9), (2, 1, 9)),
        (18, ('*', '*', 3), (3, 2, 3)),
        (24, ('*', '*', '*'), (6, 2, 2)),
        (32, ('*', '*', '*'), (4, 4, 2)),
        (8, ('*', 1, '*'), (4, 1, 2)),
        (8, ('*', '*', 1), (4, 2, 1)),
        (8, ('*', '*', '*'), (2, 2, 2)),
        (9, ('*', '*', '*'), (3, 3, 1)),
        (11, (1, '*', '*'), (1, 11, 1)),
        (22, ('*', '*', '*'), (11, 2, 1)),
        (16, ('*', 1, '*'), (4, 1, 4)),
        (32, ('*', '*', 1), (8, 4, 1)),
        (64, ('*', '*', 1), (8, 8, 1)),
        (64, ('*', 2, 4), (8, 2, 4)),
        (128, ('*', '*', 1), (16, 8, 1)),
        (231, ('*', '*', '*'), (11, 7, 3)),
        (256, (1, '*', '*'), (1, 16, 16)),
        (256, ('*', '*', '*'), (8, 8, 4)),
        (256, ('*', '*', 2), (16, 8, 2)),
        (256, ('*', 32, 2), (4, 32, 2)),
    ])
    @pytest.mark.parallel(mode=[2])
    def test_custom_topology_v2(self, comm_size, topology, dist_topology, mode):
        dummy_comm = Bunch(size=comm_size)
        custom_topology = CustomTopology(topology, dummy_comm)
        assert custom_topology == dist_topology

    @pytest.mark.parallel(mode=[(4, 'diag2')])
    @switchconfig(topology='y')
    def test_custom_topology_fallback(self, mode):
        grid = Grid(shape=(16,))
        f = Function(name='f', grid=grid)

        # The input topology was `y` but Grid only has one axis, so we decompose
        # along that instead
        assert f.shape == (4,)


class TestSubDistributor:

    sd_specs = [('middle', 2, 1), ('left', 2), ('right', 3)]

    @pytest.mark.parametrize('sd_x', sd_specs)
    @pytest.mark.parametrize('sd_y', sd_specs)
    @pytest.mark.parallel(mode=[2])
    def test_intervals(self, sd_x, sd_y, mode):
        """
        Check the interval of indices spanned by the SubDomain is correctly calculated
        within SubDistributor. Also check that the interval of indices spanned by the
        SubDomain on each rank is correct.
        """
        def check_interval(interval, spec, size, vmin=None, vmax=None):
            if spec[0] == 'middle':
                start = spec[1]
                end = size - spec[2] - 1
            elif spec[0] == 'left':
                start = 0
                end = spec[1] - 1
            else:
                start = size - spec[1]
                end = size - 1

            if vmin:
                assert interval.start == max(start, vmin)
            else:
                assert interval.start == start

            if vmax:
                assert interval.end == min(end, vmax)
            else:
                assert interval.end == end

        class MyDomain(SubDomain):

            name = 'mydomain'

            def define(self, dimensions):
                x, y = dimensions
                return {x: sd_x, y: sd_y}

        grid = Grid(shape=(10, 10))
        md = MyDomain(grid=grid)
        d = md.distributor

        check_interval(d.subdomain_interval[0], sd_x, grid.shape[0])
        check_interval(d.subdomain_interval[1], sd_y, grid.shape[1])

        if not d.intervals[0].is_empty:
            check_interval(d.intervals[0], sd_x, grid.shape[0],
                           vmin=grid.origin_ioffset[0],
                           vmax=grid.origin_ioffset[0]+grid.shape_local[0]-1)
        if not d.intervals[1].is_empty:
            check_interval(d.intervals[1], sd_y, grid.shape[1],
                           vmin=grid.origin_ioffset[1],
                           vmax=grid.origin_ioffset[1]+grid.shape_local[1]-1)

    @pytest.mark.parametrize('sd', sd_specs)
    @pytest.mark.parallel(mode=[3])
    def test_crosses(self, sd, mode):
        """
        Check that the edges of the rank crossed by the subdomain are correctly
        identified.
        """
        class MyDomain(SubDomain):

            name = 'mydomain'

            def define(self, dimensions):
                x, y = dimensions
                return {x: sd, y: y}

        grid = Grid(shape=(10, 10))
        md = MyDomain(grid=grid)
        xi, yi = md.dimensions
        d = md.distributor

        rank = grid.distributor.comm.rank
        if sd[0] == 'middle':
            if rank == 0:
                check = {LEFT: False, RIGHT: True}
            elif rank == 1:
                check = {LEFT: True, RIGHT: True}
            else:
                check = {LEFT: True, RIGHT: False}
        else:
            check = {LEFT: False, RIGHT: False}

        assert d.crosses[xi] == check

    @pytest.mark.parametrize('sd', sd_specs)
    @pytest.mark.parallel(mode=[3])
    def test_decomposition(self, sd, mode):
        """
        Check that the subdomain is correctly decomposed.
        """
        class MyDomain(SubDomain):

            name = 'mydomain'

            def define(self, dimensions):
                x, y = dimensions
                return {x: sd, y: y}

        grid = Grid(shape=(10, 10))
        md = MyDomain(grid=grid)
        d = md.distributor

        for dec, pdec, sdi, sh in zip(
            d.decomposition,
            d.parent.decomposition,
            d.subdomain_interval,
            grid.shape,
            strict=True
        ):
            # Get the global min and max
            lower_bounds = [np.amin(i) for i in dec if i.size != 0]
            upper_bounds = [np.amax(i) for i in dec if i.size != 0]

            parent_lower_bounds = [np.amin(i) for i in pdec]
            parent_upper_bounds = [np.amax(i) for i in pdec]

            dM = np.amax(upper_bounds)
            dm = np.amin(lower_bounds)

            irange = np.arange(dm, dM+1)

            # Indices increase monotonically over correct range
            assert np.all(np.concatenate(dec) == irange)

            # Inner boundaries line up with parent decomposition
            # Skip the check if the subdomain means there are no inner boundaries
            if len(lower_bounds) > 1:
                assert np.all(parent_lower_bounds[1:] == lower_bounds[1:])
            if len(upper_bounds) > 1:
                assert np.all(parent_upper_bounds[:-1] == upper_bounds[:-1])

            # Outer boundaries line up with subdomain
            if sdi is None:
                assert lower_bounds[0] == 0
                assert upper_bounds[-1] == sh - 1
            else:
                assert lower_bounds[0] == sdi.start
                assert upper_bounds[-1] == sdi.end


class TestFunction:

    @pytest.mark.parallel(mode=2)
    def test_halo_exchange_bilateral(self, mode):
        """
        Test halo exchange between two processes organised in a 2x1 cartesian grid.

        On the left, the initial ``data_with_inhalo``; on the right, the situation
        after the halo exchange.

               rank0               rank0
            0 0 0 0 0 0         0 0 0 0 0 0
            0 1 1 1 1 0         0 1 1 1 1 0
            0 1 1 1 1 0         0 1 1 1 1 0
            0 1 1 1 1 0         0 1 1 1 1 0
            0 1 1 1 1 0         0 1 1 1 1 0
            0 0 0 0 0 0         0 2 2 2 2 0
                         ---->
               rank1               rank1
            0 0 0 0 0 0         0 1 1 1 1 0
            0 2 2 2 2 0         0 2 2 2 2 0
            0 2 2 2 2 0         0 2 2 2 2 0
            0 2 2 2 2 0         0 2 2 2 2 0
            0 2 2 2 2 0         0 2 2 2 2 0
            0 0 0 0 0 0         0 0 0 0 0 0
        """
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions

        f = Function(name='f', grid=grid)
        f.data[:] = grid.distributor.myrank + 1

        # Now trigger a halo exchange...
        f.data_with_halo   # noqa

        glb_pos_map = grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x]:
            assert np.all(f.data_ro_domain[:] == 1.)
            assert np.all(f._data_ro_with_inhalo[-1, 1:-1] == 2.)
            assert np.all(f._data_ro_with_inhalo[0, :] == 0.)
        else:
            assert np.all(f.data_ro_domain[:] == 2.)
            assert np.all(f._data_ro_with_inhalo[0, 1:-1] == 1.)
            assert np.all(f._data_ro_with_inhalo[-1, :] == 0.)
        assert np.all(f._data_ro_with_inhalo[:, 0] == 0.)
        assert np.all(f._data_ro_with_inhalo[:, -1] == 0.)

    @pytest.mark.parallel(mode=2)
    def test_halo_exchange_bilateral_asymmetric(self, mode):
        """
        Test halo exchange between two processes organised in a 2x1 cartesian grid.

        In this test, the size of left and right halo regions have different size.

        On the left, the initial ``data_with_inhalo``; on the right, the situation
        after the halo exchange.

                rank0                 rank0
            0 0 0 0 0 0 0         0 0 0 0 0 0 0
            0 1 1 1 1 0 0         0 1 1 1 1 0 0
            0 1 1 1 1 0 0         0 1 1 1 1 0 0
            0 1 1 1 1 0 0         0 1 1 1 1 0 0
            0 1 1 1 1 0 0         0 1 1 1 1 0 0
            0 0 0 0 0 0 0         0 2 2 2 2 0 0
            0 0 0 0 0 0 0         0 2 2 2 2 0 0
                           ---->
                rank1                 rank1
            0 0 0 0 0 0 0         0 1 1 1 1 0 0
            0 2 2 2 2 0 0         0 2 2 2 2 0 0
            0 2 2 2 2 0 0         0 2 2 2 2 0 0
            0 2 2 2 2 0 0         0 2 2 2 2 0 0
            0 2 2 2 2 0 0         0 2 2 2 2 0 0
            0 0 0 0 0 0 0         0 0 0 0 0 0 0
            0 0 0 0 0 0 0         0 0 0 0 0 0 0
        """
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions

        f = Function(name='f', grid=grid, space_order=(1, 1, 2))
        f.data[:] = grid.distributor.myrank + 1

        # Now trigger a halo exchange...
        f.data_with_halo   # noqa

        glb_pos_map = grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x]:
            assert np.all(f.data_ro_domain[:] == 1.)
            assert np.all(f._data_ro_with_inhalo[-2:, 1:-2] == 2.)
            assert np.all(f._data_ro_with_inhalo[0:1, :] == 0.)
        else:
            assert np.all(f.data_ro_domain[:] == 2.)
            assert np.all(f._data_ro_with_inhalo[:1, 1:-2] == 1.)
            assert np.all(f._data_ro_with_inhalo[-2:, :] == 0.)
        assert np.all(f._data_ro_with_inhalo[:, :1] == 0.)
        assert np.all(f._data_ro_with_inhalo[:, -2:] == 0.)

    @pytest.mark.parallel(mode=4)
    def test_halo_exchange_quadrilateral(self, mode):
        """
        Test halo exchange between four processes organised in a 2x2 cartesian grid.

        The initial ``data_with_inhalo`` looks like:

               rank0           rank1
            0 0 0 0 0 0     0 0 0 0 0 0
            0 1 1 1 1 0     0 2 2 2 2 0
            0 1 1 1 1 0     0 2 2 2 2 0
            0 1 1 1 1 0     0 2 2 2 2 0
            0 1 1 1 1 0     0 2 2 2 2 0
            0 0 0 0 0 0     0 0 0 0 0 0

               rank2           rank3
            0 0 0 0 0 0     0 0 0 0 0 0
            0 3 3 3 3 0     0 4 4 4 4 0
            0 3 3 3 3 0     0 4 4 4 4 0
            0 3 3 3 3 0     0 4 4 4 4 0
            0 3 3 3 3 0     0 4 4 4 4 0
            0 0 0 0 0 0     0 0 0 0 0 0

        After the halo exchange, the following is expected and tested for:

               rank0           rank1
            0 0 0 0 0 0     0 0 0 0 0 0
            0 1 1 1 1 2     1 2 2 2 2 0
            0 1 1 1 1 2     1 2 2 2 2 0
            0 1 1 1 1 2     1 2 2 2 2 0
            0 1 1 1 1 2     1 2 2 2 2 0
            0 3 3 3 3 4     3 4 4 4 4 0

               rank2           rank3
            0 1 1 1 1 2     1 2 2 2 2 0
            0 3 3 3 3 4     3 4 4 4 4 0
            0 3 3 3 3 4     3 4 4 4 4 0
            0 3 3 3 3 4     3 4 4 4 4 0
            0 3 3 3 3 4     3 4 4 4 4 0
            0 0 0 0 0 0     0 0 0 0 0 0
        """
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions

        f = Function(name='f', grid=grid)
        f.data[:] = grid.distributor.myrank + 1

        # Now trigger a halo exchange...
        f.data_with_halo   # noqa

        glb_pos_map = grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert np.all(f._data_ro_with_inhalo[0] == 0.)
            assert np.all(f._data_ro_with_inhalo[:, 0] == 0.)
            assert np.all(f._data_ro_with_inhalo[1:-1, -1] == 2.)
            assert np.all(f._data_ro_with_inhalo[-1, 1:-1] == 3.)
            assert f._data_ro_with_inhalo[-1, -1] == 4.
        elif LEFT in glb_pos_map[x] and RIGHT in glb_pos_map[y]:
            assert np.all(f._data_ro_with_inhalo[0] == 0.)
            assert np.all(f._data_ro_with_inhalo[:, -1] == 0.)
            assert np.all(f._data_ro_with_inhalo[1:-1, 0] == 1.)
            assert np.all(f._data_ro_with_inhalo[-1, 1:-1] == 4.)
            assert f._data_ro_with_inhalo[-1, 0] == 3.
        elif RIGHT in glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert np.all(f._data_ro_with_inhalo[-1] == 0.)
            assert np.all(f._data_ro_with_inhalo[:, 0] == 0.)
            assert np.all(f._data_ro_with_inhalo[1:-1, -1] == 4.)
            assert np.all(f._data_ro_with_inhalo[0, 1:-1] == 1.)
            assert f._data_ro_with_inhalo[0, -1] == 2.
        else:
            assert np.all(f._data_ro_with_inhalo[-1] == 0.)
            assert np.all(f._data_ro_with_inhalo[:, -1] == 0.)
            assert np.all(f._data_ro_with_inhalo[1:-1, 0] == 3.)
            assert np.all(f._data_ro_with_inhalo[0, 1:-1] == 2.)
            assert f._data_ro_with_inhalo[0, 0] == 1.

    @pytest.mark.parallel(mode=4)
    @pytest.mark.parametrize('shape,expected', [
        ((15, 15), [((0, 8), (0, 8)), ((0, 8), (8, 15)),
                    ((8, 15), (0, 8)), ((8, 15), (8, 15))]),
    ])
    def test_local_indices(self, shape, expected, mode):
        grid = Grid(shape=shape)
        f = Function(name='f', grid=grid)

        assert all(
            i == slice(*j)
            for i, j in zip(
                f.local_indices,
                expected[grid.distributor.myrank],
                strict=True
            )
        )

    @pytest.mark.parallel(mode=4)
    @pytest.mark.parametrize('shape', [(2,), (2, 3), (4, 5, 6)])
    def test_mpi4py_nodevmpi(self, shape, mode):

        with switchconfig(mpi=False):
            # Mimic external mpi init
            MPI.Init()
            # Check that internal Function work correctly
            grid = Grid(shape=shape)
            f = Function(name="f", grid=grid, space_order=1)
            assert f.data.shape == shape
            assert f.data_with_halo.shape == tuple(s+2 for s in shape)
            assert f.data._local.shape == shape
            MPI.Finalize()


class NaNAllocator(PosixAllocator):

    """Hand out memory full of NaN, as reused memory may hold."""

    def _alloc_C_libcall(self, size, ctype):
        pointer, memfree_args = super()._alloc_C_libcall(size, ctype)
        ctypes.memset(pointer, 0xff, size*ctypes.sizeof(ctype))
        return pointer, memfree_args


class NarrowLeft(SubDomain):

    """A left slab along `axis`, spanning three of four narrow ranks."""

    name = 'narrowleft'

    def __init__(self, axis, **kwargs):
        self.axis = axis
        super().__init__(**kwargs)

    def define(self, dimensions):
        return {d: ('left', 20) if i == self.axis else d
                for i, d in enumerate(dimensions)}


ALL_MODES = ('basic', 'diag', 'diag2', 'overlap', 'overlap2', 'full')


def narrow_flux(c, u):
    """A nested derivative, reading as far as the halo of `u`."""
    return sum((c*u.diff(d)).diff(d) for d in u.grid.dimensions)


def narrow_run(shape, kwargs, allocator=None):
    """
    A plain stencil, a nested derivative, a nested derivative on a SubDomain
    and an increment, reading up to twice the 7- or 6-point ranks of `shape`.
    """
    # Unit spacing, for a stable update
    extent = tuple(i - 1. for i in shape)
    grid = Grid(shape=shape, extent=extent, dtype=np.float64, **kwargs)
    rng = np.random.default_rng(0)
    c = Function(name='c', grid=grid, space_order=8, allocator=allocator)
    c.data[:] = 0.5 + 0.3*rng.random(shape)
    fields = [TimeFunction(name=f'u{i}', grid=grid, space_order=8,
                           allocator=allocator) for i in range(3)]
    for u in fields:
        u.data[0] = rng.standard_normal(shape)

    plain, nested, side = fields
    acc = Function(name='acc', grid=grid, space_order=8, allocator=allocator)
    eqns = [Eq(plain.forward, plain + 0.1*plain.laplace),
            Eq(nested.forward, nested + 0.1*narrow_flux(c, nested)),
            Eq(side.forward, side + 0.1*narrow_flux(c, side),
               subdomain=NarrowLeft(shape.index(max(shape)), grid=grid)),
            Inc(acc, narrow_flux(c, nested))]
    Operator(eqns)(time_M=4)
    return grid, [f.data_gather() for f in (*fields, acc)]


def assert_as_serial(distributed, serial):
    """
    As serial to a few ulps: along the innermost Dimension, the local extent
    changes the vector remainder loops and so the rounding, a missing halo
    point costs orders more.
    """
    if MPI.COMM_WORLD.rank == 0:
        for i, j in zip(distributed, serial, strict=True):
            assert np.allclose(i, j, rtol=0, atol=8*np.finfo(j.dtype).eps*abs(j).max())


class TestNarrowRanks:

    """Ranks narrower than the halo, which an exchange alone does not cross."""

    @pytest.mark.parallel(mode=[(4, m) for m in ALL_MODES])
    @pytest.mark.parametrize('shape, topology', [
        ((26, 12), (4, 1)), ((12, 26), (1, 4)),
        ((26, 8, 8), (4, 1, 1)), ((8, 26, 8), (1, 4, 1)), ((8, 8, 26), (1, 1, 4))
    ])
    def test_stencils(self, shape, topology, mode):
        """Ranks of 7 and 6 points, a halo of 8: as serial."""
        grid, distributed = narrow_run(shape, {'topology': topology})
        assert min(len(i) for i in grid.distributor.glb_numb) < 8
        _, serial = narrow_run(shape, {'comm': MPI.COMM_SELF})
        assert_as_serial(distributed, serial)

    @pytest.mark.parallel(mode=[(4, m) for m in ALL_MODES])
    def test_rounds_at_runtime(self, mode):
        """
        The rounds of exchanges are read at runtime from the neighborhood: an
        Operator built once runs as serial on ranks of 16, then 3 or 2, then
        7 or 6 points, a halo of 8 taking 1, 4 and 2 rounds, while its code
        loops over `nrounds` and holds no count. Built on a wider decomposition,
        it has the same neighborhood and code.
        """
        def make(n, comm=None):
            kwargs = {'comm': comm} if comm else {'topology': (4, 1)}
            grid = Grid(shape=(n, 12), extent=(n - 1., 11.), dtype=np.float64,
                        **kwargs)
            u = TimeFunction(name='u', grid=grid, space_order=8)
            u.data[0] = np.random.default_rng(n).standard_normal(grid.shape)
            return u

        u = make(26)
        op = Operator(Eq(u.forward, u + 0.1*u.laplace))

        code = str(op)
        assert 'for (int ir = 0; ir <= nrounds' in code
        assert '(7 / (int)(nb->nx)) + 1' in code

        wide = make(64)
        nb = u.grid.distributor._obj_neighborhood
        assert wide.grid.distributor._obj_neighborhood == nb
        assert pickle.loads(pickle.dumps(nb)) == nb
        assert str(Operator(Eq(wide.forward, wide + 0.1*wide.laplace))) == code

        for n, rounds in [(64, 1), (10, 4), (26, 2)]:
            v = make(n)
            distributor = v.grid.distributor
            assert distributor.exchange_rounds(distributor.dimensions[0], 8) == rounds
            op.apply(u=v, time_M=4)

            w = make(n, MPI.COMM_SELF)
            op.apply(u=w, time_M=4)
            assert_as_serial([v.data_gather()], [w.data_gather()])

    @pytest.mark.parallel(mode=[(4, 'basic'), (4, 'overlap2')])
    def test_uninitialized_halo(self, mode):
        """
        A rank narrower than the halo sends on part of its own halo, which
        must start zeroed whatever memory it is allocated.
        """
        shape = (26, 12)
        _, distributed = narrow_run(shape, {'topology': (4, 1)}, NaNAllocator())
        _, serial = narrow_run(shape, {'comm': MPI.COMM_SELF})
        assert_as_serial(distributed, serial)

        grid = Grid(shape=shape, topology=(4, 1))
        f = Function(name='f', grid=grid, space_order=8, allocator=NaNAllocator())
        assert np.all(f.data == 0)
        assert np.all(f._data.view(np.ndarray) == 0)

    @pytest.mark.parallel(mode=[(4, 'overlap')])
    def test_regions(self, mode):
        """
        The CORE of a rank narrower than OWNED is empty, the OWNED regions
        partition the DOMAIN, not to compute a point twice, and all are within
        a point of it, as the loops over a SubDimension and the CIRE halo of
        the temporaries start from either bound.
        """
        grid = Grid(shape=(26,), topology=(4,))
        x, = grid.dimensions
        f = Function(name='f', grid=grid, space_order=8)
        eq = LoweredEq(Eq(f[x], f[x-8] + f[x+8]))
        hs = HaloScheme([eq], eq.ispace)

        regions = (hs.omapper.core,) + tuple(r for _, r in hs.omapper.owned)
        region = MPIRegion('reg', 'region', (x,), regions)
        x_M = grid.distributor.shape[0] - 1
        region._arg_values(args=ArgumentsMap({'x_m': 0, 'x_M': x_M}, grid, None))

        core = region.value[0]
        assert core.x_m > core.x_M
        for r in region.value:
            assert 0 <= r.x_m <= x_M + 1
            assert -1 <= r.x_M <= x_M

        points = [i for r in region.value[1:] for i in range(r.x_m, r.x_M + 1)]
        assert sorted(points) == list(range(x_M + 1))

    @pytest.mark.parallel(mode=4)
    def test_data_with_halo(self, mode):
        """
        `data_with_halo` is partitioned as its Decomposition, the halo past
        the domain held by the edge ranks alone, and the halo exchange fills
        the rest across narrow ranks.
        """
        n, halo = 26, 8
        grid = Grid(shape=(n, 12), topology=(4, 1))
        f = Function(name='f', grid=grid, space_order=halo)
        glb = np.repeat(np.arange(n + 2*halo, dtype=f.dtype)[:, None], 12 + 2*halo,
                        axis=1)
        f.data_with_halo[:] = glb

        rows = grid.distributor.glb_numb[0]
        start = rows[0] + halo*(rows[0] > 0)
        stop = rows[-1] + halo + 1 + halo*(rows[-1] == n - 1)
        assert np.array_equal(np.asarray(f.data_ro_with_halo), glb[start:stop])

        # Accessed to write, it exchanges the halo first
        assert np.array_equal(f._data_with_inhalo, glb[rows[0]:rows[-1] + 2*halo + 1])


class TestSparseFunction:

    @pytest.mark.parallel(mode=4)
    @pytest.mark.parametrize('shape, coords, points', [
        ((4, 4), ((1., 1.), (1., 3.), (3., 1.), (3., 3.)), 1),
        ((8, ), ((1.,), (3.,), (5.,), (7.,)), 1),
        ((8, ), ((1.,), (2.,), (3.,), (4.,), (5.,), (6.,), (7.,), (8.,)), 2)
    ])
    def test_ownership(self, shape, coords, points, mode):
        """Given a sparse point ``p`` with known coordinates, this test checks
        that the MPI rank owning ``p`` is retrieved correctly."""
        grid = Grid(shape=shape, extent=shape)

        sf = SparseFunction(name='sf', grid=grid, npoint=len(coords), coordinates=coords)

        # The domain decomposition is so that the i-th MPI rank gets exactly one
        # sparse point `p` and, incidentally, `p` is logically owned by `i`
        assert len(sf.gridpoints) == points
        ownership = grid.distributor.glb_to_rank(sf.gridpoints)
        assert list(ownership.keys()) == [grid.distributor.myrank]

    @pytest.mark.parallel(mode=4)
    @pytest.mark.parametrize('coords,expected,expectedinds', [
        ([(0.5, 0.5), (1.5, 2.5), (1.5, 1.5), (2.5, 1.5)], [[0.], [1.], [2.], [3.]],
         [(slice(0, 1), ), (slice(1, 2), ), (slice(2, 3), ), (slice(3, 4), )]),
        ([(1.5, 1.5), ], [[], [], [], [0.]],
         [(slice(0, -1), ), (slice(0, -1), ), (slice(0, -1), ), (slice(0, 1), )])
    ])
    def test_local_indices(self, coords, expected, expectedinds, mode):
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))

        data = np.array([0., 1., 2., 3.])
        coords = np.array(coords)
        sf = SparseFunction(name='sf', grid=grid, npoint=len(coords))

        # Each of the 4 MPI ranks get one (randomly chosen) sparse point if using 4 points
        # If we are only using 1 point, only the last mpi rank receives a sparse point
        npointexpected = 1 if len(coords) == 4 else (grid.distributor.myrank+1)//4
        assert sf.npoint == npointexpected

        sf.coordinates.data[:] = coords
        sf.data[:] = data
        expected = np.array(expected[grid.distributor.myrank])
        assert np.all(sf.data == expected)
        expectedinds = expectedinds[grid.distributor.myrank]
        assert sf.local_indices == expectedinds

    @pytest.mark.parallel(mode=[1, 4])
    @pytest.mark.parametrize('order', ['C', 'F'])
    def test_sparse_time_data_advanced_indexing(self, mode, order):
        """Rank-local external traces labeled by global sparse indices are routed."""
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))
        nt, npoint = 3, 8
        rec = SparseTimeFunction(name="rec", grid=grid, nt=nt, npoint=npoint)

        local_sparse = np.arange(npoint)[rec.local_indices[-1]]
        global_data = np.arange(nt*npoint, dtype=rec.dtype).reshape(nt, npoint)
        expected_local = global_data[:, local_sparse]

        rank = grid.distributor.myrank
        trace_index = np.array_split(np.arange(npoint)[::-1],
                                     grid.distributor.nprocs)[rank]
        trace_data = np.array(global_data[:, trace_index], order=order)

        rec.data_local[:, :] = 0
        rec.data[:, trace_index] = trace_data
        assert np.all(rec.data_local == expected_local)
        assert np.all(rec.data[:, trace_index] == trace_data)

    @pytest.mark.parallel(mode=4)
    def test_sparse_coordinates_advanced_indexing(self, mode):
        """Coordinates (a vector payload per point) route the same way."""
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))
        npoint = 2
        sf = SparseFunction(name="sf", grid=grid, npoint=npoint)

        rank = grid.distributor.myrank
        point_index = np.array([1, 0]) if rank == 0 else np.empty(0, dtype=np.int64)
        global_coords = np.arange(npoint*grid.dim, dtype=sf.coordinates.dtype)
        global_coords = global_coords.reshape(npoint, grid.dim)

        sf.coordinates.data[point_index] = global_coords[point_index]
        local = sf.coordinates.local_indices                 # (sparse slice, dim slice)
        assert np.all(sf.coordinates.data == global_coords[local])
        assert np.all(sf.coordinates.data[point_index] == global_coords[point_index])

    @pytest.mark.parallel(mode=4)
    def test_scatter_gather(self, mode):
        """
        Test scattering and gathering of sparse data from and to a single MPI rank.

        The initial data distribution (A, B, C, and D are generic values) looks like:

               rank0           rank1           rank2           rank3
                [D]             [C]             [B]             [A]

        Logically (i.e., given point coordinates and domain decomposition), A belongs
        to rank0, B belongs to rank1, etc. Thus, after scattering, the data distribution
        is expected to be:

               rank0           rank1           rank2           rank3
                [A]             [B]             [C]             [D]

        Then, locally on each rank, a trivial *2 multiplication is performed:

               rank0           rank1           rank2           rank3
               [A*2]           [B*2]           [C*2]           [D*2]

        Finally, we gather the data values and we get:

               rank0           rank1           rank2           rank3
               [D*2]           [C*2]           [B*2]           [A*2]
        """
        grid = Grid(shape=(4, 4), extent=(4.0, 4.0))

        # Initialization
        data = np.array([3, 2, 1, 0])
        coords = np.array([(3., 3.), (3., 1.), (1., 3.), (1., 1.)])
        sf = SparseFunction(name='sf', grid=grid, npoint=len(coords), coordinates=coords)
        sf.data[:] = data

        # Scatter
        loc_data = sf._dist_scatter()[sf]
        loc_coords = sf._dist_scatter()[sf.coordinates]
        assert len(loc_data) == 1
        assert loc_data[0] == grid.distributor.myrank
        # Do some local computation
        loc_data = loc_data*2

        # Gather
        sf._dist_data_gather(loc_data)
        assert len(sf.data) == 1
        assert np.all(sf.data == data[sf.local_indices]*2)

        sf._dist_subfunc_gather(loc_coords, sf.coordinates)
        assert sf.coordinates.data.shape == (1, 2)
        assert np.all(sf.coordinates.data == coords[sf.local_indices[0], :])

    @pytest.mark.parallel(mode=4)
    @switchconfig(condition=isinstance(configuration['compiler'],
                  (OneapiCompiler)), safe_math=True)
    def test_sparse_coords(self, mode):
        grid = Grid(shape=(21, 31, 21), extent=(20, 30, 20))
        x, y, z = grid.dimensions

        coords = np.zeros((21*31, 3))
        coords[:, 0] = np.asarray([i for i in range(21) for j in range(31)])
        coords[:, 1] = np.asarray([j for i in range(21) for j in range(31)])
        sf = SparseFunction(name="s", grid=grid, coordinates=coords, npoint=21*31)

        u = Function(name="u", grid=grid, space_order=1)
        u.data[:, :, 0] = np.reshape(np.asarray([i+j for i in range(21)
                                                 for j in range(31)]), (21, 31))

        op = Operator(sf.interpolate(u))
        op.apply()

        for i in range(21*31):
            coords_loc = sf.coordinates.data[i, 1]
            if coords_loc is not None:
                coords_loc += sf.coordinates.data[i, 0]
            assert sf.data[i] == coords_loc

    @pytest.mark.parallel(mode=4)
    def test_sparse_coords_issue1823(self, mode):
        grid = Grid((101, 101, 101), extent=(1000, 1000, 1000))
        coords = np.array([[1000., 0., 900.], [1000., 300., 700.],
                           [1000., 500., 500.], [1000., 700., 300.],
                           [1000., 900., 0.], [1000., 0., 850.]])
        rec = SparseTimeFunction(name="s", grid=grid, coordinates=coords,
                                 nt=10, npoint=6)
        ref = SparseTimeFunction(name="s1", grid=grid, coordinates=coords,
                                 nt=10, npoint=6)
        u = TimeFunction(name="u", grid=grid, space_order=1)

        Operator([Eq(u, u+1)]+rec.interpolate(u))()

        assert np.allclose(rec.coordinates.data[:], ref.coordinates.data)

    @pytest.mark.parallel(mode=4)
    @pytest.mark.parametrize('r', [2])
    def test_precomputed_sparse(self, r, mode):
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))

        coords = np.array([(1.0, 1.0), (2.0, 2.0), (1.0, 2.0), (2.0, 1.0)])
        points = np.array([(1, 1), (2, 2), (1, 2), (2, 1)])
        coeffs = np.ones((4, 2, r))

        sf1 = PrecomputedSparseFunction(name="sf1", grid=grid, coordinates=coords,
                                        npoint=4, interpolation_coeffs=coeffs, r=r)
        sf2 = PrecomputedSparseFunction(name="sf2", grid=grid, gridpoints=points,
                                        npoint=4, interpolation_coeffs=coeffs, r=r)

        assert sf1.npoint == 1
        assert sf2.npoint == 1
        assert np.all(sf1.coordinates.data.shape == (1, 2))
        assert np.all(sf2.gridpoints.data.shape == (1, 2))
        assert np.all(sf1._coords_indices == sf2.gridpoints_data)
        assert np.all(sf1.interpolation_coeffs.shape == (1, 2, r))
        assert np.all(sf2.interpolation_coeffs.shape == (1, 2, r))

        u = Function(name="u", grid=grid, space_order=r)
        u._data_with_outhalo[:] = 1
        Operator(sf2.interpolate(u))()
        assert np.all(sf2.data == 4)
        Operator(sf1.interpolate(u))()
        assert np.all(sf1.data == 4)

    @pytest.mark.parallel(mode=4)
    def test_sparse_first(self, mode):
        """
        Tests custom sprase function with sparse dimension as first index.
        """

        class SparseFirst(SparseFunction):
            """ Custom sparse class with the sparse dimension as the first one"""
            _sparse_position = 0

        dr = Dimension("cd")
        ds = DefaultDimension("ps", default_value=3)
        grid = Grid((11, 11))
        dims = grid.dimensions
        s = SparseFirst(name="s", grid=grid, npoint=4, dimensions=(dr, ds), shape=(4, 3),
                        coordinates=[[.1, .1], [.2, .2], [.3, .3], [.5, .5]])

        # Check dimensions and shape are correctly initialized
        assert s.indices[s._sparse_position] == dr
        assert s.shape == (1, 3)
        assert s.coordinates.indices[0] == dr

        # Operator
        u = TimeFunction(name="u", grid=grid, time_order=1)
        fs = Function(name="fs", grid=grid, dimensions=(*dims, ds), shape=(11, 11, 3))

        eqs = [Eq(u.forward, u+1), Eq(fs, u)]
        # No time dependence so need the implicit dim
        rec = s.interpolate(expr=s+fs, implicit_dims=grid.stepping_dim)
        op = Operator(eqs + rec)

        # Check generated code -- expected one halo exchange
        assert len(FindNodes(Call).visit(op)) == 1

        op(time_M=10)
        expected = 10*11/2  # n (n+1)/2
        assert np.allclose(s.data, expected)

    @pytest.mark.parallel(mode=[(4, 'diag2')])
    def test_no_grid_dim_slow(self, mode):
        shape = (12, 13, 14)
        nfreq = 5
        nrec = 2

        grid = Grid(shape=shape)
        f = DefaultDimension(name="f", default_value=nfreq)

        u = Function(name="u", grid=grid, dimensions=(*grid.dimensions, f),
                     shape=(*shape, nfreq), space_order=2)
        u.data.fill(1)

        class CoordSlowSparseFunction(SparseFunction):
            _sparse_position = 0

        r = Dimension(name="r")
        s = CoordSlowSparseFunction(name="s", grid=grid, dimensions=(r, f),
                                    shape=(nrec, nfreq), npoint=nrec)

        rec_eq = s.interpolate(expr=u)

        op = Operator([Eq(u, 1)] + rec_eq)

        # Check generated code -- expected one halo exchange
        assert len(FindNodes(Call).visit(op)) == 1

        op.apply()
        assert np.all(s.data == 1)

    @pytest.mark.parallel(mode=4)
    def test_no_grid_dim_slow_time(self, mode):
        shape = (12, 13, 14)
        nfreq = 5
        nrec = 2

        grid = Grid(shape=shape)
        t = grid.stepping_dim
        f = DefaultDimension(name="f", default_value=nfreq)

        u = TimeFunction(name="u", grid=grid, dimensions=(t, *grid.dimensions, f),
                         shape=(2, *shape, nfreq), space_order=2)

        class CoordSlowSparseFunction(SparseTimeFunction):
            _sparse_position = 0

        r = Dimension(name="r")
        s = CoordSlowSparseFunction(name="s", grid=grid, dimensions=(r, f),
                                    shape=(nrec, nfreq), npoint=nrec, nt=5)

        rec_eq = s.interpolate(expr=u)

        op = Operator([Eq(u, 1)] + rec_eq)

        # Check generated code -- expected one halo exchange
        assert len(FindNodes(Call).visit(op)) == 1

        op.apply(time_M=5)
        assert np.all(s.data == 1)

    @pytest.mark.parallel(mode=[2, 4])
    @pytest.mark.parametrize('ndim', [1, 2, 3])
    @pytest.mark.parametrize('interpolation,radius',
                             [('nearest', 0), ('linear', 1), ('sinc', 4)])
    def test_rank_map_equivalence(self, mode, ndim, interpolation, radius):
        """Send each point to every rank owning a cell in its interpolation stencil."""
        grid = Grid(shape=(9,)*ndim, extent=(1.,)*ndim)
        # Include partition boundaries and coordinates outside the global domain
        coordinates = np.array([[value + (axis % 2)*0.125 for axis in range(ndim)]
                                for value in (-0.25, 0., 0.125, 0.49, 0.5, 0.875,
                                              1., 1.25)],
                               dtype=np.float32)
        src = SparseFunction(name='support_src', grid=grid, npoint=len(coordinates),
                             interpolation=interpolation, r=radius)
        src.coordinates.data[:] = coordinates
        plain = Function(name='support_plain', grid=grid, space_order=8)
        shifted = Function(name='support_shifted', grid=grid, space_order=8,
                           staggered=grid.dimensions)
        Operator(src.inject(field=(plain, shifted), expr=src), name='SparseSupport')

        # Reference: enumerate all stencil cells, including the half-cell shift
        expected = grid.distributor.glb_to_rank(src._support) or {}
        assert src._dist_datamap == expected

    @pytest.mark.parallel(mode=[2, 4])
    @pytest.mark.parametrize('override', [False, True])
    def test_staggered_injection_support(self, mode, override):
        """Half-cell shifts must redistribute across partition boundaries."""
        grid = Grid(shape=(64,), extent=(63/32,))
        coordinate = 2/grid.distributor.nprocs
        x, = grid.dimensions
        u = Function(name='u', grid=grid, space_order=2, staggered=x)
        u.data[:] = 0
        src = SparseFunction(name='src', grid=grid, npoint=1)
        src.coordinates.data[:] = coordinate
        src.data[:] = 1
        op = Operator(src.inject(field=u, expr=src))
        if override:
            replacement = SparseFunction(name='replacement', grid=grid, npoint=1)
            replacement.coordinates.data[:] = coordinate
            replacement.data[:] = 1
            op(src=replacement)
        else:
            op()

        total = MPI.COMM_WORLD.allreduce(float(np.asarray(u.data).sum()), op=MPI.SUM)
        assert np.isclose(total, 1, rtol=0, atol=1e-7)

    @pytest.mark.parallel(mode=4)
    @pytest.mark.parametrize('interpolation', ['nearest', 'linear'])
    def test_staggered_support_union(self, mode, interpolation):
        grid = Grid(shape=(8, 8), extent=(7., 7.), topology=(2, 2))
        x, y = grid.dimensions
        u = Function(name='ux', grid=grid, space_order=2, staggered=x)
        v = Function(name='uy', grid=grid, space_order=2, staggered=y)
        src = SparseFunction(name='src', grid=grid, npoint=1,
                             interpolation=interpolation)
        src.coordinates.data[:] = 4.
        Operator(src.inject(field=(u, v), expr=src), name='SparseSupportUnion')

        # Boxing the union would also send the point to rank 0
        ranks = (1, 2) if interpolation == 'nearest' else (1, 2, 3)
        expected = {r: [0] for r in ranks} if src.npoint else {}
        assert src._dist_datamap == expected


class TestOperatorSimple:

    @pytest.mark.parallel(mode=[2, 4])
    @pytest.mark.parametrize('side', ['left', 'right'])
    def test_subdomain_side_spanning_ranks(self, side, mode):
        """
        A left or right SubDomain spanning ranks exchanges the halos its
        stencils read across them.
        """
        class Side(SubDomain):
            name = 'side'

            def define(self, dimensions):
                x, y = dimensions
                return {x: (side, 13), y: ('middle', 4, 4)}

        results = []
        for kwargs in ({'topology': (mode, 1)}, {'comm': MPI.COMM_SELF}):
            grid = Grid(shape=(32, 16), dtype=np.float64, **kwargs)
            region = Side(grid=grid)
            u = TimeFunction(name='u', grid=grid, space_order=8)
            psi = TimeFunction(name='psi', grid=grid, space_order=8)
            u.data[:] = np.random.default_rng(0).random(u.shape_global)
            Operator([Eq(psi.forward, 0.5*psi + u.dx, subdomain=region),
                      Eq(u.forward, u + 0.1*psi.forward.dx, subdomain=region)])(
                          time_M=1)
            results.append(u.data_gather())

        if MPI.COMM_WORLD.rank == 0:
            assert np.allclose(results[0], results[1], rtol=0, atol=1e-12)

    @pytest.mark.parallel(mode=[2, 4, 8])
    def test_trivial_eq_1d(self, mode):
        grid = Grid(shape=(32,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid)
        f.data_with_halo[:] = 1.

        op = Operator(Eq(f.forward, f[t, x-1] + f[t, x+1] + 1))
        op.apply(time=1)

        assert np.all(f.data_ro_domain[1] == 3.)
        if f.grid.distributor.myrank == 0:
            assert f.data_ro_domain[0, 0] == 5.
            assert np.all(f.data_ro_domain[0, 1:] == 7.)
        elif f.grid.distributor.myrank == f.grid.distributor.nprocs - 1:
            assert f.data_ro_domain[0, -1] == 5.
            assert np.all(f.data_ro_domain[0, :-1] == 7.)
        else:
            assert np.all(f.data_ro_domain[0] == 7.)

    @pytest.mark.parallel(mode=[2])
    def test_trivial_eq_1d_asymmetric(self, mode):
        grid = Grid(shape=(32,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid)
        f.data_with_halo[:] = 1.

        op = Operator(Eq(f.forward, f[t, x+1] + 1))
        op.apply(time=1)

        assert np.all(f.data_ro_domain[1] == 2.)
        if f.grid.distributor.myrank == 0:
            assert np.all(f.data_ro_domain[0] == 3.)
        else:
            assert np.all(f.data_ro_domain[0, :-1] == 3.)
            assert f.data_ro_domain[0, -1] == 2.

    @pytest.mark.parallel(mode=2)
    def test_trivial_eq_1d_save(self, mode):
        grid = Grid(shape=(32,))
        x = grid.dimensions[0]
        time = grid.time_dim

        f = TimeFunction(name='f', grid=grid, save=5)
        f.data_with_halo[:] = 1.

        op = Operator(Eq(f.forward, f[time, x-1] + f[time, x+1] + 1))
        op.apply()

        time_M = op._prepare_arguments()['time_M']

        assert np.all(f.data_ro_domain[1] == 3.)
        glb_pos_map = f.grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x]:
            assert np.all(f.data_ro_domain[-1, time_M:] == 31.)
        else:
            assert np.all(f.data_ro_domain[-1, :-time_M] == 31.)

    @pytest.mark.parallel(mode=[(4, 'basic'), (4, 'diag'), (4, 'overlap'),
                                (4, 'overlap2'), (4, 'diag2'), (4, 'full')])
    def test_trivial_eq_2d(self, mode):
        grid = Grid(shape=(8, 8,))
        x, y = grid.dimensions
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid, space_order=1)
        f.data_with_halo[:] = 1.

        eqn = Eq(f.forward, f[t, x-1, y] + f[t, x+1, y] + f[t, x, y-1] + f[t, x, y+1])
        op = Operator(eqn)
        op.apply(time=1)

        # Expected computed values
        corner, side, interior = 10., 13., 16.

        glb_pos_map = f.grid.distributor.glb_pos_map
        assert np.all(f.data_ro_domain[0, 1:-1, 1:-1] == interior)
        if LEFT in glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert f.data_ro_domain[0, 0, 0] == corner
            assert np.all(f.data_ro_domain[0, 1:, :1] == side)
            assert np.all(f.data_ro_domain[0, :1, 1:] == side)
        elif LEFT in glb_pos_map[x] and RIGHT in glb_pos_map[y]:
            assert f.data_ro_domain[0, 0, -1] == corner
            assert np.all(f.data_ro_domain[0, :1, :-1] == side)
            assert np.all(f.data_ro_domain[0, 1:, -1:] == side)
        elif RIGHT in glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert f.data_ro_domain[0, -1, 0] == corner
            assert np.all(f.data_ro_domain[0, -1:, 1:] == side)
            assert np.all(f.data_ro_domain[0, :-1, :1] == side)
        else:
            assert f.data_ro_domain[0, -1, -1] == corner
            assert np.all(f.data_ro_domain[0, :-1, -1:] == side)
            assert np.all(f.data_ro_domain[0, -1:, :-1] == side)

    @pytest.mark.parallel(mode=[(8, 'basic'), (8, 'diag'), (8, 'overlap'),
                                (8, 'overlap2'), (8, 'diag2'), (8, 'full')])
    def test_trivial_eq_3d(self, mode):
        grid = Grid(shape=(8, 8, 8))
        x, y, z = grid.dimensions
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid, space_order=1)
        f.data_with_halo[:] = 1.

        eqn = Eq(f.forward, (f[t, x-1, y, z] + f[t, x+1, y, z] +
                             f[t, x, y-1, z] + f[t, x, y+1, z] +
                             f[t, x, y, z-1] + f[t, x, y, z+1]))
        op = Operator(eqn)
        op.apply(time=1)

        # Expected computed values
        corner, side, face, interior = 21., 26., 31., 36.

        # Situation at t=0
        assert np.all(f.data_ro_domain[1] == 6.)
        # Situation at t=1
        # 1) corners
        for i in [[0, 0, 0], [0, 0, -1], [0, -1, 0], [0, -1, -1],
                  [-1, 0, 0], [-1, 0, -1], [-1, -1, 0], [-1, -1, -1]]:
            assert f.data_ro_domain[[0] + i] in [corner, None]
        # 2) sides
        for i in [[0, 0, slice(1, -1)], [0, -1, slice(1, -1)],
                  [0, slice(1, -1), 0], [0, slice(1, -1), -1],
                  [-1, 0, slice(1, -1)], [-1, -1, slice(1, -1)],
                  [-1, slice(1, -1), 0], [-1, slice(1, -1), -1],
                  [slice(1, -1), 0, 0], [slice(1, -1), 0, -1],
                  [slice(1, -1), -1, 0], [slice(1, -1), -1, -1]]:
            assert np.all(f.data_ro_domain[[0] + i] == side)
        # 3) faces
        for i in [[0, slice(1, -1), slice(1, -1)], [-1, slice(1, -1), slice(1, -1)],
                  [slice(1, -1), 0, slice(1, -1)], [slice(1, -1), -1, slice(1, -1)],
                  [slice(1, -1), slice(1, -1), 0], [slice(1, -1), slice(1, -1), -1]]:
            assert np.all(f.data_ro_domain[[0] + i] == face)
        # 4) interior
        assert np.all(f.data_ro_domain[0, 1:-1, 1:-1, 1:-1] == interior)

    @pytest.mark.parallel(mode=[(4, 'basic'), (4, 'diag')])
    def test_multiple_eqs_funcs(self, mode):
        grid = Grid(shape=(12,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid)
        f.data_with_halo[:] = 0.
        g = TimeFunction(name='g', grid=grid)
        g.data_with_halo[:] = 0.

        op = Operator([Eq(f.forward, f[t, x+1] + g[t, x-1] + 1),
                       Eq(g.forward, f[t, x-1] + g[t, x+1] + 1)])
        op.apply(time=1)

        assert np.all(f.data_ro_domain[1] == 1.)
        if f.grid.distributor.myrank == 0:
            assert f.data_ro_domain[0, 0] == 2.
            assert np.all(f.data_ro_domain[0, 1:] == 3.)
        elif f.grid.distributor.myrank == f.grid.distributor.nprocs - 1:
            assert f.data_ro_domain[0, -1] == 2.
            assert np.all(f.data_ro_domain[0, :-1] == 3.)
        else:
            assert np.all(f.data_ro_domain[0] == 3.)

        # Also check that there are no redundant halo exchanges. Here, only
        # one is expected before the `x` Iteration, with two components, namely
        # `f` and `g`
        calls = FindNodes(Call).visit(op)
        assert len(calls) == 1
        assert calls[0].ncomps == 2

    @pytest.mark.parallel(mode=2)
    def test_reapply_with_different_functions(self, mode):
        grid1 = Grid(shape=(30, 30, 30))
        f1 = Function(name='f', grid=grid1, space_order=4)

        op = Operator(Eq(f1, 1.))
        op.apply()

        grid2 = Grid(shape=(40, 40, 40))
        f2 = Function(name='f', grid=grid2, space_order=4)

        # Re-application
        op.apply(f=f2)

        assert np.all(f1.data == 1.)
        assert np.all(f2.data == 1.)


def check_halo_exchanges(op, exp0, exp1):
    calls = FindNodes(HaloUpdateCall).visit(op)
    assert len(calls) == exp0
    tloop = get_time_loop(op)
    calls = FindNodes(HaloUpdateCall).visit(tloop)
    assert len(calls) == exp1

    return calls, tloop


class TestGlobalIndex:

    @pytest.mark.parallel(mode=[2, 4])
    def test_dimension_as_expression(self, mode):
        """Dimensions in an expression are global indices (issue #2214)."""
        grid = Grid(shape=(8, 8))
        x, y = grid.dimensions
        f = Function(name='f', grid=grid)

        Operator(Eq(f, 10*x + y))()

        check = 10*np.arange(8)[:, None] + np.arange(8)
        assert np.all(f.data[:] == check[f.local_indices])

    @pytest.mark.parallel(mode=[2, 4])
    def test_dimension_as_expression_subdomain(self, mode):
        """Same as above, but restricted to a SubDomain."""
        grid = Grid(shape=(8, 8))
        x, y = grid.dimensions
        f = Function(name='f', grid=grid)

        Operator(Eq(f, 10*x + y, subdomain=grid.interior))()

        check = 10*np.arange(8)[:, None] + np.arange(8)
        check[[0, -1], :] = check[:, [0, -1]] = 0
        assert np.all(f.data[:] == check[f.local_indices])

    @pytest.mark.parallel(mode=[2, 4])
    def test_subdimension_as_expression(self, mode):
        """Same as above, but with the SubDimensions of a Function on the SubDomain."""
        class Inner(SubDomain):
            name = 'inner'

            def define(self, dimensions):
                return {d: ('middle', 1, 1) for d in dimensions}

        grid = Grid(shape=(8, 8))
        inner = Inner(grid=grid)
        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=inner)
        ix, iy = g.dimensions

        Operator(Eq(f, 10*ix + iy + g, subdomain=inner))()

        check = 10*np.arange(8)[:, None] + np.arange(8)
        check[[0, -1], :] = check[:, [0, -1]] = 0
        assert np.all(f.data[:] == check[f.local_indices])

    @pytest.mark.parallel(mode=[2])
    def test_dimension_indexing_unaffected(self, mode):
        """Dimensions indexing a Function remain rank-local."""
        grid = Grid(shape=(8,))
        x = grid.dimensions[0]
        f = Function(name='f', grid=grid, space_order=1)
        g = Function(name='g', grid=grid)

        f.data[:] = np.arange(8)
        Operator(Eq(g, f.subs(x, x + 1) + x))()

        # The last point reads a zero from the physical boundary halo
        check = 2*np.arange(8) + 1
        check[-1] = 7
        assert np.all(g.data[:] == check[g.local_indices])

    def test_serial_index_offsets(self):
        """Without a decomposition the index offsets are zero."""
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        f = Function(name='f', grid=grid)

        op = Operator(Eq(f, x + y))

        args = op.arguments()
        assert args['io_x'] == args['io_y'] == 0
        op.apply()
        assert np.all(f.data == np.arange(4)[:, None] + np.arange(4))

    @pytest.mark.parallel(mode=[1])
    def test_single_rank_codegen(self, mode):
        """
        The global index offsets are generated with MPI on a single rank, as
        code generated there may run on many (e.g., the DevitoPRO decoupler).
        """
        grid = Grid(shape=(9, 9))
        x, y = grid.dimensions
        sub = SubGrid(grid, factor=2)
        f = Function(name='f', grid=grid, space_order=1)
        g = Function(name='g', grid=sub)

        op = Operator([Eq(f, x + y), Eq(g, f)])

        names = {p.name for p in op.parameters}
        assert {'io_x', 'io_y', 'xso', 'yso'} <= names

        op.apply()

        check = np.arange(9)[::2, None] + np.arange(9)[::2]
        assert np.all(g.data[:] == check[g.local_indices])


class TestHaloWrites:

    @pytest.mark.parallel(mode=[1, 2])
    @pytest.mark.parametrize('axis', [0, 1])
    @pytest.mark.parametrize('side', [LEFT, RIGHT])
    @pytest.mark.parametrize('with_grid', [False, True])
    @pytest.mark.parametrize('topology', [None, ('*', 1)])
    def test_check_halo_writes(self, axis, side, with_grid, topology, mode, caplog):
        grid = Grid(shape=(16, 16), topology=topology)
        d = grid.dimensions[axis]
        k = CustomDimension(name='k', parent=d, symbolic_min=1,
                            symbolic_max=2, symbolic_size=2)
        if with_grid:
            kwargs = {'grid': grid}
        else:
            kwargs = {'dimensions': grid.dimensions, 'shape': grid.shape_local,
                      'distributor': grid.distributor}
        f = Function(name='f', space_order=2, **kwargs)
        g = Function(name='g', grid=grid)
        index = -k if side is LEFT else d.symbolic_size - 1 + k
        eqns = [Eq(f, 1), Eq(f._subs(d, index), 0), Eq(g, f.dx)]

        op = Operator(eqns, name='halo_writes')
        expected = not with_grid or topology is None or topology[axis] != 1
        assert ('HALO along potentially distributed' in caplog.text) == expected

        # Grid-backed derivatives still require normal halo exchanges,
        # even on a single rank
        assert bool(FindNodes(HaloUpdateCall).visit(op)) == with_grid

    @switchconfig(mpi=False)
    @pytest.mark.parametrize('axis', [0, 1])
    @pytest.mark.parametrize('topology', [None, ('*', 1), (1, 1), (2, 1)])
    def test_check_halo_writes_serial(self, axis, topology, caplog):
        grid = Grid(shape=(16, 16), topology=topology)
        f = Function(name='f', grid=grid)
        d = grid.dimensions[axis]

        Operator(Eq(f, 1), name='domain_writes')
        assert 'HALO along potentially distributed' not in caplog.text

        # The warning uses the requested topology, not the serial decomposition
        Operator(Eq(f._subs(d, -1), 0), name='halo_writes_serial')
        expected = topology is None or topology[axis] != 1
        assert ('HALO along potentially distributed' in caplog.text) == expected

    @pytest.mark.parallel(mode=[1, 2])
    @pytest.mark.parametrize('axis', [0, 1])
    def test_check_halo_writes_bundle(self, axis, mode, caplog):
        grid = Grid(shape=(16, 16), topology=('*', 1))
        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid)
        fg = Bundle(name='fg', components=(f, g))
        assert fg._decomposition is f._decomposition

        x, y = grid.dimensions
        hx, hy = fg._size_nodomain.left
        index = fg.indexed[x + hx, y + hy]._subs(grid.dimensions[axis], -1)
        c = Cluster([Eq(index, 0)], IterationSpace([Interval(x), Interval(y)]))

        check_halo_writes([c])
        assert ('HALO along potentially distributed' in caplog.text) == (axis == 0)

    @switchconfig(mpi=False)
    @pytest.mark.parametrize('with_halo', [False, True])
    def test_check_halo_writes_multiple_grids(self, with_halo, caplog):
        grid = Grid(shape=(16, 16))
        grid1 = Grid(shape=(16, 16), dimensions=grid.dimensions)
        x, _ = grid.dimensions
        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid1)

        eqn = Eq(f._subs(x, -1), g._subs(x, 1)) if with_halo else Eq(f, g)
        Operator(eqn, name='mixed_grid_halo_writes')

        assert ('HALO along potentially distributed' in caplog.text) == with_halo


class TestCodeGeneration:

    @pytest.mark.parallel(mode=1)
    def test_avoid_haloupdate_as_nostencil_basic(self, mode):
        grid = Grid(shape=(12,))

        f = TimeFunction(name='f', grid=grid)
        g = Function(name='g', grid=grid)

        op = Operator([Eq(f.forward, f + 1.),
                       Eq(g, f + 1.)])

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 0

    @pytest.mark.parallel(mode=1)
    def test_avoid_haloupdate_as_nostencil_advanced(self, mode):
        grid = Grid(shape=(4, 4))
        u = TimeFunction(name='u', grid=grid, space_order=4, time_order=2, save=None)
        v = TimeFunction(name='v', grid=grid, space_order=0, time_order=0, save=5)
        g = Function(name='g', grid=grid, space_order=0)
        i = Function(name='i', grid=grid, space_order=0)

        shift = Constant(name='shift', dtype=np.int32)

        step = Eq(u.forward, u - u.backward + 1)
        g_inc = Inc(g, u * v.subs(grid.time_dim, grid.time_dim - shift))
        i_inc = Inc(i, (v*v).subs(grid.time_dim, grid.time_dim - shift))

        op = Operator([step, g_inc, i_inc])

        # No stencil in the expressions, so no halo update required!
        calls = FindNodes(Call).visit(op)
        assert len(calls) == 0

    @pytest.mark.parallel(mode=1)
    def test_avoid_redundant_haloupdate(self, mode):
        grid = Grid(shape=(12,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        i = Dimension(name='i')
        j = Dimension(name='j')

        f = TimeFunction(name='f', grid=grid)
        g = Function(name='g', grid=grid)

        op = Operator([Eq(f.forward, f[t, x-1] + f[t, x+1] + 1.),
                       Inc(f[t+1, i], 1.),  # no halo update as it's an Inc
                       Eq(g, f[t, j] + 1)])  # access `f` at `t`, not `t+1`!

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 1
        calls = FindNodes(Call).visit(get_time_loop(op))
        assert len(calls) == 1

    @pytest.mark.parallel(mode=1)
    def test_avoid_redundant_haloupdate_cond(self, mode):
        grid = Grid(shape=(12,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        i = Dimension(name='i')
        j = Dimension(name='j')

        f = TimeFunction(name='f', grid=grid)
        g = Function(name='g', grid=grid)
        t_sub = ConditionalDimension(name='t_sub', parent=t, factor=2)

        op = Operator([Eq(f.forward, f[t, x-1] + f[t, x+1] + 1.),
                       Inc(f[t+1, i], 1.),  # no halo update as it's an Inc
                       # access `f` at `t`, not `t+1` through factor subdim!
                       Eq(g, f[t, j] + 1, implicit_dim=t_sub)])

        calls = FindNodes(Call).visit(get_time_loop(op))
        assert len(calls) == 1
        assert calls[0].functions[0] is f

    @pytest.mark.parallel(mode=1)
    def test_avoid_haloupdate_if_distr_but_sequential(self, mode):
        grid = Grid(shape=(12,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid)

        # There is an anti-dependence between the first and second Eqs, so
        # the compiler places them in different x-loops. However, none of the
        # two loops should be preceded by a halo exchange, though for different
        # reasons:
        # * the equation in the first loop has no stencil
        # * the equation in the second loop is inherently sequential, so the
        #   compiler should be sufficiently smart to see that there is no point
        #   in adding a halo exchange
        op = Operator([Eq(f, f + 1),
                       Eq(f, f[t, x-1] + f[t, x+1] + 1.)])

        iterations = FindNodes(Iteration).visit(op)
        assert len(iterations) == 3
        calls = FindNodes(Call).visit(op)
        assert len(calls) == 0

    @pytest.mark.parallel(mode=1)
    def test_avoid_haloupdate_with_local_subdims(self, mode):
        grid = Grid(shape=(4,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        thickness = 4

        u = TimeFunction(name='u', grid=grid, time_order=1)

        xleft = SubDimension.left(name='xleft', parent=x, thickness=thickness)
        xi = SubDimension.middle(name='xi', parent=x,
                                 thickness_left=thickness, thickness_right=thickness)

        eq_centre = Eq(u[t+1, xi], u[t, xi-1] + u[t, xi+1] + 1.)
        eq_left = Eq(u[t+1, xleft], u[t+1, xleft+1] + u[t, xleft+1] + 1.)

        # There is only one halo update -- for the `eq_centre` expression.
        # `eq_left` gets no halo update since it's a left-SubDimension, which by
        # default (i.e., unless one passes `local=False` to SubDimension.left) is
        # assumed to be a local Dimension.
        op = Operator([eq_centre, eq_left])

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 1

    @pytest.mark.parallel(mode=1)
    def test_avoid_haloupdate_with_local_customdim(self, mode):
        grid = Grid(shape=(10, 10))
        x, y = grid.dimensions

        d = CustomDimension(name='d', symbolic_min=1, symbolic_max=3, parent=y)

        u = TimeFunction(name='u', grid=grid, space_order=4)

        eq = Eq(u.forward.subs(y, -d), u.subs(y, d - 1) + 1)

        op = Operator(eq)

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 0

    @pytest.mark.parallel(mode=1)
    def test_avoid_haloupdate_with_constant_index(self, mode):
        grid = Grid(shape=(4,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid)

        eq = Eq(u.forward, u[t, 1] + u[t, 1 + x.symbolic_min] + u[t, x])
        op = Operator(eq)

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 0

    @pytest.mark.parallel(mode=1)
    def test_do_haloupdate_with_constant_locindex(self, mode):
        """
        Like `test_avoid_haloupdate_with_constant_index`, there is again
        a constant index, but this time along a loc-index (`t` Dimension),
        which needs to be handled by the `compute_loc_indices` function.
        The actual halo update is induced by u.dx.
        """
        grid = Grid(shape=(4,))
        x = grid.dimensions[0]

        u = TimeFunction(name='u', grid=grid)

        eq = Eq(u.forward, u[0, x] + u.dx)
        op = Operator(eq)

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 1

    @pytest.mark.parallel(mode=1)
    def test_hoist_haloupdate_if_no_flowdep(self, mode):
        grid = Grid(shape=(12,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        i = Dimension(name='i')

        f = TimeFunction(name='f', grid=grid)
        g = Function(name='g', grid=grid)
        h = Function(name='h', grid=grid)

        op = Operator([Eq(f.forward, f[t, x-1] + f[t, x+1] + 1.),
                       Inc(g[i], f[t, h[i]] + 1.)])

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 1
        calls = FindNodes(Call).visit(get_time_loop(op))
        assert len(calls) == 1

        # Below, there is a flow-dependence along `x`, so a further halo update
        # before the Inc is required
        op = Operator([Eq(f.forward, f[t, x-1] + f[t, x+1] + 1.),
                       Inc(g[i], f[t+1, h[i]] + 1.)])

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2

    @pytest.mark.parallel(mode=1)
    def test_hoist_haloupdate_with_subdims(self, mode):
        """
        This test stems from https://github.com/devitocodes/devito/issues/1119

        Ensure SubDimensions are treated just like any other Dimensions when it
        gets to placing halo exchanges.
        """
        grid = Grid(shape=(20, 20, 20))

        u = TimeFunction(name="u", grid=grid, space_order=2)
        U = TimeFunction(name="U", grid=grid, space_order=2)

        eqns = [Eq(u.forward, u.dx, subdomain=grid.interior),
                Eq(U.forward, U.dx + u.forward)]

        op = Operator(eqns)

        assert len(op._func_table) == 4

        # There are exactly two halo exchange calls in the Operator body
        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2
        assert calls[0].name == 'haloupdate0'
        assert calls[1].name == 'haloupdate0'

        # ... and none in the created efuncs
        bns, _ = assert_blocking(op, {'x0_blk0', 'x1_blk0'})
        calls = FindNodes(Call).visit(bns['x0_blk0'])
        assert len(calls) == 0
        calls = FindNodes(Call).visit(bns['x1_blk0'])
        assert len(calls) == 0

    @pytest.mark.parallel(mode=1)
    def test_hoist_haloupdate_from_innerloop(self, mode):
        grid = Grid(shape=(4, 4, 4))
        x, y, z = grid.dimensions

        f = Function(name='f', grid=grid, space_order=4)
        g = Function(name='g', grid=grid, space_order=2)

        eqns = [Eq(g, f.dzl + f.dzr + 1),
                Eq(f, g)]

        op = Operator(eqns, opt=('advanced', {'openmp': False}))

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 1

        # Also make sure the Call is at the right place in the IET
        assert op.body.body[-1].body[1].body[0].body[0].body[0].body[0].is_Call
        assert op.body.body[-1].body[1].body[0].body[0].body[1].is_Iteration

    @pytest.mark.parallel(mode=2)
    def test_unhoist_haloupdate_if_invariant(self, mode):
        """
        Test an Operator that computes coupled equations in which the first
        one *does require* a halo update on a Dimension-invariant Function.
        """
        grid = Grid(shape=(10,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        f = Function(name='f', grid=grid)
        u = TimeFunction(name='u', grid=grid)

        f.data_with_halo[:] = 2.
        u.data_with_halo[:] = 1.

        eqns = [Eq(u.forward, u + f[x-1] + f[x+1] + 1.),
                Eq(f, u[t+1, x-1] + u[t+1, x+1] + 1.)]

        op = Operator(eqns)
        op.apply(time=1)

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2

        glb_pos_map = grid.distributor.glb_pos_map
        R = 1e-07
        if LEFT in glb_pos_map[x]:
            assert np.allclose(f.data_ro_domain[:5], [30., 56., 62., 67., 67.], rtol=R)
        else:
            assert np.allclose(f.data_ro_domain[5:], [67., 67., 62., 56., 30.], rtol=R)

    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'diag')])
    def test_redo_haloupdate_due_to_antidep(self, mode):
        grid = Grid(shape=(12,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid)
        g = TimeFunction(name='g', grid=grid)

        op = Operator([Eq(f.forward, f[t, x-1] + f[t, x+1] + 1.),
                       Eq(g.forward, f[t+1, x-1] + f[t+1, x+1] + g)])
        op.apply(time=0)

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2

        assert np.all(f.data_ro_domain[1] == 1.)
        glb_pos_map = f.grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x]:
            assert np.all(g.data_ro_domain[1, 1:] == 2.)
        else:
            assert np.all(g.data_ro_domain[1, :-1] == 2.)

    @pytest.mark.parallel(mode=[(1, 'full')])
    def test_avoid_fullmode_if_crossloop_dep(self, mode):
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions

        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid)

        f.data_with_halo[:] = 0.
        g.data_with_halo[:] = 1.

        op = Operator([Eq(f, g[x, y-1] + g[x, y+1]),
                       Eq(g, f)])

        # Exactly 4 routines will be generated for the basic mode
        assert len(op._func_table) == 4

        # Also check the numerical values
        op.apply()
        assert np.all(f.data[:] == 2.)

    @pytest.mark.parallel(mode=2)
    def test_avoid_haloupdate_if_flowdep_along_other_dim(self, mode):
        grid = Grid(shape=(10,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        xl = SubDimension.left(name='xl', parent=x, thickness=2)

        f = TimeFunction(name='f', grid=grid)
        g = TimeFunction(name='g', grid=grid)

        f.data_with_halo[:] = 1.2
        g.data_with_halo[:] = 2.

        # Note: the subdomain is used to prevent the compiler from fusing the
        # third Eq in the first Eq's loop
        eqns = [Eq(f.forward, f[t, x-1] + f[t, x+1]),
                Eq(f[t+1, xl], f[t+1, xl] + 1.),
                Eq(g.forward, f[t, x-1] + f[t, x+1], subdomain=grid.interior)]

        op = Operator(eqns)

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 1
        calls = FindNodes(Call).visit(get_time_loop(op))
        assert len(calls) == 1

        op.apply(time_M=1)
        glb_pos_map = f.grid.distributor.glb_pos_map
        R = 1e-07  # Can't use np.all due to rounding error at the tails
        if LEFT in glb_pos_map[x]:
            assert np.allclose(f.data_ro_domain[0, :5], [5.6, 6.8, 5.8, 4.8, 4.8],
                               rtol=R)
            assert np.allclose(g.data_ro_domain[0, :5], [2., 5.8, 5.8, 4.8, 4.8],
                               rtol=R)
        else:
            assert np.allclose(f.data_ro_domain[0, 5:], [4.8, 4.8, 4.8, 4.8, 3.6],
                               rtol=R)
            assert np.allclose(g.data_ro_domain[0, 5:], [4.8, 4.8, 4.8, 4.8, 2.],
                               rtol=R)

    @pytest.mark.parallel(mode=2)
    def test_avoid_merging_if_no_locindices(self, mode):
        grid = Grid(shape=(10,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        f = Function(name='f', grid=grid, space_order=1)
        g = TimeFunction(name='g', grid=grid, space_order=1, time_order=1)

        f.data_with_halo[:] = 0.
        g.data_with_halo[:] = 1.

        eqns = [Eq(f, g[t, x+1] + g[t, x-1]),
                Eq(g.forward, f[x-1] + f[x+1])]

        op = Operator(eqns)

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2

        titer = get_time_loop(op)
        assert titer.dim is grid.time_dim
        assert len(titer.nodes[0].body[0].body[0].body[0].body) == 1
        assert titer.nodes[0].body[0].body[0].body[0].body[0].is_Call
        parent = titer.nodes[0].body[0].body[0].body[1]
        if configuration['language'] == 'openmp':
            assert parent.body[0].body[0].is_Iteration
        else:
            assert parent.is_Iteration

        op.apply(time_M=1)

        glb_pos_map = f.grid.distributor.glb_pos_map
        R = 1e-07  # Can't use np.all due to rounding error at the tails
        if LEFT in glb_pos_map[x]:
            assert np.allclose(f.data_ro_domain[:5], [5., 6., 8., 8., 8.], rtol=R)
            assert np.allclose(g.data_ro_domain[0, :5], [6., 13., 14., 16., 16.], rtol=R)
        else:
            assert np.allclose(f.data_ro_domain[5:], [8., 8., 8., 6., 5.], rtol=R)
            assert np.allclose(g.data_ro_domain[0, 5:], [16., 16., 14., 13., 6.], rtol=R)

    @pytest.fixture
    def injection_eqs(self):
        grid = Grid(shape=(8, 8, 8))
        u = TimeFunction(name="u", grid=grid, space_order=2)
        U = TimeFunction(name="U", grid=grid, space_order=2)
        src = SparseTimeFunction(name="src", grid=grid, nt=3, npoint=1,
                                 coordinates=np.array([(0.5, 0.5, 0.5)]))
        src.data[:] = np.arange(1, 4).reshape(3, 1)

        eqs = [Eq(u.forward, u.dx), src.inject(field=u.forward, expr=src),
               Eq(U.forward, U.dx + u.forward)]
        return u, U, eqs

    @pytest.mark.parallel(mode=1)
    def test_merging_diff_functions(self, mode, injection_eqs):
        """Bundle both fields into one exchange per timestep."""
        u, U, eqs = injection_eqs
        (exchange,), _ = check_halo_exchanges(Operator(eqs), 1, 1)
        assert {u, U}.issubset(exchange.functions)

    @pytest.mark.parallel(mode=[(1, 'overlap2')])
    def test_overlap_diff_functions(self, mode, injection_eqs):
        """Each field's core update runs between its halo update and wait."""
        u, U, eqs = injection_eqs
        updates, loop = check_halo_exchanges(Operator(eqs), 2, 2)
        waits = FindNodes(HaloWaitCall).visit(loop)
        for f, update, wait in zip((u, U), updates, waits, strict=True):
            assert update.arguments[0] is wait.arguments[0] is f
            core, end = FindWithin((ComputeCall, HaloWaitCall), update, wait).visit(loop)
            assert isinstance(core, ComputeCall) and f in core.functions
            assert end is wait

    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'overlap2')])
    def test_injection_halo_values(self, mode, injection_eqs):
        """Compare three timesteps against unoptimized halo exchanges."""
        u, U, eqs = injection_eqs
        u_ref, U_ref = u.func(name='u_ref'), U.func(name='U_ref')
        indices = np.arange(u.size_global).reshape(u.shape_global)
        u.data[:] = u_ref.data[:] = indices % 7 + 1
        U.data[:] = U_ref.data[:] = indices % 5 + 1

        reference = Operator(eqs, opt=('advanced', {'opt-comms': False}))
        reference(u=u_ref, U=U_ref, time_M=2)
        Operator(eqs)(time_M=2)
        assert np.allclose(u.data_ro_domain, u_ref.data_ro_domain, rtol=1e-7)
        assert np.allclose(U.data_ro_domain, U_ref.data_ro_domain, rtol=1e-7)

    @pytest.mark.parametrize('kind, shift', [('if', 0), ('switch', 1)])
    def test_sink_halospots_guard_and_time_slots(self, kind, shift):
        """Keep guard reads in place and only combine halo faces at the same time slot."""
        grid = Grid(shape=(16,))
        x, = grid.dimensions
        t = grid.stepping_dim
        f, g, u = [TimeFunction(name=i, grid=grid) for i in 'fgu']
        f0, gl, gr, out = lower_exprs([f[t, x-1], g[t, x-1], g[t+shift, x+1], u.forward])

        def scheme(rhs):
            eq = LoweredEq(Eq(out, rhs))
            return HaloScheme([eq], eq.ispace)

        # Only the guard reads f here. The next nest needs both faces of g.
        body = DummyExpr(out, 1)
        guard = Conditional(f0 > 0, body) if kind == 'if' else Switch(f0 > 0, [1], [body])
        consumer = DummyExpr(out, f0 + gl + gr)
        first = HaloSpot(Iteration(guard, x, x.symbolic_max), scheme(f0 + gl))
        second = HaloSpot(Iteration(consumer, x, x.symbolic_max), scheme(gr))
        iet = Iteration([first, second], grid.time_dim, t.symbolic_max)

        h0, h1 = FindNodes(HaloSpot).visit(_sink_halospots(iet))
        if shift:
            assert h0.halo_scheme == first.halo_scheme
            assert h1.halo_scheme == second.halo_scheme
        else:
            assert h0.halo_scheme == scheme(f0)
            assert h1.halo_scheme == scheme(gl + gr)

    @pytest.mark.parallel(mode=1)
    def test_merge_haloupdate_if_diff_locindices(self, mode):
        grid = Grid(shape=(101, 101))
        x, y = grid.dimensions
        t = grid.stepping_dim

        f = Function(name="f", grid=grid)
        u = TimeFunction(name="u", grid=grid, time_order=2, space_order=2)

        cond = ConditionalDimension(name='cond', parent=y, condition=y < 10)

        eqns = [
            Eq(f, u[t, x+2, y]),
            Eq(u.forward, u[t-1, x+2, y], implicit_dims=[cond])
        ]

        op = Operator(eqns)

        assert len(FindNodes(HaloUpdateCall).visit(op)) == 1
        _ = op.cfunction

    @pytest.mark.parallel(mode=2)
    def test_merge_and_hoist_haloupdate_if_diff_locindices(self, mode):
        """
        This test is a revisited, more complex version of
        `test_merge_haloupdate_if_diff_locindices`, also checking hoisting.
        And in addition to checking the generated code, it also checks the
        numerical output.

        In the Operator there are three Eqs:

        * the first one does *not* require a halo update
        * the second one requires a halo update for `f` at `t+1`
        * the third one requires a halo update for `f` at `t`

        Also:

        * the second and third Eqs cannot be fused in the same loop

        In the IET we end up with *two* HaloSpots, one placed before the
        time loop, and one placed before the second Eq. The third Eq,
        reading from f[t0], will seamlessly find its halo up-to-date,
        due to the f[t1] being updated in the previous time iteration.
        """
        grid = Grid(shape=(10,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid, space_order=2)
        g = TimeFunction(name='g', grid=grid)
        h = TimeFunction(name='h', grid=grid)

        f.data_with_halo[:] = 1.2
        g.data_with_halo[:] = 2.
        h.data_with_halo[:] = 3.1

        # Note: the subdomain is used to prevent the compiler from fusing the
        # third Eq in the second Eq's loop
        eqns = [Eq(f.forward, f + 1.),
                Eq(g.forward, f[t+1, x-1] + f[t+1, x+1]),
                Eq(h.forward, f[t, x-2] + f[t, x+2], subdomain=grid.interior)]

        op = Operator(eqns)

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2
        assert calls[0].arguments[3].args[0] is t.symbolic_min

        assert len(FindNodes(HaloUpdateCall).visit(body0(op).body[0])) == 1
        assert len(FindNodes(HaloUpdateCall).visit(body0(op).body[1])) == 1
        assert len(FindNodes(HaloUpdateCall).visit(body0(op).body[2])) == 0

        op.apply(time_M=1)

        glb_pos_map = f.grid.distributor.glb_pos_map
        R = 1e-07  # Can't use np.all due to rounding error at the tails
        if LEFT in glb_pos_map[x]:
            assert np.allclose(g.data_ro_domain[0, :5], [4.4, 6.4, 6.4, 6.4, 6.4], rtol=R)
            assert np.allclose(h.data_ro_domain[0, :5], [3.1, 3.4, 4.4, 4.4, 4.4], rtol=R)
        else:
            assert np.allclose(g.data_ro_domain[0, 5:], [6.4, 6.4, 6.4, 6.4, 4.4], rtol=R)
            assert np.allclose(h.data_ro_domain[0, 5:], [4.4, 4.4, 4.4, 3.4, 3.1], rtol=R)

    @pytest.mark.parallel(mode=1)
    def test_merge_haloupdate_if_diff_but_equivalent_locindices(self, mode):
        grid = Grid(shape=(65, 65, 65))

        v1 = TimeFunction(name='v1', grid=grid, space_order=2, time_order=1,
                          save=Buffer(1))
        v2 = TimeFunction(name='v2', grid=grid, space_order=2, time_order=1,
                          save=Buffer(1))

        rec = SparseTimeFunction(name='rec', grid=grid, nt=500, npoint=65)  # noqa

        eqns = [Eq(v1.forward, v2.laplace),
                Eq(v2.forward, v1.forward.laplace + v2),
                rec.interpolate(expr=v1)]

        op = Operator(eqns)
        _ = op.cfunction

        calls, _ = check_halo_exchanges(op, 2, 2)
        for i, v in enumerate([v2, v1]):
            assert calls[i].arguments[0] is v

    def test_merge_locindices_unordered(self):
        """
        Test that the time indices of HaloSchemes are compared whatever their
        order, which may differ between MPI ranks.
        """
        t0, t1 = Bunch(modulo=3), Bunch(modulo=3)
        t2, t3 = Bunch(modulo=1), Bunch(modulo=1)

        def hsf(*loc_values):
            return Bunch(loc_indices={'time'}, loc_values=loc_values)

        assert not _semantical_eq_loc_indices(hsf(t1, t0), hsf(t1))
        assert not _semantical_eq_loc_indices(hsf(t0, t1), hsf(t1))
        assert _semantical_eq_loc_indices(hsf(t0, t2), hsf(t3, t0))

    @pytest.mark.parallel(mode=1)
    @switchconfig(autopadding=True)
    def test_process_but_avoid_haloupdate_along_replicated(self, mode):
        dx = Dimension(name='dx')
        grid = Grid(shape=(10, 10))
        x, y = grid.dimensions

        u = TimeFunction(name='u', grid=grid, space_order=4)
        c = Function(name='c', grid=grid, dimensions=(x, dx), shape=(10, 5))

        cases = [
            Eq(u.forward, (u.dx*c).dx + 1),
            Eq(u.forward, (u.dx*c[x, 0]).dx + 1)
        ]

        for eq in cases:
            op = Operator(eq, opt=('advanced', {'cire-mingain': 1}))

            calls = [i for i in FindNodes(Call).visit(op)
                     if isinstance(i, HaloUpdateCall)]
            assert len(calls) == 1
            assert calls[0].arguments[0] is u

    @pytest.mark.parallel(mode=1)
    def test_conditional_dimension(self, mode):
        """
        Test the case of Functions in the condition of a ConditionalDimension.
        """
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid)
        g = Function(name='g', grid=grid)
        h = TimeFunction(name='h', grid=grid, space_order=2)

        cd = ConditionalDimension(name='cd', parent=x, condition=~Ne(g, h[t, x+1, y]))

        eqns = [Eq(f.forward, f + 1, implicit_dims=cd),
                Eq(g, h + 1)]

        op = Operator(eqns)

        # No halo update here because the `x` Iteration is SEQUENTIAL
        calls = FindNodes(Call).visit(op)
        assert len(calls) == 0

    @pytest.mark.parallel(mode=1)
    def test_conditional_dimension_v2(self, mode):
        """
        Make sure optimizations don't move around halo exchanges if embedded
        within conditionals.
        """
        grid = Grid(shape=(4, 4))
        time = grid.time_dim

        f = TimeFunction(name='f', grid=grid, space_order=2)
        h = TimeFunction(name='h', grid=grid, space_order=2)

        cd0 = ConditionalDimension(name='cd0', parent=time, condition=time <= 2)
        cd1 = ConditionalDimension(name='cd1', parent=time, condition=time > 2)

        eqns = [Eq(f.forward, f.dx2 + 1, implicit_dims=cd0),
                Eq(h.forward, h.dx2 + 1, implicit_dims=cd1)]

        op = Operator(eqns)

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2
        conds = FindNodes(Conditional).visit(op)
        assert len(conds) == 2
        assert all(isinstance(i.then_body[0].body[0].body[0].body[0],
                              HaloUpdateList) for i in conds)

    @pytest.mark.parametrize('expr,expected', [
        ('f[t,x-1,y] + f[t,x+1,y]', {'rc', 'lc'}),
        ('f[t,x,y-1] + f[t,x,y+1]', {'cr', 'cl'}),
        ('f[t,x-1,y-1] + f[t,x,y+1]', {'cr', 'rr', 'rc', 'cl'}),
        ('f[t,x-1,y-1] + f[t,x+1,y+1]', {'cr', 'rr', 'rc', 'cl', 'll', 'lc'}),
    ])
    @pytest.mark.parallel(mode=[(1, 'diag')])
    def test_diag_comm_scheme(self, expr, expected, mode):
        """
        Check that the 'diag' mode does not generate more communications
        than strictly necessary.
        """
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions  # noqa
        t = grid.stepping_dim  # noqa

        f = TimeFunction(name='f', grid=grid)  # noqa

        op = Operator(Eq(f.forward, eval(expr)), opt=('advanced', {'openmp': False}))

        calls = FindNodes(Call).visit(op._func_table['haloupdate0'])
        destinations = {str(i.arguments[-2].field) for i in calls}
        assert destinations == expected

    @pytest.mark.parallel(mode=[(1, 'full')])
    def test_poke_progress(self, mode):
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        t = grid.stepping_dim

        f = TimeFunction(name='f', grid=grid)

        eqn = Eq(f.forward, f[t, x-1, y] + f[t, x+1, y] + f[t, x, y-1] + f[t, x, y+1])
        op = Operator(eqn, opt=('advanced', {'par-dynamic-work': 0}))

        trees = retrieve_iteration_tree(op._func_table['compute0'].root)
        assert len(trees) == 2
        tree = trees[0]
        # Make sure `pokempi0` is the last node within the outer Iteration
        assert len(tree) == 2
        assert len(tree.root.nodes) == 2
        call = tree.root.nodes[1]
        assert call.name == 'pokempi0'
        assert call.arguments[0].name == 'msg0'
        if configuration['language'] == 'openmp':
            # W/ OpenMP, we prod until all comms have completed
            assert call.then_body[0].body[0].is_While
            # W/ OpenMP, we expect dynamic thread scheduling
            assert 'dynamic,1' in tree.root.pragmas[0].ccode.value
        else:
            # W/o OpenMP, it's a different story
            assert call._single_thread

        # Now we do as before, but enforcing loop blocking (by default off,
        # as heuristically it is not enabled when the Iteration nest has depth < 3)
        op = Operator(eqn, opt=('advanced', {'blockinner': True, 'par-dynamic-work': 0}))

        bns, _ = assert_blocking(op._func_table['compute0'].root, {'x0_blk0'})

        trees = retrieve_iteration_tree(bns['x0_blk0'])
        assert len(trees) == 2
        tree = trees[1]
        # Make sure `pokempi0` is the last node within the inner Iteration over blocks
        assert len(tree) == 2
        assert len(tree.root.nodes[0].nodes) == 2
        call = tree.root.nodes[0].nodes[1]
        assert call.name == 'pokempi0'
        assert call.arguments[0].name == 'msg0'
        if configuration['language'] == 'openmp':
            # W/ OpenMP, we prod until all comms have completed
            assert call.then_body[0].body[0].is_While
            # W/ OpenMP, we expect dynamic thread scheduling
            assert 'dynamic,1' in tree.root.pragmas[0].ccode.value
        else:
            # W/o OpenMP, it's a different story
            assert call._single_thread

    @pytest.mark.parallel(mode=[(1, 'diag2')])
    def test_diag2_quality(self, mode):
        grid = Grid(shape=(10, 10, 10))

        f = TimeFunction(name='f', grid=grid, space_order=2)

        eqn = Eq(f.forward, f.dx2 + 1.)

        op = Operator(eqn)

        assert len(op._func_table) == 4  # gather, scatter, haloupdate, halowait
        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2
        assert calls[0].name == 'haloupdate0'
        assert calls[1].name == 'halowait0'
        assert_blocking(op, {'x0_blk0'})

    @pytest.mark.parallel(mode=[
        (1, 'basic'),
        (1, 'diag'),
        (1, 'overlap'),
        (1, 'overlap2'),
        (1, 'diag2'),
        (1, 'full'),
    ])
    def test_min_code_size(self, mode):
        grid = Grid(shape=(10, 10, 10))

        f = TimeFunction(name='f', grid=grid, space_order=2)
        g = TimeFunction(name='g', grid=grid, space_order=2)

        eqns = [Eq(f.forward, f.dx2 + 1.),
                Eq(g.forward, g.dx2 + 1.)]

        op = Operator(eqns)

        _ = op.cfunction

        calls = FindNodes(Call).visit(op)

        if configuration['mpi'] in ('basic', 'diag'):
            assert len(op._func_table) == 4  # gather, scatter, sendrecv, haloupdate
            assert len(calls) == 1
            assert calls[0].name == 'haloupdate0'
            assert calls[0].ncomps == 2
        elif configuration['mpi'] in ('overlap'):
            assert len(op._func_table) == 8
            assert len(calls) == 4  # haloupdate, compute, halowait, remainder
            assert 'haloupdate1' not in op._func_table
        elif configuration['mpi'] in ('overlap2'):
            assert len(op._func_table) == 6
            assert len(calls) == 4  # haloupdate, compute, halowait, remainder
            assert 'haloupdate1' not in op._func_table
        elif configuration['mpi'] in ('diag2'):
            assert len(op._func_table) == 4
            assert len(calls) == 2
            assert calls[0].name == 'haloupdate0'
            assert calls[0].ncomps == 2
            assert calls[1].name == 'halowait0'
        elif configuration['mpi'] in ('full'):
            assert len(op._func_table) == 7
            assert len(calls) == 4
            assert 'haloupdate1' not in op._func_table
            assert len(FindNodes(ComputeCall).visit(op)) == 1

    @pytest.mark.parallel(mode=[(1, 'diag2')])
    def test_many_functions(self, mode):
        grid = Grid(shape=(10, 10, 10))

        eqns = []
        for i in ['a', 'b', 'c', 'd', 'e', 'f', 'g']:
            w = TimeFunction(name=i, grid=grid, space_order=2)
            eqns.append(Eq(w.forward, w.dx + 1.))

        op = Operator(eqns)

        _ = op.cfunction

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2
        assert calls[0].ncomps == 7

    @switchconfig(profiling='advanced2')
    @pytest.mark.parallel(mode=[
        (1, 'full'),
    ])
    def test_profiled_regions(self, mode):
        grid = Grid(shape=(10, 10, 10))

        f = TimeFunction(name='f', grid=grid, space_order=2)
        g = TimeFunction(name='g', grid=grid, space_order=2)

        eqns = [Eq(f.forward, f.dx2 + 1.),
                Eq(g.forward, g.dx2 + 1.)]

        op = Operator(eqns)
        assert op._profiler.all_sections == ['section0', 'haloupdate0', 'halowait0',
                                             'remainder0', 'compute0']

    @pytest.mark.parallel(mode=1)
    def test_enforce_haloupdate_if_unwritten_function(self, mode):
        grid = Grid(shape=(16, 16))

        u = TimeFunction(name='u', grid=grid)
        v = TimeFunction(name='v', grid=grid)
        w = TimeFunction(name='w', grid=grid)
        usave = TimeFunction(name='usave', grid=grid, save=10, space_order=4)

        eqns = [Eq(w.forward, v.forward.dx + w + 1., subdomain=grid.interior),
                Eq(u.forward, u + 1.),
                Eq(v.forward, u.forward + usave.dx4, subdomain=grid.interior)]

        key = lambda f: f is not usave

        op = Operator(eqns, opt=('advanced', {'dist-drop-unwritten': key}))

        calls = FindNodes(Call).visit(op)
        assert len(calls) == 2   # One for `v` and one for `usave`

    @pytest.mark.parallel(mode=1)
    def test_haloupdate_buffer1(self, mode):
        grid = Grid(shape=(4, 4))

        # With order 2 (1) forward derivatives, the loops can (and will) be fused,
        # removing the need for a halo update so space_order=4 is used to ensure
        # derivatives are centred resulting in parallel loops and halo updates
        u = TimeFunction(name='u', grid=grid, time_order=1, space_order=4, save=Buffer(1))
        v = TimeFunction(name='v', grid=grid, time_order=1, space_order=4, save=Buffer(1))

        eqns = [Eq(u.forward, div(v) + 1.),
                Eq(v.forward, div(u.forward) + 1.)]

        op = Operator(eqns)

        calls = FindNodes(Call).visit(op)
        # There should be two separate calls
        # halo(v), eq_u, halo_u, eq(v)
        assert len(calls) == 2

        # Also ensure the compiler is doing its job removing unnecessary
        # ModuloDimensions
        assert len([i for i in FindSymbols('dimensions').visit(op) if i.is_Modulo]) == 0

    @pytest.mark.parallel(mode=1)
    @pytest.mark.parametrize('sz,fwd,expr,exp0,exp1,args', [
        (1, True, 'rec.interpolate(v2)', 3, 2, ('v1', 'v2')),
        (1, True, 'Eq(v3.forward, v2.laplace + 1)', 3, 2, ('v1', 'v2')),
        (1, True, 'Eq(v3.forward, v2.forward.laplace + 1)', 3, 2, ('v1', 'v2')),
        (2, True, 'Eq(v3.forward, v2.forward.laplace + 1)', 3, 2, ('v1', 'v2')),
        (1, False, 'rec.interpolate(v2)', 3, 2, ('v1', 'v2')),
        (1, False, 'Eq(v3.backward, v2.laplace + 1)', 3, 2, ('v1', 'v2')),
        (1, False, 'Eq(v3.backward, v2.backward.laplace + 1)', 3, 2, ('v1', 'v2')),
        (2, False, 'Eq(v3.backward, v2.backward.laplace + 1)', 3, 2, ('v1', 'v2')),
    ])
    def test_haloupdate_buffer_cases(self, sz, fwd, expr, exp0, exp1, args, mode):
        grid = Grid((65, 65, 65), topology=('*', 1, '*'))

        v1 = TimeFunction(name='v1', grid=grid, space_order=4, time_order=1,
                          save=Buffer(1))
        v2 = TimeFunction(name='v2', grid=grid, space_order=4, time_order=1,
                          save=Buffer(1))
        v3 = TimeFunction(name='v3', grid=grid, space_order=4, time_order=1,  # noqa
                          save=Buffer(1))

        rec = SparseTimeFunction(name='rec', grid=grid, nt=500, npoint=65)  # noqa

        if fwd:
            eqns = [Eq(v1.forward, v2.laplace + v1),
                    Eq(v2.forward, v1.forward.dx2 + v2),
                    eval(expr)]
        else:
            eqns = [Eq(v1.backward, v2.laplace + v1),
                    Eq(v2.backward, v1.backward.dx2 + v2),
                    eval(expr)]

        op = Operator(eqns)
        _ = op.cfunction

        # Check for time loop direction
        trees = retrieve_iteration_tree(op)
        direction = Forward if fwd else Backward
        for tree in trees:
            assert tree[0].direction == direction

        calls, _ = check_halo_exchanges(op, exp0, exp1)
        for i, v in enumerate(args):
            assert calls[i].arguments[0] is eval(v)

    @pytest.mark.parallel(mode=1)
    def test_avoid_hoisting_if_antidep(self, mode):
        grid = Grid(shape=(65, 65, 65))

        v1 = TimeFunction(name='v1', grid=grid, space_order=2, time_order=1,
                          save=Buffer(1))
        v2 = TimeFunction(name='v2', grid=grid, space_order=2, time_order=1,
                          save=Buffer(1))
        v3 = TimeFunction(name='v3', grid=grid, space_order=2, time_order=1,
                          save=Buffer(1))

        eqns = [Eq(v1, v2.laplace + v3),
                Eq(v2, v1.dx2 + v2),
                Eq(v3, v2.laplace + v1)]

        op = Operator(eqns)
        _ = op.cfunction

        calls, _ = check_halo_exchanges(op, 3, 2)
        # More specifically, we ensure HaloSpot(v2) is on the last loop nest
        assert calls[0].arguments[0] is v1
        assert calls[1].arguments[0] is v2

    @pytest.mark.parallel(mode=2)
    def test_haloupdate_if_increment_reads_elsewhere(self, mode):
        """
        An increment that reads the incremented Function at other points than
        those it updates needs the halo of the Function.
        """
        grid = Grid(shape=(11, 11))
        x, y = grid.dimensions

        g = Function(name='g', grid=grid, space_order=2)

        op = Operator([Eq(g, 1),
                       Inc(g.subs(y, 0), g.subs({x: x + x.spacing, y: 1}))])
        op.apply()

        assert len(FindNodes(HaloUpdateCall).visit(op)) == 1
        # The last node reads past the domain, in the zero halo
        expected = np.full(11, 2.)
        expected[-1] = 1
        data = g.data_gather(rank=0)
        if grid.distributor.myrank == 0:
            assert np.all(data[:, 0] == expected)

    @pytest.mark.parallel(mode=1)
    def test_hoist_haloupdate_if_in_the_middle(self, mode):
        grid = Grid(shape=(65, 65, 65))

        v1 = TimeFunction(name='v1', grid=grid, space_order=2, time_order=1)
        v2 = TimeFunction(name='v2', grid=grid, space_order=2, time_order=1)

        rec = SparseTimeFunction(name='rec', grid=grid, nt=500, npoint=65)  # noqa

        eqns = [Eq(v1.forward, v2.laplace),
                Eq(v2.forward, v1.laplace + v2),
                rec.interpolate(expr=v1.forward)]

        op = Operator(eqns)
        _ = op.cfunction

        calls, _ = check_halo_exchanges(op, 3, 2)
        assert calls[0].arguments[0] is v2
        assert calls[1].arguments[0] is v1

    @pytest.mark.parallel(mode=2)
    def test_merge_smart_if_within_conditional(self, mode):
        grid = Grid(shape=(11, 11))
        time = grid.time_dim

        t_sub = ConditionalDimension(name='t_sub', parent=time, factor=3)

        f = TimeFunction(name='f', grid=grid, space_order=4)
        s = SparseTimeFunction(name='s', grid=grid, npoint=1, nt=100)

        eq = Eq(f.forward, f.laplace + .002)

        rec = s.interpolate(expr=f, implicit_dims=t_sub)

        op = Operator(rec + [eq])

        # Check generated code -- the halo exchange is expected at the top of
        # the time loop, outside of any conditional
        calls, tloop = check_halo_exchanges(op, 1, 1)
        assert tloop.nodes[0].body[0].body[0] is calls[0]

        op.apply(time_M=3)

        assert np.isclose(norm(f), 254292.75, atol=1e-1, rtol=0)
        assert np.isclose(norm(s), 191.44644, atol=1e-1, rtol=0)

        # Analogous to above, but going backwards in time
        eq1 = Eq(f.backward, f.laplace + .002)

        op1 = Operator(rec + [eq1])
        _ = op1.cfunction

        check_halo_exchanges(op1, 1, 1)

        # Check that the halo update is still at the top of the time loop and
        # so outside of any conditional
        for n in FindNodes(Conditional).visit(op1):
            assert len(FindNodes(HaloUpdateCall).visit(n)) == 0

    @pytest.mark.parametrize('dtype', [np.float32, np.complex64])
    @pytest.mark.parallel(mode=2)
    def test_allreduce_time(self, dtype, mode):
        space_order = 8
        nx, ny = 11, 11

        grid = Grid(shape=(nx, ny))
        tt = grid.time_dim
        nt = 10

        c = tt if dtype == np.float32 else tt + tt * 1j

        ux = TimeFunction(name="ux", grid=grid, time_order=1, space_order=space_order,
                          dtype=dtype)
        g = TimeFunction(name="g", grid=grid, dimensions=(tt, ), shape=(nt,),
                         dtype=dtype)

        op = Operator([Eq(ux.forward, ux + c), Inc(g, ux)], name="Op")
        assert_structure(op, ['t,x,y', 't'], 'txy')

        # Reduce should be in time loop but not in space loop
        iters = FindNodes(Iteration).visit(op)
        for i in iters:
            if i.dim.is_Time:
                assert len(FindNodes(Call).visit(i)) == 1  # one allreduce
            else:
                assert len(FindNodes(Call).visit(i)) == 0

        op.apply(time_m=0, time_M=nt-1)
        if dtype == np.float32:
            assert np.isclose(np.max(g.data), 4356.0)
        else:
            assert np.isclose(np.max(g.data), 4356.0 + 4356.0j)

    @pytest.mark.parallel(mode=2)
    def test_multi_allreduce_time(self, mode):
        space_order = 8
        nx, ny = 11, 11

        grid = Grid(shape=(nx, ny))
        tt = grid.time_dim
        nt = 10

        ux = TimeFunction(name="ux", grid=grid, time_order=1, space_order=space_order)
        g = TimeFunction(name="g", grid=grid, dimensions=(tt, ), shape=(nt,))
        h = TimeFunction(name="h", grid=grid, dimensions=(tt, ), shape=(nt,))

        op = Operator([Eq(ux.forward, ux + tt), Inc(g, ux), Inc(h, ux)], name="Op")
        assert_structure(op, ['t,x,y', 't'], 'txy')

        # Make sure the two allreduce calls are in the time the loop
        iters = FindNodes(Iteration).visit(op)
        for i in iters:
            if i.dim.is_Time:
                assert len(FindNodes(Call).visit(i)) == 2  # Two allreduce
            else:
                assert len(FindNodes(Call).visit(i)) == 0

        op.apply(time_m=0, time_M=nt-1)
        assert np.isclose(np.max(g.data), 4356.0)
        assert np.isclose(np.max(h.data), 4356.0)

    @pytest.mark.parallel(mode=2)
    def test_multi_allreduce_time_cond(self, mode):
        space_order = 8
        nx, ny = 11, 11

        grid = Grid(shape=(nx, ny))
        tt = grid.time_dim
        nt = 20
        ct = ConditionalDimension(name="ct", parent=tt, factor=2)

        ux = TimeFunction(name="ux", grid=grid, time_order=1, space_order=space_order)
        g = TimeFunction(name="g", grid=grid, dimensions=(ct, ), shape=(int(nt/2),),
                         time_dim=ct)
        h = TimeFunction(name="h", grid=grid, dimensions=(ct, ), shape=(int(nt/2),),
                         time_dim=ct)

        op = Operator([Eq(g, 0), Eq(ux.forward, tt), Inc(g, ux), Inc(h, ux)], name="Op")
        assert_structure(op, ['t', 't,x,y', 't,x,y'], 'txyxy')

        # Make sure the two allreduce calls are in the time the loop
        iters = FindNodes(Iteration).visit(op)
        for i in iters:
            if i.dim.is_Time:
                assert len(FindNodes(Call).visit(i)) == 2  # Two allreduce
            else:
                assert len(FindNodes(Call).visit(i)) == 0

        op.apply(time_m=0, time_M=nt-1)

        expected = [nx * ny * max(t-1, 0) for t in range(0, nt, 2)]
        assert np.allclose(g.data, expected)
        assert np.allclose(h.data, expected)

    @pytest.mark.parallel(mode=2)
    def test_allreduce_multicond(self, mode):
        space_order = 8
        nx, ny = 11, 11

        grid = Grid(shape=(nx, ny))
        tt = grid.time_dim
        nt = 20
        ct = ConditionalDimension(name="ct", parent=tt, factor=2)
        ct2 = ConditionalDimension(name="ct2", parent=tt, factor=8)

        ux = TimeFunction(name="ux", grid=grid, time_order=1, space_order=space_order)
        uy = TimeFunction(name="uy", grid=grid, time_order=1, space_order=space_order)
        g = TimeFunction(name="g", grid=grid, dimensions=(ct, ), shape=(int(nt/2),),
                         time_dim=ct)
        h = TimeFunction(name="h", grid=grid, dimensions=(ct, ), shape=(int(nt/2),),
                         time_dim=ct)

        op = Operator([Eq(g, 0), Eq(ux.forward, tt), Inc(g, ux), Inc(h, ux),
                       Eq(uy, tt, implicit_dims=ct2)],
                      name="Op")
        assert_structure(op, ['t', 't,x,y', 't,x,y', 't,x,y'], 'txyxyxy')

        # Make sure the two allreduce calls are in the time the loop
        iters = FindNodes(Iteration).visit(op)
        for i in iters:
            if i.dim.is_Time:
                assert len(FindNodes(Call).visit(i)) == 2  # Two allreduce
            else:
                assert len(FindNodes(Call).visit(i)) == 0

        # Check conditionals
        conds = FindNodes(Conditional).visit(op)
        assert len(conds) == 3
        # First one is just g initialization
        sym0 = FindSymbols().visit(conds[0])
        assert set(sym0) == {ct.symbolic_factor, tt, g}
        assert grid.distributor._obj_comm not in sym0
        # Second one is g and h and allreduce
        sym1 = FindSymbols().visit(conds[1])
        assert g in sym1
        assert h in sym1
        assert ux in sym1
        # The allreduce
        assert grid.distributor._obj_comm in sym1
        # Last one is only uy
        sym2 = FindSymbols().visit(conds[-1])
        assert g not in sym2
        assert h not in sym2
        assert uy in sym2
        assert grid.distributor._obj_comm not in sym2

        op.apply(time_m=0, time_M=nt-1)

        expected = [nx * ny * max(t-1, 0) for t in range(0, nt, 2)]
        assert np.allclose(g.data, expected)
        assert np.allclose(h.data, expected)

    @pytest.mark.parallel(mode=1)
    def test_lift_halo_update_outside_distributed(self, mode):
        grid = Grid(shape=(28, 28, 28))
        x, _, _ = grid.dimensions
        h_x = x.spacing

        vx = TimeFunction(name="vx", grid=grid, space_order=4, time_order=1)
        vy = TimeFunction(name="vy", grid=grid, space_order=4, time_order=1)
        vz = TimeFunction(name="vz", grid=grid, space_order=4, time_order=1)

        eqn = Eq(vz, vz.dy + vz.dx(x0=x - 5.*h_x) + (vx.dy + vy.dx).dx.dy + vz)

        # Ensure the Operator can be constructed and jit-compiled correctly
        op = Operator(eqn)
        _ = op.cfunction

        # Check generated code -- expected one halo exchange exactly at the top
        # of the time loop
        tloop = get_time_loop(op)
        halo_update = tloop.nodes[0].body[0].body[0].body[0]
        assert isinstance(halo_update, HaloUpdateList)

    @pytest.mark.parallel(mode=4)
    def test_ensure_halo_updates_within_seq_loops(self, mode):
        n = 30
        grid = Grid(shape=(n, n))

        x, y = grid.dimensions
        d = Dimension(name="d")

        a = Function(name="a", grid=grid, space_order=8)
        b = a.func(name='b')

        g = Function(name="g", grid=grid, space_order=8, dimensions=(x, y, d),
                     shape=(n, n, 2))
        h = g.func(name='h')

        eqns = [Eq(a, 0.0),
                Eq(h, b * g),
                Inc(a, b * (h.dx + h.dy))]

        op = Operator(eqns, opt=('advanced', {'openmp': True}))
        _ = op.cfunction

        # Check generated code -- expected one halo exchange within a sequential
        # `d` loop
        assert_structure(op, ['x,y', 'x,y,d', 'd', 'x,y,d'], 'xyddxyd')
        iters = FindNodes(Iteration).visit(op)
        assert iters[2].dim is d and iters[2].is_Parallel
        assert iters[3].dim is d and iters[3].is_Sequential

        # Probably unnecessary, but ensures there's no hanging
        op.apply()

    @pytest.mark.parallel(mode=4)
    def test_halo_inner_dim(self, mode):
        grid = Grid((11, 11, 11))

        np.random.seed(0)
        v = TimeFunction(name="v", grid=grid, space_order=4,
                         time_order=1, save=Buffer(1))
        v.data[:] = np.random.randn(*grid.shape)
        e = TimeFunction(name="dummy", grid=grid, space_order=4, time_order=0)

        eq = [Eq(v.forward, v + 1), Eq(e, v.forward.dydz)]

        op = Operator(eq, opt=('advanced', {'blocklevels': 0}))

        assert_structure(op, ['txyz', 't', 'txyz', 'txyz'], 'txyzxyzz')
        op(time=100)

        assert np.isclose(norm(e), 23484.863, rtol=0, atol=1e-1)

    @pytest.mark.parallel(mode=[(1, 'overlap2')])
    def test_merge_subset_comms_w_overlap(self, mode):
        grid = Grid(shape=(50, 50, 50))

        f = Function(name='f', grid=grid, space_order=8)
        g = f.func(name='g')
        u = TimeFunction(name='u', grid=grid, time_order=2, space_order=8,
                         save=Buffer(2))

        eqns = [
            Eq(f, u.dx),
            Eq(g, u.dy),
            Eq(u.forward, u + u.backward + u.laplace + f + g.dx),
        ]

        op = Operator(eqns)

        _ = op.cfunction

        # Check generated code -- expected one halo exchange for `u` before
        # the first set of loops within `tloop`, and one halo exchange for `g`
        # before the second set of loops
        tloop = get_time_loop(op)
        body = tloop.nodes[0].body[0].body
        halo_update0 = body[0].body[0]
        assert isinstance(halo_update0, HaloUpdateList)
        halo_update1 = body[1].body[0]
        assert isinstance(halo_update1, HaloUpdateList)

    @pytest.mark.parallel(mode=1)
    def test_function_on_subdomain_no_exchange(self, mode):

        class Boundary(SubDomain):
            name = 'boundary'

            def define(self, dimensions):
                x, y, z = dimensions
                return {x: ('left', 1), y: ('middle', 1, 1), z: ('right', 1)}

        grid = Grid(shape=(6, 6, 6))
        boundary = Boundary(grid=grid)

        f = TimeFunction(name='f', grid=boundary, space_order=2)

        op = Operator(Eq(f.forward, f))
        _ = op.cfunction

        # Halo should not be considered touched, despite symbolic offsets in indices due
        # to Function on SubDomain
        check_halo_exchanges(op, 0, 0)

    @pytest.mark.parallel(mode=[(1, 'overlap'), (1, 'overlap2'), (1, 'full'),
                                (2, 'overlap'), (2, 'overlap2'), (2, 'full')])
    @pytest.mark.parametrize('time_dependent', [False, True])
    def test_overlap_within_iteration(self, mode, time_dependent):
        grid = Grid(shape=(16, 16), extent=(15., 15.), topology=('*', 1))
        if time_dependent:
            u = TimeFunction(name='u', grid=grid, space_order=2)
            v = TimeFunction(name='v', grid=grid, space_order=2)
            u.data_with_halo[:] = 0
            equations = [Eq(u.forward, u + u.laplace + 1),
                         Eq(v.forward, u.forward + u.forward.laplace)]
        else:
            u = Function(name='u', grid=grid, space_order=2)
            v = Function(name='v', grid=grid, space_order=2)
            equations = [Eq(u, 1), Eq(v, u + u.laplace)]

        op = Operator(equations, name='OverlapWithinIteration')
        calls = FindNodes(ComputeCall).visit(op)
        assert len(calls) == int(time_dependent)
        if time_dependent:
            check_halo_exchanges(op, 2, 1)
            assert calls == FindNodes(ComputeCall).visit(get_time_loop(op))
            op.apply(time_M=0)
            values = np.asarray(v.data[1])
        else:
            op.apply()
            values = np.asarray(v.data)

        x, y = np.meshgrid(*grid.distributor.glb_numb, indexing='ij')
        # The zero exterior halo subtracts one at each physical boundary
        expected = 1 - (x == 0) - (x == 15) - (y == 0) - (y == 15)
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-7)

    @pytest.mark.parallel(mode=[(2, 'overlap2')])
    @pytest.mark.parametrize('blocklevels', [0, 1])
    def test_region_parameters(self, mode, blocklevels):
        """Region bindings survive blocking, parameter updates and MPI lowering."""
        grid = Grid(shape=(32, 64), topology=(1, 2))

        u = TimeFunction(name='u', grid=grid, space_order=4)

        eq = Eq(u.forward, u + .01*u.laplace + .125)

        op = Operator(eq, opt=('advanced', {'blockinner': True,
                                            'blocklevels': blocklevels}))

        compute = op._func_table['compute0'].root
        assert [str(i) for i in compute.body.unpacks] == [
            'const int y_m = reg0->y_m;', 'const int y_M = reg0->y_M;'
        ]

        # Core and boundary calls select different records of the same region array
        core, = FindNodes(ComputeCall).visit(op)
        remainder = op._func_table['remainder0'].root
        boundary, = FindNodes(ComputeCall).visit(remainder)
        assert str(core.region) == '&(reg0[0])'
        assert str(boundary.region) == '&(reg0[i + 1])'

        _ = op.cfunction

    @pytest.mark.parallel(mode=[(1, 'overlap2')])
    def test_region_reuse(self, mode):
        """Region struct types must preserve reuse of identical compute helpers."""
        grid = Grid(shape=(32, 32))
        time = grid.time_dim

        u = TimeFunction(name='u', grid=grid, space_order=2)
        v = TimeFunction(name='v', grid=grid, space_order=2)

        early = ConditionalDimension(name='early', parent=time, condition=time <= 2)
        late = ConditionalDimension(name='late', parent=time, condition=time > 2)

        eqs = [Eq(u.forward, u.dx2 + 1, implicit_dims=early),
               Eq(v.forward, v.dx2 + 1, implicit_dims=late)]

        op = Operator(eqs, name='RegionReuse')

        # One shared helper, with the region parameter renamed during abstraction
        compute, = [i.root for i in op._func_table.values()
                    if isinstance(i.root, ComputeFunction)]
        assert [str(i) for i in compute.body.unpacks] == [
            'const int x_m = o0->x_m;', 'const int x_M = o0->x_M;'
        ]

        # The two call sites retain separate records with the same C type
        regions = [i for i in op.parameters if isinstance(i, MPIRegion)]
        assert [i.pname for i in regions] == ['region0', 'region0']
        calls = FindNodes(ComputeCall).visit(op)
        assert [str(i.region) for i in calls] == ['&(reg0[0])', '&(reg1[0])']

        op.apply(time_M=3)

    @pytest.mark.parametrize('overwrite', [False, True])
    @pytest.mark.parallel(mode=[(2, 'basic'), (2, 'overlap2')])
    def test_hoisting_after_overwrite(self, overwrite, mode):
        """A late overwrite invalidates an earlier exchange for the next step."""
        class Boundary(SubDomain):
            name = 'boundary'

            def define(self, dimensions):
                x, y = dimensions
                return {x: x, y: ('left', 1)}

        grid = Grid(shape=(16, 16), extent=(15., 15.), topology=(2, 1))
        boundary = Boundary(grid=grid)

        u = TimeFunction(name='u', grid=grid, space_order=2)
        rec = SparseTimeFunction(name='rec', grid=grid, nt=4, npoint=1)

        np.asarray(rec.coordinates.data)[:] = (7.5, 0.)

        eqs = [Eq(u.forward, u + u.dx + 1), rec.interpolate(expr=u.forward)]
        if overwrite:
            eqs.append(Eq(u.forward, 0, subdomain=boundary))

        op = Operator(eqs, name='BoundaryOverwrite')

        op.apply(time_M=3)

        expected = np.ones((4, 1)) if overwrite else np.arange(1, 5)[:, None]
        assert np.allclose(np.asarray(rec.data), expected)

        calls = FindNodes(HaloUpdateCall).visit(get_time_loop(op))
        assert len(calls) == (2 if overwrite else 1)


class TestOperatorAdvanced:

    @pytest.mark.parallel(mode=4)
    def test_injection_wodup(self, mode):
        """
        Test injection operator when the sparse points don't need to be replicated
        ("wodup" -> w/o duplication) over multiple MPI ranks.
        """
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))

        f = Function(name='f', grid=grid, space_order=1)
        f.data[:] = 0.
        coords = np.array([(0.5, 0.5), (0.5, 2.5), (2.5, 0.5), (2.5, 2.5)])
        sf = SparseFunction(name='sf', grid=grid, npoint=len(coords), coordinates=coords)
        sf.data[:] = 4.

        # This is the situation at this point
        # O is a grid point
        # * is a sparse point
        #
        # O --- O --- O --- O
        # |  *  |     |  *  |
        # O --- O --- O --- O
        # |     |     |     |
        # O --- O --- O --- O
        # |  *  |     |  *  |
        # O --- O --- O --- O

        op = Operator(sf.inject(field=f, expr=sf + 1))
        op.apply()

        assert np.all(f.data == 1.25)

    @pytest.mark.parallel(mode=4)
    @switchconfig(condition=isinstance(configuration['compiler'],
                  (OneapiCompiler)), safe_math=True)
    def test_injection_wodup_wtime(self, mode):
        """
        Just like ``test_injection_wodup``, but using a SparseTimeFunction
        instead of a SparseFunction. Hence, the data scattering/gathering now
        has to correctly pack/unpack multidimensional arrays.
        """
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))

        save = 3
        f = TimeFunction(name='f', grid=grid, save=save, space_order=1)
        f.data[:] = 0.
        coords = np.array([(0.5, 0.5), (0.5, 2.5), (2.5, 0.5), (2.5, 2.5)])
        sf = SparseTimeFunction(name='sf', grid=grid, nt=save,
                                npoint=len(coords), coordinates=coords)
        sf.data[0, :] = 4.
        sf.data[1, :] = 8.
        sf.data[2, :] = 12.

        op = Operator(sf.inject(field=f, expr=sf + 1))
        op.apply()

        assert np.all(f.data[0] == 1.25)
        assert np.all(f.data[1] == 2.25)
        assert np.all(f.data[2] == 3.25)

    @pytest.mark.parallel(mode=4)
    def test_injection_dup(self, mode):
        """
        Test injection operator when the sparse points are replicated over
        multiple MPI ranks.
        """
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))
        x, y = grid.dimensions

        f = Function(name='f', grid=grid)
        f.data[:] = 0.
        coords = [(0.5, 0.5), (1.5, 2.5), (1.5, 1.5), (2.5, 1.5)]
        sf = SparseFunction(name='sf', grid=grid, npoint=len(coords), coordinates=coords)
        sf.data[:] = 4.

        # Global view (left) and local view (right, after domain decomposition)
        # O is a grid point
        # x is a halo point
        # A, B, C, D are sparse points
        #                               Rank0           Rank1
        # O --- O --- O --- O           O --- O --- x   x --- O --- O
        # |  A  |     |     |           |  A  |     |   |     |     |
        # O --- O --- O --- O           O --- O --- x   x --- O --- O
        # |     |  C  |  B  |     -->   |     |  C  |   |  C  |  B  |
        # O --- O --- O --- O           x --- x --- x   x --- x --- x
        # |     |  D  |     |           Rank2           Rank3
        # O --- O --- O --- O           x --- x --- x   x --- x --- x
        #                               |     |  C  |   |  C  |  B  |
        #                               O --- O --- x   x --- O --- O
        #                               |     |  D  |   |  D  |     |
        #                               O --- O --- x   x --- O --- O
        #
        # Expected `f.data` (global view)
        #
        # 1.25 --- 1.25 --- 0.00 --- 0.00
        #  |        |        |        |
        # 1.25 --- 2.50 --- 2.50 --- 1.25
        #  |        |        |        |
        # 0.00 --- 2.50 --- 3.75 --- 1.25
        #  |        |        |        |
        # 0.00 --- 1.25 --- 1.25 --- 0.00

        op = Operator(sf.inject(field=f, expr=sf + 1))
        op.apply()

        glb_pos_map = grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x] and LEFT in glb_pos_map[y]:  # rank0
            assert np.all(f.data_ro_domain == [[1.25, 1.25], [1.25, 2.5]])
        elif LEFT in glb_pos_map[x] and RIGHT in glb_pos_map[y]:  # rank1
            assert np.all(f.data_ro_domain == [[0., 0.], [2.5, 1.25]])
        elif RIGHT in glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert np.all(f.data_ro_domain == [[0., 2.5], [0., 1.25]])
        elif RIGHT in glb_pos_map[x] and RIGHT in glb_pos_map[y]:
            assert np.all(f.data_ro_domain == [[3.75, 1.25], [1.25, 0.]])

    @pytest.mark.parallel(mode=4)
    def test_interpolation_wodup(self, mode):
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))

        f = Function(name='f', grid=grid, space_order=1)
        f.data[:] = 4.
        coords = [(0.5, 0.5), (0.5, 2.5), (2.5, 0.5), (2.5, 2.5)]
        sf = SparseFunction(name='sf', grid=grid, npoint=len(coords), coordinates=coords)
        sf.data[:] = 0.

        # This is the situation at this point
        # O is a grid point
        # * is a sparse point
        #
        # O --- O --- O --- O
        # |  *  |     |  *  |
        # O --- O --- O --- O
        # |     |     |     |
        # O --- O --- O --- O
        # |  *  |     |  *  |
        # O --- O --- O --- O

        op = Operator(sf.interpolate(expr=f))
        op.apply()

        assert np.all(sf.data == 4.)

    @pytest.mark.parallel(mode=4)
    def test_interpolation_dup(self, mode):
        """
        Test interpolation operator when the sparse points are replicated over
        multiple MPI ranks.
        """
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))
        x, y = grid.dimensions

        # Init Function+data
        f = Function(name='f', grid=grid)
        f.data[:] = np.array([[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]])
        coords = np.array([(0.5, 0.5), (1.5, 2.5), (1.5, 1.5), (2.5, 1.5)])
        sf = SparseFunction(name='sf', grid=grid, npoint=len(coords), coordinates=coords)
        sf.data[:] = 0.

        # Global view (left) and local view (right, after domain decomposition)
        # O is a grid point
        # x is a halo point
        # A, B, C, D are sparse points
        #                               Rank0           Rank1
        # O --- O --- O --- O           O --- O --- x   x --- O --- O
        # |  A  |     |     |           |  A  |     |   |     |     |
        # O --- O --- O --- O           O --- O --- x   x --- O --- O
        # |     |  C  |  B  |     -->   |     |  C  |   |  C  |  B  |
        # O --- O --- O --- O           x --- x --- x   x --- x --- x
        # |     |  D  |     |           Rank2           Rank3
        # O --- O --- O --- O           x --- x --- x   x --- x --- x
        #                               |     |  C  |   |  C  |  B  |
        #                               O --- O --- x   x --- O --- O
        #                               |     |  D  |   |  D  |     |
        #                               O --- O --- x   x --- O --- O
        #
        # The initial `f.data` is (global view)
        #
        # 1. --- 1. --- 1. --- 1.
        # |      |      |      |
        # 2. --- 2. --- 2. --- 2.
        # |      |      |      |
        # 3. --- 3. --- 3. --- 3.
        # |      |      |      |
        # 4. --- 4. --- 4. --- 4.
        #
        # Expected `sf.data` (global view)
        #
        # 1.5 --- 2.5 --- 2.5 --- 3.5

        op = Operator(sf.interpolate(expr=f))
        op.apply()

        assert np.all(sf.data == [1.5, 2.5, 2.5, 3.5][grid.distributor.myrank])

    @pytest.mark.parallel(mode=4)
    def test_interpolation_sinc(self, mode):
        """
        Sinc interpolation reads both its gridpoints and its weights from
        host-tabulated SubFunctions, whose local size is that of the scattered
        coordinates rather than the global `npoint`.
        """
        grid = Grid(shape=(4, 4), extent=(3.0, 3.0))

        f = Function(name='f', grid=grid, space_order=2)
        f.data[:] = np.array([[1, 1, 1, 1], [2, 2, 2, 2],
                              [3, 3, 3, 3], [4, 4, 4, 4]])

        # On-node points, for which the windowed sinc weights are a delta
        coords = np.array([(1.0, 1.0), (1.0, 2.0), (2.0, 1.0), (2.0, 2.0)])
        sf = SparseFunction(name='sf', grid=grid, npoint=len(coords),
                            coordinates=coords, interpolation='sinc', r=2)
        sf.data[:] = 0.

        op = Operator(sf.interpolate(expr=f))
        op.apply()

        assert np.allclose(sf.data, [2., 2., 3., 3.][grid.distributor.myrank])

    @pytest.mark.parallel(mode=2)
    def test_subsampling(self, mode):
        grid = Grid(shape=(40,))
        x = grid.dimensions[0]
        t = grid.stepping_dim
        time = grid.time_dim

        nt = 9

        f = TimeFunction(name='f', grid=grid)
        f.data_with_halo[:] = 1.

        # Setup subsampled function
        factor = 4
        nsamples = (nt+factor-1)//factor
        times = ConditionalDimension('t_sub', parent=time, factor=factor)
        fsave = TimeFunction(name='fsave', grid=grid, save=nsamples, time_dim=times)

        eqns = [Eq(f.forward, f[t, x-1] + f[t, x+1]), Eq(fsave, f)]
        op = Operator(eqns)
        op.apply(time=nt-1)

        assert np.all(f.data_ro_domain[0] == fsave.data_ro_domain[nsamples-1])
        glb_pos_map = f.grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x]:
            assert np.all(fsave.data_ro_domain[nsamples-1, nt-1:] == 256.)
        else:
            assert np.all(fsave.data_ro_domain[nsamples-1, :-(nt-1)] == 256.)

        # Also check there are no redundant halo exchanges
        calls = FindNodes(Call).visit(op)
        assert len(calls) == 1
        # In particular, there is no need for a halo exchange within the conditional
        conditional = FindNodes(Conditional).visit(op)
        assert len(conditional) == 1
        assert len(FindNodes(Call).visit(conditional[0])) == 0

    @pytest.mark.parallel(mode=2)
    def test_arguments_subrange(self, mode):
        """
        Test op.apply when a subrange is specified for a distributed dimension.
        """
        grid = Grid(shape=(16,))
        x = grid.dimensions[0]

        f = TimeFunction(name='f', grid=grid)

        op = Operator(Eq(f.forward, f + 1.))
        op.apply(time=0, x_m=4, x_M=11)

        glb_pos_map = f.grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x]:
            assert np.all(f.data_ro_domain[1, :4] == 0.)
            assert np.all(f.data_ro_domain[1, 4:] == 1.)
        else:
            assert np.all(f.data_ro_domain[1, :-4] == 1.)
            assert np.all(f.data_ro_domain[1, -4:] == 0.)

    @pytest.mark.parallel(mode=2)
    def test_bcs_basic(self, mode):
        """
        Test MPI in presence of boundary condition loops. Here, no halo exchange
        is expected (as there is no stencil in the computed expression) but we
        check that:

            * the left BC loop is computed by the leftmost rank only
            * the right BC loop is computed by the rightmost rank only
        """
        grid = Grid(shape=(20,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        thickness = 4

        u = TimeFunction(name='u', grid=grid, time_order=1)

        xleft = SubDimension.left(name='xleft', parent=x, thickness=thickness)
        xi = SubDimension.middle(name='xi', parent=x,
                                 thickness_left=thickness, thickness_right=thickness)
        xright = SubDimension.right(name='xright', parent=x, thickness=thickness)

        t_in_centre = Eq(u[t+1, xi], 1)
        leftbc = Eq(u[t+1, xleft], u[t+1, xleft+1] + 1)
        rightbc = Eq(u[t+1, xright], u[t+1, xright-1] + 1)

        op = Operator([t_in_centre, leftbc, rightbc])

        op.apply(time_m=1, time_M=1)

        glb_pos_map = u.grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x]:
            assert np.all(u.data_ro_domain[0, thickness:] == 1.)
            assert np.all(u.data_ro_domain[0, :thickness] == range(thickness+1, 1, -1))
        else:
            assert np.all(u.data_ro_domain[0, :-thickness] == 1.)
            assert np.all(u.data_ro_domain[0, -thickness:] == range(2, thickness+2))

    @pytest.mark.parallel(mode=2)
    def test_interior_w_stencil(self, mode):
        grid = Grid(shape=(10,))
        x = grid.dimensions[0]
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid)

        op = Operator(Eq(u.forward, u[t, x-1] + u[t, x+1] + 1, subdomain=grid.interior))
        op.apply(time=1)

        glb_pos_map = u.grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x]:
            assert np.all(u.data_ro_domain[0, 1] == 2.)
            assert np.all(u.data_ro_domain[0, 2:] == 3.)
        else:
            assert np.all(u.data_ro_domain[0, -2] == 2.)
            assert np.all(u.data_ro_domain[0, :-2] == 3.)

    @pytest.mark.parallel(mode=4)
    def test_misc_dims(self, mode):
        """
        Test MPI in presence of Functions with mixed distributed/replicated
        Dimensions, with only a strict subset of the Grid dimensions used.
        """
        dx = Dimension(name='dx')
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        glb_pos_map = grid.distributor.glb_pos_map
        time = grid.time_dim

        u = TimeFunction(name='u', grid=grid, time_order=1, space_order=2, save=4)
        c = Function(name='c', grid=grid, dimensions=(x, dx), shape=(4, 5))

        step = Eq(u.forward, (
            u[time, x-2, y] * c[x, 0]
            + u[time, x-1, y] * c[x, 1]
            + u[time, x, y] * c[x, 2]
            + u[time, x+1, y] * c[x, 3]
            + u[time, x+2, y] * c[x, 4]))

        for i in range(4):
            c.data[i, 0] = 1.0+i
            c.data[i, 1] = 1.0+i
            c.data[i, 2] = 3.0+i
            c.data[i, 3] = 6.0+i
            c.data[i, 4] = 5.0+i

        u.data[:] = 0.0
        u.data[0, 2, :] = 2.0

        op = Operator(step)

        op(time_m=0, time_M=0)

        if LEFT in glb_pos_map[x]:
            assert(np.all(u.data[1, 0, :] == 10.0))
            assert(np.all(u.data[1, 1, :] == 14.0))
        else:
            assert(np.all(u.data[1, 2, :] == 10.0))
            assert(np.all(u.data[1, 3, :] == 8.0))

    @pytest.mark.parallel(mode=9)
    def test_nontrivial_operator(self, mode):
        """
        Test MPI in a non-trivial scenario: ::

            * 9 processes logically organised in a 3x3 cartesian grid (as opposed to
              most tests in this module, which only use 2 or 4 processed);
            * star-like stencil expression;
            * non-trivial Higdon-like BCs;
            * simultaneous presence of TimeFunction(grid), Function(grid), and
              Function(dimensions)
        """
        size_x, size_y = 9, 9
        tkn = 2

        # Grid and Dimensions
        grid = Grid(shape=(size_x, size_y,))
        x, y = grid.dimensions
        t = grid.stepping_dim

        # SubDimensions to implement BCs
        xl, yl = [SubDimension.left(f'{d.name}l', d, tkn) for d in [x, y]]
        xi, yi = [SubDimension.middle(f'{d.name}i', d, tkn, tkn) for d in [x, y]]
        xr, yr = [SubDimension.right(f'{d.name}r', d, tkn) for d in [x, y]]

        # Functions
        u = TimeFunction(name='f', grid=grid)
        m = Function(name='m', grid=grid)
        c = Function(name='c', grid=grid, dimensions=(x,), shape=(size_x,))

        # Data initialization
        u.data_with_halo[:] = 0.
        m.data_with_halo[:] = 1.
        c.data_with_halo[:] = 0.

        # Equations
        c_init = Eq(c, 1.)
        eqn = Eq(u[t+1, xi, yi], u[t, xi, yi] + m[xi, yi] + c[xi] + 1.)
        bc_left = Eq(u[t+1, xl, yi], u[t+1, xl+1, yi] + 1.)
        bc_right = Eq(u[t+1, xr, yi], u[t+1, xr-1, yi] + 1.)
        bc_top = Eq(u[t+1, xi, yl], u[t+1, xi, yl+1] + 1.)
        bc_bottom = Eq(u[t+1, xi, yr], u[t+1, xi, yr-1] + 1.)

        op = Operator([c_init, eqn, bc_left, bc_right, bc_top, bc_bottom])
        op.apply(time=0)

        # Expected (global view):
        # 0 0 5 5 5 5 5 0 0
        # 0 0 4 4 4 4 4 0 0
        # 5 4 3 3 3 3 3 4 5
        # 5 4 3 3 3 3 3 4 5
        # 5 4 3 3 3 3 3 4 5
        # 5 4 3 3 3 3 3 4 5
        # 0 0 4 4 4 4 4 0 0
        # 0 0 5 5 5 5 5 0 0

        assert np.all(u.data_ro_domain[0] == 0)  # The write occurs at t=1

        glb_pos_map = u.grid.distributor.glb_pos_map
        # Check cornes
        if LEFT in glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert np.all(u.data_ro_domain[1] == [[0, 0, 5], [0, 0, 4], [5, 4, 3]])
        elif LEFT in glb_pos_map[x] and RIGHT in glb_pos_map[y]:
            assert np.all(u.data_ro_domain[1] == [[5, 0, 0], [4, 0, 0], [3, 4, 5]])
        elif RIGHT in glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert np.all(u.data_ro_domain[1] == [[5, 4, 3], [0, 0, 4], [0, 0, 5]])
        elif RIGHT in glb_pos_map[x] and RIGHT in glb_pos_map[y]:
            assert np.all(u.data_ro_domain[1] == [[3, 4, 5], [4, 0, 0], [5, 0, 0]])
        # Check sides
        if not glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert np.all(u.data_ro_domain[1] == [[5, 4, 3], [5, 4, 3], [5, 4, 3]])
        elif not glb_pos_map[x] and RIGHT in glb_pos_map[y]:
            assert np.all(u.data_ro_domain[1] == [[3, 4, 5], [3, 4, 5], [3, 4, 5]])
        elif LEFT in glb_pos_map[x] and not glb_pos_map[y]:
            assert np.all(u.data_ro_domain[1] == [[5, 5, 5], [4, 4, 4], [3, 3, 3]])
        elif RIGHT in glb_pos_map[x] and not glb_pos_map[y]:
            assert np.all(u.data_ro_domain[1] == [[3, 3, 3], [4, 4, 4], [5, 5, 5]])
        # Check center
        if not glb_pos_map[x] and not glb_pos_map[y]:
            assert np.all(u.data_ro_domain[1] == 3)

    @pytest.mark.parallel(mode=[(4, 'basic'), (4, 'overlap'), (4, 'full')])
    def test_coupled_eqs_mixed_dims(self, mode):
        """
        Test an Operator that computes coupled equations over partly disjoint sets
        of Dimensions (e.g., one Eq over [x, y, z], the other Eq over [x, yi, zi]).
        """
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        xi, yi = grid.interior.dimensions
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid, space_order=2)
        v = TimeFunction(name='v', grid=grid, space_order=2)

        u.data_with_halo[:] = 1.

        eqns = [Eq(u[t+1, x, y], u[t, x-1, y] + u[t, x, y] + u[t, x+1, y] + v + 1),
                Eq(v[t+1, x, yi],
                   (v[t, x, yi] + u[t, x, yi-1] + u[t, x, yi] + u[t, x, yi+1] + 1))]

        # `u`'s stencil is
        #
        #   *
        # * C *
        #   *
        #
        # Where C is a generic point (x, y) and * are the accessed neighbours

        op = Operator(eqns)
        op.apply(time=0)

        assert np.all(u.data_ro_domain[1] == 4.)

        glb_pos_map = v.grid.distributor.glb_pos_map
        if LEFT in glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert np.all(v.data_ro_domain[1] == [[0, 4], [0, 4]])
        elif LEFT in glb_pos_map[x] and RIGHT in glb_pos_map[y]:
            assert np.all(v.data_ro_domain[1] == [[4, 0], [4, 0]])
        elif RIGHT in glb_pos_map[x] and LEFT in glb_pos_map[y]:
            assert np.all(v.data_ro_domain[1] == [[0, 4], [0, 4]])
        elif RIGHT in glb_pos_map[x] and RIGHT in glb_pos_map[y]:
            assert np.all(v.data_ro_domain[1] == [[4, 0], [4, 0]])

        # Same checks as above, but exploiting the user API
        assert np.all(v.data_ro_domain[1, :, 0] == 0.)
        assert np.all(v.data_ro_domain[1, :, 1] == 4.)
        assert np.all(v.data_ro_domain[1, :, 2] == 4.)
        assert np.all(v.data_ro_domain[1, :, 3] == 0.)

    @pytest.mark.parallel(mode=2)
    def test_haloupdate_same_timestep(self, mode):
        """
        Test an Operator that computes coupled equations in which the second
        one requires a halo update right after the computation of the first one.
        """
        grid = Grid(shape=(8, 8))
        x, y = grid.dimensions
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid)
        u.data_with_halo[:] = 1.
        v = TimeFunction(name='v', grid=grid)
        v.data_with_halo[:] = 0.

        eqns = [Eq(u.forward, u + v + 1.),
                Eq(v.forward, u[t+1, x, y-1] + u[t+1, x, y] + u[t+1, x, y+1])]

        op = Operator(eqns)
        op.apply(time=0)

        assert np.all(v.data_ro_domain[-1, :, 1:-1] == 6.)

    @pytest.mark.parallel(mode=2)
    def test_haloupdate_same_timestep_v2(self, mode):
        """
        Similar to test_haloupdate_same_timestep, but switching the expression that
        writes to subsequent time step. Also checks halo update call placement.
        MFE for issue #1483
        """
        grid = Grid(shape=(8, 8))
        x, y = grid.dimensions
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid)
        u.data_with_halo[:] = 1.
        v = TimeFunction(name='v', grid=grid)
        v.data_with_halo[:] = 0.

        eqns = [Eq(u, u + v + 1.),
                Eq(v.forward, u[t, x, y-1] + u[t, x, y] + u[t, x, y+1])]

        op = Operator(eqns)

        titer = op.body.body[-1].body[0]
        assert titer.dim is grid.time_dim
        block = titer.nodes[0].body[0].body[1]
        assert block.is_List
        assert len(block.body) == 3
        assert block.body[0].body[0].is_Call

        op.apply(time=0)

        assert np.all(v.data_ro_domain[-1, :, 1:-1] == 6.)

    @pytest.mark.parallel(mode=4)
    def test_haloupdate_multi_op(self, mode):
        """
        Test that halo updates are carried out correctly when multiple operators
        are applied consecutively.
        """
        a = np.arange(64).reshape((8, 8))
        grid = Grid(shape=a.shape, extent=(8, 8))

        so = 3
        dims = grid.dimensions
        f = Function(name='f', grid=grid, space_order=so)
        f.data[:] = a

        fo = Function(name='fo', grid=grid, space_order=so)

        for d in dims:
            rhs = generic_derivative(f, d, so, 1)
            expr = Eq(fo, rhs)
            op = Operator(expr)
            op.apply()
            f.data[:, :] = fo.data[:, :]

        assert (np.isclose(norm(f), 17.86754, atol=1e-4, rtol=0))

    @pytest.mark.parallel(mode=1)
    def test_haloupdate_issue_1613(self, mode):
        """
        Test the HaloScheme construction and generation when using u.dt2.

        This stems from issue #1613.
        """
        configuration['mpi'] = True

        grid = Grid(shape=(10, 10))
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid, space_order=4, time_order=2)

        eqns = [Eq(u.forward, u.dt2 + u.dx)]

        op = Operator(eqns)

        # The loc_indices must be along `t` (ie `t0`)
        calls = FindNodes(Call).visit(op)
        assert len(calls) == 1
        dims = [i for i in calls[0].arguments if isinstance(i, Dimension)]
        assert len(dims) == 1
        assert dims[0].is_Modulo
        assert dims[0].origin is t

    @pytest.mark.parallel(mode=[(4, 'basic'), (4, 'diag2'), (4, 'overlap2')])
    def test_cire(self, mode):
        """
        Check correctness when the DSE extracts aliases and places them
        into offset-ed loop (nest). For example, the compiler may generate:

            for i = i_m - 1 to i_M + 1
              tmp[i] = f(a[i-1], a[i], a[i+1], ...)
            for i = i_m to i_M
              u[i] = g(tmp[i-1], tmp[i], ... a[i], ...)

        If the employed MPI scheme doesn't use comp/comm overlap (i.e., `basic`,
        `diag`), then it's not so different than most of the other tests seen in
        this module. However, with comp/comm overlap, which exploits the same loops
        to compute the boundary ("OWNED") regions, the situation is more delicate.
        """
        grid = Grid(shape=(8, 8))
        x, y = grid.dimensions
        t = grid.stepping_dim

        f = Function(name='f', grid=grid)
        f.data_with_halo[:] = 1.
        u = TimeFunction(name='u', grid=grid, space_order=3)
        u.data_with_halo[:] = 0.

        eqn = Eq(u.forward, _R(_R(u[t, x, y] + u[t, x+1, y+1])*3.*f +
                               _R(u[t, x+2, y+2] + u[t, x+3, y+3])*3.*f) + 1.)
        op0 = Operator(eqn, opt='noop')
        op1 = Operator(eqn, opt=('advanced', {'cire-mingain': 0,
                                              'cire-schedule': 1}))

        assert len([i for i in FindSymbols().visit(op1.body) if i.is_Array]) == 1

        op0(time_M=1)
        u0_norm = norm(u)

        u._data_with_inhalo[:] = 0.
        op1(time_M=1)
        u1_norm = norm(u)

        assert u0_norm == u1_norm

    @pytest.mark.parallel(mode=[(4, 'overlap2'), (4, 'diag2')])
    def test_cire_with_shifted_diagonal_halo_touch(self, mode):
        """
        Like ``test_cire`` but now the diagonal halos required to compute
        the aliases are shifted due to the iteration space. Basically, this
        is checking that ``TimedAccess.touched_halo`` does the right thing
        using the information stored in ``.intervals``.
        """
        grid = Grid(shape=(8, 8))
        x, y = grid.dimensions
        t = grid.stepping_dim

        f = Function(name='f', grid=grid)
        f.data_with_halo[:] = 1.
        u = TimeFunction(name='u', grid=grid, space_order=3)
        u.data_with_halo[:] = 0.

        eqn = Eq(u.forward, _R(_R(u[t, x, y] + u[t, x+2, y])*3.*f +
                               _R(u[t, x+1, y+1] + u[t, x+3, y+1])*3.*f) + 1.)
        op0 = Operator(eqn, opt='noop')
        op1 = Operator(eqn, opt=('advanced', {'cire-mingain': 0,
                                              'cire-schedule': 1}))

        assert len([i for i in FindSymbols().visit(op1.body) if i.is_Array]) == 1

        op0(time_M=1)
        u0_norm = norm(u)

        u._data_with_inhalo[:] = 0.
        op1(time_M=1)
        u1_norm = norm(u)

        assert u0_norm == u1_norm

    @pytest.mark.parallel(mode=4)
    @pytest.mark.parametrize('opt_options', [
        {'cire-rotate': True},  # Issue #1490
        {'min-storage': True},  # Issue #1491
    ])
    def test_cire_options(self, opt_options, mode):
        """
        MFEs for issues #1490 and #1491.
        """
        grid = Grid(shape=(128, 128, 128), dtype=np.float64)

        p = TimeFunction(name='p', grid=grid, time_order=2, space_order=8)
        p1 = TimeFunction(name='p', grid=grid, time_order=2, space_order=8)

        p.data[0, 40:80, 40:80, 40:80] = 0.12
        p1.data[0, 40:80, 40:80, 40:80] = 0.12

        eqn = Eq(p.forward, (p.dx).dx + (p.dy).dy + (p.dz).dz)

        op0 = Operator(eqn, opt='noop')
        op1 = Operator(eqn, opt=('advanced', opt_options))

        # Check generated code
        bns, _ = assert_blocking(op1, {'x0_blk0'})
        arrays = [i for i in FindSymbols().visit(bns['x0_blk0']) if i.is_Array]
        assert len(arrays) == 3
        assert 'haloupdate0' in op1._func_table
        # We expect exactly one halo exchange
        calls = FindNodes(MPICall).visit(op1)
        assert len(calls) == 1
        assert calls[0].name == 'haloupdate0'

        op0.apply(time_M=1)
        op1.apply(time_M=1, p=p1)

        # TODO: we will tighten the tolerance, or switch to single precision,
        # or both, once issue #1438 is fixed
        assert np.allclose(p.data, p1.data, rtol=10e-11)

    @pytest.mark.parallel(mode=[(4, 'full')])
    def test_staggering(self, mode):
        """
        Test MPI in presence of staggered grids.

        The equations are semantically meaningless, but they are designed to
        generate the kind of loop nest structure which is typical of *-elastic
        problems (e.g., visco-elastic).
        """
        grid = Grid(shape=(8, 8))
        x, y = grid.dimensions

        so = 2
        ux = TimeFunction(name='ux', grid=grid, staggered=x, space_order=so)
        uxx = TimeFunction(name='uxx', grid=grid, staggered=NODE, space_order=so)
        uxy = TimeFunction(name='uxy', grid=grid, staggered=(x, y), space_order=so)

        eqns = [Eq(ux.forward, ux + 0.2*uxx.dx + uxy.dy + 0.5),
                Eq(uxx.forward, uxx + ux.forward.dx + ux.forward.dy + 1.),
                Eq(uxy.forward, 40.*uxy + ux.forward.dx + ux.forward.dy + 3.)]

        op = Operator(eqns)

        op(time_M=2)
        # Expected norms computed "manually" from sequential runs
        assert np.isclose(norm(ux), 7003.098, rtol=1.e-4)
        assert np.isclose(norm(uxx), 78902.21, rtol=1.e-4)
        assert np.isclose(norm(uxy), 71852.62, rtol=1.e-4)

    @pytest.mark.parallel(mode=2)
    def test_op_new_dist(self, mode):
        """
        Test that an operator made with one distributor produces correct results
        when executed with a different distributor.
        """
        grid = Grid(shape=(10, 10), comm=MPI.COMM_SELF)
        grid2 = Grid(shape=(10, 10), comm=MPI.COMM_WORLD)

        u = TimeFunction(name='u', grid=grid, space_order=2)
        u2 = TimeFunction(name='u2', grid=grid2, space_order=2)

        x, y = np.ix_(np.linspace(-1, 1, grid.shape[0]),
                      np.linspace(-1, 1, grid.shape[1]))
        dx = x - 0.5
        dy = y
        u.data[0, :, :] = 1.0 * ((dx*dx + dy*dy) < 0.125)
        u2.data[0, :, :] = 1.0 * ((dx*dx + dy*dy) < 0.125)

        # Create some operator that requires MPI communication
        eqn = Eq(u.forward, u + 0.000001 * u.laplace)
        op = Operator(eqn)

        op.apply(u=u, time_M=10)
        op.apply(u=u2, time_M=10)

        assert abs(norm(u) - norm(u2)) < 1.e-3

    @pytest.mark.parallel(mode=[(2, 'diag2'), (2, 'overlap2'), (2, 'full')])
    def test_op_new_dist_buffered(self, mode):
        """
        Like `test_op_new_dist`, but the halo exchange is performed on a
        compiler-generated buffer. Unlike user Functions, the buffer cannot be
        overridden at apply time, so it remains attached to the Grid the Operator
        was built with; the halo exchange must nonetheless use the neighbors
        of the Grid provided at apply time.
        """
        nt = 10
        grid0 = Grid(shape=(10, 10), comm=MPI.COMM_SELF)
        grid1 = Grid(shape=(10, 10), comm=MPI.COMM_WORLD)
        x, y = grid0.dimensions
        time = grid0.time_dim

        usave0 = TimeFunction(name='usave', grid=grid0, save=nt, space_order=1,
                              dtype=np.int32)
        g0 = Function(name='g', grid=grid0, dtype=np.int32)

        usave1 = TimeFunction(name='usave', grid=grid1, save=nt, space_order=1,
                              dtype=np.int32)
        g1 = Function(name='g', grid=grid1, dtype=np.int32)

        # `usave` is written by the Operator itself, so the halo of the buffer
        # can only be populated by the halo exchange
        eqns = [Eq(usave0, time),
                Eq(g0, g0 + usave0[time, x-1, y] + usave0 + usave0[time, x+1, y])]
        op = Operator(eqns, opt='buffering')

        # The exchanged `usave` reads are on a buffer, not on `usave` itself
        buffers = [i for i in FindSymbols().visit(op) if i.is_Array and i._mem_mapped]
        assert len(buffers) == 1

        op.apply(usave=usave1, g=g1, time_m=1, time_M=nt-2)

        # Interior rows read 3*t at each t=1..8, i.e. 3*36; the outermost rows
        # read the zero halo on one side, i.e. 2*36. A skipped exchange at the
        # rank boundary would make the rows next to it 2*36 as well
        assert np.all(g1.data[1:-1] == 108)
        assert np.all(g1.data[0] == 72)
        assert np.all(g1.data[-1] == 72)

    @pytest.mark.parallel(mode=[(4, 'full')])
    def test_misc_subdims(self, mode):
        """
        Test MPI full mode with an Operator having:

            * A middle SubDimension in which at least one of the extremes has
              thickness 0;
            * A left SubDimension.

        Thus, only one of the two distributed Dimensions (x and y) induces
        a halo exchange

        Derived from issue https://github.com/devitocodes/devito/issues/1121
        """
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid)
        u.data_with_halo[:] = 1.

        xi = SubDimension.middle(name='xi', parent=x, thickness_left=0, thickness_right=1)
        yl = SubDimension.left(name='yl', parent=y, thickness=1)

        # A 5 point stencil expression
        eqn = Eq(u[t+1, xi, yl], (u[t, xi, yl] + u[t, xi-1, yl] + u[t, xi+1, yl] +
                                  u[t, xi, yl-1] + u[t, xi, yl+1]))

        op = Operator(eqn)

        # Halo exchanges metadata check-up
        msgs = [i for i in op.parameters if i.name.startswith('msg')]
        assert len(msgs) == 1
        msg = msgs.pop()
        assert len(msg.halos) == 2

        op(time_M=0)

        # Also try running it
        assert np.all(u.data[1, :-1, :1] == 5.)
        assert np.all(u.data[1, -1:] == 1.)
        assert np.all(u.data[1, :, 1:] == 1.)

    @pytest.mark.parallel(mode=[(4, 'basic'), (4, 'full')])
    def test_misc_subdims_3D(self, mode):
        """
        Test `SubDims` in 3D (so that spatial blocking is introduced).

        Derived from issue https://github.com/devitocodes/devito/issues/1309
        """
        grid = Grid(shape=(12, 12, 12))
        x, y, z = grid.dimensions
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid)
        u.data_with_halo[:] = 1.

        xi = SubDimension.middle(name='xi', parent=x, thickness_left=2, thickness_right=2)
        yi = SubDimension.middle(name='yi', parent=y, thickness_left=2, thickness_right=2)
        zi = SubDimension.middle(name='zi', parent=z, thickness_left=2, thickness_right=2)

        # A 7 point stencil expression
        eqn = Eq(u[t+1, xi, yi, zi], (u[t, xi, yi, zi]
                                      + u[t, xi-1, yi, zi] + u[t, xi+1, yi, zi]
                                      + u[t, xi, yi-1, zi] + u[t, xi, yi+1, zi]
                                      + u[t, xi, yi, zi-1] + u[t, xi, yi, zi+1]))

        op = Operator(eqn)

        op(time_M=0)

        # Also try running it
        assert np.all(u.data[1, 2:-2, 2:-2, 2:-2] == 7.)
        assert np.all(u.data[1, 0:2, :, :] == 1.)
        assert np.all(u.data[1, -2:, :, :] == 1.)
        assert np.all(u.data[1, :, 0:2, :] == 1.)
        assert np.all(u.data[1, :, -2:, :] == 1.)
        assert np.all(u.data[1, :, :, 0:2] == 1.)
        assert np.all(u.data[1, :, :, -2:] == 1.)

    @pytest.mark.parallel(mode=[(4, 'basic')])
    def test_subdim_thickness_spanning_rank(self, mode):
        """
        A `left`/`right` SubDimension whose thickness covers a whole rank must
        not produce a local thickness larger than that rank's extent, or the
        generated loop runs off the ends of its temporaries.
        """
        # 4 ranks along `y`, so each holds 2 points against 3-point layers
        grid = Grid(shape=(4, 8), topology=(1, 4))
        y = grid.dimensions[1]

        f = Function(name='f', grid=grid)

        yl = SubDimension.left(name='yl', parent=y, thickness=3)
        yr = SubDimension.right(name='yr', parent=y, thickness=3)

        op = Operator([Eq(f.subs(y, yl), 1), Eq(f.subs(y, yr), 2)])

        args = op.arguments(f=f)
        loc_size = grid.distributor.shape[1]
        assert args['y_ltkn0'] <= loc_size
        assert args['y_rtkn1'] <= loc_size

        op.apply(f=f)

        glb = f.data_gather(rank=0)
        if grid.distributor.myrank == 0:
            assert np.all(glb[:, :3] == 1.)
            assert np.all(glb[:, 3:-3] == 0.)
            assert np.all(glb[:, -3:] == 2.)

    @pytest.mark.parametrize('mode', [
        pytest.param(None, id='serial'),
        pytest.param(4, marks=pytest.mark.parallel, id='basic')
    ])
    @pytest.mark.parametrize('expand', [True, False])
    @pytest.mark.parametrize('transpose', [False, True])
    @pytest.mark.parametrize('region, inside', [
        (('middle', 6, 6), slice(6, 58)), (('middle', 16, 16), slice(16, 48)),
        (('middle', 15, 17), slice(15, 47)), (('left', 17), slice(None, 17)),
        (('right', 18), slice(46, None)), (('middle', 0, 17), slice(None, 47)),
        (('middle', 18, 0), slice(18, None))
    ])
    def test_halo_zero_subdomain(self, region, inside, transpose, expand, mode):
        """
        Derivatives with `halo=0` treat their argument as zero outside the global
        SubDomain, not outside its part on each rank, and read the halo past the
        Grid edges. With 4 ranks, the rank edges lie at 16, 32 and 48, within the
        stencil radius of some of the SubDomain edges.
        """
        class Region(SubDomain):
            name = 'region'

            def define(self, dimensions):
                x, = dimensions
                return {x: region}

        grid = Grid(shape=(64,))
        subdomain = Region(grid=grid)
        f, f_zero, out, ref = (Function(name=n, grid=grid, space_order=4)
                               for n in ('f', 'f_zero', 'out', 'ref'))

        rng = np.random.default_rng(0)
        values = rng.normal(size=grid.shape)
        f.data[:] = values
        f_zero.data[inside] = values[inside]

        # Non-zero halos past the Grid edges, read where the SubDomain touches them.
        # Globally indexed, so on the edge ranks only
        h = f._size_halo[grid.dimensions[0]].left
        left, right = rng.normal(size=h), rng.normal(size=h)
        f.data_with_halo[:h], f.data_with_halo[-h:] = left, right
        if inside.start is None:
            f_zero.data_with_halo[:h] = left
        if inside.stop is None:
            f_zero.data_with_halo[-h:] = right

        deriv, deriv_ref = f.dx(halo=0), f_zero.dx
        if transpose:
            deriv, deriv_ref = deriv.T, deriv_ref.T
        # The reference everywhere, as the `halo=0` derivative extends past the
        # SubDomain
        Operator([Eq(out, deriv, subdomain=subdomain), Eq(ref, deriv_ref)],
                 opt=('advanced', {'expand': expand})).apply()

        assert np.allclose(out.data, ref.data)

    @pytest.mark.parametrize('mode', [
        pytest.param(None, id='serial'),
        pytest.param(4, marks=pytest.mark.parallel, id='basic')
    ])
    def test_inc_subdomain_halo(self, mode):
        """
        An `Inc` on a SubDomain reading its target Function with a stencil, at the
        previous time step, exchanges the halo of that Function.
        """
        class Core(SubDomain):
            name = 'core'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 6, 0), y: y}

        grid = Grid(shape=(64, 8), dtype=np.float64)
        core = Core(grid=grid)
        u, ref = (TimeFunction(name=n, grid=grid, space_order=4) for n in ('u', 'ref'))

        u.data[:] = ref.data[:] = np.random.default_rng(0).normal(size=u.shape_global)

        Operator([Eq(u.forward, u), Inc(u.forward, 0.1*u.dx, subdomain=core),
                  Eq(ref.forward, ref),
                  Eq(ref.forward, ref + 0.1*ref.dx, subdomain=core)]).apply(time_M=1)

        assert np.allclose(u.data, ref.data)

    @pytest.mark.parallel(mode=4)
    def test_rank_offset_empty(self, mode):
        """
        The offsets of a rank from the Grid edges, including an empty rank, also
        once unpickled.
        """
        grid = Grid(shape=(3,))
        x = grid.dimensions[0]

        lofs = pickle.loads(pickle.dumps(RankOffset(name='x_lofs', side=LEFT, root=x)))
        rofs = pickle.loads(pickle.dumps(RankOffset(name='x_rofs', side=RIGHT, root=x)))
        values = (lofs._arg_values(grid=grid)['x_lofs'],
                  rofs._arg_values(grid=grid)['x_rofs'])

        # Rank 3 is empty
        assert values == [(0, 2), (1, 1), (2, 0), (0, 0)][grid.distributor.myrank]

    @pytest.mark.parallel(mode=[(4, 'full')])
    def test_custom_subdomain(self, mode):
        """
        This test uses a custom SubDomain such that we end up with two loop
        nests with a data dependence across them inducing two halo exchanges,
        one for each loop nests. A crucial aspect of this test is that the data
        dependence is across a Dimension (xl) that does *not* require a halo
        exchange (xl is a local SubDimension). Unlike more typical cases of
        when a dependence occurs along time, here the dependence distance goes
        to infinity (there are indeed two consecutive separate loop nests), so
        a halo exchange *is* required even though the halo Dimension (y) is not
        the one inducing the dependence.
        """

        class mydomain(SubDomain):
            name = 'd1'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('left', 2), y: y}

        mydomain = mydomain()

        grid = Grid(shape=(8, 8), subdomains=mydomain)

        x, y = grid.dimensions
        t = grid.stepping_dim

        u = TimeFunction(name="u", grid=grid)
        v = TimeFunction(name="v", grid=grid)

        u.data[:] = 0.6
        v.data[:] = 0.4

        eqns = [Eq(u.forward, u[t, x, y-1] + 1, subdomain=grid.subdomains['d1']),
                Eq(v.forward, u[t+1, x+1, y+1] + 1, subdomain=grid.subdomains['d1'])]

        op = Operator(eqns, subs=grid.spacing_map)

        # We expect 2 halo-exchange sets of calls, for a total of 8 calls
        calls = FindNodes(Call).visit(op)
        assert len(calls) == 8

        # Compilation + run
        op(time_M=4)

        # Check numerical values
        assert np.isclose(norm(u), 23.70654, atol=1e-5, rtol=0)
        assert np.isclose(norm(v), 21.14994, atol=1e-5, rtol=0)

    @pytest.mark.parallel(mode=2)
    def test_overriding_from_different_grid(self, mode):
        """
        MFE for issue #1629.
        """
        grid = Grid(shape=(10, 10))
        x, y = grid.dimensions
        xi = SubDimension.middle(name='xi', parent=x, thickness_left=3, thickness_right=3)
        yi = SubDimension.middle(name='yi', parent=y, thickness_left=3, thickness_right=3)
        u = TimeFunction(name='u', grid=grid, space_order=2, time_order=0)

        eqn = Eq(u.forward, u + 1).subs({x: xi, y: yi})
        op = Operator(eqn)

        grid2 = Grid(shape=(10, 10), dimensions=(x, y))
        u2 = TimeFunction(name='u', grid=grid2, space_order=2, time_order=0)

        op.apply(time_M=0, u=u2)
        assert np.all(u2.data[0, 3:-3, 3:-3] == 1.)

        grid3 = Grid(shape=(10, 10))
        u3 = TimeFunction(name='u', grid=grid3, space_order=2, time_order=0)

        op.apply(time_M=0, u=u3)
        assert np.all(u3.data[0, 3:-3, 3:-3] == 1.)

    @pytest.mark.parallel(mode=4)
    def test_fission_due_to_antidep_along_innermost_dim(self, mode):
        grid = Grid(shape=(16, 16, 64), dtype=np.float64)

        u = TimeFunction(name='u', grid=grid, space_order=4)
        u1 = TimeFunction(name='u1', grid=grid, space_order=4)
        v = TimeFunction(name='v', grid=grid, space_order=4)
        v1 = TimeFunction(name='v1', grid=grid, space_order=4)

        eqns = [Eq(u.forward, v.laplace),
                Eq(v.forward, u.forward.dz2)]

        op1 = Operator(eqns, opt=('advanced', {'openmp': True}))

        # First, check the generated code
        assert_structure(op1, ['t',
                               't,x0_blk0,y0_blk0,x,y,z',
                               't,x1_blk0,y1_blk0,x,y,z'],
                         'tx0_blk0y0_blk0xyzx1_blk0y1_blk0xyz')

        def init(f, v=1):
            f.data[:] = np.indices(grid.shape).sum(axis=0) % (.004*v) + .01

        init(u1)
        init(v1, 2)
        op1(u=u1, v=v1, time_M=5, h_z=20.)

        assert np.isclose(norm(u1), 12445251.87, rtol=1e-7)
        assert np.isclose(norm(v1), 147063.38, rtol=1e-7)

    @pytest.mark.parallel(mode=1)
    def test_interpolation_at_uforward(self, mode):
        grid = Grid(shape=(10, 10, 10))
        t = grid.stepping_dim

        u = TimeFunction(name='u', grid=grid, space_order=2, time_order=2)

        rec = SparseTimeFunction(name="rec", grid=grid, npoint=1, nt=10)

        eqns = [Eq(u.forward, u.laplace + u.backward + 1),
                rec.interpolate(expr=u.forward)]

        op = Operator(eqns)

        _ = op.cfunction

        calls, _ = check_halo_exchanges(op, 2, 1)
        args = calls[0].arguments
        t2 = next(filter(lambda a: isinstance(a, ModuloDimension), args))
        assert t2.name == 't2'
        assert t2.origin == t + 1

    @pytest.mark.parallel(mode=4)
    @pytest.mark.parametrize('side', ['left', 'right', 'middle'])
    def test_thickness_covering_ranks(self, side, mode):
        """
        A thickness of 20 points over four ranks of 16 points each covers a rank
        entirely, so the local thickness of the latter is its whole extent.
        """
        class Band(SubDomain):
            name = 'band'

            def define(self, dimensions):
                x, y = dimensions
                return {x: (side, 20, 20) if side == 'middle' else (side, 20), y: y}

        grid = Grid(shape=(64, 4), topology=(4, 1))
        band = Band(grid=grid)
        f = Function(name='f', grid=grid, space_order=0)
        g = Function(name='g', grid=grid, space_order=0)

        op = Operator(Eq(f, 1, subdomain=band), name='Thickness')

        args = op.arguments()
        rank = grid.distributor.myrank
        if side in ['left', 'middle']:
            assert args['x_ltkn0'] == [16, 4, 0, 0][rank]
        if side in ['right', 'middle']:
            assert args['x_rtkn0'] == [0, 0, 4, 16][rank]

        op.apply()

        inside = {'left': slice(0, 20), 'right': slice(44, 64),
                  'middle': slice(20, 44)}[side]
        g.data[inside] = 1
        assert np.all(f.data == g.data)

    @pytest.mark.parallel(mode=[(3, 'overlap2')])
    def test_alignment_empty_core(self, mode):
        grid = Grid(shape=(24,), topology=('*',))
        x, = grid.dimensions
        f = Function(name='f', grid=grid, space_order=2)
        eq = LoweredEq(Eq(f[x], f[x-2] + f[x+2]))
        hs = HaloScheme([eq], eq.ispace)._rebuild(alignment=4)

        regions = (hs.omapper.core,) + tuple(r for _, r in hs.omapper.owned)
        region = MPIRegion('reg', 'region', (x,), regions)
        args = ArgumentsMap({'x_m': 0, 'x_M': 3}, grid, None)
        region._arg_values(args=args)

        # On the middle rank the requested range [0, 3] leaves an empty CORE [2, 1].
        if grid.distributor.myrank == 1:
            assert region.value[0].x_m > region.value[0].x_M

    @pytest.mark.parallel(mode=[(2, 'overlap2')])
    def test_region_arguments(self, mode):
        """Packed regions preserve runtime overrides of distributed bounds."""
        grid = Grid(shape=(32, 64), extent=(31., 63.), topology=(1, 2))

        u = TimeFunction(name='u', grid=grid, space_order=4)
        v = TimeFunction(name='v', grid=grid, space_order=4)

        eq0 = Eq(v.forward, v + .01*v.laplace + .125)
        eq1 = Eq(u.forward, u + .01*u.laplace + .125)

        with switchconfig(mpi='basic'):
            reference = Operator(eq0, name='RegionReference')
        op = Operator(eq1, name='RegionArguments',
                      opt=('advanced', {'blockinner': True}))

        for bounds in ({}, {'x_m': 2, 'x_M': 29, 'y_m': 5, 'y_M': 58}):
            for f in (u, v):
                f.data_with_halo.fill(0)

            reference.apply(time_M=3, **bounds)
            op.apply(time_M=3, **bounds)

            np.testing.assert_allclose(np.asarray(u.data), np.asarray(v.data),
                                       rtol=1.e-6, atol=1.e-7)

    @pytest.mark.parallel(mode=[(4, 'overlap')])
    def test_empty_owned_regions(self, mode):
        grid = Grid(shape=(32, 32, 16), topology=(2, 2, 1))
        u = TimeFunction(name='u', grid=grid, space_order=2)
        op = Operator(Eq(u.forward, u.dx + u.dy + 1), name='EmptyOwned')

        op.apply(time_M=0)

        region, = [p for p in op.parameters if isinstance(p, MPIRegion)]
        records = [(r.x_m, r.x_M, r.y_m, r.y_M) for r in region.value]

        # Each rank has one receive neighbor per axis and three active OWNED rows.
        px, py, _ = grid.distributor.mycoords
        core = [(0, 13), (2, 15)]
        edge = [(14, 15), (0, 1)]
        assert len(records) == 9
        assert records[:4] == [core[px] + core[py], core[px] + edge[py],
                               edge[px] + core[py], edge[px] + edge[py]]
        assert all(x_m > x_M or y_m > y_M for x_m, x_M, y_m, y_M in records[4:])
        np.testing.assert_array_equal(u.data[1], 1)

    @pytest.mark.parallel(mode=[(4, 'overlap2')])
    def test_function_on_subdomain(self, mode):

        class Band(SubDomain):

            name = 'band'

            def define(self, dimensions):
                x, y = dimensions
                return {x: ('middle', 16, 16), y: y}

        grid = Grid(shape=(64, 16), extent=(63., 15.), topology=(4, 1))
        band = Band(grid=grid)
        u = TimeFunction(name='u', grid=band, space_order=2)
        v = TimeFunction(name='v', grid=band, space_order=2)
        eqn = Eq(u.forward, u + .01*u.laplace + 1)

        with switchconfig(mpi='basic'):
            reference = Operator(eqn)
        op = Operator(eqn)

        reference.apply(u=v, time_M=3)
        op.apply(time_M=3)

        np.testing.assert_allclose(np.asarray(u.data), np.asarray(v.data),
                                   rtol=1.e-6, atol=1.e-7)

    @pytest.mark.parallel(mode=[(2, 'overlap'), (2, 'overlap2'), (4, 'overlap2')])
    def test_region_communicator(self, mode):
        """Pickled COMM_SELF construction uses the runtime Grid's neighbors."""
        construction_grid = Grid(shape=(32, 32), extent=(31., 31.),
                                 topology=('*', '*'), comm=MPI.COMM_SELF)
        u = TimeFunction(name='u', grid=construction_grid, space_order=2)
        op = Operator(Eq(u.forward, u + .01*u.laplace + 1), name='RegionCommunicator')
        _ = op.cfunction
        op = pickle.loads(pickle.dumps(op))

        grid = Grid(shape=(32, 32), extent=(31., 31.), topology=('*', '*'))
        u = TimeFunction(name='u', grid=grid, space_order=2)
        v = TimeFunction(name='v', grid=grid, space_order=2)
        with switchconfig(mpi='basic'):
            reference = Operator(Eq(v.forward, v + .01*v.laplace + 1))
        for f in (u, v):
            f.data_with_halo.fill(0)
        reference.apply(time_M=3)
        op.apply(u=u, time_M=3)
        np.testing.assert_allclose(np.asarray(u.data), np.asarray(v.data),
                                   rtol=1.e-6, atol=1.e-7)

        region, = [i for i in op.parameters if isinstance(i, MPIRegion)]
        core = region.value[0]
        for d, size in zip(grid.dimensions, grid.shape_local, strict=True):
            neighbors = grid.distributor.neighborhood[d]
            left = 0 if neighbors[LEFT] == MPI.PROC_NULL else 2
            right = 0 if neighbors[RIGHT] == MPI.PROC_NULL else 2
            assert getattr(core, d.min_name) == left
            assert getattr(core, d.max_name) == size - right - 1


def gen_serial_norms(shape, so):
    """
    Computes the norms of the outputs in serial mode to compare with
    """
    day = np.datetime64('today')
    try:
        l = np.load(f"norms{len(shape)}.npy", allow_pickle=True)
        assert l[-1] == day
    except:
        tn = 500.  # Final time
        nrec = 130  # Number of receivers

        # Create solver from preset
        solver = acoustic_setup(shape=shape, spacing=[15. for _ in shape],
                                tn=tn, space_order=so, nrec=nrec,
                                preset='layers-isotropic', dtype=np.float64)
        # Run forward operator
        rec, u, _ = solver.forward()
        Eu = norm(u)
        Erec = norm(rec)

        # Run adjoint operator
        srca, v, _ = solver.adjoint(rec=rec)
        Ev = norm(v)
        Esrca = norm(srca)

        np.save(f"norms{len(shape)}.npy", (Eu, Erec, Ev, Esrca, day), allow_pickle=True)


class TestIsotropicAcoustic:

    """
    Test the isotropic acoustic wave equation with MPI.
    """
    _shapes = {1: (60,), 2: (60, 70), 3: (60, 70, 80)}
    _so = {1: 12, 2: 8, 3: 4}
    gen_serial_norms((60,), 12)
    gen_serial_norms((60, 70), 8)
    gen_serial_norms((60, 70, 80), 4)

    @cached_property
    def norms(self):
        return {1: np.load("norms1.npy", allow_pickle=True)[:-1],
                2: np.load("norms2.npy", allow_pickle=True)[:-1],
                3: np.load("norms3.npy", allow_pickle=True)[:-1]}

    @pytest.mark.parametrize('shape,kernel,space_order,save', [
        ((60, ), 'OT2', 4, False),
        ((60, 70), 'OT2', 8, False),
    ])
    @pytest.mark.parallel(mode=1)
    def test_adjoint_codegen(self, shape, kernel, space_order, save, mode):
        solver = acoustic_setup(shape=shape, spacing=[15. for _ in shape], kernel=kernel,
                                tn=500, space_order=space_order, nrec=130,
                                preset='layers-isotropic', dtype=np.float64)
        op_fwd = solver.op_fwd(save=save)
        fwd_calls = FindNodes(Call).visit(op_fwd)

        op_adj = solver.op_adj()
        adj_calls = FindNodes(Call).visit(op_adj)

        assert len(fwd_calls) == 1
        assert len(adj_calls) == 1

    def run_adjoint_F(self, nd):
        """
        Unlike `test_adjoint_F` in test_adjoint.py, here we explicitly check the norms
        of all Operator-evaluated Functions. The numbers we check against are derived
        "manually" from sequential runs of test_adjoint::test_adjoint_F
        """
        Eu, Erec, Ev, Esrca = self.norms[nd]
        shape = self._shapes[nd]
        so = self._so[nd]
        tn = 500.  # Final time
        nrec = 130  # Number of receivers

        # Create solver from preset
        solver = acoustic_setup(shape=shape, spacing=[15. for _ in shape],
                                tn=tn, space_order=so, nrec=nrec,
                                preset='layers-isotropic', dtype=np.float64)

        # Run forward operator
        src = solver.geometry.src
        rec, u, _ = solver.forward(src=src)

        assert np.isclose(norm(u) / Eu, 1.0)
        assert np.isclose(norm(rec) / Erec, 1.0)

        # Run adjoint operator
        srca = src.func(name='srca')
        srca, v, _ = solver.adjoint(srca=srca, rec=rec)

        assert np.isclose(norm(v) / Ev, 1.0)
        assert np.isclose(norm(srca) / Esrca, 1.0)

        # Adjoint test: Verify <Ax,y> matches  <x, A^Ty> closely
        term1 = inner(srca, solver.geometry.src)
        term2 = norm(rec)**2
        assert np.isclose((term1 - term2)/term1, 0., rtol=1.e-10)

    @pytest.mark.parametrize('nd', [1, 2, 3])
    @pytest.mark.parallel(mode=[(4, 'basic'), (4, 'diag'), (4, 'overlap'),
                                (4, 'overlap2'), (4, 'full')])
    def test_adjoint_F(self, nd, mode):
        self.run_adjoint_F(nd)

    @pytest.mark.parallel(mode=[(8, 'diag2'), (8, 'full')])
    @switchconfig(language='C')
    def test_adjoint_F_no_omp(self, mode):
        """
        ``run_adjoint_F`` with OpenMP disabled. By disabling OpenMP, we can
        practically scale up to higher process counts.
        """
        self.run_adjoint_F(3)


class TestElasticLike:

    @pytest.mark.parallel(mode=[(1, 'diag')])
    def test_elastic_structure(self, mode):

        so = 4
        grid = Grid(shape=(3, 3))

        v = VectorTimeFunction(name='v', grid=grid, space_order=so)
        tau = TensorTimeFunction(name='t', grid=grid, space_order=so)

        damp = Function(name='damp', grid=grid)
        l = Function(name='lam', grid=grid)
        mu = Function(name='mu', grid=grid)
        ro = Function(name='b', grid=grid)

        rec = SparseTimeFunction(name="rec", grid=grid, npoint=1, nt=10)
        rec_term = rec.interpolate(expr=v[0] + v[1])

        # First order elastic wave equation
        pde_v = v.dt - ro * div(tau)
        pde_tau = (tau.dt - l * diag(div(v.forward)) -
                   mu * (grad(v.forward) + grad(v.forward).transpose(inner=False)))

        # Time update
        u_v = Eq(v.forward, damp * solve(pde_v, v.forward))
        u_t = Eq(tau.forward, damp * solve(pde_tau, tau.forward))

        op = Operator([u_v] + [u_t] + rec_term)
        _ = op.cfunction

        assert len(op._func_table) == 11

        calls = [i for i in FindNodes(Call).visit(op) if isinstance(i, HaloUpdateCall)]
        assert len(calls) == 5
        assert len(FindNodes(HaloUpdateCall).visit(body0(op).body[1].body[0])) == 1
        assert len(FindNodes(HaloUpdateCall).visit(body0(op).body[1].body[1])) == 4
        assert len(FindNodes(HaloUpdateCall).visit(body0(op).body[1].body[2])) == 0

        assert calls[0].arguments[0] is v[0]
        assert calls[0].arguments[1] is v[1]
        assert calls[1].arguments[0] is tau[0, 0]
        assert calls[2].arguments[0] is tau[0, 1]
        assert calls[3].arguments[0] is tau[1, 1]
        assert calls[4].arguments[0] is v[0]
        assert calls[4].arguments[1] is v[1]

    @pytest.fixture
    def setup(self):
        """
        This fixture sets up the grid, fields, elastic-like
        equations and receivers for test_issue_2448_*.
        """
        shape = (2,)
        so = 2
        tn = 30

        grid = Grid(shape=shape)

        # Velocity and pressure fields
        v = TimeFunction(name='v', grid=grid, space_order=so)
        tau = TimeFunction(name='tau', grid=grid, space_order=so)

        # First order elastic-like dependencies equations
        pde_v = v.dt - (tau.dx)
        pde_tau = tau.dt - ((v.forward).dx)
        u_v = Eq(v.forward, solve(pde_v, v.forward))
        u_tau = Eq(tau.forward, solve(pde_tau, tau.forward))

        rec = SparseTimeFunction(name="rec", grid=grid, npoint=1, nt=tn)
        rec.coordinates.data[:, 0] = np.linspace(0., shape[0], num=1)

        return grid, v, tau, u_v, u_tau, rec

    @pytest.mark.parallel(mode=1)
    def test_issue_2448_v0(self, mode, setup):
        _, v, tau, u_v, u_tau, rec = setup

        rec_term0 = rec.interpolate(expr=v)

        op0 = Operator([u_v, u_tau, rec_term0])

        check_halo_exchanges(op0, 3, 2)
        calls = [i for i in FindNodes(Call).visit(op0) if isinstance(i, HaloUpdateCall)]

        assert len(calls) == 3
        assert len(FindNodes(HaloUpdateCall).visit(body0(op0).body[1].body[0])) == 1
        assert len(FindNodes(HaloUpdateCall).visit(body0(op0).body[1].body[1])) == 2
        assert calls[0].arguments[0] is v
        assert calls[1].arguments[0] is tau
        assert calls[2].arguments[0] is v

    @pytest.mark.parallel(mode=1)
    def test_issue_2448_v1(self, mode, setup):
        _, v, tau, u_v, u_tau, rec = setup

        rec_term1 = rec.interpolate(expr=v.forward)

        op1 = Operator([u_v, u_tau, rec_term1])
        _ = op1.cfunction

        calls, _ = check_halo_exchanges(op1, 2, 2)
        assert calls[0].arguments[0] is tau
        assert calls[1].arguments[0] is v

    @pytest.mark.parallel(mode=1)
    def test_issue_2448_v2(self, mode, setup):
        grid, v, tau, u_v, u_tau, rec = setup

        # Additional velocity and pressure fields
        v2 = TimeFunction(name='v2', grid=grid, space_order=2)
        tau2 = TimeFunction(name='tau2', grid=grid, space_order=2)

        # First order elastic-like dependencies equations
        pde_v2 = v2.dt - (tau2.dx)
        pde_tau2 = tau2.dt - ((v2.forward).dx)
        u_v2 = Eq(v2.forward, solve(pde_v2, v2.forward))
        u_tau2 = Eq(tau2.forward, solve(pde_tau2, tau2.forward))

        rec2 = SparseTimeFunction(name="rec2", grid=grid, npoint=1, nt=30)
        rec2.coordinates.data[:, 0] = np.linspace(0., grid.shape[0], num=1)

        rec_term0 = rec.interpolate(expr=v)
        rec_term2 = rec2.interpolate(expr=v2)

        op2 = Operator([u_v, u_v2, u_tau, u_tau2, rec_term0, rec_term2])

        calls = [i for i in FindNodes(Call).visit(op2) if isinstance(i, HaloUpdateCall)]

        assert len(calls) == 5
        assert len(FindNodes(HaloUpdateCall).visit(body0(op2).body[1].body[0])) == 2
        assert len(FindNodes(HaloUpdateCall).visit(body0(op2).body[1].body[1])) == 3
        assert calls[0].arguments[0] is v
        assert calls[1].arguments[0] is v2
        assert calls[2].arguments[0] is tau
        assert calls[2].arguments[1] is tau2
        assert calls[3].arguments[0] is v
        assert calls[4].arguments[0] is v2

    @pytest.mark.parallel(mode=1)
    def test_issue_2448_v3(self, mode, setup):
        grid, v, tau, u_v, u_tau, rec = setup

        # Additional velocity and pressure fields
        v2 = TimeFunction(name='v2', grid=grid, space_order=2)
        tau2 = TimeFunction(name='tau2', grid=grid, space_order=2)

        # First order elastic-like dependencies equations
        pde_v2 = v2.dt - (tau2.dx)
        pde_tau2 = tau2.dt - ((v2.forward).dx)
        u_v2 = Eq(v2.forward, solve(pde_v2, v2.forward))
        u_tau2 = Eq(tau2.forward, solve(pde_tau2, tau2.forward))

        rec2 = SparseTimeFunction(name="rec2", grid=grid, npoint=1, nt=30)
        rec2.coordinates.data[:, 0] = np.linspace(0., grid.shape[0], num=1)

        rec_term0 = rec.interpolate(expr=v)
        rec_term3 = rec2.interpolate(expr=v2.forward)

        op3 = Operator([u_v, u_v2, u_tau, u_tau2, rec_term0, rec_term3])
        _ = op3.cfunction

        calls = [i for i in FindNodes(Call).visit(op3) if isinstance(i, HaloUpdateCall)]

        assert len(calls) == 4
        assert len(FindNodes(HaloUpdateCall).visit(body0(op3).body[1].body[0])) == 1
        assert len(FindNodes(HaloUpdateCall).visit(body0(op3).body[1].body[1])) == 3
        assert calls[0].arguments[0] is v
        assert calls[1].arguments[0] is tau
        assert calls[1].arguments[1] is tau2
        assert calls[2].arguments[0] is v
        assert calls[3].arguments[0] is v2

    @pytest.mark.parallel(mode=1)
    def test_issue_2448_backward(self, mode):
        """
        Similar to test_issue_2448, but with backward instead of forward
        so that the hoisted halo has different starting point
        """
        shape = (2,)
        so = 2

        grid = Grid(shape=shape)
        t = grid.stepping_dim

        tn = 7

        # Velocity and pressure fields
        v = TimeFunction(name='v', grid=grid, space_order=so)
        v.data_with_halo[0, :] = 1.
        v.data_with_halo[1, :] = 3.

        tau = TimeFunction(name='tau', grid=grid, space_order=so)
        tau.data_with_halo[:] = 1.

        # First order elastic-like dependencies equations
        pde_v = v.dt - (tau.dx)
        pde_tau = tau.dt - ((v.backward).dx)

        u_v = Eq(v.backward, solve(pde_v, v))
        u_tau = Eq(tau.backward, solve(pde_tau, tau))

        # Test two variants of receiver interpolation
        nrec = 1
        rec = SparseTimeFunction(name="rec", grid=grid, npoint=nrec, nt=tn)
        rec.coordinates.data[:, 0] = np.linspace(0., shape[0], num=nrec)

        # Test receiver interpolation 0, here we have a halo exchange hoisted
        op0 = Operator([u_v] + [u_tau] + rec.interpolate(expr=v))

        calls = [i for i in FindNodes(Call).visit(op0)
                 if isinstance(i, HaloUpdateCall)]

        assert len(calls) == 3
        assert len(FindNodes(HaloUpdateCall).visit(body0(op0).body[1].body[0])) == 1
        assert len(FindNodes(HaloUpdateCall).visit(body0(op0).body[1].body[1])) == 2
        assert calls[0].arguments[0] is v
        assert calls[0].arguments[3].args[0] is t.symbolic_max
        assert calls[1].arguments[0] is tau
        assert calls[2].arguments[0] is v


class TestTTIOp:

    @pytest.mark.parallel(mode=1)
    def test_halo_structure(self, mode):
        from test_dse import TestTTI
        solver = TestTTI().tti_operator(opt='advanced', space_order=8)
        op = solver.op_fwd(save=False)

        calls = [i for i in FindNodes(Call).visit(op) if isinstance(i, HaloUpdateCall)]

        assert len(calls) == 1
        assert calls[0].functions[0].name == 'u'
        assert calls[0].functions[1].name == 'v'


def get_time_loop(op):
    iters = FindNodes(Iteration).visit(op)
    for i in iters:
        if i.dim.is_Time:
            return i
    raise AssertionError('Assert False')


if __name__ == "__main__":
    # configuration['mpi'] = 'overlap'
    # TestDecomposition().test_reshape_left_right()
    # TestOperatorSimple().test_trivial_eq_2d()
    # TestFunction().test_halo_exchange_bilateral()
    # TestSparseFunction().test_sparse_coords()
    # TestSparseFunction().test_precomputed_sparse(2)
    # TestOperatorAdvanced().test_fission_due_to_antidep()
    TestOperatorAdvanced().test_injection_wodup_wtime()
    # TestIsotropicAcoustic().test_adjoint_F(1)
