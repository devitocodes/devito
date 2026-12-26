import json
import logging
import os
from functools import reduce
from itertools import permutations
from operator import mul

import numpy as np
import pytest
import sympy

# Try-except required to allow for import of classes from this file
# for testing in PRO
try:
    from ..conftest import assert_structure, skipif
except ImportError:
    from conftest import assert_structure, skipif

from devito import (  # noqa
    CELL, NODE, Buffer, CondEq, Constant, Dimension, Eq, Function, Ge, Grid, Gt, Inc, Le,
    Lt, Operator, SpaceDimension, SparseFunction, SparseTimeFunction, SubDimension,
    TensorFunction, TensorTimeFunction, TimeFunction, VectorFunction, VectorTimeFunction,
    configuration, dimensions, div, error, exp, grad, sin, switchconfig
)
from devito.arch import compiler_registry
from devito.arch.archinfo import Device
from devito.arch.compiler import GNUCompiler
from devito.exceptions import InvalidOperator
from devito.finite_differences.differentiable import diff2sympy
from devito.ir.clusters import Cluster
from devito.ir.equations import ClusterizedEq, LoweredEq
from devito.ir.equations.algorithms import lower_exprs
from devito.ir.iet import (
    Callable, Conditional, Expression, FindNodes, FindSymbols, IsPerfectIteration,
    Iteration, Section, TimedList, retrieve_iteration_tree
)
from devito.ir.support import Any, Backward, Forward, WaitLock
from devito.passes.clusters import fuse
from devito.passes.iet.languages.C import CDataManager
from devito.symbolics import ListInitializer, indexify, retrieve_indexed
from devito.tools import as_fp64_decimal, flatten, powerset, timed_region
from devito.types import (
    Array, Barrier, ConditionalDimension, CustomDimension, Indirection, Lock, Scalar,
    Symbol
)
from devito.warnings import DevitoWarning


class AbiCompiler(GNUCompiler):

    """Model a compiler upgrade at the same executable path."""

    def get_version(self):
        return 'test compiler build'


compiler_registry['abi-test'] = AbiCompiler


def dimify(dimensions):
    assert isinstance(dimensions, str)
    return tuple(SpaceDimension(name=i) for i in dimensions.split())


def symbol(name, dimensions, value=0., shape=(3, 5), mode='function'):
    """Short-cut for symbol creation to test "function"
    and "indexed" API."""
    assert(mode in ['function', 'indexed'])
    s = Function(name=name, dimensions=dimensions, shape=shape)
    s.data_with_halo[:] = value
    return s.indexify() if mode == 'indexed' else s


class TestOperatorSetup:

    def test_platform_compiler_language(self):
        """
        Test code generation when ``platform``, ``compiler`` and ``language``
        are explicitly supplied to an Operator, thus bypassing the global values
        stored in ``configuration``.
        """
        grid = Grid(shape=(3, 3, 3))

        u = TimeFunction(name='u', grid=grid)

        # Unrecognised platform name -> exception
        try:
            Operator(Eq(u, u + 1), platform='asga')
            raise AssertionError('Assert False')
        except InvalidOperator:
            assert True

        # Operator with auto-detected CPU platform (ie, `configuration['platform']`)
        op1 = Operator(Eq(u, u + 1))
        # Operator with preset platform
        op2 = Operator(Eq(u, u + 1), platform='nvidiaX')

        # Definitely should be
        assert str(op1) != str(op2)

        # `op2` should have OpenMP offloading code
        assert '#pragma omp target' in str(op2)

        # `op2` uses a user-supplied `platform`, so the Compiler gets rebuilt
        # to make sure it can JIT for the target platform
        assert op1._compiler is not op2._compiler

        # The compiler itself can also be passed explicitly ...
        Operator(Eq(u, u + 1), platform='nvidiaX', compiler='gcc')
        # ... but it will raise an exception if an unknown one
        try:
            Operator(Eq(u, u + 1), platform='nvidiaX', compiler='asf')
            raise AssertionError('Assert False')
        except InvalidOperator:
            assert True

        # Now with explicit platform *and* language
        op3 = Operator(Eq(u, u + 1), platform='nvidiaX', language='openacc')
        assert '#pragma acc parallel' in str(op3)
        assert op3._compiler is not configuration['compiler']
        assert (op3._compiler.__class__.__name__ ==
                configuration['compiler'].__class__.__name__)

        # Unsupported combination of `platform` and `language` should throw an error
        try:
            Operator(Eq(u, u + 1), platform='bdw', language='openacc')
            raise AssertionError('Assert False')
        except InvalidOperator:
            assert True

        # Check that local config takes precedence over global config
        op4 = switchconfig(language='openmp')(Operator)(Eq(u, u + 1), language='C')
        assert '#pragma omp for' not in str(op4)

    def test_opt_options(self):
        grid = Grid(shape=(3, 3, 3))

        u = TimeFunction(name='u', grid=grid)

        # Unknown pass
        try:
            Operator(Eq(u, u + 1), opt=('aaa'))
            raise AssertionError('Assert False')
        except InvalidOperator:
            assert True

        # Unknown optimization option
        try:
            Operator(Eq(u, u + 1), opt=('advanced', {'aaa': 1}))
            raise AssertionError('Assert False')
        except InvalidOperator:
            assert True

        # `npthreads` is a direct count, not a boolean switch
        for npthreads in (False, True, 0, -1, 1.5):
            with pytest.raises(InvalidOperator, match='positive integer'):
                Operator(Eq(u, u + 1),
                         opt=('advanced', {'npthreads': npthreads}))

        for async_degree in (False, True, -1, 1.5):
            with pytest.raises(InvalidOperator, match='non-negative integer'):
                Operator(Eq(u, u + 1),
                         opt=('advanced', {'buf-async-degree': async_degree}))

        for mode in (False, 'float16'):
            with pytest.raises(InvalidOperator, match='arithm-mode.*default.*fp16'):
                Operator(Eq(u, u + 1), sym_opt={'arithm-mode': mode})

    @pytest.mark.parametrize('mode', ['default', 'fp16'])
    def test_arithmetic_mode(self, mode):
        grid = Grid(shape=(4, 4))

        f = Function(name='f', grid=grid, dtype=np.float16)

        eq = Eq(f, f + 1)

        options = {'arithm-mode': mode}
        op = Operator(eq, sym_opt=options)

        assert op._sym_options['arithm-mode'] == mode
        assert options == {'arithm-mode': mode}

    def test_compiler_uniqueness(self):
        grid = Grid(shape=(3, 3, 3))

        u = TimeFunction(name='u', grid=grid)

        eqns = [Eq(u.forward, u + 1)]

        op0 = Operator(eqns)
        op1 = Operator(eqns)
        op2 = Operator(eqns, compiler='gcc')

        assert op0._compiler is not op1._compiler
        assert op0._compiler is not op2._compiler
        assert op1._compiler is not op2._compiler

    @pytest.mark.parametrize('rpath', [False, True])
    def test_jit_library_dirs(self, rpath, tmp_path):
        grid = Grid(shape=(3, 3, 3))
        u = TimeFunction(name='u', grid=grid)
        eq = Eq(u.forward, u + 1)

        operators = []
        for name in ('lib0', 'lib1', 'lib1'):
            op = Operator(eq, name='library_paths')
            op._compiler.add_library_dirs([str(tmp_path/name)], rpath=rpath)
            operators.append(op)

        op0, op1, op2 = operators
        assert str(op0) == str(op1) == str(op2)
        assert op0._soname != op1._soname
        assert op1._soname == op2._soname

    @pytest.mark.parametrize('envvar, flags', [
        ('CFLAGS', ('-O1 -O2', '-O2 -O1')),
        ('LDFLAGS', ('-Wl,-rpath,/lib0 -Wl,-rpath,/lib1',
                     '-Wl,-rpath,/lib1 -Wl,-rpath,/lib0'))
    ])
    def test_jit_compiler_flags(self, envvar, flags, monkeypatch):
        grid = Grid(shape=(3, 3, 3))
        u = TimeFunction(name='u', grid=grid)
        eq = Eq(u.forward, u + 1)

        operators = []
        for value in (*flags, flags[-1]):
            monkeypatch.setenv(envvar, value)
            operators.append(Operator(eq, name='compiler_flags', compiler='custom'))

        op0, op1, op2 = operators
        assert str(op0) == str(op1) == str(op2)
        assert op0._soname != op1._soname
        assert op1._soname == op2._soname

    def test_jit_compiler_abi(self):
        """The JIT key includes the ABI even when source and flags match."""
        grid = Grid(shape=(4, 4))

        f = Function(name='f', grid=grid)

        eq = Eq(f, f + 1)

        first, second = [Operator(eq, platform='cpu64', language='C', compiler=name)
                         for name in ('gcc', 'abi-test')]

        assert str(first.ccode) == str(second.ccode)
        assert first._compiler._signature_items() == second._compiler._signature_items()
        assert first._soname != second._soname

    @pytest.mark.parametrize('name', ['r0', 'r1'])
    def test_generated_names_avoid_inputs(self, name):
        grid = Grid(shape=(8, 8), extent=(7., 7.))
        f = Function(name=name, grid=grid, space_order=4)
        u = Function(name='u', grid=grid)
        x, y = np.indices(f.data_with_halo.shape, dtype=np.float32)
        f.data_with_halo[:] = x + 2*y

        op = Operator(Eq(u, f.dx + f.dy))
        op.apply()

        np.testing.assert_allclose(u.data, 3., rtol=1.e-5, atol=1.e-6)


class TestCodeGen:

    def test_parameters(self):
        """Tests code generation for Operator parameters."""
        grid = Grid(shape=(3,))
        a_dense = Function(name='a_dense', grid=grid)
        const = Constant(name='constant')
        eqn = Eq(a_dense, a_dense + 2.*const)
        op = Operator(eqn, opt=('advanced', {'openmp': False}))
        assert len(op.parameters) == 5
        assert op.parameters[0].name == 'a_dense'
        assert op.parameters[0].is_AbstractFunction
        assert op.parameters[1].name == 'constant'
        assert op.parameters[1].is_Symbol
        assert op.parameters[2].name == 'x_M'
        assert op.parameters[2].is_Symbol
        assert op.parameters[3].name == 'x_m'
        assert op.parameters[3].is_Symbol
        assert op.parameters[4].name == 'timers'
        assert op.parameters[4].is_Object
        assert 'a_dense[x + 1] = 2.0F*constant + a_dense[x + 1]' in str(op)

    @pytest.mark.parametrize('expr, so, to, expected', [
        ('Eq(u.forward,u+1)', 0, 1, 'Eq(u[t+1,x,y,z],u[t,x,y,z]+1)'),
        ('Eq(u.forward,u+1)', 1, 1, 'Eq(u[t+1,x+1,y+1,z+1],u[t,x+1,y+1,z+1]+1)'),
        ('Eq(u.forward,u+1)', 1, 2, 'Eq(u[t+1,x+1,y+1,z+1],u[t,x+1,y+1,z+1]+1)'),
        ('Eq(u.forward,u+u.backward + m)', 8, 2,
         'Eq(u[t+1,x+8,y+8,z+8],m[x,y,z]+u[t,x+8,y+8,z+8]+u[t-1,x+8,y+8,z+8])')
    ])
    def test_index_shifting(self, expr, so, to, expected):
        """Tests that array accesses get properly shifted based on the halo and
        padding regions extent."""
        grid = Grid(shape=(4, 4, 4))
        x, y, z = grid.dimensions
        t = grid.stepping_dim  # noqa

        u = TimeFunction(name='u', grid=grid, space_order=so, time_order=to)  # noqa
        m = Function(name='m', grid=grid, space_order=0)  # noqa

        expr = eval(expr)

        with timed_region('x'):
            expr = Operator._lower_exprs([expr], options={})[0]

        assert str(expr).replace(' ', '') == expected

    @pytest.mark.parametrize('expr, so, expected', [
        ('Lt(0.1*(g1 + g2), 0.2*(g1 + g2))', 0,
         '0.1*g1[x,y]+0.1*g2[x,y]<0.2*g1[x,y]+0.2*g2[x,y]'),
        ('Le(0.1*(g1 + g2), 0.2*(g1 + g2))', 1,
         '0.1*g1[x+1,y+1]+0.1*g2[x+1,y+1]<=0.2*g1[x+1,y+1]+0.2*g2[x+1,y+1]'),
        ('Ge(0.1*(g1 + g2), 0.2*(g1 + g2))', 2,
         '0.1*g1[x+2,y+2]+0.1*g2[x+2,y+2]>=0.2*g1[x+2,y+2]+0.2*g2[x+2,y+2]'),
        ('Gt(0.1*(g1 + g2), 0.2*(g1 + g2))', 4,
         '0.1*g1[x+4,y+4]+0.1*g2[x+4,y+4]>0.2*g1[x+4,y+4]+0.2*g2[x+4,y+4]'),
    ])
    def test_relationals_index_shifting(self, expr, so, expected):

        grid = Grid(shape=(3, 3))
        g1 = Function(name='g1', grid=grid, space_order=so)  # noqa
        g2 = Function(name='g2', grid=grid, space_order=so)  # noqa
        expr = eval(expr)
        expr = lower_exprs(expr)

        assert str(expr).replace(' ', '') == expected

    @pytest.mark.parametrize('expr,exp_uindices,exp_mods', [
        ('Eq(v.forward, u[0, x, y, z] + v + 1)', [(0, 5), (2, 5)], {'v': 5}),
        ('Eq(v.forward, u + v + 1)', [(0, 5), (2, 5), (0, 2)], {'v': 5, 'u': 2}),
    ])
    def test_multiple_steppers(self, expr, exp_uindices, exp_mods):
        """Tests generation of multiple, mixed time stepping indices."""
        grid = Grid(shape=(3, 3, 3))
        x, y, z = grid.dimensions
        time = grid.time_dim

        u = TimeFunction(name='u', grid=grid)  # noqa
        v = TimeFunction(name='v', grid=grid, time_order=4)  # noqa

        op = Operator(eval(expr), opt='noop')

        iters = FindNodes(Iteration).visit(op)
        time_iter = [i for i in iters if i.dim.is_Time]
        assert len(time_iter) == 1
        time_iter = time_iter[0]

        # Check uindices in Iteration header
        signatures = [(i._offset, i._modulo) for i in time_iter.uindices]
        assert len(signatures) == len(exp_uindices)
        exp_uindices = [(time + i, j) for i, j in exp_uindices]
        assert all(i in signatures for i in exp_uindices)

        # Check uindices within each TimeFunction
        exprs = [i.expr for i in FindNodes(Expression).visit(op)]
        assert(i.indices[i.function._time_position].modulo == exp_mods[i.function.name]
               for i in flatten(retrieve_indexed(i) for i in exprs))

    def test_lower_stepping_dims_with_mutiple_iterations(self):
        """
        Test lowering SteppingDimensions for a time dimension with
        more than one iteration loop with different ModuloDimensions.
        MFE for issue #1486
        """
        grid = Grid(shape=(4, 4))

        f = Function(name="f", grid=grid, space_order=4)
        g = Function(name="g", grid=grid, space_order=4)
        h = TimeFunction(name="h", grid=grid, space_order=4, time_order=2)

        f.data[:] = 0.0
        h.data[:] = 0.0

        eqn = [Eq(f, h + 1), Eq(g, f),
               Eq(h.forward, h + g + 1)]

        op = Operator(eqn)

        for iter in [i for i in FindNodes(Iteration).visit(op) if i.dim.is_Time]:
            exprtimeindices = set([a.indices[a.function._time_position] for
                                   expr in FindNodes(Expression).visit(iter) for
                                   a in retrieve_indexed(expr.expr) if
                                   isinstance(a.function, TimeFunction)])
            # Check if iteration time indices match with expressions time indices
            assert (exprtimeindices == set(iter.uindices))
            # Check if expressions time indices are modulo dimensions
            assert(all([i.is_Modulo for i in exprtimeindices]))

        op.apply(time_M=10)

        assert np.all(h.data[0, :] == 18)
        assert np.all(h.data[1, :] == 20)
        assert np.all(h.data[2, :] == 22)

    @skipif('device')
    def test_timedlist_wraps_time_if_parallel(self):
        """
        Test that if the time loop is parallel, then it must be wrapped by a
        Section (and consequently by a TimedList).
        """
        grid = Grid(shape=(3, 3, 3))

        u = TimeFunction(name='u', grid=grid, save=3)

        op = Operator(Eq(u, u + 1), platform='intel64')

        section, = FindNodes(Section).visit(op)
        timedlist, = section.body
        assert isinstance(timedlist, TimedList)
        assert FindNodes(Iteration).visit(timedlist)[0].dim is grid.time_dim

    def test_nested_lowering(self):
        """
        Tests that deeply nested (depth > 2) functions over subdomains are lowered.
        """
        grid = Grid(shape=(4, 4), dtype=np.int32)
        x, y = grid.dimensions
        x0, y0 = dimensions('x0 y0')

        u0 = Function(name="u0", grid=grid)
        u1 = Function(name="u1", shape=grid.shape, dimensions=(x0, y0), dtype=np.int32)
        u2 = Function(name="u2", grid=grid)

        u0.data[:2, :2] = 1
        u0.data[2:, 2:] = 2
        u1.data[:, :] = 1
        u2.data[:, :] = 1

        eq0 = Eq(u0, u0[u1[x0+1, y0+2], u2[x, u2]], subdomain=grid.interior)
        eq1 = Eq(u0, u0[u1[x0+1, y0+2], u2[x, u2[x, y]]], subdomain=grid.interior)

        op0 = Operator(eq0)
        op1 = Operator(eq1)
        op0.apply()

        # Check they indeed produced the same code
        assert str(op0.ccode) == str(op1.ccode)

        # Also check for numerical correctness
        assert np.all(u0.data[0, 3] == 0) and np.all(u0.data[3, 0] == 0)
        assert np.all(u0.data[:2, :2] == 1) and np.all(u0.data[1:3, 1:3] == 1)
        assert np.all(u0.data[2:3, 3] == 2) and np.all(u0.data[3, 2:3] == 2)

    def test_nested_lowering_indexify(self):
        """
        Tests that nested function are lowered if only used as index.
        """
        grid = Grid(shape=(4, 4), dtype=np.int32)
        x, y = grid.dimensions

        u0 = Function(name="u0", grid=grid)
        u1 = Function(name="u1", grid=grid)
        u2 = Function(name="u2", grid=grid)

        u0.data[:, :] = 2
        u1.data[:, :] = 1
        u2.data[:, :] = 1

        # Function as index only
        eq0 = Eq(u0._subs(x, u1), 2*u0)
        # Function as part of expression as index only
        eq1 = Eq(u0._subs(x, u1._subs(y, u2) + 1), 4*u0)

        op0 = Operator(eq0)
        op0.apply()
        op1 = Operator(eq1)
        op1.apply()
        assert np.all(np.all(u0.data[i, :] == 2) for i in [0, 3])
        assert np.all(u0.data[1, :] == 4)
        assert np.all(u0.data[2, :] == 8)

    def test_scalar_type(self):
        grid = Grid(shape=(4, 4), dtype=np.float32)
        u = Function(name='u', grid=grid, space_order=4)

        eq = Eq(u, u.laplace)
        op0 = Operator(eq)
        scalars = [s for s in FindSymbols().visit(op0) if s.name.startswith('r')]
        assert all(s.dtype == np.float32 for s in scalars)

        op1 = Operator(eq, opt=('advanced', {'scalar-min-type': np.float64}))
        scalars = [s for s in FindSymbols().visit(op1) if s.name.startswith('r')]
        assert all(s.dtype == np.float64 for s in scalars)


class TestArithmetic:

    @pytest.mark.parametrize('expr, result', [
        ('Eq(a, a + b + 5.)', 10.),
        ('Eq(a, b - a)', 1.),
        ('Eq(a, 4 * (b * a))', 24.),
        ('Eq(a, (6. / b) + (8. * a))', 18.),
    ])
    @pytest.mark.parametrize('mode', ['function'])
    def test_flat(self, expr, result, mode):
        """Tests basic point-wise arithmetic on two-dimensional data"""
        i, j = dimify('i j')
        a = symbol(name='a', dimensions=(i, j), value=2., mode=mode)
        b = symbol(name='b', dimensions=(i, j), value=3., mode=mode)
        fa = a.base.function if mode == 'indexed' else a
        fb = b.base.function if mode == 'indexed' else b

        eqn = eval(expr)
        Operator(eqn)(a=fa, b=fb)
        assert np.allclose(fa.data, result, rtol=1e-12)

    @pytest.mark.parametrize('expr, result', [
        ('Eq(a, a + b + 5.)', 10.),
        ('Eq(a, b - a)', 1.),
        ('Eq(a, 4 * (b * a))', 24.),
        ('Eq(a, (6. / b) + (8. * a))', 18.),
    ])
    @pytest.mark.parametrize('mode', ['function', 'indexed'])
    def test_deep(self, expr, result, mode):
        """Tests basic point-wise arithmetic on multi-dimensional data"""
        i, j, k, l = dimify('i j k l')
        a = symbol(name='a', dimensions=(i, j, k, l), shape=(3, 5, 7, 6),
                   value=2., mode=mode)
        b = symbol(name='b', dimensions=(j, k), shape=(5, 7),
                   value=3., mode=mode)
        fa = a.base.function if mode == 'indexed' else a
        fb = b.base.function if mode == 'indexed' else b

        eqn = eval(expr)
        Operator(eqn)(a=fa, b=fb)
        assert np.allclose(fa.data, result, rtol=1e-12)

    @pytest.mark.parametrize('expr, result', [
        ('Eq(a[j, l], a[j - 1 , l] + 1.)',
         np.meshgrid(np.arange(2., 8.), np.arange(2., 7.))[1]),
        ('Eq(a[j, l], a[j, l - 1] + 1.)',
         np.meshgrid(np.arange(2., 8.), np.arange(2., 7.))[0]),
    ])
    def test_indexed_increment(self, expr, result):
        """Tests point-wise increments with stencil offsets in one dimension"""
        j, l = dimify('j l')
        a = symbol(name='a', dimensions=(j, l), value=1., shape=(5, 6),
                   mode='indexed').base
        fa = a.function
        fa.data[:] = 0.

        eqn = eval(expr)
        Operator(eqn)(a=fa)
        assert np.allclose(fa.data, result, rtol=1e-12)

    @pytest.mark.parametrize('expr, result', [
        ('Eq(a[j, l], b[j - 1 , l] + 1.)', np.zeros((5, 6)) + 3.),
        ('Eq(a[j, l], b[j , l - 1] + 1.)', np.zeros((5, 6)) + 3.),
        ('Eq(a[j, l], b[j - 1, l - 1] + 1.)', np.zeros((5, 6)) + 3.),
        ('Eq(a[j, l], b[j + 1, l + 1] + 1.)', np.zeros((5, 6)) + 3.),
    ])
    def test_indexed_stencil(self, expr, result):
        """Test point-wise arithmetic with stencil offsets across two
        functions in indexed expression format"""
        j, l = dimify('j l')
        a = symbol(name='a', dimensions=(j, l), value=0., shape=(5, 6),
                   mode='indexed').base
        fa = a.function
        b = symbol(name='b', dimensions=(j, l), value=2., shape=(5, 6),
                   mode='indexed').base
        fb = b.function

        eqn = eval(expr)
        Operator(eqn)(a=fa, b=fb)
        assert np.allclose(fa.data[1:-1, 1:-1], result[1:-1, 1:-1], rtol=1e-12)

    @pytest.mark.parametrize('expr, result', [
        ('Eq(a[1, j, l], a[0, j - 1 , l] + 1.)', np.zeros((5, 6)) + 3.),
        ('Eq(a[1, j, l], a[0, j , l - 1] + 1.)', np.zeros((5, 6)) + 3.),
        ('Eq(a[1, j, l], a[0, j - 1, l - 1] + 1.)', np.zeros((5, 6)) + 3.),
        ('Eq(a[1, j, l], a[0, j + 1, l + 1] + 1.)', np.zeros((5, 6)) + 3.),
    ])
    def test_indexed_buffered(self, expr, result):
        """Test point-wise arithmetic with stencil offsets across a single
        functions with buffering dimension in indexed expression format"""
        i, j, l = dimify('i j l')
        a = symbol(name='a', dimensions=(i, j, l), value=2., shape=(3, 5, 6),
                   mode='indexed').base
        fa = a.function

        eqn = eval(expr)
        Operator(eqn)(a=fa)
        assert np.allclose(fa.data[1, 1:-1, 1:-1], result[1:-1, 1:-1], rtol=1e-12)

    @pytest.mark.parametrize('expr, result', [
        ('Eq(a[1, j, l], a[0, j - 1 , l] + 1.)', np.zeros((5, 6)) + 3.),
    ])
    def test_indexed_open_loops(self, expr, result):
        """Test point-wise arithmetic with stencil offsets and open loop
        boundaries in indexed expression format"""
        i, j, l = dimify('i j l')
        a = Function(name='a', dimensions=(i, j, l), shape=(3, 5, 6))
        fa = a.function
        fa.data[0, :, :] = 2.

        eqn = eval(expr)
        Operator(eqn)(a=fa)
        assert np.allclose(fa.data[1, 1:-1, 1:-1], result[1:-1, 1:-1], rtol=1e-12)

    def test_indexed_w_indirections(self):
        """Test point-wise arithmetic with indirectly indexed Functions."""
        grid = Grid(shape=(10, 10))
        x, y = grid.dimensions

        p_poke = Dimension('p_src')
        d = Dimension('d')

        npoke = 1

        u = Function(name='u', grid=grid, space_order=0)
        coordinates = Function(name='coordinates', dimensions=(p_poke, d),
                               shape=(npoke, grid.dim), space_order=0, dtype=np.int32)
        coordinates.data[0, 0] = 4
        coordinates.data[0, 1] = 3

        poke_eq = Eq(u[coordinates[p_poke, 0], coordinates[p_poke, 1]], 1.0)
        op = Operator(poke_eq)
        op.apply()

        ix, iy = np.where(u.data == 1.)
        assert len(ix) == len(iy) == 1
        assert ix[0] == 4 and iy[0] == 3
        assert np.all(u.data[0:3] == 0.) and np.all(u.data[5:] == 0.)
        assert np.all(u.data[:, 0:3] == 0.) and np.all(u.data[:, 5:] == 0.)

    def test_constant_time_dense(self):
        """Test arithmetic between different data objects, namely Constant
        and Function."""
        i, j = dimify('i j')
        const = Constant(name='truc', value=2.)
        a = Function(name='a', shape=(20, 20), dimensions=(i, j))
        a.data[:] = 2.
        eqn = Eq(a, a + 2.*const)
        op = Operator(eqn)

        op.apply(a=a, truc=const)
        assert(np.allclose(a.data, 6.))

        # Applying a different constant still works
        op.apply(a=a, truc=Constant(name='truc2', value=3.))
        assert(np.allclose(a.data, 12.))

    def test_incs_same_lhs(self):
        """Test point-wise arithmetic with multiple increments expressed
        as different equations."""
        grid = Grid(shape=(10, 10))
        u = Function(name='u', grid=grid, space_order=0)
        op = Operator([Eq(u, u+1.0), Eq(u, u+2.0)])
        u.data[:] = 0.0
        op.apply()
        assert np.all(u.data[:] == 3)

    def test_sparsefunction_inject(self):
        """
        Test injection of a SparseFunction into a Function
        """
        grid = Grid(shape=(11, 11))
        u = Function(name='u', grid=grid, space_order=1)

        sf1 = SparseFunction(name='s', grid=grid, npoint=1)
        op = Operator(sf1.inject(u, expr=sf1))

        assert sf1.data.shape == (1, )
        sf1.coordinates.data[0, :] = (0.6, 0.6)
        sf1.data[0] = 5.0
        u.data[:] = 0.0

        op.apply()

        # This should be exactly on a point, all others 0
        assert u.data[6, 6] == pytest.approx(5.0)
        assert np.sum(u.data) == pytest.approx(5.0)

    def test_sparsefunction_interp(self):
        """
        Test interpolation of a SparseFunction from a Function
        """
        grid = Grid(shape=(11, 11))
        u = Function(name='u', grid=grid, space_order=1)

        sf1 = SparseFunction(name='s', grid=grid, npoint=1)
        op = Operator(sf1.interpolate(u))

        assert sf1.data.shape == (1, )
        sf1.coordinates.data[0, :] = (0.45, 0.45)
        sf1.data[:] = 0.0
        u.data[:] = 0.0
        u.data[4, 4] = 4.0

        op.apply()

        # Exactly in the middle of 4 points, only 1 nonzero is 4
        assert sf1.data[0] == pytest.approx(1.0)

    def test_sparsetimefunction_interp(self):
        """
        Test injection of a SparseTimeFunction into a TimeFunction
        """
        grid = Grid(shape=(11, 11))
        u = TimeFunction(name='u', grid=grid, time_order=2, save=5, space_order=1)

        sf1 = SparseTimeFunction(name='s', grid=grid, npoint=1, nt=5)
        op = Operator(sf1.interpolate(u))

        assert sf1.data.shape == (5, 1)
        sf1.coordinates.data[0, :] = (0.45, 0.45)
        sf1.data[:] = 0.0
        u.data[:] = 0.0
        u.data[:, 4, 4] = 8*np.arange(5)+4

        # Because of time_order=2 this is probably the range we get anyway, but
        # to be sure...
        op.apply(time_m=1, time_M=3)

        # Exactly in the middle of 4 points, only 1 nonzero is 4
        assert np.all(sf1.data[:, 0] == pytest.approx([0.0, 3.0, 5.0, 7.0, 0.0]))

    def test_sparsetimefunction_inject(self):
        """
        Test injection of a SparseTimeFunction from a TimeFunction
        """
        grid = Grid(shape=(11, 11))
        u = TimeFunction(name='u', grid=grid, time_order=2, save=5, space_order=1)

        sf1 = SparseTimeFunction(name='s', grid=grid, npoint=1, nt=5)
        op = Operator(sf1.inject(u, expr=3*sf1))

        assert sf1.data.shape == (5, 1)
        sf1.coordinates.data[0, :] = (0.45, 0.45)
        sf1.data[:, 0] = np.arange(5)
        u.data[:] = 0.0

        # Because of time_order=2 this is probably the range we get anyway, but
        # to be sure...
        op.apply(time_m=1, time_M=3)

        # Exactly in the middle of 4 points, only 1 nonzero is 4
        assert np.all(u.data[1, 4:6, 4:6] == pytest.approx(0.75))
        assert np.all(u.data[2, 4:6, 4:6] == pytest.approx(1.5))
        assert np.all(u.data[3, 4:6, 4:6] == pytest.approx(2.25))
        assert np.sum(u.data[:]) == pytest.approx(4*0.75+4*1.5+4*2.25)

    def test_sparsetimefunction_inject_dt(self):
        """
        Test injection of the time derivative of a SparseTimeFunction into a TimeFunction
        """
        grid = Grid(shape=(11, 11))
        u = TimeFunction(name='u', grid=grid, time_order=2, save=5, space_order=1)

        sf1 = SparseTimeFunction(name='s', grid=grid, npoint=1, nt=5, time_order=2)

        # This should end up as a central difference operator
        op = Operator(sf1.inject(u, expr=3*sf1.dt))

        assert sf1.data.shape == (5, 1)
        sf1.coordinates.data[0, :] = (0.45, 0.45)
        sf1.data[:, 0] = np.arange(5)
        u.data[:] = 0.0

        # Because of time_order=2 this is probably the range we get anyway, but
        # to be sure...
        op.apply(time_m=1, time_M=3, dt=1)

        # Exactly in the middle of 4 points, only 1 nonzero is 4
        assert np.all(u.data[1:4, 4:6, 4:6] == pytest.approx(0.75))
        assert np.sum(u.data[:]) == pytest.approx(12*0.75)

    @pytest.mark.parametrize('func1', [TensorFunction, TensorTimeFunction,
                                       VectorFunction, VectorTimeFunction])
    def test_tensor(self, func1):
        grid = Grid(tuple([5]*3))
        f1 = func1(name="f1", grid=grid)
        op1 = Operator(Eq(f1, f1.dx))
        op2 = Operator([Eq(f, f.dx) for f in f1.values()])
        assert str(op1.ccode) == str(op2.ccode)

    @pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
    def test_complex(self, dtype):
        grid = Grid((5, 5))
        x, y = grid.dimensions

        c = Constant(name='c', dtype=dtype)
        u = Function(name="u", grid=grid, dtype=dtype)

        eq = Eq(u, x + sympy.I*y + exp(sympy.I + x.spacing) * c)
        op = Operator(eq)
        op(c=1.0 + 2.0j)

        # Check against numpy
        dx = grid.spacing_map[x.spacing]
        xx, yy = np.meshgrid(np.linspace(0, 4, 5), np.linspace(0, 4, 5))
        npres = xx + 1j*yy + np.exp(1j + dx) * (1.0 + 2.0j)

        assert np.allclose(u.data, npres.T, rtol=1e-7, atol=0)


class TestAllocation:

    @pytest.mark.parametrize('shape', [(20, 20),
                                       (20, 20, 20),
                                       (20, 20, 20, 20)])
    def test_first_touch(self, shape):
        dimensions = dimify('i j k l')[:len(shape)]
        grid = Grid(shape=shape, dimensions=dimensions)
        m = Function(name='m', grid=grid, first_touch=True)
        assert(np.allclose(m.data, 0))
        m2 = Function(name='m2', grid=grid, first_touch=False)
        assert(np.allclose(m2.data, 0))
        assert(np.array_equal(m.data, m2.data))

    @pytest.mark.parametrize('ndim', [2, 3])
    def test_staggered(self, ndim):
        """
        Test the "deformed" allocation for staggered functions
        """
        grid = Grid(shape=tuple([11]*ndim))
        for stagg in tuple(powerset(grid.dimensions))[1::] + (NODE, CELL):
            f = Function(name='f', grid=grid, staggered=stagg)
            assert f.data.shape == tuple([11]*ndim)
            # Add a non-staggered field to ensure that the auto-derived
            # dimension size arguments are at maximum
            g = Function(name='g', grid=grid)
            # Test insertion into a central point
            index = tuple(5 for _ in f.dimensions)
            set_f = Eq(f[index], 2.)
            set_g = Eq(g[index], 3.)

            Operator([set_f, set_g])()
            assert f.data[index] == 2.

    @pytest.mark.parametrize('ndim', [2, 3])
    def test_staggered_time(self, ndim):
        """
        Test the "deformed" allocation for staggered functions
        """
        grid = Grid(shape=tuple([11]*ndim))
        for stagg in tuple(powerset(grid.dimensions))[1::] + (NODE,):
            f = TimeFunction(name='f', grid=grid, staggered=stagg)
            assert f.data.shape[1:] == tuple([11]*ndim)
            # Add a non-staggered field to ensure that the auto-derived
            # dimension size arguments are at maximum
            g = TimeFunction(name='g', grid=grid)
            # Test insertion into a central point
            index = tuple([0] + [5 for _ in f.dimensions[1:]])
            set_f = Eq(f[index], 2.)
            set_g = Eq(g[index], 3.)

            Operator([set_f, set_g])()
            assert f.data[index] == 2.


class TestApplyArguments:

    def verify_arguments(self, arguments, expected):
        """
        Utility function to verify an argument dictionary against
        expected values.
        """
        for name, v in expected.items():
            if isinstance(v, (Function, SparseFunction)):
                condition = v._C_as_ndarray(arguments[name])[v._mask_domain] == v.data
                condition = condition.all()
            elif isinstance(arguments[name], range):
                condition = arguments[name].start <= v < arguments[name].stop
            else:
                condition = arguments[name] == v

            if not condition:
                error(f'Wrong argument {name}: expected {v}, got {arguments[name]}')
            assert condition

    def verify_parameters(self, parameters, expected):
        """
        Utility function to verify a parameter set against expected
        values.
        """
        boilerplate = ['timers']
        parameters = [p.name for p in parameters]
        for expi in expected:
            if expi not in parameters + boilerplate:
                error(f"Missing parameter: {expi}")
            assert expi in parameters + boilerplate
        extra = [p for p in parameters if p not in expected and p not in boilerplate]
        if len(extra) > 0:
            error(f"Redundant parameters: {str(extra)}")
        assert len(extra) == 0

    def test_default_functions(self):
        """
        Test the default argument derivation for functions.
        """
        grid = Grid(shape=(5, 6, 7))
        f = TimeFunction(name='f', grid=grid)
        g = Function(name='g', grid=grid)
        op = Operator(Eq(f.forward, g + f), opt=('advanced', {'openmp': False}))

        expected = {
            'x_m': 0, 'x_M': 4,
            'y_m': 0, 'y_M': 5,
            'z_m': 0, 'z_M': 6,
            'f': f, 'g': g,
        }
        self.verify_arguments(op.arguments(time=4), expected)
        exp_parameters = ['f', 'g', 'x_m', 'x_M', 'y_m', 'y_M', 'z_m', 'z_M',
                          'x0_blk0_size', 'y0_blk0_size', 'time_m', 'time_M']
        self.verify_parameters(op.parameters, exp_parameters)

    def test_default_sparse_functions(self):
        """
        Test the default argument derivation for composite functions.
        """
        grid = Grid(shape=(5, 6, 7))
        f = TimeFunction(name='f', grid=grid)
        s = SparseTimeFunction(name='s', grid=grid, npoint=3, nt=4)
        s.coordinates.data[:, 0] = np.arange(0., 3.)
        s.coordinates.data[:, 1] = np.arange(1., 4.)
        s.coordinates.data[:, 2] = np.arange(2., 5.)
        op = Operator(s.interpolate(f))

        # Note: coord-based SparseFunctions no longer emit `s_coords` in the
        # compiled kernel; positions and coefficients are precomputed on the
        # host and passed as `gps`/`ws{d}` tables.
        expected = {
            's': s,
            # Default dimensions of the sparse data
            'p_s_size': 3, 'p_s_m': 0, 'p_s_M': 2,
            'time_size': 4, 'time_m': 0, 'time_M': 3,
        }
        self.verify_arguments(op.arguments(), expected)

    def test_override_function_size(self):
        """
        Test runtime size overrides for Function dimensions.

        Note: The current behaviour for size-only arguments seems
        ambiguous (eg. op(x=3, y=4), as it sets `dim_size` as well as
        `dim_end`. Since `dim_size` is used for the cast, we can get
        garbage results if it does not agree with the shape of the
        provided data. This should error out, or potentially we could
        set the corresponding size, while aliasing `dim` to `dim_e`?

        The same should be tested for TimeFunction once fixed.
        """
        grid = Grid(shape=(5, 6, 7))
        g = Function(name='g', grid=grid)

        op = Operator(Eq(g, 1.))
        args = {'x': 3, 'y': 4, 'z': 5}
        arguments = op.arguments(**args)
        expected = {
            'x_m': 0, 'x_M': 3,
            'y_m': 0, 'y_M': 4,
            'z_m': 0, 'z_M': 5,
            'g': g
        }
        self.verify_arguments(arguments, expected)
        # Verify execution
        op(**args)
        assert (g.data[4:] == 0.).all()
        assert (g.data[:, 5:] == 0.).all()
        assert (g.data[:, :, 6:] == 0.).all()
        assert (g.data[:4, :5, :6] == 1.).all()

    def test_override_function_subrange(self):
        """
        Test runtime start/end override for Function dimensions.
        """
        grid = Grid(shape=(5, 6, 7))
        g = Function(name='g', grid=grid)

        op = Operator(Eq(g, 1.))
        args = {'x_m': 1, 'x_M': 3, 'y_m': 2, 'y_M': 4, 'z_m': 3, 'z_M': 5}
        arguments = op.arguments(**args)
        expected = {
            'x_m': 1, 'x_M': 3,
            'y_m': 2, 'y_M': 4,
            'z_m': 3, 'z_M': 5,
            'g': g
        }
        self.verify_arguments(arguments, expected)
        # Verify execution
        op(**args)
        mask = np.ones((5, 6, 7), dtype=bool)
        mask[1:4, 2:5, 3:6] = False
        assert (g.data[mask] == 0.).all()
        assert (g.data[1:4, 2:5, 3:6] == 1.).all()

    def test_override_timefunction_subrange(self):
        """
        Test runtime start/end overrides for TimeFunction dimensions.
        """
        grid = Grid(shape=(5, 6, 7))
        f = TimeFunction(name='f', grid=grid, time_order=0)

        # Suppress opts to work around a know bug with GCC and OpenMP:
        # https://github.com/devitocodes/devito/issues/320
        op = Operator(Eq(f, 1.), opt=None)
        # TODO: Currently we require the `time` subrange to be set
        # explicitly. Ideally `t` would directly alias with `time`,
        # but this seems broken currently.
        args = {'x_m': 1, 'x_M': 3, 'y_m': 2, 'y_M': 4,
                'z_m': 3, 'z_M': 5, 't_m': 1, 't_M': 4}
        arguments = op.arguments(**args)
        expected = {
            'x_m': 1, 'x_M': 3,
            'y_m': 2, 'y_M': 4,
            'z_m': 3, 'z_M': 5,
            'time_m': 1, 'time_M': 4,
            'f': f
        }
        self.verify_arguments(arguments, expected)
        # Verify execution
        op(**args)
        mask = np.ones((1, 5, 6, 7), dtype=bool)
        mask[:, 1:4, 2:5, 3:6] = False
        assert (f.data[mask] == 0.).all()
        assert (f.data[:, 1:4, 2:5, 3:6] == 1.).all()

    def test_override_function_data(self):
        """
        Test runtime data overrides for Function symbols.
        """
        grid = Grid(shape=(5, 6, 7))
        a = Function(name='a', grid=grid)
        op = Operator(Eq(a, a + 3))

        # Run with default value
        a.data[:] = 1.
        op()
        assert (a.data[:] == 4.).all()

        # Override with symbol (different name)
        a1 = Function(name='a1', grid=grid)
        a1.data[:] = 2.
        op(a=a1)
        assert (a1.data[:] == 5.).all()

        # Override with symbol (same name as original)
        a2 = Function(name='a', grid=grid)
        a2.data[:] = 3.
        op(a=a2)
        assert (a2.data[:] == 6.).all()

        # Override with user-allocated numpy data
        a3 = np.zeros_like(a._data_allocated)
        a3[:] = 4.
        op(a=a3)
        assert (a3[a._mask_domain] == 7.).all()

    def test_override_timefunction_data(self):
        """
        Test runtime data overrides for TimeFunction symbols.
        """
        grid = Grid(shape=(5, 6, 7))
        a = TimeFunction(name='a', grid=grid, save=2)
        # Suppress opts to work around a know bug with GCC and OpenMP:
        # https://github.com/devitocodes/devito/issues/320
        op = Operator(Eq(a, a + 3), opt=None)

        # Run with default value
        a.data[:] = 1.
        op(time_m=0, time=1)
        assert (a.data[:] == 4.).all()

        # Override with symbol (different name)
        a1 = TimeFunction(name='a1', grid=grid, save=2)
        a1.data[:] = 2.
        op(time_m=0, time=1, a=a1)
        assert (a1.data[:] == 5.).all()

        # Override with symbol (same name as original)
        a2 = TimeFunction(name='a', grid=grid, save=2)
        a2.data[:] = 3.
        op(time_m=0, time=1, a=a2)
        assert (a2.data[:] == 6.).all()

        # Override with user-allocated numpy data
        a3 = np.zeros_like(a._data_allocated)
        a3[:] = 4.
        op(time_m=0, time=1, a=a3)
        assert (a3[a._mask_domain] == 7.).all()

    def test_dimension_size_infer(self, nt=100):
        """Test that the dimension sizes are being inferred correctly"""
        grid = Grid(shape=(3, 5, 7))
        a = Function(name='a', grid=grid)
        b = TimeFunction(name='b', grid=grid, save=nt)
        op = Operator(Eq(b, a))

        time = b.indices[0]
        op_arguments = op.arguments()
        assert(op_arguments[time.min_name] == 0)
        assert(op_arguments[time.max_name] == nt-1)

    def test_dimension_offset_adjust(self, nt=100):
        """Test that the dimension sizes are being inferred correctly"""
        i, j, k = dimify('i j k')
        shape = (10, 10, 10)
        grid = Grid(shape=shape, dimensions=(i, j, k))
        a = Function(name='a', grid=grid)
        b = TimeFunction(name='b', grid=grid, save=nt)
        time = b.indices[0]
        eqn = Eq(b[time + 1, i, j, k], b[time - 1, i, j, k]
                 + b[time, i, j, k] + a[i, j, k])
        op = Operator(eqn)
        op_arguments = op.arguments(time=nt-10)
        assert(op_arguments[time.min_name] == 1)
        assert(op_arguments[time.max_name] == nt - 10)

    def test_dimension_size_override(self):
        """Test explicit overrides for the leading time dimension"""
        grid = Grid(shape=(3, 5, 7))
        a = TimeFunction(name='a', grid=grid)
        one = Function(name='one', grid=grid)
        one.data[:] = 1.
        op = Operator(Eq(a.forward, a + one))

        # Test dimension override via the buffered dimensions
        a.data[0] = 0.
        op(a=a, t=5)
        assert(np.allclose(a.data[1], 5.))

        # Test dimension override via the parent dimensions
        a.data[0] = 0.
        op(a=a, time=4)
        assert(np.allclose(a.data[0], 4.))

    def test_override_sparse_data_fix_dim(self):
        """
        Ensure the arguments are derived correctly for an input SparseFunction.
        The dimensions are forced to be the same in this case to verify
        the aliasing on the SparseFunction name.
        """
        grid = Grid(shape=(10, 10))
        time = grid.time_dim

        u = TimeFunction(name='u', grid=grid, time_order=2, space_order=2)

        original_coords = (1., 1.)
        new_coords = (2., 2.)
        p_dim = Dimension(name='p_src')
        src1 = SparseTimeFunction(name='src1', grid=grid, dimensions=(time, p_dim), nt=10,
                                  npoint=1, coordinates=original_coords, time_order=2)
        src2 = SparseTimeFunction(name='src2', grid=grid, dimensions=(time, p_dim),
                                  npoint=1, nt=10, coordinates=new_coords, time_order=2)
        op = Operator(src1.inject(u, src1))

        # Move the source from the location where the setup put it so we can test
        # whether the override picks up the original coordinates or the changed ones

        args = op.arguments(src1=src2, time=0)
        # Coord-based sparse functions no longer emit `s_coords` in the
        # kernel; check the precomputed cell indices (`gp*`) instead.
        gp = src1.interpolator._gridpoints()
        spacing = np.array([as_fp64_decimal(h) for h in grid.spacing])
        origin = np.array([as_fp64_decimal(o) for o in grid.origin])
        expected = np.floor(
            (np.asarray(new_coords, dtype=np.float64) - origin) / spacing
        ).astype(np.int32)
        assert np.array_equal(gp._C_as_ndarray(args[gp.name]).ravel(), expected)

    def test_override_sparse_data_default_dim(self):
        """
        Ensure the arguments are derived correctly for an input SparseFunction.
        The dimensions are the defaults (name dependant 'p_name') in this case to verify
        the aliasing on the SparseFunction coordinates and dimensions.
        """
        grid = Grid(shape=(10, 10))
        original_coords = (1., 1.)
        new_coords = (2., 2.)
        u = TimeFunction(name='u', grid=grid, time_order=2, space_order=2)
        src1 = SparseTimeFunction(name='src1', grid=grid, npoint=1, nt=10,
                                  coordinates=original_coords, time_order=2)
        src2 = SparseTimeFunction(name='src2', grid=grid, npoint=1, nt=10,
                                  coordinates=new_coords, time_order=2)
        op = Operator(src1.inject(u, src1))

        # Move the source from the location where the setup put it so we can test
        # whether the override picks up the original coordinates or the changed ones

        args = op.arguments(src1=src2, t=0)
        gp = src1.interpolator._gridpoints()
        spacing = np.array([as_fp64_decimal(h) for h in grid.spacing])
        origin = np.array([as_fp64_decimal(o) for o in grid.origin])
        expected = np.floor(
            (np.asarray(new_coords, dtype=np.float64) - origin) / spacing
        ).astype(np.int32)
        assert np.array_equal(gp._C_as_ndarray(args[gp.name]).ravel(), expected)

    def test_argument_derivation_order(self, nt=100):
        """ Ensure the precedence order of arguments is respected
        Defaults < (overridden by) Tensor Arguments < Dimensions < Scalar Arguments
        """
        i, j, k = dimify('i j k')
        shape = (10, 10, 10)
        grid = Grid(shape=shape, dimensions=(i, j, k))
        a = Function(name='a', grid=grid)
        b = TimeFunction(name='b', grid=grid, save=nt)
        time = b.indices[0]
        op = Operator(Eq(b, a))

        # Simple case, same as that tested above.
        # Repeated here for clarity of further tests.
        op_arguments = op.arguments()
        assert(op_arguments[time.min_name] == 0)
        assert(op_arguments[time.max_name] == nt-1)

        # Providing a tensor argument should infer the dimension size from its shape
        b1 = TimeFunction(name='b1', grid=grid, save=nt+1)
        op_arguments = op.arguments(b=b1)
        assert(op_arguments[time.min_name] == 0)
        assert(op_arguments[time.max_name] == nt)

        # Providing a dimension size explicitly should override the automatically inferred
        op_arguments = op.arguments(b=b1, time=nt - 1)
        assert(op_arguments[time.min_name] == 0)
        assert(op_arguments[time.max_name] == nt - 1)

        # Providing a scalar argument explicitly should override the automatically
        # inferred
        op_arguments = op.arguments(b=b1, time_M=nt - 2)
        assert(op_arguments[time.min_name] == 0)
        assert(op_arguments[time.max_name] == nt - 2)

    def test_derive_constant_value(self):
        """Ensure that values for Constant symbols are derived correctly."""
        grid = Grid(shape=(5, 6))
        f = Function(name='f', grid=grid)
        a = Constant(name='a', value=3.)
        Operator(Eq(f, a))()
        assert np.allclose(f.data, 3.)

        g = Function(name='g', grid=grid)
        b = Constant(name='b')
        op = Operator(Eq(g, b))
        b.data = 4.
        op()
        assert np.allclose(g.data, 4.)

    def test_argument_from_index_constant(self):
        nx, ny = 30, 30
        grid = Grid(shape=(nx, ny))
        x, y = grid.dimensions

        arbdim = Dimension('arb')
        u = TimeFunction(name='u', grid=grid, save=None, time_order=2, space_order=0)
        snap = Function(name='snap', dimensions=(arbdim, x, y), shape=(5, nx, ny),
                        space_order=0)

        save_t = Constant(name='save_t', dtype=np.int32)
        save_slot = Constant(name='save_slot', dtype=np.int32)

        expr = Eq(snap.subs(arbdim, save_slot), u.subs(grid.stepping_dim, save_t))
        op = Operator(expr)
        u.data[:] = 0.0
        snap.data[:] = 0.0
        u.data[0, 10, 10] = 1.0
        op.apply(save_t=0, save_slot=1)
        assert snap.data[1, 10, 10] == 1.0

    def test_argument_no_shifting(self):
        """Tests that there's no shifting in the written-to region when
        iteration bounds are prescribed."""
        grid = Grid(shape=(11, 11))
        x, y = grid.dimensions
        a = Function(name='a', grid=grid)
        a.data[:] = 1.

        # Try with an operator w/o stencil offsets
        op = Operator(Eq(a, a + a))
        op(x_m=3, x_M=7)
        assert (a.data[:3, :] == 1.).all()
        assert (a.data[3:7, :] == 2.).all()
        assert (a.data[8:, :] == 1.).all()

        # Try with an operator w/ stencil offsets
        a.data[:] = 1.
        op = Operator(Eq(a, a + (a[x-1, y] + a[x+1, y]) / 2.))
        op(x_m=3, x_M=7)
        assert (a.data[:3, :] == 1.).all()
        assert (a.data[3:7, :] >= 2.).all()
        assert (a.data[8:, :] == 1.).all()

    def test_argument_unknown(self):
        """Check that Operators deal with unknown runtime arguments."""
        grid = Grid(shape=(11, 11))
        a = Function(name='a', grid=grid)

        op = Operator(Eq(a, a + a))
        try:
            op.apply(b=3)
            raise AssertionError('Assert False')
        except ValueError:
            # `b` means nothing to `op`, so we end up here
            assert True

        try:
            configuration['ignore-unknowns'] = True
            op.apply(b=3)
            assert True
        except ValueError as e:
            # we should not end up here as we're now ignoring unknown arguments
            raise AssertionError('Assert False') from e
        finally:
            configuration['ignore-unknowns'] = configuration._defaults['ignore-unknowns']

    @pytest.mark.parametrize('so,to,expected', [
        (0, 1, (2, 4, 4, 4)),
        (2, 1, (2, 8, 8, 8)),
        (4, 1, (2, 12, 12, 12)),
        (4, 3, (4, 12, 12, 12)),
        ((2, 5, 2), 1, (2, 11, 11, 11)),
    ])
    def test_function_dataobj(self, so, to, expected):
        """
        Tests that the C-level structs from DiscreteFunctions are properly
        populated upon application of an Operator.
        """
        grid = Grid(shape=(4, 4, 4))

        u = TimeFunction(name='u', grid=grid, space_order=so, time_order=to)

        op = Operator(Eq(u, 1), opt='noop')

        u_arg = op.arguments(time=0)['u']
        u_arg_shape = tuple(u_arg._obj.size[i] for i in range(u.ndim))

        assert u_arg_shape == expected

    def test_illegal_override(self):
        grid0 = Grid(shape=(11, 11))
        grid1 = Grid(shape=(13, 13))

        a0 = Function(name='a', grid=grid0)
        b0 = Function(name='b', grid=grid0)
        a1 = Function(name='a', grid=grid1)

        op = Operator(Eq(a0, a0 + b0 + 1))
        op.apply()

        try:
            op.apply(a=a1, b=b0)
            raise AssertionError('Assert False')
        except ValueError as e:
            assert 'Override' in e.args[0]  # Check it's hitting the right error msg
        except Exception as e:
            raise AssertionError('Assert False') from e

    def test_incomplete_override(self):
        """
        Simulate a typical user error when one has to supply replacements for lots
        of Functions (a complex Operator) but at least one is forgotten.
        """
        grid0 = Grid(shape=(11, 11))
        grid1 = Grid(shape=(13, 13))

        a0 = Function(name='a', grid=grid0)
        a1 = Function(name='a', grid=grid1)
        b = Function(name='b', grid=grid0)

        op = Operator(Eq(a0, a0 + b + 1))
        op.apply()

        try:
            op.apply(a=a1)
            raise AssertionError('Assert False')
        except ValueError as e:
            assert 'Default' in e.args[0]  # Check it's hitting the right error msg
        except Exception as e:
            raise AssertionError('Assert False') from e

    @pytest.mark.parallel(mode=1)
    def test_new_distributor(self, mode):
        """
        Test that `comm` and `nb` are correctly updated when a different distributor
        from that it was originally built with is required by an operator.
        Note that MPI is required to ensure `comm` and `nb` are included in op.objects.
        """
        from devito.mpi import MPI
        grid = Grid(shape=(10, 10), comm=MPI.COMM_SELF)
        grid2 = Grid(shape=(10, 10), comm=MPI.COMM_WORLD)

        u = TimeFunction(name='u', grid=grid, space_order=2)
        u2 = TimeFunction(name='u2', grid=grid2, space_order=2)

        # Create some operator that requires MPI communication
        eqn = Eq(u.forward, u + u.laplace)
        op = Operator(eqn)
        assert op.arguments(u=u, time_M=0)['comm'] is grid.distributor._obj_comm.value
        assert (op.arguments(u=u, time_M=0)['nb'] is
                grid.distributor._obj_neighborhood.value)
        assert op.arguments(u=u2, time_M=0)['comm'] is grid2.distributor._obj_comm.value
        assert (op.arguments(u=u2, time_M=0)['nb'] is
                grid2.distributor._obj_neighborhood.value)

    def test_spacing_from_new_grid(self):
        """
        MFE for issue #1518.
        """
        grid = Grid(shape=(10, 10), extent=(9, 9))
        u = Function(name='u', grid=grid, space_order=1)

        # A bogus operator that just assigns the x spacing into the array
        # Note, grid.dimensions[0].spacing here is not a number, it's the symbol h_x
        op = Operator(Eq(u, grid.dimensions[0].spacing))

        # Create a new grid with different spacing, and a function defined on it
        grid2 = Grid(shape=(5, 5), extent=(9, 9))
        u2 = Function(name='u', grid=grid2, space_order=1)
        op(u=u2)

        # The h_x that was passed to the C code must be the one `grid2`, not `grid`
        assert u2.data[2, 2] == grid2.spacing[0]

    def test_loose_kwargs(self):
        grid = Grid(shape=(10, 10))

        x, y = grid.dimensions
        s = Symbol(name='s', dtype=np.int32)

        eq = Eq(s, x.symbolic_size + y.symbolic_size)

        op = Operator(eq)

        # Exception expected here because a binding for `x_size` and `y_size`
        # needs to be provided
        with pytest.raises(ValueError):
            op.arguments()

        # But the following should work perfectly fine
        op.arguments(x_size=2, y_size=2)

    @pytest.mark.parametrize('vfact', [1, 3, 4])
    def test_apply_args_consitency(self, vfact):
        nt = 201
        grid = Grid(shape=(11, 11, 11))
        time = grid.time_dim

        u = TimeFunction(name='u', grid=grid, time_order=2, space_order=4)
        rec = SparseTimeFunction(name='rec', grid=grid, npoint=1, nt=nt)

        factor = Constant(name='factor', value=vfact, dtype=np.int32)
        time_sub = ConditionalDimension(name='t_sub', parent=time, factor=factor)
        usave = TimeFunction(name='usave', grid=grid, space_order=4, time_order=0,
                             save=nt, time_dim=time_sub)

        eqns = [
            Eq(u.forward, u + 1),
            Eq(usave, u),
        ] + rec.interpolate(expr=u)

        op = Operator(eqns, opt='noop')
        args0 = op.arguments(time_m=0, time_M=nt-2)
        args1 = op.arguments(time_m=0, time_M=nt-2, rec=rec, usave=usave)

        for k, v in args0.items():
            assert k in args1
            if isinstance(v, int):
                assert args1[k] == v

    def test_warn_if_shrunk_spacedim_bounds(self):
        grid = Grid(shape=(20, 20))

        f = Function(name='f', grid=grid, space_order=0)
        u = TimeFunction(name='u', grid=grid, space_order=8)

        eq = Eq(u.forward, u + (u*f).laplace)

        op = Operator(eq)

        u.data[:] = 2.
        f.data[:] = 3.

        with pytest.warns(DevitoWarning, match="Shrinking bounds*"):
            op.apply(time_M=3)


@skipif('device')
class TestDeclarator:

    def test_conditional_declarations(self):
        x = Dimension(name="x")
        a = Array(name='a', dimensions=(x,), dtype=np.int32, scope='stack')
        init_value = ListInitializer([0, 0])
        list_initialize = Expression(ClusterizedEq(Eq(a[x], init_value), ispace=None))
        iet = Conditional(x < 3, list_initialize, list_initialize)
        iet = Callable('test', iet, 'void')
        dm = CDataManager(sregistry=None)
        iet = CDataManager.place_definitions.__wrapped__(dm, iet)[0]
        for i in iet.body.body[0].children:
            assert len(i) == 1
            assert i[0].is_Expression
            assert i[0].expr.rhs is init_value

    def test_zero_init_array(self):
        """
        An Array whose entries outside the DOMAIN are data, rather than
        scratch, is zeroed right after being allocated.
        """
        grid = Grid(shape=(4, 4))

        class ZeroInitArray(Array):
            _is_zero_init = True

        a = ZeroInitArray(name='a', dimensions=grid.dimensions,
                          dtype=grid.dtype, space='local')
        b = Array(name='b', dimensions=grid.dimensions, dtype=grid.dtype,
                  space='local')

        f = Function(name='f', grid=grid)

        assert 'memset(a' in str(Operator(Eq(f, a.indexify())))
        assert 'memset(b' not in str(Operator(Eq(f, b.indexify())))

    def test_nested_scalar_assigns(self):
        grid = Grid(shape=(4, 4))

        f = Function(name='f', grid=grid)
        s = Symbol(name='s', dtype=grid.dtype)

        eqns = [Eq(s, 0),
                Eq(s, s + f + 1)]

        op = Operator(eqns)

        exprs = FindNodes(Expression).visit(op)
        nlin = 2 if op._options['linearize'] else 0

        assert len(exprs) == 2 + nlin
        assert exprs[nlin].init
        assert 'float' in str(exprs[nlin])
        assert not exprs[1+nlin].init
        assert 'float' not in str(exprs[1+nlin])


class TestLoopScheduling:

    def test_permutations_without_deps(self):
        """
        Test that if none of the Function accesses in the equations use
        offsets, implying that there are no carried dependences, then no
        matter the order in which the equations are provided to an Operator
        the resulting loop nest is the same, and the input ordering of the
        equations is honored.
        """
        grid = Grid(shape=(4, 4, 4))

        ti0 = Function(name='ti0', grid=grid)
        ti1 = Function(name='ti1', grid=grid)
        tu = TimeFunction(name='tu', grid=grid)
        tv = TimeFunction(name='tv', grid=grid)

        eq1 = Eq(tu, tv*ti0 + ti0)
        eq2 = Eq(ti0, tu + 3.)
        eq3 = Eq(tv, ti0*ti1)
        op1 = Operator([eq1, eq2, eq3], opt='noop')
        op2 = Operator([eq2, eq1, eq3], opt='noop')
        op3 = Operator([eq3, eq2, eq1], opt='noop')

        trees = [retrieve_iteration_tree(i) for i in [op1, op2, op3]]
        assert all(len(i) == 1 for i in trees)
        trees = [i[0] for i in trees]
        for tree in trees:
            assert IsPerfectIteration().visit(tree[1])
            exprs = FindNodes(Expression).visit(tree[-1])
            assert len(exprs) == 3

    def test_fusion_mixed_dtypes(self):
        grid = Grid(shape=(4, 4))

        f = Function(name='f', grid=grid, dtype=np.uint16)
        g = Function(name='g', grid=grid, dtype=np.float32)

        op = Operator([Eq(f, 1), Eq(g, 1)])

        assert_structure(op, ['x,y'], 'x,y')

    @pytest.mark.parametrize('exprs,fissioned,shared', [
        # 0) Trivial case
        (('Eq(u, 1)', 'Eq(v, u.dxl)'), '(1,x)', [0]),
        # 1) Anti-dependence along x
        (('Eq(u, 1)', 'Eq(v, u.dxr)'), '(1,x)', [0]),
        # 2, 3) As above, but with an additional Dimension-independent dependence
        (('Eq(u, v)', 'Eq(v, u.dxl)'), '(1,x)', [0]),
        (('Eq(u, v)', 'Eq(v, u.dxr)'), '(1,x)', [0]),
        # 4) Slightly more convoluted than above, as the additional dependence is
        # now carried along x
        (('Eq(u, v)', 'Eq(v, u.dxr)'), '(1,x)', [0]),
        # 5) No backward carried dependences, no storage related dependences
        (('Eq(us.forward, vs)', 'Eq(vs, us.dxl)'), '(0,time)', []),
        # 6) No backward carried dependences, no storage related dependences
        (('Eq(us.forward, vs)', 'Eq(vs, us.dxr)'), '(0,time)', []),
        # 7) Three fissionable Eqs
        (('Eq(u, u.dxl + v.dxr)', 'Eq(v, w.dxr)', 'Eq(w, u*w.dxl)'), '(1,x)', [0]),
        # 8) There are carried backward dependences, but not in the Dimension
        # that gets fissioned
        (('Eq(u.forward, u + v.dx)', 'Eq(v.forward, v + u.forward.dx)'), '(1,x)', [0])
    ])
    def test_fission_for_parallelism(self, exprs, fissioned, shared):
        """
        Test that expressions are scheduled to separate loops if this can
        turn one sequential loop into two parallel loops ("loop fission").
        """
        grid = Grid(shape=(3, 3))
        t = grid.stepping_dim  # noqa
        time = grid.time_dim  # noqa
        x, y = grid.dimensions  # noqa

        u = TimeFunction(name='u', grid=grid)  # noqa
        v = TimeFunction(name='v', grid=grid)  # noqa
        w = TimeFunction(name='w', grid=grid)  # noqa
        us = TimeFunction(name='u', grid=grid, save=5)  # noqa
        vs = TimeFunction(name='v', grid=grid, save=5)  # noqa

        # List comprehension would need explicit locals/globals mappings to eval
        eqns = []
        for e in exprs:
            eqns.append(eval(e))

        # `opt='noop'` is only to avoid loop blocking, hence making the asserts
        # below much simpler to write and understand
        op = Operator(eqns, opt='noop')

        # Fission expected
        trees = retrieve_iteration_tree(op)
        assert len(trees) == len(eqns)

        exp_depth, exp_dim = eval(fissioned)
        for i in trees:
            # Some outer loops may still be shared
            for j in shared:
                assert i[j] is trees[0][j]
            # Fission happened
            assert i[exp_depth].dim is exp_dim

    def test_fission_for_parallelism_b(self):
        so = 2
        grid = Grid(shape=(10, 10, 10))
        x, y, z = grid.dimensions

        f0 = TimeFunction(name='f0', grid=grid, space_order=so, staggered=(x,))
        f1 = TimeFunction(name='f1', grid=grid, space_order=so, staggered=(y,))

        f2 = TimeFunction(name='f2', grid=grid, space_order=so, staggered=(x, z))
        f3 = TimeFunction(name='f3', grid=grid, space_order=so, staggered=(y, z))

        f4 = TimeFunction(name='f4', grid=grid, space_order=so, staggered=NODE)

        eq0 = Eq(f2, f0.dz)
        eq1 = Eq(f3, f1.dz)
        eq2 = Eq(f4, f2 + f3)

        op = Operator([eq0, eq1, eq2])

        trees = retrieve_iteration_tree(op)

        # First two equations should be fused for parallelism, but the third should be
        # fissioned
        assert len(trees) == 2
        assert len(trees[0][-1].nodes[0].exprs) == 2
        assert len(trees[1][-1].nodes[0].exprs) == 1

        def check_expr_contents(expr, expected):
            assert all(f.base in expr.expr_symbols for f in expected)

        # Check expressions match equations
        check_expr_contents(trees[0][-1].nodes[0].exprs[0], (f2, f0))
        check_expr_contents(trees[0][-1].nodes[0].exprs[1], (f3, f1))

        check_expr_contents(trees[1][-1].nodes[0].exprs[0], (f4, f2, f3))

    @pytest.mark.parametrize('exprs', [
        # 0) Storage related dependence
        ('Eq(u.forward, v)', 'Eq(v, u.dxl)'),
        # 1) Backward carried flow-dependence through `v`
        ('Eq(u, v.forward)', 'Eq(v, u)'),
        # 2) Backward carried flow-dependence through `vs`
        ('Eq(us.forward, vs)', 'Eq(vs.forward, us.dxl)'),
        # 3) Classic coupled forward-marching equations
        ('Eq(u.forward, u + u.backward + v)', 'Eq(v.forward, v + v.backward + u)'),
        # 4) Three non-fissionable Eqs
        ('Eq(u, v.dxl)', 'Eq(v, w.dxl)', 'Eq(w, u*w.dxl)')
    ])
    def test_no_fission_as_illegal(self, exprs):
        """
        Antithesis of `test_fission_for_parallelism`.
        """
        grid = Grid(shape=(3, 3))
        x, y = grid.dimensions

        u = TimeFunction(name='u', grid=grid)  # noqa
        v = TimeFunction(name='v', grid=grid)  # noqa
        w = TimeFunction(name='w', grid=grid)  # noqa
        us = TimeFunction(name='u', grid=grid, save=5)  # noqa
        vs = TimeFunction(name='v', grid=grid, save=5)  # noqa

        # List comprehension would need explicit locals/globals mappings to eval
        eqns = []
        for e in exprs:
            eqns.append(eval(e))

        op = Operator(eqns)

        # No fission expected
        trees = retrieve_iteration_tree(op)
        assert len(trees) == 1

    @pytest.mark.parametrize('exprs,directions,expected,visit', [
        # 0) WAR 2->3, 3 fissioned to maximize parallelism
        (('Eq(ti0[x,y,z], ti0[x,y,z] + ti1[x,y,z])',
          'Eq(ti1[x,y,z], ti3[x,y,z])',
          'Eq(ti3[x,y,z], ti1[x,y,z+1] + 1.)'),
         '++++', ['xyz', 'xyz'], 'xyzz'),
        # 1) WAR 1->2, 2->3
        (('Eq(ti0[x,y,z], ti0[x,y,z] + ti1[x,y,z])',
          'Eq(ti1[x,y,z], ti0[x,y,z+1])',
          'Eq(ti3[x,y,z], ti1[x,y,z-2] + 1.)'),
         '+++++', ['xyz', 'xyz', 'xyz'], 'xyzzz'),
        # 2) WAR 1->2, 2->3, RAW 2->3
        (('Eq(ti0[x,y,z], ti0[x,y,z] + ti1[x,y,z])',
          'Eq(ti1[x,y,z], ti0[x,y,z+1])',
          'Eq(ti3[x,y,z], ti1[x,y,z-2] + ti1[x,y,z+2])'),
         '+++++', ['xyz', 'xyz', 'xyz'], 'xyzzz'),
        # 3) WAR 1->3
        (('Eq(ti0[x,y,z], ti0[x,y,z] + ti1[x,y,z])',
          'Eq(ti1[x,y,z], ti3[x,y,z])',
          'Eq(ti3[x,y,z], ti0[x,y,z+1] + 1.)'),
         '++++', ['xyz', 'xyz'], 'xyzz'),
        # 4) WAR 1->3
        # Like before, but the WAR is along `y`, an inner Dimension
        (('Eq(ti0[x,y,z], ti0[x,y,z] + ti1[x,y,z])',
          'Eq(ti1[x,y,z], ti3[x,y,z])',
          'Eq(ti3[x,y,z], ti0[x,y+1,z] + 1.)'),
         '+++++', ['xyz', 'xyz'], 'xyzyz'),
        # 5) WAR 1->2, 2->3; WAW 1->3
        # Similar to the cases above, but the last equation does not iterate over `z`
        (('Eq(ti0[x,y,z], ti0[x,y,z] + ti1[x,y,z])',
          'Eq(ti1[x,y,z], ti0[x,y,z+2])',
          'Eq(ti0[x,y,0], ti0[x,y,0] + 1.)'),
         '++++', ['xyz', 'xyz', 'xy'], 'xyzz'),
        # 6) WAR 1->2; WAW 1->3
        # Basically like above, but with the time dimension. This should have no impact
        (('Eq(tu[t,x,y,z], tu[t,x,y,z] + tv[t,x,y,z])',
          'Eq(tv[t,x,y,z], tu[t,x,y,z+2])',
          'Eq(tu[t,x,y,0], tu[t,x,y,0] + 1.)'),
         '+++++++', ['txyz', 'txyz', 'txy'], 'txyzxyz'),
        # 7) WAR 1->2, 2->3
        (('Eq(tu[t,x,y,z], tu[t,x,y,z] + tv[t,x,y,z])',
          'Eq(tv[t,x,y,z], tu[t,x,y,z+2])',
          'Eq(tw[t,x,y,z], tv[t,x,y,z-1] + 1.)'),
         '++++++++++', ['txyz', 'txyz', 'txyz'], 'txyzxyzxyz'),
        # 8) WAR 1->2; WAW 1->3
        (('Eq(tu[t,x,y,z], tu[t,x,y,z] + tv[t,x,y,z])',
          'Eq(tv[t,x,y,z], tu[t,x+2,y,z])',
          'Eq(tu[t,3,y,0], tu[t,3,y,0] + 1.)'),
         '++++++++', ['txyz', 'txyz', 'ty'], 'txyzxyzy'),
        # 9) RAW 1->2, WAR 2->3
        (('Eq(tu[t,x,y,z], tu[t,x,y,z] + tv[t,x,y,z])',
          'Eq(tv[t,x,y,z], tu[t,x,y,z-2])',
          'Eq(tw[t,x,y,z], tv[t,x,y+1,z] + 1.)'),
         '++++++++++', ['txyz', 'txyz', 'txyz'], 'txyzxyzxyz'),
        # 10) WAR 1->2; WAW 1->3
        (('Eq(tu[t-1,x,y,z], tu[t,x,y,z] + tv[t,x,y,z])',
          'Eq(tv[t,x,y,z], tu[t,x,y,z+2])',
          'Eq(tu[t-1,x,y,0], tu[t,x,y,0] + 1.)'),
         '-+++', ['txyz', 'txy'], 'txyz'),
        # 11) WAR 1->2
        (('Eq(tu[t-1,x,y,z], tu[t,x,y,z] + tv[t,x,y,z])',
          'Eq(tv[t,x,y,z], tu[t,x,y,z+2] + tu[t,x,y,z-2])',
          'Eq(tw[t,x,y,z], tv[t,x,y,z] + 2)'),
         '-+++', ['txyz'], 'txyz'),
        # 12) Time goes backward so that information flows in time
        (('Eq(tu[t-1,x,y,z], tu[t,x+3,y,z] + tv[t,x,y,z])',
          'Eq(tv[t-1,x,y,z], tu[t,x,y,z+2])',
          'Eq(tw[t-1,x,y,z], tu[t,x,y+1,z] + tv[t,x,y-1,z])'),
         '-+++', ['txyz'], 'txyz'),
        # 13) Time goes backward so that information flows in time, but the
        # first and last Eqs are interleaved by a completely independent
        # Eq. This results in three disjoint sets of loops
        (('Eq(tu[t-1,x,y,z], tu[t,x+3,y,z] + tv[t,x,y,z])',
          'Eq(ti0[x,y,z], ti1[x,y,z+2])',
          'Eq(tw[t-1,x,y,z], tu[t,x,y+1,z] + tv[t,x,y-1,z])'),
         '-++++++++++', ['txyz', 'xyz', 'txyz'], 'txyzxyztxyz'),
        # 14) Time goes backward so that information flows in time
        (('Eq(ti0[x,y,z], ti1[x,y,z+2])',
          'Eq(tu[t-1,x,y,z], tu[t,x+3,y,z] + tv[t,x,y,z])',
          'Eq(tw[t-1,x,y,z], tu[t,x,y+1,z] + ti0[x,y-1,z])'),
         '+++-+++', ['xyz', 'txyz'], 'xyztxyz'),
        # 15) WAR 2->1
        # Here the difference is that we're using SubDimensions
        (('Eq(tv[t,xi,yi,zi], tu[t,xi-1,yi,zi] + tu[t,xi+1,yi,zi])',
          'Eq(tu[t+1,xi,yi,zi], tu[t,xi,yi,zi] + tv[t,xi-1,yi,zi] + tv[t,xi+1,yi,zi])'),
         '+++++++', ['txyz', 'txyz'], 'txyzxyz'),
        # 16) RAW 3->1; expected=2
        # Time goes backward, but the third equation should get fused with
        # the first one, as the time dependence is loop-carried
        (('Eq(tv[t-1,x,y,z], tv[t,x-1,y,z] + tv[t,x+1,y,z])',
          'Eq(tv[t-1,z,z,z], tv[t-1,z,z,z] + 1)',
          'Eq(f[x,y,z], tu[t-1,x,y,z] + tu[t,x,y,z] + tu[t+1,x,y,z] + tv[t,x,y,z])'),
         '-++++', ['txyz', 'tz'], 'txyzz'),
        # 17) WAR 2->3, 2->4; expected=4
        (('Eq(tu[t+1,x,y,z], tu[t,x,y,z] + 1.)',
          'Eq(tu[t+1,y,y,y], tu[t+1,y,y,y] + tw[t+1,y,y,y])',
          'Eq(tw[t+1,z,z,z], tw[t+1,z,z,z] + 1.)',
          'Eq(tv[t+1,x,y,z], tu[t+1,x,y,z] + 1.)'),
         '+++++++++', ['txyz', 'ty', 'tz', 'txyz'], 'txyzyzxyz'),
        # 18) WAR 1->3; expected=3
        # 5 is expected to be moved before 4 but after 3, to be merged with 3
        (('Eq(tu[t+1,x,y,z], tv[t,x,y,z] + 1.)',
          'Eq(tv[t+1,x,y,z], tu[t,x,y,z] + 1.)',
          'Eq(tw[t+1,x,y,z], tu[t+1,x+1,y,z] + tu[t+1,x-1,y,z])',
          'Eq(f[x,x,z], tu[t,x,x,z] + tw[t,x,x,z])',
          'Eq(ti0[x,y,z], tw[t+1,x,y,z] + 1.)'),
         '++++++++', ['txyz', 'txyz', 'txz'], 'txyzxyzz'),
        # 19) WAR 1->3; expected=3
        # Cannot merge 1 with 3 otherwise we would break an anti-dependence
        (('Eq(tv[t+1,x,y,z], tu[t,x,y,z] + tu[t,x+1,y,z])',
          'Eq(tu[t+1,xi,yi,zi], tv[t+1,xi,yi,zi] + tv[t+1,xi+1,yi,zi])',
          'Eq(tw[t+1,x,y,z], tv[t+1,x,y,z] + tv[t+1,x+1,y,z])'),
         '++++++++++', ['txyz', 'txyz', 'txyz'], 'txyzxyzxyz'),
        # 20) RAW 1->3, WAR 2->3; expected=2
        # It's important the split occurs after the second equation, since the
        # first two can safely be fused together (previously, instead,
        # due to an issue in `break_for_parallelism`, the eqns were split over
        # three loop nests)
        (('Eq(tu[t+1,x,y,z], tu[t,x,y,z] + tu[t,x+1,y,z])',
          'Eq(tv[t+1,x,y,z], tv[t,x,y,z] + 1)',
          'Eq(tw[t+1,x,y,z], tu[t+1,x+1,y,z] + tw[t,x+1,y,z] + tv[t+1,x+1,y,z])'),
         '+++++++', ['txyz', 'txyz'], 'txyzxyz'),
    ])
    def test_consistency_anti_dependences(self, exprs, directions, expected, visit):
        """
        Test that anti dependences end up generating multi loop nests, rather
        than a single loop nest enclosing all of the equations.
        """
        grid = Grid(shape=(4, 4, 4))
        x, y, z = grid.dimensions  # noqa
        xi, yi, zi = grid.interior.dimensions  # noqa
        t = grid.stepping_dim  # noqa

        ti0 = Array(name='ti0', shape=grid.shape, dimensions=grid.dimensions)  # noqa
        ti1 = Array(name='ti1', shape=grid.shape, dimensions=grid.dimensions)  # noqa
        ti3 = Array(name='ti3', shape=grid.shape, dimensions=grid.dimensions)  # noqa
        f = Function(name='f', grid=grid)  # noqa
        tu = TimeFunction(name='tu', grid=grid)  # noqa
        tv = TimeFunction(name='tv', grid=grid)  # noqa
        tw = TimeFunction(name='tw', grid=grid)  # noqa

        # List comprehension would need explicit locals/globals mappings to eval
        eqns = []
        for e in exprs:
            eqns.append(eval(e))

        # Note: `topofuse` is a subset of `advanced` mode. We use it merely to
        # bypass 'blocking', which would complicate the asserts below
        op = Operator(eqns, opt=('topofuse', {'openmp': False, 'opt-comms': False}))

        trees = retrieve_iteration_tree(op)
        iters = FindNodes(Iteration).visit(op)
        assert len(trees) == len(expected)
        assert len(iters) == len(directions)
        # mapper just makes it quicker to write out the test parametrization
        mapper = {'time': 't'}
        assert ["".join(mapper.get(i.dim.name, i.dim.name) for i in j)
                for j in trees] == expected
        assert "".join(mapper.get(i.dim.name, i.dim.name) for i in iters) == visit
        # mapper just makes it quicker to write out the test parametrization
        mapper = {'+': Forward, '-': Backward, '*': Any}
        assert all(
            i.direction == mapper[j]
            for i, j in zip(iters, directions, strict=True)
        )

    def test_expressions_imperfect_loops(self):
        """
        Test that equations depending only on a subset of all indices
        appearing across all equations are placed within earlier loops
        in the loop nest tree.
        """
        grid = Grid(shape=(3, 3, 3))
        x, y, z = grid.dimensions

        t0 = Constant(name='t0')
        t1 = Scalar(name='t1')
        e = Function(name='e', shape=(3,), dimensions=(x,), space_order=0)
        f = Function(name='f', shape=(3, 3), dimensions=(x, y), space_order=0)
        g = Function(name='g', grid=grid, space_order=0)
        h = Function(name='h', grid=grid, space_order=0)

        eq0 = Eq(t1, e*1.)
        eq1 = Eq(f, t0*3. + t1)
        eq2 = Eq(h, g + 4. + f*5.)
        op = Operator([eq0, eq1, eq2], opt='noop')
        trees = retrieve_iteration_tree(op)
        assert len(trees) == 3
        outer, middle, inner = trees
        assert len(outer) == 1 and len(middle) == 2 and len(inner) == 3
        assert outer[0] == middle[0] == inner[0]
        assert middle[1] == inner[1]
        assert outer[-1].nodes[0].exprs[0].expr.rhs == diff2sympy(indexify(eq0.rhs))
        assert (str(middle[-1].nodes[0].exprs[0].expr.rhs) ==
                str(diff2sympy(indexify(eq1.rhs))))
        assert (str(inner[-1].nodes[0].exprs[0].expr.rhs) ==
                str(diff2sympy(indexify(eq2.rhs))))

    def test_equations_emulate_bc(self):
        """
        Test that bc-like equations get inserted into the same loop nest
        as the "main" equations.
        """
        grid = Grid(shape=(3, 3, 3))
        x, y, z = grid.dimensions
        time = grid.time_dim
        t0 = Scalar(name='t0')
        a = Function(name='a', grid=grid)
        b = TimeFunction(name='b', grid=grid, save=6)
        main = Eq(b[time + 1, x, y, z], b[time - 1, x, y, z] + a[x, y, z] + 3.*t0)
        bcs = [Eq(b[time, 0, y, z], 0.),
               Eq(b[time, x, 0, z], 0.),
               Eq(b[time, x, y, 0], 0.)]
        op = Operator([main] + bcs, opt='noop')
        trees = retrieve_iteration_tree(op)
        assert len(trees) == 4
        assert all(id(trees[0][0]) == id(i[0]) for i in trees)

    def test_different_section_nests(self):
        grid = Grid((3, 3, 3))
        tu = TimeFunction(name='tu', grid=grid, space_order=4)
        t0 = Scalar(name='t0')
        t1 = Scalar(name='t1')
        ti0 = Array(name='ti0', shape=(3, 5, 7), dimensions=grid.dimensions,
                    scope='heap').indexify()
        eq1 = Eq(ti0, t0*3.)
        eq2 = Eq(tu, ti0 + t1*3.)
        op = Operator([eq1, eq2], opt='noop')
        trees = retrieve_iteration_tree(op)
        assert len(trees) == 2
        assert str(trees[0][-1].nodes[0].exprs[0].expr.rhs) == str(eq1.rhs)
        assert str(trees[1][-1].nodes[0].exprs[0].expr.rhs) == str(eq2.rhs)

    @pytest.mark.parametrize('exprs', [
        ['Eq(ti0[x,y,z], ti0[x,y,z] + t0*2.)', 'Eq(ti0[0,0,z], 0.)'],
        ['Eq(ti0[x,y,z], ti0[x,y,z-1] + t0*2.)', 'Eq(ti0[0,0,z], 0.)'],
        ['Eq(ti0[x,y,z], ti0[x,y,z] + t0*2.)', 'Eq(ti0[0,y,0], 0.)'],
        ['Eq(ti0[x,y,z], ti0[x,y,z] + t0*2.)', 'Eq(ti0[0,y,z], 0.)'],
    ])
    def test_directly_indexed_expression(self, exprs):
        """
        Test that equations using integer indices are inserted in the right
        loop nest, at the right loop nest depth.
        """
        grid = Grid(shape=(4, 4, 4))
        x, y, z = grid.dimensions  # noqa

        ti0 = Function(name='ti0', grid=grid, space_order=0)  # noqa
        t0 = Scalar(name='t0')  # noqa

        eqs = [eval(exprs[0]), eval(exprs[1])]

        op = Operator(eqs, opt='noop')

        trees = retrieve_iteration_tree(op)
        assert len(trees) == 2
        assert str(trees[0][-1].nodes[0].exprs[0].expr.rhs) == str(eqs[0].rhs)
        assert str(trees[1][-1].nodes[0].exprs[0].expr.rhs) == str(eqs[1].rhs)

    @pytest.mark.parametrize('shape', [(11, 11), (11, 11, 11)])
    def test_equations_mixed_functions(self, shape):
        """
        Test that equations using a mixture of Function and TimeFunction objects
        are embedded within the same time loop.
        """
        dims0 = Grid(shape).dimensions
        for dims in permutations(dims0):
            grid = Grid(shape=shape, dimensions=dims, dtype=np.float64)
            time = grid.time_dim
            a = TimeFunction(name='a', grid=grid, time_order=2, space_order=2)
            p_aux = Dimension(name='p_aux')
            b = Function(name='b', shape=shape + (10,), dimensions=dims + (p_aux,),
                         space_order=2, dtype=np.float64)
            b.data_with_halo[:] = 1.0
            b2 = Function(name='b2', shape=(10,) + shape, dimensions=(p_aux,) + dims,
                          space_order=2, dtype=np.float64)
            b2.data_with_halo[:] = 1.0
            eqns = [Eq(a.forward, a.laplace + 1.),
                    Eq(b, time*b*a + b)]
            eqns2 = [Eq(a.forward, a.laplace + 1.),
                     Eq(b2, time*b2*a + b2)]
            subs = {
                d.spacing: v
                for d, v in zip(dims0, [2.5, 1.5, 2.0][:grid.dim], strict=True)
            }

            op = Operator(eqns, subs=subs, opt='noop')
            trees = retrieve_iteration_tree(op)
            assert len(trees) == 2
            assert all(trees[0][i] is trees[1][i] for i in range(3))

            op2 = Operator(eqns2, subs=subs, opt='noop')
            trees = retrieve_iteration_tree(op2)
            assert len(trees) == 2

            # Verify both operators produce the same result
            op(time=10)
            a.data_with_halo[:] = 0.
            op2(time=10)

            for i in range(10):
                assert(np.allclose(b2.data[i, ...].reshape(-1),
                                   b.data[..., i].reshape(-1),
                                   rtol=1e-9))

    def test_equations_mixed_timedim_stepdim(self):
        """"
        Test that two equations one using a TimeDimension the other a derived
        SteppingDimension end up in the same loop nest.
        """
        grid = Grid(shape=(3, 3, 3))
        x, y, z = grid.dimensions
        time = grid.time_dim
        t = grid.stepping_dim
        u1 = TimeFunction(name='u1', grid=grid)
        u2 = TimeFunction(name='u2', grid=grid, save=2)
        eqn_1 = Eq(u1[t+1, x, y, z], u1[t, x, y, z] + 1.)
        eqn_2 = Eq(u2[time+1, x, y, z], u2[time, x, y, z] + 1.)
        op = Operator([eqn_1, eqn_2], opt='topofuse')
        trees = retrieve_iteration_tree(op)
        assert len(trees) == 1
        assert len(trees[0][-1].nodes[0].exprs) == 2
        assert trees[0][-1].nodes[0].exprs[0].write == u1
        assert trees[0][-1].nodes[0].exprs[1].write == u2

    def test_flow_detection(self):
        """
        Test detection of spatial flow directions inside a time loop.

        Stencil uses values at new timestep as well as those at previous ones
        This forces an evaluation order onto x.
        Weights are:

               x=0     x=1     x=2     x=3
        t=n     2    ---3
                v   /
        t=n+1   o--+----4

        Flow dependency should traverse x in the negative direction

               x=2     x=3     x=4     x=5      x=6
        t=0             0   --- 0     -- 1    -- 0
                        v  /    v    /   v   /
        t=1            44 -+--- 11 -+--- 2--+ -- 0
        """
        grid = Grid(shape=(10, 10))
        x, y = grid.dimensions
        u = TimeFunction(name='u', grid=grid, save=2, time_order=1, space_order=0)
        step = Eq(u.forward, 2*u
                  + 3*u.subs(x, x+x.spacing)
                  + 4*u.forward.subs(x, x+x.spacing))
        op = Operator(step)

        u.data[:] = 0.0
        u.data[0, 5, 5] = 1.0

        op.apply(time_M=0)
        assert u.data[1, 5, 5] == 2
        assert u.data[1, 4, 5] == 11
        assert u.data[1, 3, 5] == 44
        assert u.data[1, 2, 5] == 4*44
        assert u.data[1, 1, 5] == 4*4*44
        assert u.data[1, 0, 5] == 4*4*4*44
        assert np.all(u.data[1, 6:, :] == 0)
        assert np.all(u.data[1, :, 0:5] == 0)
        assert np.all(u.data[1, :, 6:] == 0)

    def test_scheduling_sparse_functions(self):
        """Tests loop scheduling in presence of sparse functions."""
        grid = Grid((10, 10))
        time = grid.time_dim

        u1 = TimeFunction(name="u1", grid=grid, save=10, time_order=2)
        u2 = TimeFunction(name="u2", grid=grid, time_order=2)
        sf1 = SparseTimeFunction(name='sf1', grid=grid, npoint=1, nt=10)
        sf2 = SparseTimeFunction(name='sf2', grid=grid, npoint=1, nt=10)

        # Deliberately inject into u1, rather than u1.forward, to create a WAR w/ eqn3
        eqn1 = Eq(u1.forward, u1 + 2.0 - u1.backward)
        eqn2 = sf1.inject(u1, expr=sf1)
        eqn3 = Eq(u2.forward, u2 + 2*u2.backward - u1.dt2)
        eqn4 = sf2.interpolate(u2)

        # Note: opts disabled only because with OpenMP otherwise there might be more
        # `trees` than 6
        op = Operator([eqn1] + eqn2 + [eqn3] + eqn4, opt=('noop', {'openmp': False}))
        trees = retrieve_iteration_tree(op)
        assert len(trees) == 5
        # Single, shared time loop despite the WAR: splitting it would run the
        # injection into `u1[time]` to completion before eqn3 reads
        # `u1[time + 1]`, reversing the very dependence it stems from
        assert trees[0][0].dim is time
        assert all(trees[0][0] is i[0] for i in trees)

        # Now single, shared time loop expected
        eqn2 = sf1.inject(u1.forward, expr=sf1)
        op = Operator([eqn1] + eqn2 + [eqn3] + eqn4, opt=('noop', {'openmp': False}))
        trees = retrieve_iteration_tree(op)
        assert len(trees) == 5
        assert all(trees[0][0] is i[0] for i in trees)

    def test_no_time_fission_reversing_war(self):
        """
        The time loop must not be split to disambiguate iteration directions
        when doing so reverses a WAR carried in time.
        """
        nt = 6
        grid = Grid((3, 3))
        u1 = TimeFunction(name='u1', grid=grid, save=nt + 2, time_order=2)
        u2 = TimeFunction(name='u2', grid=grid, time_order=2)

        # `Inc(u1, ...)` writes the current time slot, which eqn3 reads one
        # step ahead as `u1[time + 1]`
        eqns = [Eq(u1.forward, u1 + 2.0 - u1.backward),
                Inc(u1, 100.0),
                Eq(u2.forward, u2 + 2 * u2.backward - u1.dt2)]

        op = Operator(eqns, opt=('noop', {'openmp': False}))
        assert len({i[0] for i in retrieve_iteration_tree(op)}) == 1

        op.apply(time_m=1, time_M=nt, dt=1.0)

        # Reference: the same equations, in order, one time step at a time
        r1 = np.zeros((nt + 2, 3, 3), dtype=grid.dtype)
        r2 = np.zeros((3, 3, 3), dtype=grid.dtype)
        for t in range(1, nt + 1):
            r1[t + 1] = r1[t] + 2.0 - r1[t - 1]
            r1[t] += 100.0
            tm1, t0, tp1 = (t - 1) % 3, t % 3, (t + 1) % 3
            r2[tp1] = r2[t0] + 2 * r2[tm1] - (r1[t + 1] - 2 * r1[t] + r1[t - 1])

        assert np.allclose(u1.data, r1)
        assert np.allclose(u2.data, r2)

    def test_no_time_fission_backward_recurrence(self):
        """
        Update `u[t]`, step `u.backward`, then read `u.backward`, as in an adjoint
        with a source injection before the stencil and a gradient update after
        it. Computed as if `time` ran Forward, the dependences are both flow and
        anti; the time loop cannot be split (sub-iterators), and the only Cluster
        with carried self-dependences, `u[t-1] = f(u[t], u[t+1])`, requires
        Backward. Hence a single, backward time loop is expected (issue #2780).
        """
        nt = 8
        grid = Grid((4, 4))
        time = grid.time_dim

        u = TimeFunction(name='u', grid=grid, time_order=2)
        f = Function(name='f', grid=grid)

        eqns = [Eq(u, u + 1.0),
                Eq(u.backward, 2*u - u.forward),
                Inc(f, u.backward)]

        op = Operator(eqns, opt=('noop', {'openmp': False}))
        trees = retrieve_iteration_tree(op)
        assert len({i[0] for i in trees}) == 1
        assert trees[0][0].dim is time
        assert trees[0][0].direction is Backward

        op.apply(time_m=1, time_M=nt)

        # Reference: the same equations, in order, one time step at a time
        r = np.zeros((3, 4, 4), dtype=grid.dtype)
        rf = np.zeros((4, 4), dtype=grid.dtype)
        for t in range(nt, 0, -1):
            tm1, t0, tp1 = (t - 1) % 3, t % 3, (t + 1) % 3
            r[t0] += 1.0
            r[tm1] = 2*r[t0] - r[tp1]
            rf += r[tm1]

        assert np.allclose(u.data, r)
        assert np.allclose(f.data, rf)

    def test_no_time_fission_splitting_temporaries(self):
        """
        The time loop must not be split between a sparse function's position
        temporaries and the accesses that use them.
        """
        grid = Grid((11, 11))
        time = grid.time_dim

        u = TimeFunction(name='u', grid=grid, space_order=2, save=Buffer(2))
        v = TimeFunction(name='v', grid=grid, space_order=2, save=Buffer(2))
        sf = SparseTimeFunction(name='sf', grid=grid, npoint=1, nt=10)
        sf.coordinates.data[:] = 0.5

        # `u` is stepped for `n2` steps, then `v` for `n1`, and so on, with the
        # two live time slots handed over at each phase boundary
        n1, n2 = 2, 3
        mod = time % (n1 + n2)
        cv = ConditionalDimension(name='cv', parent=time, condition=Lt(mod, n1))
        cu = ConditionalDimension(name='cu', parent=time, condition=Ge(mod, n1))
        cuv = ConditionalDimension(name='cuv', parent=time, condition=CondEq(mod, 0))
        cvu = ConditionalDimension(name='cvu', parent=time, condition=CondEq(mod, n1))

        eqns = ([Eq(u.forward, u.laplace + u, implicit_dims=cu)] +
                sf.inject(u.forward, expr=sf, implicit_dims=cu) +
                [Eq(v.forward, v, implicit_dims=cuv), Eq(v, u, implicit_dims=cuv)] +
                [Eq(v.forward, v.laplace + v, implicit_dims=cv)] +
                sf.inject(v.forward, expr=sf, implicit_dims=cv) +
                [Eq(u.forward, v.forward, implicit_dims=cvu),
                 Eq(u, v, implicit_dims=cvu)])

        # Would raise if a position temporary were left behind in another loop
        Operator(eqns).cfunction  # noqa B018

    def test_scheduling_with_free_dims(self):
        """Tests loop scheduling in presence of free dimensions."""
        grid = Grid((4, 4))
        time = grid.time_dim
        x, y = grid.dimensions

        u = TimeFunction(name="u", grid=grid)
        f = Function(name="f", grid=grid)

        eq0 = Eq(u.forward, u + 1)
        eq1 = Eq(f, time*2)

        # Note that `eq1` doesn't impose any constraint on the ordering of
        # the `time` Dimension w.r.t. the `grid` Dimensions, as `time` appears
        # as a free Dimension and not within an array access such as [time, x, y]
        op = Operator([eq0, eq1], opt='topofuse')
        trees = retrieve_iteration_tree(op)
        assert len(trees) == 1
        tree = trees[0]
        assert len(tree) == 3
        assert tree[0].dim is time
        assert tree[1].dim is x
        assert tree[2].dim is y

    def test_issue_1897(self):
        grid = Grid(shape=(11, 11, 11))

        v = VectorTimeFunction(name='v', grid=grid, time_order=1, space_order=4)
        tau = TensorTimeFunction(name='tau', grid=grid, time_order=1, space_order=4)

        eqns = [
            Eq(v.forward, div(tau) + v),
            Eq(tau.forward, grad(v.forward) + tau)
        ]

        op = Operator(eqns)

        assert_structure(
            op,
            ['t,x0_blk0,y0_blk0,x,y,z', 't,x1_blk0,y1_blk0,x,y,z'],
            't,x0_blk0,y0_blk0,x,y,z,x1_blk0,y1_blk0,x,y,z'
        )

    def test_barrier_halts_topofuse(self):
        grid = Grid(shape=(4, 4, 4))
        x, y, z = grid.dimensions
        t = grid.stepping_dim
        time = grid.time_dim

        f = Function(name='f', grid=grid)
        tu = TimeFunction(name='tu', grid=grid)
        tv = TimeFunction(name='tv', grid=grid)

        eqns0 = [Eq(tv, 0),
                 Eq(tv[t-1, z, z, z], 1),
                 Eq(tu, f + 1)]

        # No surprises here -- the third equation gets swapped with the second
        # one so as to be fused with the first equation
        op0 = Operator(eqns0, opt=('advanced', {'openmp': True}))
        assert_structure(op0, ['t,x,y,z', 't', 't,z'], 't,x,y,z,z')

        class DummyBarrier(sympy.Function, Barrier):
            pass

        eqns1 = list(eqns0)
        eqns1[1] = Eq(Symbol('dummy'), DummyBarrier(time))

        op1 = Operator(eqns1, opt=('advanced', {'openmp': True}))
        assert_structure(op1, ['t,x,y,z', 't', 't,x,y,z'], 't,x,y,z,x,y,z')

        # Again, but now a swap is performed *before* the barrier so it's legal
        eqns2 = list(eqns0)
        eqns2.append(eqns1[1])

        op2 = Operator(eqns2, opt=('advanced', {'openmp': True}))
        assert_structure(op2, ['t,x,y,z', 't', 't,z'], 't,x,y,z,z')

    @pytest.mark.parametrize('order', [(0, 1, 2), (0, 2, 1), (1, 0, 2)])
    @pytest.mark.parametrize('stencil_on_input', [True, False])
    def test_topofuse_halotouch(self, order, stencil_on_input):
        """Fuse both updates reading p in one time loop, ahead of the f0 consumer."""
        grid = Grid(shape=(16, 16))
        p = TimeFunction(name='p', grid=grid, space_order=2)
        f0, f1, f2 = [Function(name=f'f{i}', grid=grid, space_order=2)
                      for i in range(3)]

        if stencil_on_input:
            independent, dependent = Eq(f2, p.dx), Eq(f1, f0)
        else:
            independent, dependent = Eq(f1, p), Eq(f2, f0.dx)
        eqs = (Eq(f0, p), independent, dependent)
        op = Operator([eqs[i] for i in order])

        first, second = retrieve_iteration_tree(op)
        assert first.dimensions == [grid.time_dim, *grid.dimensions]
        assert second.dimensions == list(grid.dimensions)
        assert {e.write for e in FindNodes(Expression).visit(first.inner)} == \
            {f0, independent.lhs}
        assert [e.write for e in FindNodes(Expression).visit(second.inner)] == \
            [dependent.lhs]

    def test_array_shared_w_topofuse(self):
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        i = Dimension('i')

        a0 = Array(name='a0', dimensions=(x, y), halo=((2, 2), (2, 2)),
                   scope='shared')
        a1 = Array(name='a1', dimensions=(x, y), halo=((2, 2), (2, 2)),
                   scope='shared')
        w = Array(name='w', dimensions=(i,))
        s = Symbol(name='s')

        eqns = [Eq(a1, 1),
                Inc(s, w*a1[x+2, y], implicit_dims=(i, x, y)),
                Eq(a0, 2)]

        # For thread-shared Arrays, WAR dependencies shouldn't prevent topo-fusion
        # opportunities, since they're not really WAR's as classic Lamport
        # theory would tag
        op = Operator(eqns, opt=('advanced', {'openmp': True}))
        assert_structure(op, ['x,y', 'i,x,y'], 'x,y,i,x,y')

    def test_topofuse_w_numeric_dim(self):
        r = Dimension('r')
        i = CustomDimension('i', 0, 3)

        a = Array(name='a', dimensions=(i,))
        b = Array(name='b', dimensions=(r,))
        f = Function(name='f', dimensions=(r, i), shape=(3, 4))
        g = Function(name='g', dimensions=(r, i), shape=(3, 4))

        eqns = [Eq(a[i], r, implicit_dims=(r, i)),
                Eq(f, 1),
                Eq(b[r], 2),
                Eq(g, a[4])]

        op = Operator(eqns)

        assert_structure(op, ['r,i', 'r'], 'r,i')

    def test_topofuse_loop_setup(self):
        """Compute s[x] before opening the y loop shared by a and b."""
        grid = Grid(shape=(8, 8))
        x, y = grid.dimensions
        a, b, f = [Function(name=n, grid=grid) for n in 'abf']
        s, c = [Function(name=n, dimensions=(x,), shape=grid.shape[:1]) for n in 'sc']

        eqs = [Eq(a, f + 1), Eq(s, f[x, 0]), Eq(b, f + s), Eq(c, a[x, 0])]
        op = Operator(eqs, opt=('advanced', {'openmp': False}))
        assert len([i for i in FindNodes(Iteration).visit(op) if i.dim is y]) == 1

    def test_topofuse_preserves_nonadjacent_fission(self):
        """
        A shallower IterationSpace may separate a stencil producer and consumer
        during adjacent scheduling. Topofusion must preserve their fission.
        """
        x, y = dimensions('x y')

        u = Function(name='u_nonadj', dimensions=(x, y), shape=(16, 16),
                     space_order=1)
        v = Function(name='v_nonadj', dimensions=(x, y), shape=(16, 16),
                     space_order=1)
        w = Function(name='w_nonadj', dimensions=(x,), shape=(16,))

        eqns = [Eq(u, 1),
                Eq(w, 2),
                Eq(v, u[x, y - 1] + u[x, y + 1])]

        op = Operator(eqns, opt=('topofuse', {'openmp': False}))

        assert_structure(op, ['x,y', 'x', 'x,y'])

    def test_wait_halts_topofuse(self):
        """
        No reader of a Function is scheduled ahead of a wait on it, e.g. for its
        prefetch to complete, even to fuse with a Cluster with the same guards.
        """
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions

        a, b, f, g = [Function(name=i, grid=grid) for i in 'abfg']
        lock = Lock(name='lock', dimensions=CustomDimension(name='ld', symbolic_size=1))

        exprs = [LoweredEq(i) for i in lower_exprs([Eq(a, 1), Eq(b, f), Eq(g, f)])]
        c0, c1, c2 = [Cluster(i, i.ispace) for i in exprs]

        # `c2` has the same guards as `c0`, so it would be scheduled right after
        # it, ahead of `c1` and its wait on `f`
        guards = {y: Gt(x, 1)}
        c0 = c0.rebuild(guards=guards)
        c1 = c1.rebuild(syncs={y: (WaitLock(lock[0], f),)})
        c2 = c2.rebuild(guards=guards)

        with timed_region('x'):
            clusters = fuse([c0, c1, c2], toposort=True)

        readers = [c for c in clusters if f in c.scope.reads]
        assert readers[0].syncs == c1.syncs

    def test_wait_leaves_scope_untouched(self):
        """
        A wait on a Function orders its readers upon scheduling, but it is not
        an access of the waiting Cluster: e.g., a copy of a prefetched Function
        into shared memory remains a write to shared memory only.
        """
        grid = Grid(shape=(4, 4))

        f = Function(name='f', grid=grid)
        shm = Array(name='shm', dimensions=grid.dimensions, scope='shared')
        lock = Lock(name='lock', dimensions=CustomDimension(name='ld', symbolic_size=1))

        expr, = [LoweredEq(i) for i in lower_exprs([Eq(shm, f)])]
        c = Cluster(expr, expr.ispace)
        c = c.rebuild(syncs={grid.dimensions[1]: (WaitLock(lock[0], f),)})

        assert set(c.scope.writes) == {shm}
        assert c.is_shm_write
        assert f in c.sync_scope.writes

    def test_nonadjacent_constraints_preserve_directions(self):
        """
        Constraints inferred from non-adjacent Clusters must not replace the
        directions inferred while the intervening Clusters were still visible.
        """
        x, y = dimensions('x y')

        u = Function(name='u_direction', dimensions=(x, y), shape=(16, 16),
                     space_order=1)
        p = Function(name='p_direction', dimensions=(x, y), shape=(16, 16),
                     space_order=1)
        q = Function(name='q_direction', dimensions=(x,), shape=(16,),
                     space_order=1)

        eqns = [Eq(u[x, y], 1),
                Eq(q[x], p[x + 1, 0]),
                Eq(u[x, y + 1], 2),
                Eq(p[x, y], 3)]

        op = Operator(eqns, opt=('topofuse', {'openmp': False}))

        assert_structure(op, ['x,y', 'x', 'x,y'], 'x,y,y')

        iterations = FindNodes(Iteration).visit(op)
        assert iterations[0].direction is Backward

    @pytest.mark.parametrize('eqns, expected, exp_trees, exp_iters', [
        (['Eq(u[0, x], 1)',
            'Eq(u[1, x], u[0, x + h_x] + u[0, x - h_x] - 2*u[0, x])'],
            np.array([[1., 1., 1.], [-1., 0., -1.]]),
            ['x', 'x'], 'x,x')
    ])
    def test_2194(self, eqns, expected, exp_trees, exp_iters):
        grid = Grid(shape=(3, ))
        u = TimeFunction(name='u', grid=grid)
        x = grid.dimensions[0]
        h_x = x.spacing  # noqa: F841

        for i, e in enumerate(list(eqns)):
            eqns[i] = eval(e)

        op = Operator(eqns)
        assert_structure(op, exp_trees, exp_iters)

        op.apply()
        assert(np.all(u.data[:] == expected[:]))

    @pytest.mark.parametrize('eqns, expected, exp_trees, exp_iters', [
        (['Eq(u[0, y], 1)', 'Eq(u[1, y], u[0, y + 1])'],
            np.array([[1., 1.], [1., 0.]]),
            ['y', 'y'], 'y,y'),
        (['Eq(u[0, y], 1)', 'Eq(u[1, y], u[0, 2])'],
            np.array([[1., 1.], [0., 0.]]),
            ['y', 'y'], 'y,y'),
        (['Eq(u[0, y], 1)', 'Eq(u[1, y], u[0, 1])'],
            np.array([[1., 1.], [1., 1.]]),
            ['y', 'y'], 'y,y'),
        (['Eq(u[0, y], 1)', 'Eq(u[1, y], u[0, y + 1])'],
            np.array([[1., 1.], [1., 0.]]),
            ['y', 'y'], 'y,y'),
        (['Eq(u[0, 1], 1)', 'Eq(u[x, y], u[0, y])'],
            np.array([[0., 1.], [0., 1.]]),
            ['xy'], 'x,y')
    ])
    def test_2194_v2(self, eqns, expected, exp_trees, exp_iters):
        grid = Grid(shape=(2, 2))
        u = Function(name='u', grid=grid)
        x, y = grid.dimensions

        for i, e in enumerate(list(eqns)):
            eqns[i] = eval(e)

        op = Operator(eqns)
        assert_structure(op, exp_trees, exp_iters)

        op.apply()
        assert(np.all(u.data[:] == expected[:]))

    def test_pseudo_time_dep(self):
        """
        Test that a data dependency through a field is correctly
        ignored when not direction dependent
        """
        grid = Grid((11, 11))
        ct = ConditionalDimension(name='ct', parent=grid.time_dim, factor=2)
        f = TimeFunction(name='f', grid=grid, time_order=1)
        g = Function(name='g', grid=grid)

        eq = [Eq(f.backward, div(f) + 1),
              Eq(g, g + f.symbolic_shape[1], implicit_dims=ct),
              Eq(g, g + 1, implicit_dims=ct)]
        op = Operator(eq)

        assert_structure(op, ['t,x,y', 't', 't,x,y'], 't,x,y,x,y')

    def test_topofuse_weak_keys(self):
        """Different shared-read preferences must not suppress topological sorting."""
        grid = Grid(shape=(4, 4))
        a, b, p, q = [Function(name=n, grid=grid, space_order=0) for n in 'abpq']
        shared = Array(name='shared', dimensions=grid.dimensions, scope='shared')
        r0, r1 = [Symbol(name=n) for n in ('r0', 'r1')]
        equations = [Eq(r0, 2*a), Eq(p, r0*shared),
                     Eq(r1, 3*b), Eq(q, r1*shared)]
        op = Operator(equations, opt=('topofuse', {'openmp': False}))
        writes = [e.expr.lhs for e in FindNodes(Expression).visit(op)]
        assert writes == [r0, r1, p.indexify(), q.indexify()]


class TestInternals:

    def test_indirection(self):
        nt = 10
        grid = Grid(shape=(4, 4))
        time = grid.time_dim
        x, y = grid.dimensions

        f = TimeFunction(name='f', grid=grid, save=nt)
        g = TimeFunction(name='g', grid=grid)

        idx = time + 1
        s = Indirection(name='ofs0', mapped=idx)

        eqns = [
            Eq(s, idx),
            Eq(f[s, x, y], g + 3.)
        ]

        op = Operator(eqns)

        assert op._dspace[time].lower == 0
        assert op._dspace[time].upper == 1
        assert op.arguments()['time_M'] == nt - 2

        op()

        assert np.all(f.data[0] == 0.)
        assert np.all(f.data[i] == 3. for i in range(1, 10))


class TestEstimateMemory:
    """Tests for the Operator.estimate_memory() utility"""

    _array_temp = "r0L0(" if "CXX" in configuration['language'] else "r0["

    def parse_output(self, summary, check, arrays=0):
        device = isinstance(configuration['platform'], Device)
        expected = ((check, check + arrays) if device else (check + arrays, 0))
        assert (summary['host'], summary['device']) == expected

    def sum_sizes(self, funcs):
        return sum(func.size_allocated*np.dtype(func.dtype).itemsize
                   for func in funcs)

    @pytest.mark.parametrize('shape', [(11,), (101, 101), (101, 101, 101)])
    @pytest.mark.parametrize('dtype', [np.int8, np.int16, np.float32,
                                       np.float32, np.complex64])
    @pytest.mark.parametrize('so', [0, 2, 4, 6])
    def test_basic_usage(self, caplog, shape, dtype, so):
        grid = Grid(shape=shape)
        f = Function(name='f', grid=grid, space_order=so, dtype=dtype)
        with switchconfig(log_level='DEBUG'), caplog.at_level(logging.DEBUG):
            op = Operator(Eq(f, 1))

            summary = op.estimate_memory()
            # Check that no allocation occurs as estimate_memory should avoid data touch
            assert "Allocating" not in caplog.text

            # Check output of estimate_memory
            host = reduce(mul, f.shape_allocated)*np.dtype(f.dtype).itemsize
            self.parse_output(summary, host)

    def test_multiple_objects(self, caplog):
        grid = Grid(shape=(101, 101))

        f = Function(name='f', grid=grid, space_order=2, dtype=np.float32)
        g = Function(name='g', grid=grid, space_order=4, dtype=np.float64)
        with switchconfig(log_level='DEBUG'), caplog.at_level(logging.DEBUG):
            op = Operator([Eq(f, 1), Eq(g, 1)])
            summary = op.estimate_memory()
            assert "Allocating" not in caplog.text

            check = self.sum_sizes((f, g))
            self.parse_output(summary, check)

    @pytest.mark.parametrize('time', [True, False])
    def test_sparse(self, caplog, time):
        grid = Grid(shape=(101, 101))
        f = Function(name='f', grid=grid, space_order=2)
        if time:
            src = SparseTimeFunction(name='src', grid=grid, npoint=1000, nt=10)
        else:
            src = SparseFunction(name='src', grid=grid, npoint=1000)
        src_term = src.inject(field=f, expr=src)

        with switchconfig(log_level='DEBUG'), caplog.at_level(logging.DEBUG):
            op = Operator(src_term)
            summary = op.estimate_memory()
            assert "Allocating" not in caplog.text

            # Coord-based sparse functions ship precomputed gridpoints/coeffs
            # tables as operator inputs (built on the host from `coordinates`).
            tables = (src.interpolator._gridpoints(),) + \
                src.interpolator._coeffs()
            check = self.sum_sizes((f, src, *tables))
            self.parse_output(summary, check)

    @pytest.mark.parametrize('save', [None, Buffer(3), 10])
    def test_timefunction(self, caplog, save):
        grid = Grid(shape=(101, 101))
        f = Function(name='f', grid=grid, space_order=2, save=save)

        with switchconfig(log_level='DEBUG'), caplog.at_level(logging.DEBUG):
            op = Operator(Eq(f, 1))
            summary = op.estimate_memory()
            assert "Allocating" not in caplog.text
            check = reduce(mul, f.shape_allocated)*np.dtype(f.dtype).itemsize
            self.parse_output(summary, check)

    def test_mashup(self, caplog):
        grid = Grid(shape=(101, 101))
        f = Function(name='f', grid=grid, space_order=4)
        g = TimeFunction(name='g', grid=grid, space_order=4)

        src0 = SparseFunction(name='src0', grid=grid, npoint=100)
        src1 = SparseFunction(name='src1', grid=grid, npoint=100)

        eq0 = Eq(f, 1)
        eq1 = Eq(g, 1)

        src_term0 = src0.inject(field=f, expr=src0)
        src_term1 = src1.inject(field=f, expr=src1)

        with switchconfig(log_level='DEBUG'), caplog.at_level(logging.DEBUG):
            op = Operator([eq0, eq1] + src_term0 + src_term1)
            summary = op.estimate_memory()
            assert "Allocating" not in caplog.text

            tables = ((src0.interpolator._gridpoints(),) +
                      src0.interpolator._coeffs() +
                      (src1.interpolator._gridpoints(),) +
                      src1.interpolator._coeffs())
            check = self.sum_sizes((f, g, src0, src1, *tables))
            self.parse_output(summary, check)

    @pytest.mark.parametrize('override', [True, False])
    def test_temp_array(self, caplog, override):
        """Check that temporary arrays will be factored into the memory calculation"""
        grid = Grid(shape=(101, 101))
        f = TimeFunction(name='f', grid=grid, space_order=2)
        g = TimeFunction(name='g', grid=grid, space_order=2)
        a = Function(name='a', grid=grid, space_order=2)

        if override:
            grid0 = Grid(shape=(51, 51))
            f0 = TimeFunction(name='f0', grid=grid0, space_order=2)
            g0 = TimeFunction(name='g0', grid=grid0, space_order=2)
            a0 = Function(name='a0', grid=grid0, space_order=2)
            funcs = (f0, g0, a0)
            kwargs = {'f': f0, 'g': g0, 'a': a0}

            # Fake array allocated in Python land so that shape_allocated can be used
            b = Function(name='b', grid=grid0, space_order=0)
        else:
            funcs = (f, g, a)
            kwargs = {}
            b = Function(name='b', grid=grid, space_order=0)

        # Reuse an expensive function to encourage generation of an array temp
        eq0 = Eq(f.forward, g + sin(a).dx)
        eq1 = Eq(g.forward, f + sin(a).dx)

        # Ensure the same behavior (and thus honours legacy) irrespective of the
        # Operator.CIRE_MINMEM value
        opt = ('advanced', {'cire-minmem': True})

        with switchconfig(log_level='DEBUG'), caplog.at_level(logging.DEBUG):
            op = Operator([eq0, eq1], opt=opt)

            # Regression to ensure this test functions as intended
            # Ensure an array temporary is created
            assert self._array_temp in str(op.ccode)

            summary = op.estimate_memory(**kwargs)
            assert "Allocating" not in caplog.text

            check = self.sum_sizes(funcs)

            # Factor in the temp array
            # Note: temp array size is incremented by one in the x dimension
            # due to derivative.
            array_check = (b.shape_allocated[0]+1)*b.shape_allocated[1]
            array_check *= np.dtype(b.dtype).itemsize
            self.parse_output(summary, check, arrays=array_check)

    def test_overrides(self, caplog):
        def setup(size, npoint, nt, counter):
            grid = Grid(shape=(size, size))
            # Original fields
            f = Function(name=f'f{counter}', grid=grid, space_order=4)
            tf = TimeFunction(name=f'tf{counter}', grid=grid, space_order=4)
            s = SparseFunction(name=f's{counter}', grid=grid, npoint=npoint)
            st = SparseTimeFunction(name=f'st{counter}', grid=grid, npoint=npoint, nt=nt)

            return f, tf, s, st

        # Original fields
        f0, tf0, s0, st0 = setup(101, 100, 10, 0)
        # Replacement fields with bigger grid, etc
        f1, tf1, s1, st1 = setup(201, 200, 20, 1)
        # Replacement fields with smaller grid, etc
        f2, tf2, s2, st2 = setup(51, 50, 5, 2)

        eq0 = Eq(f0, 1)
        eq1 = Eq(tf0, 1)
        s0_term = s0.inject(field=f0, expr=s0)
        st0_term = st0.inject(field=tf0, expr=st0)

        with switchconfig(log_level='DEBUG'), caplog.at_level(logging.DEBUG):
            op = Operator([eq0, eq1] + s0_term + st0_term)

            # Interpolator-owned tables are baked in from the *original*
            # sparse functions and don't get re-sized by overrides.
            tables = ((s0.interpolator._gridpoints(),) +
                      s0.interpolator._coeffs() +
                      (st0.interpolator._gridpoints(),) +
                      st0.interpolator._coeffs())

            # Apply overrides for the check
            summary0 = op.estimate_memory(f0=f1, tf0=tf1, s0=s1, st0=st1)

            check0 = self.sum_sizes((f1, tf1, s1, st1, *tables))
            self.parse_output(summary0, check0)

            # Check with a second set of overrides
            summary1 = op.estimate_memory(f0=f2, tf0=tf2, s0=s2, st0=st2)
            assert "Allocating" not in caplog.text

            check1 = self.sum_sizes((f2, tf2, s2, st2, *tables))
            self.parse_output(summary1, check1)

    def test_device(self, caplog):
        # Note: this uses switchconfig and runs on all backends to reflect expected
        # usage: users are likely to run the estimate on the orchestration node which
        # may not have the intended hardware, before using this output to determine which
        # nodes to farm jobs out to.
        grid = Grid(shape=(101, 101))

        f = Function(name='f', grid=grid, space_order=2)

        # Compiler is never invoked, so this is fine
        config = {'log_level': 'DEBUG', 'language': 'openacc',
                  'platform': 'nvidiaX'}
        with switchconfig(**config), caplog.at_level(logging.DEBUG):
            op = Operator(Eq(f, 1))

            summary = op.estimate_memory()
            assert "Allocating" not in caplog.text

            check = reduce(mul, f.shape_allocated)*np.dtype(f.dtype).itemsize

            # Matching memory allocated both on host and device for memmap
            self.parse_output(summary, check)

    def test_to_json(self):
        grid = Grid(shape=(101, 101))
        f = Function(name='f', grid=grid, space_order=2)
        op = Operator(Eq(f, 1))
        summary = op.estimate_memory()

        summary.to_json("memory_estimate_output.json")

        with open("memory_estimate_output.json") as infile:
            json_object = json.load(infile)

            assert json_object['name'] == summary.name
            assert json_object['host'] == summary['host']
            assert json_object['device'] == summary['device']

        # Clean up
        os.remove("memory_estimate_output.json")
