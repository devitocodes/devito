import pickle
import re

import numpy as np
import pytest
from sympy import Or

from devito import (
    Buffer, CondEq, ConditionalDimension, Constant, Eq, Function, Grid, Inc, Operator,
    PrecomputedSparseFunction, SpaceDimension, SparseFunction, SubDomain, SubGrid,
    TimeFunction, switchconfig
)
from devito.ir.iet import Conditional, Expression, FindNodes, FindSymbols, Iteration
from devito.mpi import MPI
from devito.symbolics import retrieve_indexed
from devito.tools import as_tuple
from devito.types.dimension import SubsamplingOffset


def iteration(op, name):
    """The Iteration over the Dimension named `name` in `op`."""
    for i in FindNodes(Iteration).visit(op):
        if i.dim.name == name:
            return i
    raise KeyError(name)


def subsampled(shape, factor, ndim=2):
    """
    A grid, a Function `f` over it, a Function `g` subsampled by `factor` along
    the leading Dimension, and the ConditionalDimension tying them together.
    """
    grid = Grid(shape=shape[:ndim])
    dims = grid.dimensions
    cd = ConditionalDimension(name='xs', parent=dims[0], factor=factor)

    f = Function(name='f', grid=grid)
    gshape = ((shape[0] + factor - 1)//factor,) + tuple(shape[1:ndim])
    g = Function(name='g', shape=gshape, dimensions=(cd,) + dims[1:],
                 grid=grid, space_order=0)

    return grid, f, g, cd


class TestStridedCodegen:

    """
    Subsampling iterates the subsampled Dimension directly, with unit stride,
    rescaling parent accesses -- rather than striding the parent's loop. A
    non-unitary increment would escape the Lamport-style dependence analysis
    the compiler relies on.
    """

    def test_codegen(self):
        _, f, g, cd = subsampled((11, 11), 2)
        op = Operator(Eq(g, f))

        # No guard...
        assert not FindNodes(Conditional).visit(op)
        # ...instead the loop is over `cd` itself, with unit stride
        assert iteration(op, cd.name).limits[2] == 1
        with pytest.raises(KeyError):
            iteration(op, 'x')

    @pytest.mark.parametrize('factor', [2, 3, 4, 5])
    def test_parent_access_rescaled(self, factor):
        """
        Parent accesses become `cd*factor`; the subgrid access stays `cd`.

        Asserted on the expressions rather than the emitted C, which renders
        accesses as `gL0(xs, y)` macros when linearization is on.
        """
        _, f, g, cd = subsampled((16, 8), factor)
        op = Operator(Eq(g, f))

        # Pick the Expression writing `g`; linearization adds Size/Stride
        # setup Expressions alongside it
        expr, = [i.expr for i in FindNodes(Expression).visit(op)
                 if i.write is g]

        # The subgrid Function is indexed by `cd` itself...
        lhs, = retrieve_indexed(expr.lhs)
        assert lhs.indices[0] == cd
        # ...while the parent read is rescaled to `cd*factor`
        rhs, = retrieve_indexed(expr.rhs)
        assert rhs.indices[0].has(cd.symbolic_factor)

        assert iteration(op, cd.name).limits[2] == 1   # no strided loop
        assert not FindNodes(Conditional).visit(op)

    def test_unit_stride_everywhere(self):
        """Every Iteration keeps a unit increment, so DDA stays applicable."""
        grid = Grid(shape=(12, 12))
        sub = SubGrid(grid, factor=(3, 2))
        u = Function(name='u', grid=grid)
        f = Function(name='f', grid=sub, space_order=0)

        op = Operator(Eq(f, u))

        for i in FindNodes(Iteration).visit(op):
            assert i.limits[2] == 1

    def test_innermost_strided(self):
        """
        The innermost Dimension is strided too. The alternative is a guard
        *inside* the SIMD loop -- a predicated store on every iteration --
        which is worse than striding on both instruction count and branching.
        """
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions
        ys = ConditionalDimension(name='ys', parent=y, factor=3)
        u = Function(name='u', grid=grid)
        usub = Function(name='usub', grid=grid, dimensions=(x, ys),
                        shape=(12, 4), space_order=0)

        op = Operator(Eq(usub, u))

        assert iteration(op, ys.name).limits[2] == 1
        assert f'{ys.name}*{ys.symbolic_factor.name}' in str(op.ccode)
        assert not FindNodes(Conditional).visit(op)

    def test_innermost_numerics(self):
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions
        ys = ConditionalDimension(name='ys', parent=y, factor=3)
        u = Function(name='u', grid=grid)
        usub = Function(name='usub', grid=grid, dimensions=(x, ys),
                        shape=(12, 4), space_order=0)
        data = np.arange(144, dtype=u.dtype).reshape(12, 12)
        u.data[:] = data

        Operator(Eq(usub, u)).apply()

        assert np.array_equal(usub.data, data[:, ::3])

    def test_multiple_dimensions_strided(self):
        """Each subsampled Dimension gets its own independent stride."""
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions
        xs = ConditionalDimension(name='xs', parent=x, factor=3)
        ys = ConditionalDimension(name='ys', parent=y, factor=2)
        u = Function(name='u', grid=grid)
        usub = Function(name='usub', grid=grid, dimensions=(xs, ys),
                        shape=(4, 6), space_order=0)

        op = Operator(Eq(usub, u))

        assert not FindNodes(Conditional).visit(op)
        for d in (xs, ys):
            assert iteration(op, d.name).limits[2] == 1
            assert f'{d.name}*{d.symbolic_factor.name}' in str(op.ccode)

    def test_multiple_dimensions_numerics(self):
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions
        xs = ConditionalDimension(name='xs', parent=x, factor=3)
        ys = ConditionalDimension(name='ys', parent=y, factor=2)
        u = Function(name='u', grid=grid)
        usub = Function(name='usub', grid=grid, dimensions=(xs, ys),
                        shape=(4, 6), space_order=0)
        data = np.arange(144, dtype=u.dtype).reshape(12, 12)
        u.data[:] = data

        Operator(Eq(usub, u)).apply()

        assert np.array_equal(usub.data, data[::3, ::2])

    def test_properties_inherited(self):
        """
        The subsampled Dimension must inherit the parent's computational
        properties: it covers the same points, just in subsampled coordinates.
        Losing them costs the loop its PARALLEL/VECTORIZED status, and with it
        all of its OpenMP.
        """
        grid = Grid(shape=(32, 32))
        x, y = grid.dimensions
        sub = SubGrid(grid, factor=2)
        u = Function(name='u', grid=grid)
        f = Function(name='f', grid=sub, space_order=0)

        # What the same copy gets on the parent Grid...
        v = Function(name='v', grid=grid)
        ref = Operator(Eq(v, u))
        expected = {i.dim.name: i.properties
                    for i in FindNodes(Iteration).visit(ref)}

        # ...the subsampled version must get too
        op = Operator(Eq(f, u))
        for i in FindNodes(Iteration).visit(op):
            parent = i.dim.parent if i.dim.is_Conditional else i.dim
            assert i.properties == expected[parent.name], i.dim.name

    @switchconfig(language='openmp')
    def test_openmp_emitted(self):
        """The subsampled loop nest is still parallelized and vectorized."""
        grid = Grid(shape=(32, 32))
        sub = SubGrid(grid, factor=2)
        u = Function(name='u', grid=grid)
        f = Function(name='f', grid=sub, space_order=0)

        ccode = str(Operator(Eq(f, u)).ccode)

        assert '#pragma omp for' in ccode
        assert '#pragma omp simd' in ccode

    def test_bounds_are_subsampled(self):
        """
        The loop runs over the subsampled Dimension's own runtime bounds,
        which `ConditionalDimension._arg_values` already derives as
        `ceil(x_m/factor) .. ceil(x_M/factor)`. No anchoring is needed.
        """
        _, f, g, cd = subsampled((12, 12), 3)
        op = Operator(Eq(g, f))

        assert iteration(op, cd.name).limits[0] == cd.symbolic_min
        args = op.arguments()
        assert args[cd.min_name] == 0
        assert args[cd.max_name] == 3


class TestNumerics:

    """Results must match an independent reference."""

    def test_or_relation_stays_fused(self):
        """
        Two `Or`-related guards writing overlapping slots of the same Function
        must stay in one loop. Splitting them into separate loops reorders the
        writes: `f[ci]` and `f[ci+1]` alias, so the second loop would overwrite
        what the first produced instead of interleaving per iteration.

        Injectivity says distinct iterations map to distinct indices, so only
        the *same* iteration can reach the same location. It does not say two
        different offsets off that Dimension cannot collide, which is why the
        exemption is keyed on a zero distance.
        """
        size, factor = 18, 4
        i = SpaceDimension(name='i')
        grid = Grid(shape=(size,), dimensions=(i,))

        ci = ConditionalDimension(name='ci', parent=i, factor=factor,
                                  relation=Or)
        cend = ConditionalDimension(name='cend', parent=i,
                                    condition=CondEq(i, size - 1), relation=Or)

        g = Function(name='g', grid=grid, shape=(size,), dimensions=(i,))
        f = Function(name='f', grid=grid, shape=(size//factor + 2,),
                     dimensions=(ci,))

        op = Operator([Eq(g, i), Eq(f, g),
                       Eq(f[ci + 1], g, implicit_dims=cend)])
        op.apply()

        # One loop, not one per guard
        assert len(FindNodes(Iteration).visit(op)) == 1

        assert np.array_equal(g.data, np.arange(size, dtype=g.dtype))
        for j in range(size//factor + 1):
            assert f.data[j] == g.data[j*factor]
        assert f.data[-1] == g.data[-1]

    @pytest.mark.parametrize('shape,factor,ndim', [
        ((12,), 2, 1), ((12,), 3, 1), ((13,), 4, 1),
        ((12, 12), 2, 2), ((12, 12), 3, 2), ((11, 9), 4, 2),
        ((9, 9, 9), 3, 3),
    ])
    def test_against_numpy(self, shape, factor, ndim):
        _, f, g, _ = subsampled(shape, factor, ndim=ndim)
        data = np.arange(f.data.size, dtype=f.dtype).reshape(f.data.shape)
        f.data[:] = data
        Operator(Eq(g, f)).apply()

        assert np.array_equal(g.data, data[::factor])

    @pytest.mark.parametrize('x_m,x_M', [
        (0, 11), (1, 11), (2, 11), (3, 11), (0, 9), (4, 10),
    ])
    def test_anchoring(self, x_m, x_M):
        """
        Exactly the points of `[x_m, x_M]` that lie on the subsampling grid
        must be written; `x_m` need not be a multiple of `factor`.
        """
        factor = 3
        _, f, g, _ = subsampled((12, 12), factor)
        f.data[:] = 1.
        g.data[:] = -1.
        Operator(Eq(g, f)).apply(x_m=x_m, x_M=x_M)

        # The loop runs over the subsampled Dimension's own bounds,
        # `ceil(x_m/factor) .. floor(x_M/factor)`
        written = set(range(-(-x_m//factor), x_M//factor + 1))
        for i in range(g.data.shape[0]):
            expected = 1. if i in written else -1.
            assert np.all(g.data[i] == expected), (i, x_m, x_M)

    @pytest.mark.parametrize('x_M,expected', [
        (8, 2), (9, 3), (10, 3), (11, 3),
    ])
    def test_max_bound_floors(self, x_M, expected):
        """
        The subsampled max is `floor(x_M/factor)`, the last subsampled point at
        or before `x_M` -- not `ceil`, which would run one point past the end
        of the Function and corrupt the heap.
        """
        _, f, g, cd = subsampled((12, 12), 3)
        op = Operator(Eq(g, f))

        args = op.arguments(x_M=x_M)

        assert args[cd.max_name] == expected
        assert args[cd.max_name] < g.shape[0]

    def test_constant_factor(self):
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions
        factor = Constant(name='factor', dtype=np.int32, value=3)
        cd = ConditionalDimension(name='xs', parent=x, factor=factor)
        f = Function(name='f', grid=grid)
        g = Function(name='g', shape=(4, 12), dimensions=(cd, y), grid=grid,
                     space_order=0)
        data = np.arange(144, dtype=f.dtype).reshape(12, 12)
        f.data[:] = data
        Operator(Eq(g, f)).apply(factor=3)

        assert np.array_equal(g.data, data[::3])

    def test_bounds_from_user_values(self):
        """The bounds follow the parent's, also when only given as keywords."""
        grid = Grid(shape=(5, 5))
        ct = ConditionalDimension(name='ct', parent=grid.time_dim, factor=2)

        vals = ct._arg_values(None, time_m=4, time_M=7)

        assert vals[ct.min_name] == 2
        assert vals[ct.max_name] == 3

    def test_time_subsampling(self):
        """
        Time is SEQUENTIAL, so this keeps its guard -- but must still save the
        right slices.
        """
        nt, factor = 9, 4
        grid = Grid(shape=(5, 5))
        ts = ConditionalDimension(name='ts', parent=grid.time_dim,
                                  factor=factor)
        u = TimeFunction(name='u', grid=grid)
        usave = TimeFunction(name='usave', grid=grid, time_dim=ts,
                             save=(nt + factor - 1)//factor)

        Operator([Eq(u.forward, u + 1.), Eq(usave, u)]).apply(time_M=nt-2)

        # Time keeps its guard even where it is parallel
        op = Operator(Eq(usave, 1.))
        assert FindNodes(Conditional).visit(op)
        assert all(i.dim is not ts for i in FindNodes(Iteration).visit(op))

        # time runs 0..nt-2, so only the slots whose time index is reached
        # are written; `u` holds the step count at that point
        nwritten = (nt - 2)//factor + 1
        for i in range(nwritten):
            assert np.allclose(usave.data[i], i*factor)


class TestEquivalence:

    """The strided loop must visit exactly the guard's point set."""

    @pytest.mark.parametrize('factor', [1, 2, 3, 4, 5, 6])
    def test_point_set_identical(self, factor):
        """
        Exhaustive check of the rewrite's arithmetic: iterating
        `range(anchor, x_M + 1, factor)` with
        `anchor = x_m + (factor - x_m%factor)%factor` enumerates exactly the
        points of `[x_m, x_M]` that satisfy `x%factor == 0`.
        """
        for x_m in range(0, 14):
            for x_M in range(x_m, 20):
                guarded = [x for x in range(x_m, x_M + 1) if x % factor == 0]
                anchor = x_m + (factor - x_m % factor) % factor
                strided = list(range(anchor, x_M + 1, factor))

                assert guarded == strided, (factor, x_m, x_M)


class TestLegality:

    """Cases that must keep the pointwise guard."""

    def test_mixed_guarded_and_unguarded(self):
        """
        An unguarded expression sharing the loop nest must keep running at
        every point, so the guard cannot become a stride.
        """
        grid = Grid(shape=(12,))
        x, = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=4)
        f = Function(name='f', grid=grid)
        g = Function(name='g', shape=(3,), dimensions=(cd,), grid=grid,
                     space_order=0)

        op = Operator([Eq(f, 1), Eq(g, f)])

        assert len(FindNodes(Conditional).visit(op)) == 1
        assert iteration(op, 'x').limits[2] == 1

    def test_mixed_guards_reach_one_callback(self):
        """
        The guarded and unguarded Clusters must be handed to the pass
        *together*, as one group: that is what lets it see the nest is shared
        and refuse the rewrite. Grouping by guard instead would hide the
        unguarded Cluster and silently drop the guard.
        """
        import importlib

        module = importlib.import_module('devito.passes.clusters.subsampling')
        subsampling_queue = vars(module)['Subsampling']

        seen = []
        original = subsampling_queue.callback

        def callback(self, clusters, prefix):
            if prefix:
                d = prefix[-1].dim
                seen.append({type(c.guards.get(d)).__name__ for c in clusters})
            return original(self, clusters, prefix)

        grid = Grid(shape=(12,))
        x, = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=4)
        f = Function(name='f', grid=grid)
        g = Function(name='g', shape=(3,), dimensions=(cd,), grid=grid,
                     space_order=0)

        subsampling_queue.callback = callback
        try:
            Operator([Eq(f, 1), Eq(g, f)])
        finally:
            subsampling_queue.callback = original

        assert {'BooleanTrue', 'GuardFactorEq'} in seen

    def test_mixed_numerics(self):
        grid = Grid(shape=(12,))
        x, = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=4)
        f = Function(name='f', grid=grid)
        g = Function(name='g', shape=(3,), dimensions=(cd,), grid=grid,
                     space_order=0)
        g.data[:] = -1

        Operator([Eq(f, x), Eq(g, f)]).apply()

        assert np.array_equal(f.data, np.arange(12))
        assert np.array_equal(g.data, np.arange(12)[::4])

    def test_non_affine_access(self):
        """
        An indirectly indexed read is not affine in the subsampled Dimension,
        so the points the stride would skip cannot be shown to be unneeded.
        """
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=3)
        idx = Function(name='idx', grid=grid, dtype=np.int32)
        u = Function(name='u', grid=grid)
        g = Function(name='g', shape=(4, 12), dimensions=(cd, y), grid=grid,
                     space_order=0)

        op = Operator(Eq(g, u[idx[x, y], y]))

        assert iteration(op, 'x').limits[2] == 1
        assert FindNodes(Conditional).visit(op)

    def test_user_condition(self):
        """A `condition=` must still be evaluated pointwise."""
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions
        f = Function(name='f', grid=grid)
        cd = ConditionalDimension(name='xs', parent=x, factor=3,
                                  condition=CondEq(x % 2, 0))
        g = Function(name='g', shape=(4, 12), dimensions=(cd, y), grid=grid,
                     space_order=0)

        f.data[:] = 1.
        op = Operator(Eq(g, f))
        op.apply()

        assert FindNodes(Conditional).visit(op)
        assert iteration(op, 'x').limits[2] == 1

    def test_or_relation(self):
        """
        A factor guard `Or`-ed with another condition fires on more points
        than the subsampling grid, so it cannot become a stride.
        """
        grid = Grid(shape=(10, 10))
        x, y = grid.dimensions
        c_even = ConditionalDimension(name='ceven', parent=x, factor=2,
                                      relation=Or)
        c_edge = ConditionalDimension(name='cedge', parent=x,
                                      condition=CondEq(x, x.symbolic_max),
                                      relation=Or)
        f = Function(name='f', grid=grid, dimensions=(c_even, y),
                     shape=(5, 10), space_order=0)

        op = Operator(Eq(f, 1, implicit_dims=c_edge))

        assert FindNodes(Conditional).visit(op)
        assert iteration(op, 'x').limits[2] == 1

    def test_uniformly_guarded_sequential(self):
        """
        The case that isolates the parallelism gate: the subsampled Dimension
        `x` is *uniformly* guarded (so the shared-nest check does not apply)
        and is *not* innermost (so the SIMD check does not apply), but it
        carries a flow dependence and is therefore SEQUENTIAL. Only the
        parallelism gate can reject it; striding here would skip the
        iterations that feed the retained ones.
        """
        grid = Grid(shape=(12, 12))
        x, y = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=3)
        f = Function(name='f', grid=grid)
        g = Function(name='g', shape=(4, 12), dimensions=(cd, y), grid=grid,
                     space_order=0)

        op = Operator(Eq(g, g.subs(cd, cd-1) + f))

        assert iteration(op, 'x').limits[2] == 1
        assert FindNodes(Conditional).visit(op)

    def test_sequential_dimension(self):
        """
        A dependence carried along the subsampled Dimension forbids skipping
        points: the discarded iterations feed the retained ones.
        """
        grid = Grid(shape=(12,))
        x, = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=3)
        f = Function(name='f', grid=grid)
        g = Function(name='g', shape=(4,), dimensions=(cd,), grid=grid,
                     space_order=0)

        # `f[x] = f[x-1] + 1` carries a flow dependence along `x`
        op = Operator([Eq(f, f.subs(x, x-1) + 1), Eq(g, f)])
        op.apply()

        assert iteration(op, 'x').limits[2] == 1
        assert np.array_equal(g.data, f.data[::3])


class TestInteractions:

    def test_with_blocking(self):
        """Striding comes first, so blocking tiles the subsampled Dimension."""
        grid = Grid(shape=(32, 32))
        x, y = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=4)
        u = Function(name='u', grid=grid, space_order=4)
        g = Function(name='g', shape=(8, 32), dimensions=(cd, y), grid=grid,
                     space_order=0)
        u.data[:] = np.arange(32*32).reshape(32, 32).astype(u.dtype)

        eq = Eq(g, u.dx2 + u.dy2)
        Operator(eq, opt='noop').apply()
        expected = np.array(g.data)
        g.data[:] = 0.

        op = Operator(eq, opt=('advanced', {'blockrelax': True}))
        op.apply()

        assert not FindNodes(Conditional).visit(op)
        assert any(i.dim.is_Block and i.dim.parent is cd
                   for i in FindNodes(Iteration).visit(op))
        # `h^-2*eps*u` of float32 roundoff, as the two builds reorder flops
        assert np.allclose(g.data, expected, atol=0.5)

    @switchconfig(language='openmp')
    def test_with_openmp(self):
        _, f, g, _ = subsampled((16, 16), 2)
        data = np.arange(256, dtype=f.dtype).reshape(16, 16)
        f.data[:] = data
        Operator(Eq(g, f)).apply()

        assert np.array_equal(g.data, data[::2])


class Middle(SubDomain):

    name = 'middle'

    def define(self, dimensions):
        # Thicknesses deliberately not multiples of the SubGrid factors
        return {d: ('middle', 2, 3) for d in dimensions}


def middle_of(data):
    """`data` zeroed outside the `Middle` SubDomain."""
    ret = np.zeros_like(data)
    ret[2:-3, 2:-3] = data[2:-3, 2:-3]
    return ret


class TestSubGrid:

    """The `SubGrid` API."""

    def test_derived_properties(self):
        grid = Grid(shape=(9, 9), extent=(8., 8.))
        sub = SubGrid(grid, factor=2)

        assert sub.parent is grid
        assert sub.factor == (2, 2)
        assert sub.shape == (5, 5)
        assert all(d.is_Conditional for d in sub.dimensions)
        assert all(d.parent is p
                   for d, p in zip(sub.dimensions, grid.dimensions, strict=True))

    def test_spacing_scaled(self):
        """Physical spacing is `factor` times the parent's; extent is kept."""
        grid = Grid(shape=(9, 9), extent=(8., 8.))
        sub = SubGrid(grid, factor=2)

        assert np.allclose(sub.spacing, [2*s for s in grid.spacing])
        assert np.allclose(sub.extent, grid.extent)
        assert np.allclose(sub.origin, grid.origin)

    def test_rebuild_onto_subgrid(self):
        """Rebuilding a Function onto another Grid moves it onto its Dimensions."""
        grid = Grid(shape=(9, 9))
        sub = SubGrid(grid, factor=2)

        f = Function(name='f', grid=grid, space_order=2)
        g = f._rebuild(grid=sub)
        assert g.dimensions == sub.dimensions
        assert g.shape == (5, 5)

        h = g._rebuild(grid=grid)
        assert h.dimensions == grid.dimensions
        assert h.shape == (9, 9)

        u = TimeFunction(name='u', grid=grid, save=3)
        v = u._rebuild(grid=sub)
        assert v.dimensions == (grid.time_dim, *sub.dimensions)
        assert v.shape == (3, 5, 5)

    def test_function_needs_no_shape(self):
        """`Function(grid=sub)` derives both dimensions and shape."""
        grid = Grid(shape=(9, 9))
        sub = SubGrid(grid, factor=2)

        f = Function(name='f', grid=sub, space_order=0)

        assert f.dimensions == sub.dimensions
        assert f.shape == (5, 5)

    @pytest.mark.parametrize('shape,factor,expected', [
        ((9, 9), 2, (5, 5)),
        ((9, 9), (2, 1), (5, 9)),
        ((10,), 3, (4,)),
        ((10,), 5, (2,)),
        ((8, 8, 8), (2, 4, 1), (4, 2, 8)),
    ])
    def test_shape_derivation(self, shape, factor, expected):
        sub = SubGrid(Grid(shape=shape), factor=factor)

        assert sub.shape == expected

    @pytest.mark.parametrize('factor', [2, 3, (2, 1), (1, 3), (3, 2)])
    def test_copy_from_parent(self, factor):
        """Writing a SubGrid Function from a parent Function is a strided copy."""
        grid = Grid(shape=(12, 12))
        sub = SubGrid(grid, factor=factor)

        u = Function(name='u', grid=grid)
        f = Function(name='f', grid=sub, space_order=0)
        data = np.arange(144, dtype=u.dtype).reshape(12, 12)
        u.data[:] = data

        Operator(Eq(f, u)).apply()

        fx, fy = sub.factor
        assert np.array_equal(f.data, data[::fx, ::fy])

    @pytest.mark.parametrize('factor', [2, 3, (2, 1), (3, 2)])
    def test_copy_on_subdomain(self, factor):
        """Within a SubDomain, only the SubGrid points inside it are written."""
        grid = Grid(shape=(12, 12))
        sub = SubGrid(grid, factor=factor)

        u = Function(name='u', grid=grid)
        f = Function(name='f', grid=sub, space_order=0)
        data = np.arange(1, 145, dtype=u.dtype).reshape(12, 12)
        u.data[:] = data

        Operator(Eq(f, u, subdomain=Middle(grid=grid))).apply()

        fx, fy = sub.factor
        assert np.array_equal(f.data, middle_of(data)[::fx, ::fy])

    def test_copy_is_strided(self):
        """
        No guard is emitted, every loop keeps a unit stride, and the Operator
        runs to the right answer.
        """
        grid = Grid(shape=(12, 12))
        sub = SubGrid(grid, factor=3)

        u = Function(name='u', grid=grid)
        f = Function(name='f', grid=sub, space_order=0)
        data = np.arange(144, dtype=u.dtype).reshape(12, 12)
        u.data[:] = data

        op = Operator(Eq(f, u))
        op.apply()

        assert not FindNodes(Conditional).visit(op)
        for d in sub.dimensions:
            assert iteration(op, d.name).limits[2] == 1
        assert np.array_equal(f.data, data[::3, ::3])

    @switchconfig(language='openmp')
    def test_openmp_and_numerics(self):
        """A SubGrid Operator is parallelized, vectorized, and correct."""
        grid = Grid(shape=(32, 32))
        sub = SubGrid(grid, factor=(4, 2))

        u = Function(name='u', grid=grid)
        f = Function(name='f', grid=sub, space_order=0)
        data = np.arange(32*32, dtype=u.dtype).reshape(32, 32)
        u.data[:] = data

        op = Operator(Eq(f, u))
        op.apply()

        ccode = str(op.ccode)
        assert '#pragma omp for' in ccode
        assert '#pragma omp simd' in ccode
        assert np.array_equal(f.data, data[::4, ::2])

    def test_shared_nest_numerics(self):
        """
        A SubGrid Function sharing a nest with an unguarded Eq: the guard is
        kept and both results are right.
        """
        grid = Grid(shape=(12,))
        sub = SubGrid(grid, factor=4)

        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=sub, space_order=0)
        g.data[:] = -1.

        op = Operator([Eq(f, 1), Eq(g, f)])
        op.apply()

        assert FindNodes(Conditional).visit(op)
        assert np.all(f.data == 1.)
        assert np.all(g.data == 1.)

    def test_sequential_numerics(self):
        """A SubGrid Function accumulating along the subsampled Dimension."""
        grid = Grid(shape=(12, 12))
        sub = SubGrid(grid, factor=(3, 1))
        xs = sub.dimensions[0]

        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=sub, space_order=0)
        f.data[:] = 1.
        g.data[:] = 0.

        Operator(Eq(g, g.subs(xs, xs-1) + f)).apply()

        # Row 0 reads the halo (zero), then each row adds one
        assert np.allclose(g.data[:, 0], [0., 1., 2., 3.])

    def test_factor_one_is_passthrough(self):
        """A factor of 1 leaves the Dimension untouched."""
        grid = Grid(shape=(9, 9))
        sub = SubGrid(grid, factor=(2, 1))

        assert sub.dimensions[0].is_Conditional
        assert sub.dimensions[1] is grid.dimensions[1]

    def test_shares_parent_time_dimensions(self):
        """
        A SubGrid coarsens space only, so a TimeFunction on it must step over
        the same buffer indices as one on the parent.
        """
        grid = Grid(shape=(9, 9))
        sub = SubGrid(grid, factor=2)

        assert sub.time_dim is grid.time_dim
        assert sub.stepping_dim is grid.stepping_dim

        u = TimeFunction(name='u', grid=grid)
        us = TimeFunction(name='us', grid=sub, space_order=0)

        assert u.dimensions[0] is us.dimensions[0]

    def test_time_stepping_operator(self):
        grid = Grid(shape=(9, 9))
        sub = SubGrid(grid, factor=2)

        u = TimeFunction(name='u', grid=grid)
        us = TimeFunction(name='us', grid=sub, space_order=0)

        Operator([Eq(u.forward, u + 1.), Eq(us.forward, u.forward)]).apply(time_M=4)

        assert np.allclose(us.data[-1], u.data[-1][::2, ::2])

    def test_derivative_uses_coarse_spacing(self):
        """
        `f.dx` on a SubGrid Function differentiates over the coarse spacing:
        `ConditionalDimension.spacing` is `factor*h_x`, so the stencil steps
        `factor*h_x` and the weights scale by `1/(factor*h_x)`.
        """
        grid = Grid(shape=(11, 11), extent=(10., 10.))
        sub = SubGrid(grid, factor=2)
        xs = sub.dimensions[0]

        assert xs.spacing == 2*grid.dimensions[0].spacing

        f = Function(name='f', grid=sub, space_order=2)
        expr = f.dx.evaluate

        # Steps by the coarse spacing, with correspondingly halved weights
        assert str(expr) == '-0.5*f(xs, ys)/h_x + 0.5*f(xs + 2*h_x, ys)/h_x'

    def test_derivative_numerics(self):
        """A linear field differentiates exactly on the SubGrid."""
        grid = Grid(shape=(21, 21), extent=(20., 20.))
        sub = SubGrid(grid, factor=2)
        xs, ys = sub.dimensions

        f = Function(name='f', grid=sub, space_order=2)
        d = Function(name='d', grid=sub, space_order=2)

        # f = 3*x on the coarse grid, so df/dx == 3 everywhere inside
        for i in range(f.shape[0]):
            f.data[i, :] = 3.*i*float(sub.spacing[0])

        Operator(Eq(d, f.dx)).apply()

        assert np.allclose(d.data[1:-1, 1:-1], 3., atol=1e-4)

    @pytest.mark.parametrize('so', [4, 8])
    @pytest.mark.parametrize('shape,factor,opt', [
        ((33, 33), 2, 'noop'),
        ((33, 33), 2, 'advanced'),
        ((33, 33), (2, 3), 'advanced'),
        ((33, 33), (2, 3), ('advanced', {'blockrelax': True})),
        ((17, 17, 17), (2, 2, 4), 'advanced'),
    ])
    def test_high_order_derivatives(self, so, shape, factor, opt):
        """
        Stencils reaching beyond the adjacent SubGrid points match those on a
        plain Grid of the same shape and extent, also once CIRE kicks in.
        """
        sub = SubGrid(Grid(shape=shape), factor=factor)
        plain = Grid(shape=sub.shape, extent=sub.extent)

        results = []
        for grid, o in ((sub, opt), (plain, 'noop')):
            u = Function(name='u', grid=grid, space_order=so)
            v = Function(name='v', grid=grid, space_order=so)
            u.data[:] = np.sin(np.arange(u.data.size).reshape(u.shape)/7.)

            op = Operator(Eq(v, u.laplace + u.dx.dy), opt=o)
            op.apply()
            results.append(np.array(v.data))

            if grid is sub and opt != 'noop':
                assert any(i.is_Array for i in FindSymbols().visit(op))

        assert np.abs(results[0] - results[1]).max() <= 1e-6*np.abs(results[1]).max()

    @pytest.mark.parametrize('opt', [
        'noop', 'advanced',
        ('advanced', {'blockrelax': True, 'cire-block-temps': False}),
    ])
    def test_subdomain_high_order(self, opt):
        """As above, for Functions on a SubDomain of the SubGrid."""
        sub = SubGrid(Grid(shape=(33, 33)), factor=2)
        plain = Grid(shape=sub.shape, extent=sub.extent)

        results = []
        for grid, o in ((sub, opt), (plain, 'noop')):
            middle = Middle(grid=grid)
            u = Function(name='u', grid=middle, space_order=4)
            v = Function(name='v', grid=middle, space_order=4)
            u.data[:] = np.sin(np.arange(u.data.size).reshape(u.shape)/7.)

            Operator(Eq(v, u.laplace + u.dx.dy), opt=o).apply()
            results.append(np.array(v.data))

        assert np.abs(results[0] - results[1]).max() <= 1e-6*np.abs(results[1]).max()

    @pytest.mark.parametrize('interpolation', ['linear', 'sinc', 'precomputed'])
    @pytest.mark.parametrize('subdomain', [False, True])
    def test_sparse_matches_plain(self, interpolation, subdomain):
        """
        Interpolation and injection on a SubGrid match those on a plain Grid of
        the same shape and extent, including in the last cell and at the corners.
        """
        sub = SubGrid(Grid(shape=(33, 33), extent=(32., 32.)), factor=2)
        plain = Grid(shape=sub.shape, extent=sub.extent)
        coords = np.array([[5., 5.], [12.5, 5.], [29., 29.], [31.9, 7.],
                           [32., 32.], [32., 5.], [0., 0.]])
        npoint = len(coords)

        results = []
        for grid in (sub, plain):
            target = Middle(grid=grid) if subdomain else grid
            u = Function(name='u', grid=target, space_order=4)
            v = Function(name='v', grid=target, space_order=4)
            u.data[:] = np.sin(np.arange(u.data.size).reshape(u.shape)/7.)

            if interpolation == 'precomputed':
                gridpoints = np.minimum(coords // np.array(grid.spacing),
                                        np.array(grid.shape) - 2).astype(np.int32)
                coeffs = np.random.default_rng(0).uniform(size=(npoint, 2, 2))
                kwargs = {'r': 2, 'gridpoints': gridpoints,
                          'interpolation_coeffs': coeffs.astype(np.float32)}
                sf = PrecomputedSparseFunction
            else:
                kwargs = {'coordinates': coords, 'interpolation': interpolation,
                          'r': 2, 'space_order': 4}
                sf = SparseFunction

            s = sf(name='s', grid=grid, npoint=npoint, **kwargs)
            Operator(s.interpolate(u)).apply()
            results.append(np.array(s.data))

            s.data[:] = np.arange(1, npoint + 1)
            Operator(s.inject(v, expr=s)).apply()
            results.append(np.array(v.data))

        assert np.array_equal(results[0], results[2])
        assert np.array_equal(results[1], results[3])

    @pytest.mark.parametrize('factor,err', [
        (0, 'must be >= 1'),
        (-1, 'must be >= 1'),
        (2.5, 'Non-integer'),
        ((2, 2, 2), 'Expected 1 or 2 factors'),
        (9, 'single point'),
        (10, 'single point'),
        ((2, 9), 'single point'),
    ])
    def test_invalid_factor(self, factor, err):
        grid = Grid(shape=(9, 9))

        with pytest.raises(ValueError, match=err):
            SubGrid(grid, factor=factor)

    @pytest.mark.parametrize('f0,f1,combined', [
        (2, 3, (6, 6)),
        (2, (3, 1), (6, 2)),
        ((3, 2), (2, 4), (6, 8)),
    ])
    def test_cannot_nest(self, f0, f1, combined):
        """
        Nesting is rejected, and the message names the equivalent single-level
        call rather than leaving the user to work out the arithmetic.
        """
        grid = Grid(shape=(24, 24))
        sub = SubGrid(grid, factor=f0)

        with pytest.raises(ValueError) as e:
            SubGrid(sub, factor=f1)

        assert f'factor={combined}' in str(e.value)

    @pytest.mark.parametrize('f0,f1,combined', [
        (2, 3, (6, 6)),
        (2, (3, 1), (6, 2)),
        ((3, 2), (2, 4), (6, 8)),
    ])
    def test_nesting_suggestion_is_equivalent(self, f0, f1, combined):
        """
        The combined factor the error suggests must really select the points a
        two-step subsampling would have.
        """
        grid = Grid(shape=(24, 24))
        sub = SubGrid(grid, factor=f0)
        suggested = SubGrid(grid, factor=combined, name='c')

        u = Function(name='u', grid=grid)
        f = Function(name='f', grid=suggested, space_order=0)
        data = np.arange(24*24, dtype=u.dtype).reshape(24, 24)
        u.data[:] = data

        Operator(Eq(f, u)).apply()

        # Two-step reference: coarsen by `f0`, then by `f1`
        g0, g1 = sub.factor
        h0, h1 = as_tuple(f1)*2 if len(as_tuple(f1)) == 1 else as_tuple(f1)
        two_step = data[::g0, ::g1][::h0, ::h1]

        assert np.array_equal(f.data, two_step)

    def test_non_integer_factor_suggests_valid_factors(self):
        """The suggested fallbacks must themselves be legal factors."""
        grid = Grid(shape=(9, 9))

        for bad in (0.5, 1.2, 2.5):
            with pytest.raises(ValueError) as e:
                SubGrid(grid, factor=bad)
            suggested = re.findall(r'use `(\d+)` or `(\d+)`', str(e.value))
            assert suggested, str(e.value)
            for v in suggested[0]:
                assert int(v) >= 1
                SubGrid(grid, factor=int(v))        # must not raise

    def test_parent_must_be_grid(self):
        with pytest.raises(ValueError, match='must be a Grid'):
            SubGrid(Grid(shape=(9, 9)).interior, factor=2)

    def test_custom_dimension_names(self):
        grid = Grid(shape=(9, 9))
        sub = SubGrid(grid, factor=2, name='c')

        assert [d.name for d in sub.dimensions] == ['xc', 'yc']


class TestBlocking:

    """
    Striding happens first, so that blocking tiles the subsampled Dimensions.
    """

    @staticmethod
    def build(factor, shape=(21, 21, 21)):
        grid = Grid(shape=shape)
        sub = SubGrid(grid, factor=factor)
        x = grid.dimensions[0]

        u = Function(name='u', grid=grid, space_order=2)
        g = Function(name='g', grid=sub, space_order=2)
        u.data[:] = np.arange(np.prod(shape), dtype=np.float64).reshape(shape) % 1009

        eq = Eq(g, g + u.subs({x: x + 1})*u)
        return eq, g, sub

    def test_blocked_and_strided(self):
        """The block loops span the subsampled Dimensions, with no guards."""
        eq, _, sub = self.build(2)

        op = Operator(eq, opt=('advanced', {'blockrelax': True}))

        assert not FindNodes(Conditional).visit(op)
        blocks = [i for i in FindNodes(Iteration).visit(op) if i.dim.is_Block]
        assert {i.dim.parent for i in blocks if i.dim._depth == 1} == \
            set(sub.dimensions)
        for d in sub.dimensions:
            assert iteration(op, d.name).limits[2] == 1

    @pytest.mark.parametrize('factor', [2, (2, 3, 4), (3, 2, 1), (1, 2, 2)])
    @pytest.mark.parametrize('block_size', [None, 3, 5])
    def test_numerics(self, factor, block_size):
        """Any tiling of a strided nest visits each point exactly once."""
        eq, g, _ = self.build(factor)
        Operator(eq, opt='noop').apply()
        expected = np.array(g.data)

        g.data[:] = 0.

        op = Operator(eq, opt=('advanced', {'blockrelax': True}))
        sizes = {p.name: block_size for p in op.parameters
                 if block_size and p.name.endswith('_size')}
        assert sizes or block_size is None
        op.apply(**sizes)

        assert np.array_equal(np.asarray(g.data), expected)

    def test_manual_conditional_dimensions(self):
        """Hand-built ConditionalDimensions are tiled like a SubGrid's."""
        grid = Grid(shape=(21, 21, 21))
        x, y, z = grid.dimensions
        xd, yd, zd = [ConditionalDimension(f'{d.name}d', parent=d, factor=2)
                      for d in grid.dimensions]

        u = Function(name='u', grid=grid, space_order=2)
        g = Function(name='g', dimensions=(xd, yd, zd), shape=(11, 11, 11),
                     grid=grid, space_order=2)

        op = Operator(Eq(g, g + u[x + 1, y, z]*u[x - 1, y, z]),
                      opt=('advanced', {'blockrelax': True}))

        assert not FindNodes(Conditional).visit(op)
        assert any(i.dim.is_Block and i.dim.parent is xd
                   for i in FindNodes(Iteration).visit(op))

    def test_shared_nest_keeps_guards(self):
        """A nest shared with unguarded work is blocked, not strided."""
        grid = Grid(shape=(21, 21, 21))
        sub = SubGrid(grid, factor=2)
        x, y, z = grid.dimensions

        u = Function(name='u', grid=grid, space_order=2)
        v = Function(name='v', grid=grid, space_order=2)
        g = Function(name='g', grid=sub, space_order=2)
        u.data[:] = 2.

        op = Operator([Eq(v, u[x + 1, y, z] + u[x - 1, y, z]), Eq(g, g + v)],
                      opt=('advanced', {'blockrelax': True}))
        op.apply()

        assert np.all(np.asarray(g.data[1:-1, :, :]) == 4.)


class TestMPI:

    """
    Subsampling under domain decomposition. The subsampled Dimension's bounds
    are derived per rank from the parent's, so each rank writes exactly its own
    share of the subgrid.
    """

    @pytest.mark.parallel(mode=[2, 4])
    @pytest.mark.parametrize('factor', [2, 3, 4])
    def test_copy_from_parent(self, mode, factor):
        """A strided copy must agree with numpy slicing on every rank."""
        n = 24
        grid = Grid(shape=(n, n))
        sub = SubGrid(grid, factor=factor)

        u = Function(name='u', grid=grid)
        g = Function(name='g', grid=sub, space_order=0)

        glob = np.arange(n*n, dtype=u.dtype).reshape(n, n)
        u.data[:] = glob

        Operator(Eq(g, u)).apply()

        expected = glob[::factor, ::factor][g.local_indices]
        assert np.array_equal(np.asarray(g.data), expected)

    @pytest.mark.parallel(mode=[2, 4])
    @pytest.mark.parametrize('factor', [2, 3])
    def test_copy_on_subdomain(self, mode, factor):
        """The SubDomain bounds the SubGrid on every rank."""
        n = 24
        grid = Grid(shape=(n, n))
        sub = SubGrid(grid, factor=factor)

        u = Function(name='u', grid=grid)
        g = Function(name='g', grid=sub, space_order=0)

        glob = np.arange(1, n*n + 1, dtype=u.dtype).reshape(n, n)
        u.data[:] = glob

        Operator(Eq(g, u, subdomain=Middle(grid=grid))).apply()

        expected = middle_of(glob)[::factor, ::factor][g.local_indices]
        assert np.array_equal(np.asarray(g.data), expected)

    @pytest.mark.parallel(mode=[2, 4])
    @pytest.mark.parametrize('factor', [2, 3, 4])
    def test_rank_boundary_off_the_subgrid(self, mode, factor):
        """The factor applies to global indices, wherever the ranks split."""
        n = 21
        grid = Grid(shape=(n, n))
        sub = SubGrid(grid, factor=factor)

        u = Function(name='u', grid=grid)
        g = Function(name='g', grid=sub, space_order=0)

        glob = np.arange(n*n, dtype=u.dtype).reshape(n, n)
        u.data[:] = glob

        Operator(Eq(g, u)).apply()

        expected = glob[::factor, ::factor][g.local_indices]
        assert np.array_equal(np.asarray(g.data), expected)

    @pytest.mark.parallel(mode=[2])
    def test_guarded_rank_boundary_off_the_subgrid(self, mode):
        """A guard surviving in a shared nest also uses global indices."""
        n, factor = 21, 2
        grid = Grid(shape=(n, n))
        sub = SubGrid(grid, factor=factor)

        u = Function(name='u', grid=grid)
        v = Function(name='v', grid=grid)
        g = Function(name='g', grid=sub, space_order=0)

        glob = np.arange(n*n, dtype=u.dtype).reshape(n, n)
        u.data[:] = glob

        op = Operator([Eq(v, u + 1.), Eq(g, u)])

        assert FindNodes(Conditional).visit(op)
        op.apply()

        expected = glob[::factor, ::factor][g.local_indices]
        assert np.array_equal(np.asarray(g.data), expected)

    @pytest.mark.parallel(mode=[2])
    def test_subgrid_only(self, mode):
        """With no parent Function, the SubGrid alone sets the bounds."""
        grid = Grid(shape=(21, 21))
        sub = SubGrid(grid, factor=3)

        g = Function(name='g', grid=sub, space_order=0)

        Operator(Eq(g, 1.)).apply()

        assert np.all(np.asarray(g.data) == 1.)

    @pytest.mark.parallel(mode=[2])
    @pytest.mark.parametrize('factor', [2, 3])
    def test_blocked_rank_boundary_off_the_subgrid(self, mode, factor):
        """Blocking a strided nest preserves the global sampling."""
        n = 21
        grid = Grid(shape=(n, n, n))
        sub = SubGrid(grid, factor=factor)
        x = grid.dimensions[0]

        u = Function(name='u', grid=grid, space_order=2)
        g = Function(name='g', grid=sub, space_order=2)

        glob = np.arange(n**3, dtype=np.float64).reshape(n, n, n) % 1009
        u.data[:] = glob

        op = Operator(Eq(g, g + u.subs({x: x + 1})*u),
                      opt=('advanced', {'blockrelax': True}))

        assert not FindNodes(Conditional).visit(op)
        assert any(i.dim.is_Block for i in FindNodes(Iteration).visit(op))
        op.apply()

        padded = np.zeros((n + 1, n, n))
        padded[:n] = glob
        expected = (padded[1:]*glob)[::factor, ::factor, ::factor]
        assert np.array_equal(np.asarray(g.data), expected[g.local_indices])

    @pytest.mark.parallel(mode=[4])
    def test_decomposition_follows_parent(self, mode):
        """A rank owns exactly the subgrid points on its parent points."""
        n, factor = 13, 6
        grid = Grid(shape=(n,))
        sub = SubGrid(grid, factor=factor)

        for parent, child in zip(grid.distributor.decomposition[0],
                                 sub.distributor.decomposition[0], strict=True):
            assert np.array_equal(child*factor, parent[parent % factor == 0])

    @pytest.mark.parallel(mode=[2])
    def test_manual_function_stays_in_rank(self, mode):
        """A strided nest over a non-decomposed Function stops at the rank."""
        grid = Grid(shape=(21, 21))
        x, y = grid.dimensions
        factor = 2

        xd = ConditionalDimension('xd', parent=x, factor=factor)
        yd = ConditionalDimension('yd', parent=y, factor=factor)

        u = Function(name='u', grid=grid)
        g = Function(name='g', dimensions=(xd, yd), shape=(11, 11), grid=grid,
                     space_order=0)

        args = Operator(Eq(g, u)).arguments()

        assert args['xd_M'] == args['x_M'] // factor

    @pytest.mark.parallel(mode=[2])
    def test_offset_is_rank_data(self, mode):
        """Each rank's offset lands its loop on the global subgrid."""
        grid = Grid(shape=(21,))
        sub = SubGrid(grid, factor=2)
        offset = sub.dimensions[0].offset

        expected = {0: 0, 1: 1}[grid.distributor.myrank]
        assert offset._arg_values(grid=grid) == {offset.name: expected}

    def test_offset_pickles(self):
        """An offset is rebuilt from its factor, so it holds no rank data."""
        grid = Grid(shape=(21,))
        x = grid.dimensions[0]
        offset = SubsamplingOffset(name='xso', root=x, factor=3)

        new = pickle.loads(pickle.dumps(offset))

        assert new.name == offset.name
        assert new.factor == 3
        assert new.root.name == x.name

    def test_serial_offset(self):
        """Without a decomposition the offset is zero."""
        grid = Grid(shape=(21,))
        x = grid.dimensions[0]
        sub = SubGrid(grid, factor=2)
        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=sub)

        op = Operator([Eq(f, x), Eq(g, f)])

        assert op.arguments()[sub.dimensions[0].offset.name] == 0
        op.apply()
        assert np.all(g.data == np.arange(0, 21, 2))

    @pytest.mark.parallel(mode=[2, 4])
    def test_strided_codegen(self, mode):
        """The guard still becomes a unit-stride subgrid loop under MPI."""
        n = 24
        grid = Grid(shape=(n, n))
        sub = SubGrid(grid, factor=3)

        u = Function(name='u', grid=grid)
        g = Function(name='g', grid=sub, space_order=0)

        op = Operator(Eq(g, u))

        assert not FindNodes(Conditional).visit(op)
        for d in sub.dimensions:
            assert iteration(op, d.name).limits[2] == 1

    @pytest.mark.parallel(mode=[2])
    def test_halo_exchange_strided(self, mode):
        """A halo exchange binds to a strided nest."""
        n, factor = 24, 3
        grid = Grid(shape=(n, n))
        sub = SubGrid(grid, factor=factor)
        x, y = grid.dimensions

        u = Function(name='u', grid=grid, space_order=2)
        g = Function(name='g', grid=sub, space_order=0)

        glob = np.arange(n*n, dtype=u.dtype).reshape(n, n)
        u.data[:] = glob

        op = Operator(Eq(g, u[x + 1, y]))

        assert not FindNodes(Conditional).visit(op)
        op.apply()

        expected = glob[1::factor, ::factor][g.local_indices]
        assert np.array_equal(np.asarray(g.data), expected)

    @pytest.mark.parallel(mode=[2, 4])
    def test_bounds_partition_the_subgrid(self, mode):
        """
        Every subgrid point is written exactly once across all ranks: the
        per-rank bounds must tile the global subgrid with no gaps or overlap.
        Checked with a sentinel, since a reduction into a subsampled Function
        is not supported under MPI.
        """
        n, factor = 24, 3
        grid = Grid(shape=(n, n))
        sub = SubGrid(grid, factor=factor)

        u = Function(name='u', grid=grid)
        g = Function(name='g', grid=sub, space_order=0)
        u.data[:] = 1.
        g.data[:] = -7.                     # sentinel: never written

        Operator(Eq(g, u)).apply()

        # No gaps: this rank's whole slice was written
        assert not np.any(np.asarray(g.data) == -7.)
        assert np.all(np.asarray(g.data) == 1.)

        # No overlap: the local sizes sum to the global count
        local = int(np.asarray(g.data).size)
        total = grid.distributor.comm.allreduce(local)
        assert total == sub.shape[0]*sub.shape[1]

    @pytest.mark.parallel(mode=[2, 4])
    def test_subgrid_shares_parent_decomposition(self, mode):
        """
        The SubGrid must decompose along the same axes as its parent, so that
        a rank's subgrid points come from its own parent points.
        """
        grid = Grid(shape=(24, 24))
        sub = SubGrid(grid, factor=3)

        assert sub.root is grid.root
        assert sub.distributor.nprocs == grid.distributor.nprocs
        assert sub.distributor.topology == grid.distributor.topology

    @pytest.mark.parallel(mode=[2, 4])
    def test_time_subsampling(self, mode):
        """Saving a wavefield every `factor` steps, decomposed in space."""
        nt, factor = 9, 4
        grid = Grid(shape=(16, 16))
        ts = ConditionalDimension(name='ts', parent=grid.time_dim,
                                  factor=factor)

        v = TimeFunction(name='v', grid=grid)
        vsave = TimeFunction(name='vsave', grid=grid, time_dim=ts,
                             save=(nt + factor - 1)//factor)

        Operator([Eq(v.forward, v + 1.), Eq(vsave, v)]).apply(time_M=nt-2)

        for i in range((nt - 2)//factor + 1):
            assert np.allclose(vsave.data[i], i*factor)

    @pytest.mark.parallel(mode=[2, 4])
    def test_conditional_dimensions_function(self, mode):
        """A Function over user ConditionalDimensions is decomposed like a SubGrid's."""
        n, nt = 21, 10
        grid = Grid(shape=(n, n, n), extent=(1., 1., 1.))
        x, y, z = grid.dimensions
        t = grid.time_dim
        x_dec = ConditionalDimension(name="x_dec", parent=x, factor=2)
        y_dec = ConditionalDimension(name="y_dec", parent=y, factor=2)
        z_dec = ConditionalDimension(name="z_dec", parent=z, factor=2)

        f = TimeFunction(name="f", grid=grid, time_order=0, space_order=8,
                         save=Buffer(1))
        g = TimeFunction(name="g", grid=grid, time_order=0, space_order=8,
                         save=Buffer(1))
        og = Function(name="og", grid=grid, space_order=8, shape=(11, 11, 11),
                      dimensions=(x_dec, y_dec, z_dec))

        op = Operator([Eq(f, x + y + t), Eq(g, x + y + t),
                       Eq(og, og + f.subs({x: x+1, y: y+1})*g.subs({x: x-1, y: y-1}))])
        op.apply(time_m=0, time_M=nt-1)

        assert og.shape_global == (11, 11, 11)
        sub = SubGrid(grid, factor=2)
        assert og._decomposition == sub.distributor.decomposition

        # Out-of-domain points read the zero halo
        idx = np.arange(n)
        padded = np.zeros((nt, n + 2, n + 2))
        padded[:, 1:-1, 1:-1] = (idx[:, None] + idx[None, :] +
                                 np.arange(nt)[:, None, None])
        expected = (padded[:, 2:, 2:]*padded[:, :-2, :-2]).sum(axis=0)[::2, ::2]
        expected = np.broadcast_to(expected[..., None], (11, 11, 11))

        assert expected[8, 8, 8] == 13365
        assert np.array_equal(np.asarray(og.data), expected[og.local_indices])

    @pytest.mark.parallel(mode=[2])
    def test_conditional_dimension_offset(self, mode):
        """A factor ConditionalDimension of a space Dimension is anchored globally."""
        grid = Grid(shape=(21,))
        x = grid.dimensions[0]
        xd = ConditionalDimension(name='xd', parent=x, factor=2)
        td = ConditionalDimension(name='td', parent=grid.time_dim, factor=2)

        assert isinstance(xd.offset, SubsamplingOffset)
        assert td.offset == 0

        expected = {0: 0, 1: 1}[grid.distributor.myrank]
        assert xd.offset._arg_values(grid=grid) == {xd.offset.name: expected}

    def test_serial_conditional_dimension_offset(self):
        """Without a decomposition the offset is zero and the parent max unchanged."""
        grid = Grid(shape=(10,))
        x = grid.dimensions[0]
        xd = ConditionalDimension(name='xd', parent=x, factor=2)
        g = Function(name='g', grid=grid, dimensions=(xd,), shape=(5,))

        op = Operator(Eq(g, x))

        args = op.arguments()
        assert args[xd.offset.name] == 0
        assert args['x_M'] == 9
        assert g._distributor is grid.distributor
        op.apply()
        assert np.all(g.data == np.arange(0, 10, 2))

    @pytest.mark.parallel(mode=[2])
    def test_conditional_dimension_built_without_mpi(self, mode):
        """The offset is used if MPI is on at Operator build, not at creation."""
        grid = Grid(shape=(21,))
        x = grid.dimensions[0]
        with switchconfig(mpi=False):
            xd = ConditionalDimension(name='xd', parent=x, factor=2)
        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid, dimensions=(xd,), shape=(11,))

        Operator([Eq(f, x), Eq(g, f)]).apply()

        assert np.all(g.data == np.arange(0, 21, 2)[g.local_indices])

    @pytest.mark.parallel(mode=[(4, 'basic'), (4, 'diag2'), (4, 'full')])
    @pytest.mark.parametrize('shape,topology,factor', [
        ((16, 24), (1, 4), (1, 10)),
        ((24, 24), (4, 1), (10, 1)),
        ((12, 16), (4, 1), (6, 1)),
    ])
    def test_empty_ranks(self, mode, shape, topology, factor):
        """
        The halo of a rank next to one owning no SubGrid points comes from the
        next populated rank, diagonals included.
        """
        grid = Grid(shape=shape, topology=topology)
        sub = SubGrid(grid, factor=factor)
        t = sub.stepping_dim
        x, y = sub.dimensions

        assert any(len(i) == 0 for d in sub.distributor.decomposition for i in d)

        u = TimeFunction(name='u', grid=sub, space_order=1)
        glob = np.sin(np.arange(np.prod(sub.shape)).reshape(sub.shape))
        u.data[0] = glob

        Operator(Eq(u.forward, u[t, x + 1, y] + u[t, x - 1, y + 1]
                    + 2*u[t, x, y - 1])).apply(time_M=0)

        # The empty ranks have nothing to check, and `local_indices` would give
        # them `slice(0, -1)`
        if not sub.distributor.loc_empty:
            padded = np.pad(glob, 1)
            expected = padded[2:, 1:-1] + padded[:-2, 2:] + 2*padded[1:-1, :-2]
            assert np.allclose(np.asarray(u.data[1]), expected[u.local_indices[1:]])

    @pytest.mark.parallel(mode=[4])
    def test_sparse_empty_ranks(self, mode):
        """Sparse operations with ranks owning no SubGrid points."""
        grid = Grid(shape=(24, 24), extent=(23., 23.), topology=(4, 1))
        sub = SubGrid(grid, factor=(10, 1))
        coords = np.random.default_rng(0).uniform(size=(20, 2))*np.array(sub.extent)
        xx, yy = np.meshgrid(*[np.arange(n)*h for n, h in
                               zip(sub.shape, sub.spacing, strict=True)],
                             indexing='ij')

        u = Function(name='u', grid=sub)
        v = Function(name='v', grid=sub)
        u.data[:] = xx + 10*yy
        s = SparseFunction(name='s', grid=sub, npoint=len(coords), coordinates=coords)

        # Linear interpolation is exact on a linear field
        Operator(s.interpolate(u)).apply()
        expected = coords[:, 0] + 10*coords[:, 1]
        assert np.allclose(np.asarray(s.data), expected[s.local_indices], rtol=1e-5)

        # The linear weights sum to one, so injection conserves the total
        s.data[:] = 1.
        Operator(s.inject(v, expr=s)).apply()
        total = grid.distributor.comm.allreduce(float(np.sum(v.data)))
        assert np.isclose(total, len(coords))

    @pytest.mark.parallel(mode=[(2, 'basic'), (4, 'diag2')])
    def test_high_order_mpi(self, mode):
        """High-order stencils on a SubGrid match a serial plain Grid."""
        sub = SubGrid(Grid(shape=(33, 33)), factor=2)
        plain = Grid(shape=sub.shape, extent=sub.extent, comm=MPI.COMM_SELF)

        glob = np.sin(np.arange(np.prod(sub.shape)).reshape(sub.shape)/7.)

        vs = []
        for grid in (sub, plain):
            u = Function(name='u', grid=grid, space_order=4)
            v = Function(name='v', grid=grid, space_order=4)
            u.data[:] = glob

            Operator(Eq(v, u.laplace + u.dx.dy)).apply()
            vs.append(v)

        v, expected = vs[0], np.asarray(vs[1].data)[vs[0].local_indices]
        assert np.abs(np.asarray(v.data) - expected).max() <= 1e-6*np.abs(expected).max()


class TestIncReduction:

    """
    `Inc` into a factor-subsampled Function must not be treated as a
    reduction. The write index `i -> i//factor` is one-to-one on the guarded
    points, so no two iterations touch the same location and the loop is
    plainly parallel.

    Treating it as one emitted an OpenMP array reduction over the whole
    Function; with several such Functions the private copies overflowed the
    stack and the kernel segfaulted.
    """

    @pytest.mark.parametrize('factor', [1, 2, 3])
    def test_no_reduction_clause(self, factor):
        n = 12
        grid = Grid(shape=(n, n))
        x, y = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=factor)

        f = Function(name='f', shape=((n + factor - 1)//factor, n),
                     dimensions=(cd, y), grid=grid, space_order=0)

        with switchconfig(language='openmp'):
            op = Operator(Inc(f, 1))

        assert 'reduction' not in str(op.ccode)

    @pytest.mark.parametrize('factor', [1, 2, 3])
    def test_dimensions_are_parallel(self, factor):
        """
        The properties must match what the same `Inc` gets on a plain
        Function, i.e. PARALLEL rather than PARALLEL_IF_ATOMIC.
        """
        n = 12
        grid = Grid(shape=(n, n))
        x, y = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=factor)

        f = Function(name='f', shape=((n + factor - 1)//factor, n),
                     dimensions=(cd, y), grid=grid, space_order=0)

        op = Operator(Inc(f, 1))

        for i in FindNodes(Iteration).visit(op):
            assert i.is_Parallel

    @pytest.mark.parametrize('factor', [1, 2, 3])
    def test_accumulates(self, factor):
        """Dropping the reduction must not drop the accumulation."""
        n = 12
        grid = Grid(shape=(n, n))
        x, y = grid.dimensions
        cd = ConditionalDimension(name='xs', parent=x, factor=factor)

        f = Function(name='f', shape=((n + factor - 1)//factor, n),
                     dimensions=(cd, y), grid=grid, space_order=0)
        f.data[:] = 0.

        op = Operator(Inc(f, 1))
        op.apply()
        op.apply()

        assert np.all(f.data == 2.)

    def test_many_functions(self):
        """
        The original failure: nine subsampled Functions incremented together.
        The spurious array reductions needed ~13 MiB of thread-private copies
        and overflowed the stack.
        """
        n = 40
        grid = Grid(shape=(n, n, n))
        dims = tuple(ConditionalDimension(name=f'{d.name}s', parent=d, factor=1)
                     for d in grid.dimensions)

        fs = [Function(name=f'og_{i}', grid=grid, shape=(n, n, n),
                       dimensions=dims) for i in range(9)]
        for f in fs:
            f.data[:] = 0.

        with switchconfig(language='openmp'):
            op = Operator([Inc(f, 1) for f in fs])
            assert 'reduction' not in str(op.ccode)
            op.apply()

        for f in fs:
            assert np.all(f.data == 1.)


class TestInjectivity:

    """`is_Injective` must be claimed only where it holds."""

    def test_factor_is_injective(self):
        grid = Grid(shape=(8, 8))
        x, _ = grid.dimensions

        assert ConditionalDimension(name='a', parent=x, factor=2).is_Injective

    def test_stepping_is_not(self):
        """`time % 2` deliberately revisits the same slot."""
        grid = Grid(shape=(8, 8))

        assert not grid.stepping_dim.is_Injective

    def test_condition_is_not(self):
        """An arbitrary condition carries no one-to-one promise."""
        grid = Grid(shape=(8, 8))
        x, _ = grid.dimensions
        cd = ConditionalDimension(name='b', parent=x, condition=CondEq(x, 0))

        assert not cd.is_Injective

    def test_factor_with_condition_is_not(self):
        grid = Grid(shape=(8, 8))
        x, _ = grid.dimensions
        cd = ConditionalDimension(name='c', parent=x, factor=2,
                                  condition=CondEq(x % 4, 0))

        assert not cd.is_Injective

    def test_plain_dimension_is_not(self):
        grid = Grid(shape=(8, 8))
        x, _ = grid.dimensions

        assert not x.is_Injective
