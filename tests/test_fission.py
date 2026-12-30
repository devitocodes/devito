import numpy as np

from conftest import assert_structure
from devito import (
    NODE, Buffer, Eq, Function, Grid, Inc, Operator, SubDimension, SubDomain,
    TimeFunction, solve
)
from devito.ir.iet import retrieve_iteration_tree
from devito.ir.support.properties import PARALLEL


def test_issue_1725():

    class ToyPMLLeft(SubDomain):
        name = 'toypmlleft'

        def define(self, dimensions):
            x, y = dimensions
            return {x: x, y: ('left', 2)}

    class ToyPMLRight(SubDomain):
        name = 'toypmlright'

        def define(self, dimensions):
            x, y = dimensions
            return {x: x, y: ('right', 2)}

    subdomains = [ToyPMLLeft(), ToyPMLRight()]
    grid = Grid(shape=(20, 20), subdomains=subdomains)

    u = TimeFunction(name='u', grid=grid, time_order=2, space_order=2)

    eqns = [Eq(u.forward, solve(u.dt2 - u.laplace, u.forward), subdomain=sd)
            for sd in subdomains]

    op = Operator(eqns, opt='fission')

    # Note the `x` loop is fissioned, so now both loop nests can be collapsed
    # for maximum parallelism
    assert_structure(op, ['t,x,y', 't,x,y'], 't,x,y,x,y')


def test_nofission_as_unprofitable():
    """
    Test there's no fission if no increase in number of collapsible loops.
    """
    grid = Grid(shape=(20, 20))
    x, y = grid.dimensions
    t = grid.stepping_dim

    yl = SubDimension.left(name='yl', parent=y, thickness=4)
    yr = SubDimension.right(name='yr', parent=y, thickness=4)

    u = TimeFunction(name='u', grid=grid)

    eqns = [Eq(u.forward, u[t + 1, x, y + 1] + 1.).subs(y, yl),
            Eq(u.forward, u[t + 1, x, y - 1] + 1.).subs(y, yr)]

    op = Operator(eqns, opt='fission')

    assert_structure(op, ['t,x,y', 't,x,y'], 't,x,y,y')


def test_nofission_as_illegal():
    """
    Test there's no fission if dependencies would break.
    """
    grid = Grid(shape=(20, 20))
    x, y = grid.dimensions

    f = Function(name='f', grid=grid, dimensions=(y,), shape=(20,))
    u = TimeFunction(name='u', grid=grid)
    v = TimeFunction(name='v', grid=grid)

    eqns = [Inc(f, v + 1.),
            Eq(u.forward, f[y + 1] + 1.)]

    op = Operator(eqns, opt='fission')

    assert_structure(op, ['t,x,y', 't,x,y'], 't,x,y,y')


def test_nofission_local_scalar_dependence():
    """
    Test there's no fission across a local scalar dependence.
    """
    grid = Grid(shape=(3, 3))
    time = grid.time_dim
    x, y = grid.dimensions

    g = Function(name='g', grid=grid, dtype=np.int32, space_order=0)
    h = Function(name='h', grid=grid, space_order=0)

    eqns = [Eq(y.symbolic_max, g[x, 0], implicit_dims=(time, x)),
            Eq(h, y, implicit_dims=(time, x, y))]

    op = Operator(eqns, opt='fission')

    assert_structure(op, ['t,x', 't,x,y'], 't,x,y')


def test_fission_partial():
    """
    Test there's no fission if no increase in number of collapsible loops.
    """
    grid = Grid(shape=(20, 20))
    x, y = grid.dimensions
    t = grid.stepping_dim

    yl = SubDimension.left(name='yl', parent=y, thickness=4)
    yr = SubDimension.right(name='yr', parent=y, thickness=4)

    u = TimeFunction(name='u', grid=grid)

    eqns = [Eq(u.forward, u[t + 1, x, y + 1] + 1.).subs(y, yl),
            Eq(u.forward, u[t + 1, x, y - 1] + 1.).subs(y, yr),
            Eq(u.forward, u[t + 1, x, y] + 1.)]

    op = Operator(eqns, opt='fission')

    assert_structure(op, ['t,x,y', 't,x,y', 't,x,y'], 't,x,y,y,x,y')


def test_issue_1921():
    space_order = 4
    grid = Grid(shape=(8, 8), dtype=np.int32)

    f = Function(name='f', grid=grid, space_order=space_order)
    g = TimeFunction(name='g', grid=grid, space_order=space_order)
    g1 = TimeFunction(name='g', grid=grid, space_order=space_order)

    f.data[:] = np.arange(8*8).reshape((8, 8))

    t, x, y = g.dimensions
    ymin = y.symbolic_min

    eqns = []
    eqns.append(Eq(g.forward, f + g))
    for i in range(space_order//2):
        eqns.append(Eq(g[t+t.spacing, x, ymin-i], g[t+t.spacing, x, ymin+i]))

    op0 = Operator(eqns)
    op1 = Operator(eqns, opt='fission')

    assert_structure(op1, ['t,x,y', 't,x'], 't,x,y,x')

    op0.apply(time_m=1, time_M=5)
    op1.apply(time_m=1, time_M=5, g=g1)

    assert np.all(g.data == g1.data)


def test_buffer1_v0():
    """
    Tests an edge case whereby inability to spot the equivalence of
    `f.forward`/`backward` and `f` when using `Buffer(1)` would cause
    data dependance analysis to incorrectly determine that `x` and `y`
    loops should be sequential.
    """
    so = 2

    class SD0(SubDomain):
        name = 'sd0'

        def __init__(self, so, **kwargs):
            self.so = so
            super().__init__(**kwargs)

        def define(self, dimensions):
            map_d = {d: d for d in dimensions}
            map_d[dimensions[-1]] = ('left', self.so)
            return map_d

    grid = Grid(shape=(101, 101, 101))
    z = grid.dimensions[-1]

    sd0 = SD0(so, grid=grid)
    iz = sd0.dimensions[-1]

    f0 = TimeFunction(name='f0', grid=grid,
                      space_order=so, save=Buffer(1))
    f1 = TimeFunction(name='f1', grid=grid,
                      space_order=so, save=Buffer(1))

    f2 = TimeFunction(name='f2', grid=grid,
                      space_order=so, save=Buffer(1))
    f3 = TimeFunction(name='f3', grid=grid,
                      space_order=so, save=Buffer(1))

    # Free-surface like conditions plus derivative creates a dependence
    eq0 = Eq(f0.backward.subs(z, iz-so), -f0.backward.subs(z, so-iz))
    eq1 = Eq(f1.backward.subs(z, iz-so), -f1.backward.subs(z, so-iz))

    eq2 = Eq(f2, f0.dx + f2)
    eq3 = Eq(f3, f1.dy + f3)

    eqs = [eq0, eq1, eq2, eq3]

    op = Operator(eqs)

    trees = retrieve_iteration_tree(op)

    # If the equivalence of f0.backward and f0 are not spotted by the
    # compiler, data dependence analysis will determine x and y loops
    # to be sequential.
    for tree in trees:
        for i in range(1, 3):
            assert PARALLEL in tree[i].properties

    # If parallelisation failed, then there will also be no blocking on
    # x and y
    assert 'x0_blk0_size' in str(op.parameters)
    assert 'y0_blk0_size' in str(op.parameters)

    # Two loop nests: free-surface-like and update-like
    assert_structure(op, ['t,x,y,z', 't,x0_blk0,y0_blk0,x,y,z'],
                     't,x,y,z,x0_blk0,y0_blk0,x,y,z')


def test_buffer1_v1():
    grid = Grid((11, 11, 11))
    x, y, z = grid.dimensions

    image_vs = Function(name='image_vs', grid=grid, space_order=1, staggered=NODE)
    p_back_xy = TimeFunction(name='p_back_xy', grid=grid, staggered=(x, y),
                             space_order=4, time_order=1, save=Buffer(1))

    eqns = [Eq(image_vs, p_back_xy + image_vs),
            Eq(p_back_xy.backward, p_back_xy)]

    op = Operator(eqns)

    assert_structure(
        op,
        ['t,x0_blk0,y0_blk0,x,y,z', 't,x1_blk0,y1_blk0,x,y,z'],
        'tx0_blk0y0_blk0xyzx1_blk0y1_blk0xyz'
    )


class TestFissionWrites:

    def test_independent(self):
        """Functions sharing at most temporaries of what they read split."""
        grid = Grid((16, 16, 16))
        u = TimeFunction(name='u', grid=grid, space_order=4)
        v = TimeFunction(name='v', grid=grid, space_order=4)
        w = TimeFunction(name='w', grid=grid, space_order=4)
        u.data[:] = np.random.default_rng(0).random(u.shape)
        eqs = [Eq(v.forward, u.dx + v), Eq(w.forward, u.dy + w)]

        results = []
        for fission in (False, True):
            v.data[:] = 0
            w.data[:] = 0
            op = Operator(eqs, opt=('advanced', {'fission-writes': fission}))
            op(time_M=1)
            results.append((op, v.data.copy(), w.data.copy()))

        assert str(results[1][0]).count('for (int z') == \
            2*str(results[0][0]).count('for (int z')
        for a, b in zip(results[0][1:], results[1][1:], strict=True):
            assert np.allclose(a, b, rtol=1e-5, atol=1e-5*np.abs(a).max())

    def test_shared(self):
        """Functions sharing a temporary that reads arrays they do not stay fused."""
        grid = Grid((16, 16, 16))
        u = TimeFunction(name='u', grid=grid, space_order=4)
        v = TimeFunction(name='v', grid=grid, space_order=4)
        w = TimeFunction(name='w', grid=grid, space_order=4)
        b = Function(name='b', grid=grid)
        c = Function(name='c', grid=grid)
        shared = (b*c + 1)/(b + c)
        eqs = [Eq(v.forward, shared*u + v), Eq(w.forward, shared*u.dy + w)]

        fused = Operator(eqs)
        op = Operator(eqs, opt=('advanced', {'fission-writes': True}))

        assert str(op).count('for (int z') == str(fused).count('for (int z')

    def test_dependent(self):
        """A Function reading another one it is fused with stays fused."""
        grid = Grid((16, 16, 16))
        u = TimeFunction(name='u', grid=grid, space_order=4)
        v = TimeFunction(name='v', grid=grid, space_order=4)
        eqs = [Eq(u.forward, u.laplace), Eq(v.forward, u.forward + v)]

        fused = Operator(eqs)
        op = Operator(eqs, opt=('advanced', {'fission-writes': True}))

        assert str(op).count('for (int z') == str(fused).count('for (int z')
