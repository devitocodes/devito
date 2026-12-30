import pickle

import numpy as np
import pytest

from devito import (
    NODE, Boundary, Derivative, Eq, FreeSurface, Function, Grid, Operator, Sponge,
    TimeFunction, VectorTimeFunction, cos, div, grad, sin, solve
)
from devito.passes.equations import lower_boundary


class Dirichlet(Boundary):

    """A standalone condition: the field is zero on its slabs."""

    def defines(self, eq, region):
        return [Eq(eq.lhs, 0, subdomain=region)]


def gaussian(shape, center, parity):
    """A gaussian with its value on the first row along the last axis
    consistent with `parity` about that row."""
    axes = np.meshgrid(*[np.arange(n) for n in shape], indexing='ij')
    values = np.exp(-sum((a - c)**2 for a, c in zip(axes, center, strict=True)) / 6.)
    values = values.astype(np.float32)
    if parity == -1:
        values[..., 0] = 0
    return values


def mirrored(values, parity, side):
    """`values` continued past its first (left) or last (right) row along the
    last axis by its image of the given parity."""
    if side == 'left':
        return np.concatenate([parity * values[..., :0:-1], values], axis=-1)
    return np.concatenate([values, parity * values[..., -2::-1]], axis=-1)


class TestPadding:

    @pytest.mark.parametrize('padding, expected', [
        (None, ((0, 0), (0, 0))),
        (2, ((2, 2), (2, 2))),
        ((1, 3), ((1, 1), (3, 3))),
        (((1, 2), 3), ((1, 2), (3, 3))),
    ])
    def test_normalization(self, padding, expected):
        grid = Grid(shape=(11, 11), padding=padding)
        assert tuple(grid.padding) == expected

    @pytest.mark.parametrize('padding', [-1, (1, 2, 3), ((5, 6), 0), 1.5])
    def test_invalid(self, padding):
        with pytest.raises(ValueError):
            Grid(shape=(11, 11), padding=padding)

    def test_no_padding(self):
        grid = Grid(shape=(5, 5))
        assert grid.boundary == ()
        assert grid.physical.shape == (5, 5)

    def test_empty_sides_skipped(self):
        grid = Grid(shape=(11, 11), padding=((2, 0), (0, 3)))
        names = [s.name for s in grid.boundary]
        assert names == ['boundary_x_left', 'boundary_y_right']

    @pytest.mark.parametrize('shape, padding', [
        ((12, 10), ((3, 2), (1, 4))),
        ((11, 9, 8), ((3, 2), (2, 2), (1, 3))),
    ])
    def test_partition(self, shape, padding):
        """`physical` and the slabs cover every point exactly once."""
        grid = Grid(shape=shape, padding=padding)
        f = Function(name='f', grid=grid)
        regions = (grid.physical,) + grid.boundary
        Operator([Eq(f, f + 1, subdomain=r) for r in regions])()
        assert np.all(f.data == 1)
        assert sum(np.prod(r.shape) for r in regions) == np.prod(shape)

    def test_corners_in_last_dimension(self):
        """The slabs of the last Dimension span the whole of the others."""
        grid = Grid(shape=(12, 10), padding=((3, 2), (1, 4)))
        slabs = {s.name: s for s in grid.boundary}
        assert slabs['boundary_y_left'].shape == (12, 1)
        assert slabs['boundary_y_right'].shape == (12, 4)
        assert slabs['boundary_x_left'].shape == (3, 5)
        assert slabs['boundary_x_right'].shape == (2, 5)

    def test_pickle(self):
        grid = Grid(shape=(11, 11), padding=((1, 2), (3, 4)))
        _ = grid.physical
        new_grid = pickle.loads(pickle.dumps(grid))
        assert new_grid.padding == grid.padding
        assert new_grid.physical.shape == grid.physical.shape
        assert len(new_grid.boundary) == 4


class TestLowering:

    def test_placement(self):
        """Each Boundary's equations come right after the update of its field."""
        grid = Grid(shape=(11, 11), padding=2)
        u = TimeFunction(name='u', grid=grid)
        v = TimeFunction(name='v', grid=grid)
        eq_u = Eq(u.forward, u + 1, subdomain=grid.physical)
        eq_v = Eq(v.forward, u.forward + 1, subdomain=grid.physical)
        out = lower_boundary([Dirichlet(v), eq_u, eq_v, Dirichlet(u)])

        assert len(out) == 2 + 2*len(grid.boundary)
        assert out[0] is eq_u
        assert [e.subdomain for e in out[1:5]] == list(grid.boundary)
        assert all(e.lhs == u.forward for e in out[1:5])
        assert out[5] is eq_v
        assert all(e.lhs == v.forward for e in out[6:])

    def test_no_boundary(self):
        grid = Grid(shape=(11, 11), padding=2)
        u = TimeFunction(name='u', grid=grid)
        eqs = (Eq(u.forward, u + 1),)
        assert lower_boundary(eqs) == eqs

    def test_sides(self):
        grid = Grid(shape=(11, 11), padding=2)
        x, y = grid.dimensions
        u = TimeFunction(name='u', grid=grid)
        eq = Eq(u.forward, u + 1, subdomain=grid.physical)
        out = lower_boundary([eq, Dirichlet(u, sides=[(y, 'right')])])
        assert [e.subdomain.name for e in out[1:]] == ['boundary_y_right']

    def test_unpadded_side(self):
        grid = Grid(shape=(11, 11), padding=((2, 2), (0, 2)))
        x, y = grid.dimensions
        u = TimeFunction(name='u', grid=grid)
        with pytest.raises(ValueError, match='not a padded side'):
            Dirichlet(u, sides=[(y, 'left')])

    def test_no_padding(self):
        grid = Grid(shape=(11, 11))
        u = TimeFunction(name='u', grid=grid)
        with pytest.raises(ValueError, match='no padding'):
            Sponge(u)

    def test_no_update(self):
        grid = Grid(shape=(11, 11), padding=2)
        u = TimeFunction(name='u', grid=grid)
        v = TimeFunction(name='v', grid=grid)
        eq = Eq(u.forward, u + 1, subdomain=grid.physical)
        with pytest.raises(ValueError, match='no equation updates'):
            Operator([eq, Dirichlet(v)])

    def test_not_physical(self):
        grid = Grid(shape=(11, 11), padding=2)
        u = TimeFunction(name='u', grid=grid)
        with pytest.raises(ValueError, match='outside of `grid.physical`'):
            Operator([Eq(u.forward, u + 1), Dirichlet(u)])

    def test_composition(self):
        """Boundaries reaching the same slab compose in the order given."""
        grid = Grid(shape=(11, 11), padding=2)
        x, y = grid.dimensions
        u = TimeFunction(name='u', grid=grid)
        eq = Eq(u.forward, u + 1, subdomain=grid.physical)
        sponge = Sponge(u, sides=[(x, 'left')])
        out = lower_boundary([eq, sponge, Dirichlet(u, sides=[(y, 'left')])])
        by_region = {e.subdomain.name: e for e in out[1:]}
        profile = sponge.profiles[u]

        # The x layer reaches the y slabs at the corners
        assert set(by_region) == {'boundary_x_left', 'boundary_y_left',
                                  'boundary_y_right'}
        assert by_region['boundary_x_left'].rhs == profile * (u + 1)
        assert by_region['boundary_y_right'].rhs == profile * (u + 1)
        # The Dirichlet condition comes after the sponge, so it wins
        assert by_region['boundary_y_left'].rhs == 0

        out = lower_boundary([eq, Dirichlet(u, sides=[(y, 'left')]), sponge])
        by_region = {e.subdomain.name: e for e in out[1:]}
        assert by_region['boundary_y_left'].rhs == 0 * profile

    def test_shared_equation(self):
        """An equation object a Boundary returns more than once is written once."""
        class Shared(Boundary):

            def __init__(self, field, auxiliary):
                super().__init__(field)
                self.auxiliary = auxiliary
                self.equations = {s: Eq(auxiliary, 1, subdomain=s)
                                  for s in field.grid.boundary}

            def defines(self, eq, region):
                return [self.equations[region], Eq(eq.lhs, 0, subdomain=region)]

        grid = Grid(shape=(11, 11), padding=2)
        v = VectorTimeFunction(name='v', grid=grid)
        f = TimeFunction(name='f', grid=grid)
        eqs = [Eq(c.forward, c + 1, subdomain=grid.physical) for c in v]
        out = lower_boundary(eqs + [Shared(v, f)])
        assert len([e for e in out if e.lhs is f]) == len(grid.boundary)
        assert len(out) == 2 + 3 * len(grid.boundary)

    def test_repr(self):
        grid = Grid(shape=(11, 11), padding=((2, 2), (1, 2)))
        x, y = grid.dimensions
        u = TimeFunction(name='u', grid=grid, space_order=2)
        v = VectorTimeFunction(name='v', grid=grid, space_order=2)
        vx, vy = v
        assert str(Sponge(u, damping=0.01, sides=[(x, 'left'), (y, 'right')])) == \
            'Sponge(u, damping=0.01, sides=[x left, y right])'
        assert str(FreeSurface(u)) == 'FreeSurface(u, side=y left, parity={u: -1})'
        assert str(FreeSurface(v, parity={vx: -1, vy: 1})) == \
            'FreeSurface(v, side=y left, parity={v_x: -1, v_y: 1})'
        assert str(Dirichlet(u)) == \
            'Dirichlet(u, sides=[x left, x right, y left, y right])'
        assert repr([Dirichlet(u)]) == f'[{Dirichlet(u)}]'
        eps = Function(name='eps', grid=grid)
        assert str(Sponge(u, subs={eps: 0})) == \
            'Sponge(u, damping=0.015, sides=[x left, x right, y left, y right], ' \
            'subs={eps: 0})'
        assert str(FreeSurface(u, subs={eps: 0})) == \
            'FreeSurface(u, side=y left, parity={u: -1}, subs={eps: 0})'

    def test_subs(self):
        """
        `subs` applies to the update before `defines`: derivatives of terms
        that vanish disappear, and values may be expressions.
        """
        class Identity(Boundary):

            def defines(self, eq, region):
                return [eq._rebuild(subdomain=region)]

        grid = Grid(shape=(11, 11), padding=2)
        x, y = grid.dimensions
        u = TimeFunction(name='u', grid=grid, space_order=4)
        eps = Function(name='eps', grid=grid, space_order=4)
        delta = Function(name='delta', grid=grid, space_order=4)
        rhs = ((1 + 2*eps) * u.dx2 + Derivative(eps * u.dy, y)
               + (delta * u).dx2 + u.dy2)
        eq = Eq(u.forward, rhs, subdomain=grid.physical)

        out = lower_boundary([eq, Identity(u, subs={eps: 0, delta: 0})])
        assert out[0] is eq
        # No `Derivative(0, y)` left over
        assert all(e.rhs == u.dx2 + u.dy2 for e in out[1:])
        assert all(e.subdomain is r
                   for e, r in zip(out[1:], grid.boundary, strict=True))

        out = lower_boundary([eq, Identity(u, subs={eps: 0, delta: 2*eps + 1})])
        for e in out[1:]:
            assert e.rhs == u.dx2 + ((2*eps + 1) * u).dx2 + u.dy2

        # Evaluated, so that the terms of a vanishing angle vanish with it
        tilted = Eq(u.forward, cos(eps)**2 * u.dx2 + sin(eps) * cos(eps) * u.dxdy,
                    subdomain=grid.physical)
        out = lower_boundary([tilted, Identity(u, subs={eps: 0})])
        assert all(e.rhs == u.dx2 for e in out[1:])

        # Nested values too, once the inner ones are numbers
        nested = Eq(u.forward, cos(sin(eps)) * u.dx2 + sin(2*eps) * u.dxdy
                    + (cos(eps)**2 * u).dy2, subdomain=grid.physical)
        out = lower_boundary([nested, Identity(u, subs={eps: 0})])
        assert all(e.rhs == u.dx2 + u.dy2 for e in out[1:])

        # Composed, each Boundary applies its own substitutions
        out = lower_boundary([eq, Identity(u, subs={eps: 0}),
                              Identity(u, subs={delta: 0})])
        assert all(e.rhs == u.dx2 + u.dy2 for e in out[1:])

    def test_subs_vector(self):
        grid = Grid(shape=(11, 11), padding=2)
        v = VectorTimeFunction(name='v', grid=grid, space_order=4)
        p = TimeFunction(name='p', grid=grid, space_order=4, staggered=NODE)
        eps = Function(name='eps', grid=grid, space_order=4)
        eq = Eq(v.forward, v + grad((1 + eps) * p), subdomain=grid.physical)
        out = lower_boundary([eq, Dirichlet(v, subs={eps: 0})])
        assert len(out) == 1 + len(grid.boundary)
        out = lower_boundary([eq, Sponge(v, subs={eps: 0})])
        for e in out[1:]:
            assert not e.rhs.has(eps)

    @pytest.mark.parametrize('subs', [True, False])
    def test_subs_run(self, subs):
        """
        With an anisotropy only in the padding, substituting it away on the
        slabs gives the isotropic run exactly.
        """
        def run(anisotropic, subs):
            grid = Grid(shape=(31, 31), extent=(30., 30.), padding=8)
            eps = Function(name='eps', grid=grid, space_order=4)
            eps.data[:] = 0.2
            eps.data[8:-8, 8:-8] = 0
            u = TimeFunction(name='u', grid=grid, time_order=2, space_order=4)
            stretch = 1 + 2*eps if anisotropic else 1
            pde = u.dt2 - stretch * u.dx2 - u.dy2
            eq = Eq(u.forward, solve(pde, u.forward), subdomain=grid.physical)
            u.data[0] = u.data[1] = gaussian(grid.shape, (15, 15), 1)
            sponge = Sponge(u, subs={eps: 0} if subs else None)
            Operator([eq, sponge])(time_M=30, dt=0.5)
            return u.data[0]

        reference = run(False, False)
        result = run(True, subs)
        assert np.abs(reference).max() > 0.1
        assert np.array_equal(result, reference) == subs

    def test_custom(self):
        grid = Grid(shape=(11, 11), padding=((1, 2), (3, 0)))
        u = TimeFunction(name='u', grid=grid)
        u.data[:] = 5
        eq = Eq(u.forward, u + 1, subdomain=grid.physical)
        Operator([eq, Dirichlet(u)])(time_M=0)
        expected = np.zeros((11, 11))
        expected[1:-2, 3:] = 6
        assert np.all(u.data[1] == expected)

    def test_vector(self):
        grid = Grid(shape=(11, 11), padding=2)
        v = VectorTimeFunction(name='v', grid=grid)
        eq = Eq(v.forward, v + 1, subdomain=grid.physical)
        out = lower_boundary([eq, Dirichlet(v)])
        assert len(out) == 1 + len(grid.boundary)
        out = lower_boundary([*eq._flatten, Dirichlet(v)])
        assert len(out) == 2 * (1 + len(grid.boundary))


class TestSponge:

    def test_no_sides(self):
        """A layer on no side reaches no slab."""
        grid = Grid(shape=(10, 8), padding=2)
        u = TimeFunction(name='u', grid=grid)
        eq = Eq(u.forward, u + 1, subdomain=grid.physical)
        sponge = Sponge(u, sides=())
        assert sponge.regions == ()
        assert lower_boundary([eq, sponge]) == (eq,)

    def test_profile(self):
        grid = Grid(shape=(10, 8), padding=((3, 2), (0, 4)))
        x, y = grid.dimensions
        u = TimeFunction(name='u', grid=grid)
        sponge = Sponge(u, damping=0.2)

        def factor(depth):
            return np.exp(-(0.2 * depth)**2)

        profile = sponge.profiles[u].data
        assert np.allclose(profile[3:8, :4], 1)
        assert np.isclose(profile[0, 2], factor(3))
        assert np.isclose(profile[9, 0], factor(2))
        assert np.isclose(profile[5, 7], factor(4))
        assert np.isclose(profile[0, 7], factor(3) * factor(4))

    def test_staggered_profile(self):
        """A staggered component reads the profile sampled where it lives."""
        grid = Grid(shape=(10, 8), padding=((3, 2), (0, 4)))
        v = VectorTimeFunction(name='v', grid=grid)
        vx, vy = v
        sponge = Sponge(v, damping=0.2)
        assert sponge.profiles[vx].indices_ref == vx.indices_ref[1:]
        assert sponge.profiles[vy].indices_ref == vy.indices_ref[1:]
        # The half node of `vx` at x=2 is half a point into the left layer
        assert np.isclose(sponge.profiles[vx].data[2, 0], np.exp(-0.1**2))
        assert np.isclose(sponge.profiles[vy].data[2, 0], np.exp(-0.2**2))

        # Regions partition indices: the physical update owns the physical
        # indices, wherever a staggered component lives
        eq = Eq(v.forward, v + 1, subdomain=grid.physical)
        Operator([eq, sponge])(time_M=0)
        for c in v:
            expected = np.array(sponge.profiles[c].data)
            expected[3:8, :4] = 1
            assert np.allclose(c.data[1], expected)

    def test_update(self):
        """
        The update is scaled by the profile on the slabs the layer reaches:
        those of its sides and, at the corners, those of `y`, which span `x`
        whole. The `x` right slab is not reached, and is not updated.
        """
        grid = Grid(shape=(10, 8), padding=((3, 2), (1, 4)))
        x, y = grid.dimensions
        u = TimeFunction(name='u', grid=grid)
        eq = Eq(u.forward, u + 1, subdomain=grid.physical)
        sponge = Sponge(u, damping=0.2, sides=[(x, 'left'), (y, 'right')])
        Operator([eq, sponge])(time_M=0)

        expected = np.array(sponge.profiles[u].data)
        expected[8:, 1:4] = 0
        assert np.allclose(u.data[1], expected)
        assert not np.allclose(expected[:3, 0], 1)

    @pytest.mark.parametrize('direction', ['forward', 'backward'])
    def test_previous_level(self, direction):
        """A second order update has its previous level damped too."""
        grid = Grid(shape=(11, 11), padding=2)
        u = TimeFunction(name='u', grid=grid, time_order=2)
        target, previous = ((u.forward, u.backward) if direction == 'forward'
                            else (u.backward, u.forward))
        eq = Eq(target, 2*u - previous, subdomain=grid.physical)
        sponge = Sponge(u)
        profile = sponge.profiles[u]
        out = lower_boundary([eq, sponge])
        assert all(e.rhs == profile * (2*u - profile * previous) for e in out[1:])

    def test_absorbs(self):
        """The sponge drains the energy a reflecting box keeps."""
        def run(grid, boundaries):
            u = TimeFunction(name='u', grid=grid, time_order=2, space_order=4)
            subdomain = grid.physical if boundaries else None
            eq = Eq(u.forward, solve(u.dt2 - u.laplace, u.forward),
                    subdomain=subdomain)
            u.data[0] = u.data[1] = gaussian(grid.shape, (40, 40), 1)
            Operator([eq] + [b(u) for b in boundaries])(time_M=600, dt=0.5)
            return np.sum(u.data[0]**2)

        absorbed = run(Grid(shape=(81, 81), extent=(80., 80.), padding=20),
                       [Sponge])
        reflected = run(Grid(shape=(81, 81), extent=(80., 80.)), [])
        assert absorbed < 0.1 * reflected


class TestFreeSurface:

    def test_too_thin(self):
        grid = Grid(shape=(11, 11), padding=((0, 0), (1, 0)))
        u = TimeFunction(name='u', grid=grid, space_order=4)
        with pytest.raises(ValueError, match='at least 2'):
            FreeSurface(u)

    def test_parity(self):
        grid = Grid(shape=(11, 11), padding=((0, 0), (2, 0)))
        u = TimeFunction(name='u', grid=grid, space_order=4)
        with pytest.raises(ValueError, match='parity'):
            FreeSurface(u, parity=2)

    @pytest.mark.parametrize('parity', [-1, 1])
    @pytest.mark.parametrize('side', ['left', 'right'])
    def test_image_acoustic(self, parity, side):
        """
        The free surface reproduces, to round-off, the solution on a domain
        twice as deep started from the mirror image of the initial state.
        """
        so, nx, nz, nt, dt = 8, 31, 21, 60, 0.4

        def run(grid, values, subdomain):
            u = TimeFunction(name='u', grid=grid, time_order=2, space_order=so)
            kwargs = {} if subdomain is None else {'subdomain': subdomain}
            eqs = [Eq(u.forward, solve(u.dt2 - u.laplace, u.forward), **kwargs)]
            if subdomain is not None:
                eqs.append(FreeSurface(u, side=(grid.dimensions[-1], side),
                                       parity=parity))
            u.data[0] = u.data[1] = values
            Operator(eqs)(time_M=nt, dt=dt)
            return u.data[0]

        values = gaussian((nx, nz), (15, 5), parity)
        if side == 'right':
            values = values[:, ::-1].copy()
        padding = ((0, 0), (so // 2, 0) if side == 'left' else (0, so // 2))
        grid = Grid(shape=(nx, nz), extent=(nx - 1., nz - 1.), padding=padding)
        result = run(grid, values, grid.physical)

        grid = Grid(shape=(nx, 2*nz - 1), extent=(nx - 1., 2*nz - 2.))
        reference = run(grid, mirrored(values, parity, side), None)
        reference = reference[:, nz-1:] if side == 'left' else reference[:, :nz]

        assert np.abs(reference).max() > 0.1
        assert np.allclose(result, reference, atol=1e-6, rtol=0)

    @pytest.mark.parametrize('side', ['left', 'right'])
    def test_image_staggered(self, side):
        """As `test_image_acoustic`, for a staggered first order system."""
        so, nx, nz, nt, dt = 8, 31, 21, 40, 0.5

        def run(grid, values, subdomain):
            p = TimeFunction(name='p', grid=grid, space_order=so, staggered=NODE)
            v = VectorTimeFunction(name='v', grid=grid, space_order=so)
            kwargs = {} if subdomain is None else {'subdomain': subdomain}
            eqs = [Eq(v.forward, v - dt * grad(p), **kwargs),
                   Eq(p.forward, p - dt * div(v.forward), **kwargs)]
            if subdomain is not None:
                surface = (grid.dimensions[-1], side)
                vx, vz = v
                eqs += [FreeSurface(v, side=surface, parity={p: -1}),
                        FreeSurface(p, side=surface, parity={vx: -1, vz: 1})]
            p.data[0] = values
            Operator(eqs)(time_M=nt)
            return p.data[0]

        values = gaussian((nx, nz), (15, 6), -1)
        if side == 'right':
            values = values[:, ::-1].copy()
        padding = ((0, 0), (so // 2, 0) if side == 'left' else (0, so // 2))
        grid = Grid(shape=(nx, nz), extent=(nx - 1., nz - 1.), padding=padding)
        result = run(grid, values, grid.physical)

        grid = Grid(shape=(nx, 2*nz - 1), extent=(nx - 1., 2*nz - 2.))
        reference = run(grid, mirrored(values, -1, side), None)
        reference = reference[:, nz-1:] if side == 'left' else reference[:, :nz]

        assert np.abs(reference).max() > 0.1
        assert np.allclose(result, reference, atol=1e-6, rtol=0)

    def test_mirrored_coefficient(self):
        """
        A coefficient mirrored with the field inside the derivatives, as in an
        adjoint update, compiles with CIRE and matches the unoptimized run.
        """
        grid = Grid(shape=(31, 31), extent=(30., 30.), padding=((0, 0), (4, 0)),
                    dtype=np.float64)
        b = Function(name='b', grid=grid, space_order=8)
        v = TimeFunction(name='v', grid=grid, time_order=2, space_order=8)
        b.data[:] = 1 + np.random.default_rng(0).random(grid.shape)
        s = grid.stepping_dim.spacing
        eqs = [Eq(v.backward, 2*v - v.forward + (s**2 * b * v).laplace,
                  subdomain=grid.physical),
               FreeSurface(v, parity={v: -1, b: 1})]

        results = []
        for opt in ('advanced', 'noop'):
            v.data[:] = gaussian(grid.shape, (15, 8), -1)
            Operator(eqs, opt=opt)(time_m=1, time_M=30, dt=0.3)
            results.append(v.data.copy())

        assert np.abs(results[1]).max() > 0.1
        assert np.allclose(*results, atol=1e-12, rtol=0)

    def test_with_sponge(self):
        """
        Free surface on top, sponge elsewhere: the surface stays exactly at
        zero across the whole top, corners included.
        """
        so, nbl = 8, 20
        grid = Grid(shape=(81, 61), extent=(80., 60.),
                    padding=((nbl, nbl), (so // 2, nbl)))
        x, y = grid.dimensions
        u = TimeFunction(name='u', grid=grid, time_order=2, space_order=so)
        eq = Eq(u.forward, solve(u.dt2 - u.laplace, u.forward),
                subdomain=grid.physical)
        u.data[0] = u.data[1] = gaussian(grid.shape, (40, 12), -1)
        Operator([eq, Sponge(u, sides=[(x, 'left'), (x, 'right'), (y, 'right')]),
                  FreeSurface(u)])(time_M=400, dt=0.5)
        assert np.abs(u.data[:, :, 0]).max() == 0
        assert np.abs(u.data).max() > 1e-4


class TestMPI:

    @pytest.mark.parallel(mode=[2])
    @pytest.mark.parametrize('topology', [(2, 1), (1, 2)])
    def test_free_surface_image(self, topology, mode):
        so, nx, nz, nt, dt = 8, 31, 21, 60, 0.4

        def run(grid, values, subdomain):
            u = TimeFunction(name='u', grid=grid, time_order=2, space_order=so)
            kwargs = {} if subdomain is None else {'subdomain': subdomain}
            eqs = [Eq(u.forward, solve(u.dt2 - u.laplace, u.forward), **kwargs)]
            if subdomain is not None:
                eqs.append(FreeSurface(u))
            u.data[0] = values
            u.data[1] = values
            Operator(eqs)(time_M=nt, dt=dt)
            return u.data_gather()

        values = gaussian((nx, nz), (15, 5), -1)
        grid = Grid(shape=(nx, nz), extent=(nx - 1., nz - 1.),
                    padding=((0, 0), (so // 2, 0)), topology=topology)
        result = run(grid, values, grid.physical)

        grid = Grid(shape=(nx, 2*nz - 1), extent=(nx - 1., 2*nz - 2.),
                    topology=topology)
        reference = run(grid, mirrored(values, -1, 'left'), None)

        if grid.distributor.myrank == 0:
            assert np.allclose(result, reference[..., nz-1:], atol=1e-6, rtol=0)
