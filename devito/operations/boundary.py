"""
Boundary treatments: the equations a field obeys on the padding of its Grid.

A Grid created with ``padding`` is split into ``grid.physical`` and the slabs
of ``grid.boundary``, which together cover every point exactly once. The
physics is written once, on ``grid.physical``. A Boundary placed among the
equations of an Operator says what its field obeys on the slabs, and
``lower_boundary`` writes it there before any derivative is evaluated.
"""

import numpy as np
import sympy

from devito.finite_differences.elementary import Max, Min, sign
from devito.symbolics import retrieve_derivatives, retrieve_functions, uxreplace
from devito.tools import frozendict
from devito.types import Function

__all__ = ['Boundary', 'FreeSurface', 'Sponge']


class Boundary:

    """
    The equations a field obeys on the boundary slabs of its Grid.

    A Boundary is passed to an Operator alongside the equations. Each
    equation updating `field` must be defined on ``grid.physical``; for each
    of them and each slab of `regions`, the Boundary's equations are written
    right after it. A slab no Boundary reaches is not updated.

    Boundaries reaching the same slab compose in the order they are given:
    the first receives the update as written, each next one the equations
    of its field the previous ones defined there.

    To create a new boundary treatment, subclass Boundary and override
    `defines`.

    Parameters
    ----------
    field : Function or TimeFunction or TensorFunction
        The field the Boundary is for.
    sides : iterable of (Dimension, str), optional
        The (Dimension, 'left' | 'right') sides the Boundary applies to.
        Defaults to every padded side of the Grid.
    subs : dict, optional
        Substitutions applied to each equation before the Boundary defines its
        own from it, e.g. `{epsilon: 0, delta: 0}` to run an isotropic update
        on the slabs of an anisotropic model. Values may be numbers or
        expressions; derivatives of terms that vanish are dropped.

    Examples
    --------
    A Dirichlet condition, a standalone equation on each slab

    >>> from devito import Boundary, Eq, Grid, Operator, TimeFunction
    >>> class Dirichlet(Boundary):
    ...     def defines(self, eq, region):
    ...         return [Eq(eq.lhs, 0, subdomain=region)]
    >>> grid = Grid(shape=(10, 10), padding=2)
    >>> u = TimeFunction(name='u', grid=grid)
    >>> op = Operator([Eq(u.forward, u + 1, subdomain=grid.physical),
    ...                Dirichlet(u)])
    """

    def __init__(self, field, sides=None, subs=None):
        padded = tuple((s.dimension, s.side) for s in field.grid.boundary)
        if not padded:
            raise ValueError(f"{type(self).__name__}: the Grid of `{field.name}` "
                             "has no padding; create it with `padding=...`")
        if sides is None:
            sides = padded
        else:
            sides = tuple(tuple(i) for i in sides)
            for side in sides:
                if side not in padded:
                    raise ValueError(f"{type(self).__name__}: `{side}` is not a "
                                     f"padded side of the Grid; the padded sides "
                                     f"are `{padded}`")
        self.field = field
        self.sides = sides
        self.subs = frozendict(subs or {})

    def __repr__(self):
        kwargs = ', '.join(f'{k}={v}' for k, v in self._repr_kwargs().items())
        return f"{type(self).__name__}({self.field.name}, {kwargs})"

    __str__ = __repr__

    def _repr_kwargs(self):
        """The parameters shown when printing the Boundary, by name."""
        return {'sides': _format_sides(self.sides), **self._subs_kwargs()}

    def _subs_kwargs(self):
        """`subs` as a printable parameter, if set."""
        if not self.subs:
            return {}
        subs = ', '.join(f'{getattr(k, "name", k)}: {v}' for k, v in self.subs.items())
        return {'subs': f'{{{subs}}}'}

    def substitute(self, eq):
        """
        `eq` with `subs` applied simultaneously to its right-hand side,
        derivatives included: those of vanishing terms disappear.
        """
        if not self.subs:
            return eq
        # Into the derivatives too, which `xreplace` would only postpone to
        # their evaluation
        rhs = uxreplace(eq.rhs, self.subs)
        # Evaluated where the values make it numeric, so that, e.g., the terms
        # in `sin(theta)` vanish with `theta`; from the inside out, as each
        # value may make the function around it numeric, e.g. `cos(sin(0))`
        while True:
            numeric = {f: f.func(*f.args) for f in rhs.atoms(sympy.Function)
                       if f.args and all(i.is_Number for i in f.args)}
            numeric = {k: v for k, v in numeric.items() if v != k}
            if not numeric:
                return eq._rebuild(rhs=rhs)
            rhs = uxreplace(rhs, numeric)

    @property
    def grid(self):
        """The Grid of the field."""
        return self.field.grid

    @property
    def regions(self):
        """The slabs the Boundary applies to, in Grid order."""
        return tuple(s for s in self.grid.boundary
                     if (s.dimension, s.side) in self.sides)

    @property
    def layer_regions(self):
        """
        The slabs a layer on `sides` reaches: those of `sides` and, at the
        corners, those of the later Dimensions, which span the earlier ones
        whole. A slab is updated as a whole, so a layer reaching one at a
        corner defines the update across all of it.
        """
        dims = self.grid.dimensions
        if not self.sides:
            return ()
        first = min(dims.index(d) for d, _ in self.sides)
        return tuple(s for s in self.grid.boundary
                     if (s.dimension, s.side) in self.sides
                     or dims.index(s.dimension) > first)

    @property
    def components(self):
        """The scalar Functions making up the field."""
        if self.field.is_Matrix:
            return frozenset(self.field.values())
        return frozenset({self.field})

    def defines(self, eq, region):
        """
        The equations the field obeys on `region`.

        Parameters
        ----------
        eq : Eq
            An equation updating the field: on ``grid.physical`` as written
            by the user or, if Boundaries before this one reach `region`, on
            `region` as they defined it.
        region : BoundarySlab
            One of the slabs of `regions`.

        Returns
        -------
        list of Eq
            Equations defined on `region`, either standalone or derived from
            `eq`.
        """
        raise NotImplementedError


class Sponge(Boundary):

    """
    An absorbing sponge layer, after Cerjan et al. (1985).

    Within the layer both time levels the field's update steps from are
    scaled at every step by

        exp(-(damping * depth)**2)

    with `depth` the number of points into the padding, counted from 1 at
    the first padding point: the update is scaled, and so is the previous
    level it reads, if any (that of a second order in time update). Damping
    the update alone would also damp the field itself, not only its rate of
    change, and reflect. Where layers meet, the factors of all the sides
    reaching a point multiply. The factor is sampled where each component of
    the field lives, so a staggered field reads it unaveraged.

    Parameters
    ----------
    field : Function or TimeFunction or TensorFunction
        The field the Boundary is for.
    damping : float, default=0.015
        Strength of the damping per point of depth.
    sides : iterable of (Dimension, str), optional
        The sides to absorb on. Defaults to every padded side of the Grid.
    subs : dict, optional
        Substitutions applied to the update first, see `Boundary`.
    """

    def __init__(self, field, damping=0.015, sides=None, subs=None):
        super().__init__(field, sides=sides, subs=subs)
        self.damping = damping
        staggers = sorted({_stagger(c) for c in self.components})
        profiles = {k: self._profile(k, i) for i, k in enumerate(staggers)}
        self.profiles = frozendict({c: profiles[_stagger(c)]
                                    for c in self.components})

    @property
    def regions(self):
        return self.layer_regions

    def _repr_kwargs(self):
        return {'damping': self.damping, **super()._repr_kwargs()}

    def _profile(self, stagger, count):
        """The scaling factor, as a Function staggered as `stagger` says."""
        grid = self.grid
        values = np.ones(grid.shape, dtype=grid.dtype)
        for d, side in self.sides:
            axis = grid.dimensions.index(d)
            size = grid.shape[axis]
            left, right = grid.padding[d]
            index = np.arange(size) + (0.5 if stagger[axis] else 0)
            if side == 'left':
                depth = np.maximum(left - index, 0)
            else:
                depth = np.maximum(index - (size - 1 - right), 0)
            factor = np.exp(-(self.damping * depth)**2).astype(grid.dtype)
            values *= factor.reshape([-1 if i == axis else 1
                                      for i in range(grid.dim)])
        suffix = f'{count}' if count else ''
        staggered = tuple(d for d, s in zip(grid.dimensions, stagger, strict=True)
                          if s)
        profile = Function(name=f'{self.field.name}_sponge{suffix}', grid=grid,
                           space_order=0, staggered=staggered or None)
        profile.data[:] = values
        return profile

    def defines(self, eq, region):
        processed = []
        for e in eq._flatten:
            function = e.lhs.function
            factor = self.profiles[function]
            # The level before the current one, in the direction of the update
            if e.lhs == function.forward:
                previous = function.backward
            elif e.lhs == function.backward:
                previous = function.forward
            else:
                previous = None
            rhs = e.rhs
            if previous is not None:
                rhs = rhs.xreplace({previous: factor * previous})
            processed.append(e.func(e.lhs, factor * rhs, subdomain=region))
        return processed


class FreeSurface(Boundary):

    """
    A free surface on one side of the Grid, by the image method.

    The surface lies on the outermost point of the side. On its slab the
    field's update is the physical update with every derivative normal to
    the surface folded back at it: an access past the surface reads the
    mirror image of the accessed function, scaled by its parity. A parity of
    -1 makes the function vanish on the surface (e.g. the pressure), +1
    makes its normal derivative vanish.

    The slab must be at least half the space order wide, so that no stencil
    of the physical region crosses the surface.

    Parameters
    ----------
    field : Function or TimeFunction or TensorFunction
        The field the Boundary is for.
    side : (Dimension, str), optional
        The side of the surface. Defaults to the left side of the last
        Dimension, the top of a seismic model.
    parity : int or dict of {Function: int}, default=-1
        Parity of the image, -1 (odd) or 1 (even). A dict sets it per
        function, and may name functions other than the field, e.g. the
        other fields of a first order system; only the functions it names
        are mirrored.
    subs : dict, optional
        Substitutions applied to the update first, see `Boundary`.
    """

    def __init__(self, field, side=None, parity=-1, subs=None):
        side = side or (field.grid.dimensions[-1], 'left')
        super().__init__(field, sides=(side,), subs=subs)

        if isinstance(parity, dict):
            parity = frozendict(parity)
        else:
            parity = frozendict({c: parity for c in self.components})
        if any(p not in (-1, 1) for p in parity.values()):
            raise ValueError(f"FreeSurface: parity must be -1 or 1, got `{parity}`")
        self.parity = parity

        region, = self.regions
        radius = max(f.space_order // 2 for f in parity)
        if region.width < radius:
            raise ValueError(f"FreeSurface: the slab `{region.name}` is "
                             f"{region.width} points wide, but the stencils "
                             f"reach {radius}; pad the Grid by at least {radius} "
                             f"on that side")

    def _repr_kwargs(self):
        side, = self.sides
        parity = ', '.join(f'{f.name}: {p}' for f, p in self.parity.items())
        return {'side': _format_sides([side])[1:-1], 'parity': f'{{{parity}}}',
                **self._subs_kwargs()}

    def defines(self, eq, region):
        dim = region.dimension
        return [e.func(e.lhs, self._fold(e, dim, region), subdomain=region)
                for e in eq._flatten]

    def _fold(self, eq, dim, region):
        """The right-hand side of `eq` folded back at the surface."""
        lhs, rhs = eq.args

        # The outermost derivatives along `dim`, evaluated
        derivs = {i for i in retrieve_derivatives(rhs) if dim in i.dims}
        derivs -= {i for d in derivs for i in retrieve_derivatives(d.expr)
                   if dim in i.dims}
        derivs = {d: d._eval_at(lhs).evaluate for d in derivs}

        subdim = region.dimension_map[dim]
        surface = 0 if region.side == 'left' else dim.symbolic_max
        mapper = {}
        for f in retrieve_functions(list(derivs.values())):
            try:
                parity = self.parity[f.function]
            except KeyError:
                continue
            axis = f.function.dimensions.index(dim)
            position = f.indices[axis]
            # The staggering of `f`, e.g. `h/2`. A staggered access is lowered
            # by shifting `dim` back by it, so the image is written such that
            # the shift leaves the mirrored point an integer
            stagger = f.function.indices_ref[axis] - dim
            offset = (position - stagger - dim).as_coeff_Mul()[0]
            if region.side == 'left' and offset < 0:
                image = Max(position, -position - 2*stagger)
            elif region.side == 'right' and offset > 0:
                image = Min(position, 2*surface - position - 2*stagger)
            else:
                continue
            factor = 1
            if parity == -1:
                distance = (position - surface) * (1 if region.side == 'left' else -1)
                factor = sign(distance.subs({dim: subdim, dim.spacing: 1}))
            mapper[f] = factor * f.subs({position: image})

        folded = {d: v.subs(mapper) for d, v in derivs.items()}
        return rhs.subs(folded)


def _stagger(function):
    """Whether `function` lives at the half nodes, per space Dimension."""
    return tuple(r != d for r, d in zip(function.indices_ref, function.dimensions,
                                        strict=True) if d.is_Space)


def _format_sides(sides):
    """`sides` as text, e.g. `[x left, y right]`."""
    return '[' + ', '.join(f'{d.name} {side}' for d, side in sides) + ']'
