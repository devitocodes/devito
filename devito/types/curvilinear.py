"""
Curvilinear grids: grids whose nodes are moved vertically by a map.

A CurvilinearGrid works like a Grid for loops, halos, domain decomposition and
SubDomains. Its derivatives are taken w.r.t. the physical coordinates, using the
metric terms of the map (see `devito.finite_differences.curvilinear`).
"""
import math
from collections import namedtuple
from functools import cached_property
from itertools import combinations_with_replacement, product

import numpy as np
import sympy

from devito.mpi import MPI
from devito.tools import generator
from devito.types.dense import Function
from devito.types.dimension import DerivedDimension
from devito.types.grid import Grid

__all__ = ['CurvilinearGrid', 'CurvilinearMap', 'MeshMap', 'TerrainFollowing']

# Names of the computational coordinates, by number of Dimensions
_NAMES = {1: ('xi',), 2: ('xi', 'eta'), 3: ('xi', 'eta', 'zeta')}

# A geometric term whose relative spread is below this is a constant
_CONSTANT_TOLERANCE = 1e-10

# The secant steps of `to_computational`, and the tolerance on its steps relative to
# the vertical spacing
_SECANT_STEPS = 50
_SECANT_TOLERANCE = 1e-12

# A counter that gives the geometric Functions of each grid unique names
_grid_number = generator()

# The geometric terms at the points of one staggering
_MetricTerms = namedtuple('MetricTerms',
                          ('metrics', 'jacobian', 'normal_ratios'))


class CurvilinearMap:

    """
    A map from computational to physical coordinates.

    The map moves each node of a grid vertically, along the last Dimension. The
    lateral coordinates stay the same. A subclass implements `forward`, and may
    override `validate`.

    Parameters
    ----------
    order : int, optional, default=8
        The order of the finite differences and interpolation of the map, and
        the default halo of the geometric Functions of the grid.
    """

    def __init__(self, order=8):
        if order < 2 or order % 2:
            raise ValueError(f"The order of a map is an even number from 2, not {order}")
        self._order = order

    @property
    def order(self):
        """The order of the finite differences and interpolation of the map."""
        return self._order

    def validate(self, grid):
        """
        Check that the map can place the nodes of `grid`.

        Raises
        ------
        ValueError
            If the map cannot place the nodes.
        """

    def forward(self, grid, computational):
        """
        Return the depth of computational points.

        Parameters
        ----------
        grid : CurvilinearGrid
            The grid the map places.
        computational : tuple of ndarray
            The computational coordinates, one array per Dimension of `grid`.
            The arrays must broadcast together.

        Returns
        -------
        ndarray
            The depth, which broadcasts to the shape of the computational
            coordinates.
        """
        raise NotImplementedError


class TerrainFollowing(CurvilinearMap):

    """
    A map whose top row follows a surface, e.g. topography.

    The surface is the row at computational depth 0. Without `depth`, the nodes
    of each column are spread evenly between the surface and the flat bottom of
    the grid:

        z(x, eta) = s(x) + eta * (b - s(x)) / b

    where `s` is the depth of the surface and `b` is the computational depth of
    the last row. With `depth`, the rows flatten over a layer of that thickness
    under the surface:

        z(x, eta) = eta + r + (s(x) - r) * g(eta / depth)

    where `r` is the `reference` depth and `g(t) = 1 - t^3 (10 - 15 t + 6 t^2)`
    falls smoothly from 1 at the surface to 0 at the bottom of the layer, with its
    first two derivatives 0 at both ends. Below the layer, the rows are those of a
    Cartesian grid, shifted down by `r`. A negative vertical origin adds rows above
    the surface, parallel to it.

    Parameters
    ----------
    surface : array_like or callable
        The depth of the surface, positive down: an array with one value per
        lateral grid node, or a function of the lateral coordinates.
    depth : float, optional
        The computational thickness of the layer over which the rows flatten.
        Without it, they flatten down to the bottom of the grid.
    reference : float, optional
        The depth the rows flatten to, with `depth`. Defaults to the middle of the
        range of the surface over the lateral nodes, which stretches the cells of
        the layer and compresses them the least.
    order : int, optional, default=8
        See `CurvilinearMap`.

    Examples
    --------
    >>> import numpy as np
    >>> from devito import CurvilinearGrid, TerrainFollowing
    >>> x = np.linspace(0., 1000., 11)
    >>> elevation = 50.*np.exp(-((x - 500.)/200.)**2)
    >>> grid = CurvilinearGrid(shape=(11, 21), extent=(1000., 1000.),
    ...                        mapping=TerrainFollowing(surface=-elevation))
    >>> z = grid.coordinates[-1]
    >>> float(z.data[5, 0]), float(z.data[5, -1])
    (-50.0, 1000.0)

    Over a layer 500 deep, the rows below it are flat, about 25 above those of the
    computational grid, at the middle of the surface:

    >>> grid = CurvilinearGrid(shape=(11, 21), extent=(1000., 1000.),
    ...                        mapping=TerrainFollowing(-elevation, depth=500.))
    >>> z = grid.coordinates[-1]
    >>> float(z.data[5, 0]), round(float(z.data[0, -1])), round(float(z.data[5, -1]))
    (-50.0, 975, 975)
    """

    def __init__(self, surface, depth=None, reference=None, order=8):
        super().__init__(order)
        if callable(surface):
            self._surface = surface
        else:
            self._surface = np.array(surface, dtype=np.float64)
        if depth is not None and not depth > 0:
            raise ValueError(f"The layer of a TerrainFollowing map has a positive "
                             f"depth, not {depth}")
        self._depth = depth
        self._reference = reference

    @property
    def surface(self):
        """The depth of the surface: an array of node values, or a callable."""
        return self._surface

    @property
    def depth(self):
        """The thickness of the layer over which the rows flatten, or None."""
        return self._depth

    @property
    def reference(self):
        """The depth the rows flatten to, or None for the middle of the surface."""
        return self._reference

    def validate(self, grid):
        if grid.dim < 2:
            raise ValueError("A TerrainFollowing map needs a lateral Dimension")
        if not callable(self._surface) and self._surface.shape != grid.shape[:-1]:
            raise ValueError(f"The surface has shape {self._surface.shape}, expected one "
                             f"value per lateral node, {grid.shape[:-1]}")
        if self._depth is None and _bottom(grid) <= 0:
            raise ValueError("A TerrainFollowing map needs the last row of the grid at "
                             "a positive computational depth")

    def forward(self, grid, computational):
        *lateral, eta = [np.asarray(c, dtype=np.float64) for c in computational]
        surface = self._surface_at(grid, lateral)
        if self._depth is None:
            bottom = _bottom(grid)
            return surface + eta*(bottom - surface)/bottom

        reference = self._reference_depth(grid)
        t = np.clip(eta/self._depth, 0, 1)
        return eta + reference + (surface - reference)*(1 - t**3*(10 - 15*t + 6*t**2))

    def _reference_depth(self, grid):
        """The depth the rows flatten to: `reference`, or the middle of the surface."""
        if self._reference is not None:
            return float(self._reference)
        if callable(self._surface):
            lateral = np.meshgrid(*[float(o) + float(h)*np.arange(n) for o, h, n in
                                    zip(grid.origin[:-1], grid.spacing[:-1],
                                        grid.shape[:-1], strict=True)],
                                  indexing='ij', sparse=True)
            values = self._surface_at(grid, lateral)
        else:
            values = self._surface
        return (float(np.min(values)) + float(np.max(values)))/2

    def _surface_at(self, grid, lateral):
        """Return the depth of the surface at the lateral coordinates `lateral`."""
        if callable(self._surface):
            shape = np.broadcast_shapes(*(np.shape(v) for v in lateral))
            return np.broadcast_to(np.asarray(self._surface(*lateral), dtype=np.float64),
                                   shape)

        positions = [(v - float(o))/float(h)
                     for v, o, h in zip(lateral, grid.origin[:-1], grid.spacing[:-1],
                                        strict=True)]
        return _interpolate(self._surface, positions, self.order)


class MeshMap(CurvilinearMap):

    """
    A map given by the depth of every node of a mesh.

    Depths between nodes are interpolated. Across the lateral padding, each row
    keeps its depth at the edge of the mesh, e.g. flat across absorbing layers.
    Past the edges of that, the depth is extended by odd reflection, which keeps
    linear trends, e.g. the spacing of the rows above and below the mesh. The rows
    of the mesh may bend, e.g. to follow a seabed, as long as the depth increases
    down each column.

    Parameters
    ----------
    depth : array_like
        The depth of each node, positive down, with the shape of the mesh. It is
        only read in slices, so it can be a memory map.
    padding : tuple of int, optional
        The number of grid nodes before the mesh along each Dimension, e.g. for
        absorbing layers. Defaults to 0.
    order : int, optional, default=8
        See `CurvilinearMap`.

    Examples
    --------
    >>> import numpy as np
    >>> from devito import CurvilinearGrid, MeshMap
    >>> x, eta = np.meshgrid(np.linspace(0., 100., 11), np.linspace(0., 100., 11),
    ...                      indexing='ij')
    >>> grid = CurvilinearGrid(shape=(11, 11), extent=(100., 100.),
    ...                        mapping=MeshMap(eta + .1*x))
    >>> float(grid.coordinates[-1].data[-1, 0])
    10.0
    """

    def __init__(self, depth, padding=None, order=8):
        super().__init__(order)
        self._depth = depth
        self._padding = tuple(padding or (0,)*np.ndim(depth))

    @property
    def depth(self):
        """The depth of the nodes of the mesh."""
        return self._depth

    @property
    def padding(self):
        """The number of grid nodes before the mesh along each Dimension."""
        return self._padding

    @property
    def shape(self):
        """The shape of the mesh."""
        return np.shape(self._depth)

    def validate(self, grid):
        if len(self.shape) != grid.dim or len(self._padding) != grid.dim:
            raise ValueError(f"The mesh has {len(self.shape)} Dimensions and padding "
                             f"{self._padding}, the grid {grid.dim} Dimensions")
        if any(p + n > s for p, n, s in zip(self._padding, self.shape, grid.shape,
                                            strict=True)):
            raise ValueError(f"The mesh of shape {self.shape}, after the padding "
                             f"{self._padding}, does not fit the grid {grid.shape}")

    def forward(self, grid, computational):
        # The mesh, flat across the lateral padding, from the first node of the grid
        *lateral, vertical = self._padding
        widths = [(p, s - p - n) for p, s, n in zip(lateral, grid.shape[:-1],
                                                    self.shape[:-1], strict=True)]
        depth = _EdgePadded(self._depth, widths + [(0, 0)])
        positions = [(np.asarray(c, dtype=np.float64) - float(o))/float(h)
                     for c, o, h in zip(computational, grid.origin, grid.spacing,
                                        strict=True)]
        positions[-1] = positions[-1] - vertical
        return _interpolate(depth, positions, self.order)


class _EdgePadded:

    """
    An array padded by its edge values, read by slices only, e.g. from a memory map.

    Parameters
    ----------
    values : array_like
        The array, read by slices only.
    widths : list of tuple of int
        The number of edge values before and after the array along each axis.
    """

    def __init__(self, values, widths):
        self._values = values
        self._widths = tuple(widths)

    @property
    def shape(self):
        """The shape of the padded array."""
        return tuple(n + a + b for n, (a, b) in zip(np.shape(self._values),
                                                    self._widths, strict=True))

    def __getitem__(self, slices):
        # The indices of the array each slice reads, its edges repeated
        indices = [np.clip(np.arange(s.start - a, s.stop - a), 0, n - 1)
                   for s, n, (a, _) in zip(slices, np.shape(self._values), self._widths,
                                           strict=True)]
        window = np.asarray(self._values[tuple(slice(int(i.min()), int(i.max()) + 1)
                                               for i in indices)])
        for axis, i in enumerate(indices):
            window = np.take(window, i - i.min(), axis=axis)
        return window


def _bottom(grid):
    """Return the computational depth of the last row of `grid`."""
    return float(grid.origin[-1]) + float(grid.extent[-1])


def _interpolate(values, positions, order):
    """
    Interpolate tabulated values at fractional indices, with Lagrange
    polynomials.

    Past the edges of `values`, the values are extended by odd reflection,
    `v(-i) = 2 v(0) - v(i)`, which keeps linear trends. Only the part of
    `values` that the stencils read is loaded.

    Parameters
    ----------
    values : array_like
        The tabulated values, read by slices only.
    positions : list of ndarray
        The fractional indices along each axis of `values`. They must broadcast
        together.
    order : int
        The number of Lagrange points along each axis.

    Returns
    -------
    ndarray
        The interpolated values, of the broadcast shape of `positions`.
    """
    positions = [np.asarray(p, dtype=np.float64) for p in positions]
    shape = np.shape(values)

    # Load only the part of `values` that the stencils read, and pad it by odd
    # reflection as far as they reach past its edges
    starts = [max(0, int(np.floor(p.min(initial=0))) - order) for p in positions]
    stops = [min(n, int(np.ceil(p.max(initial=0))) + order + 1)
             for p, n in zip(positions, shape, strict=True)]
    window = np.asarray(values[tuple(slice(a, b) for a, b in zip(starts, stops,
                                                                 strict=True))],
                        dtype=np.float64)
    # How far the stencils reach past the edges of `values`
    reach = max([int(np.ceil(max(-p.min(initial=0), p.max(initial=0) - n + 1))) + order
                 for p, n in zip(positions, shape, strict=True)] + [0])
    window = np.pad(window, reach, mode='reflect', reflect_type='odd')
    positions = [p - start + reach for p, start in zip(positions, starts, strict=True)]

    # The interpolation is separable if each position varies along its own axis only
    separable = all(size == 1 for k, p in enumerate(positions)
                    for axis, size in enumerate(np.shape(p)) if axis != k)
    if separable:
        # Interpolate one axis at a time
        for axis, p in enumerate(positions):
            window = _interpolate_axis(window, axis, p.ravel(), order)
        return window.reshape(np.broadcast_shapes(*(np.shape(p) for p in positions)))

    # Scattered positions: sum the tensor product of the weights along each axis
    positions = np.broadcast_arrays(*positions)
    stencils = [_lagrange(p, order) for p in positions]
    out = 0
    for taps in product(range(order), repeat=len(positions)):
        weight = np.prod([w[k] for k, (_, w) in zip(taps, stencils, strict=True)],
                         axis=0)
        index = tuple(first + k for k, (first, _) in zip(taps, stencils, strict=True))
        out = out + weight*window[index]
    return out


def _interpolate_axis(values, axis, positions, order):
    """Interpolate `values` along `axis` at the fractional indices `positions`."""
    first, weights = _lagrange(positions, order)
    moved = np.moveaxis(values, axis, 0)
    out = sum(w[(slice(None),) + (None,)*(moved.ndim - 1)]*moved[first + k]
              for k, w in enumerate(weights))
    return np.moveaxis(out, 0, axis)


def _lagrange(positions, order):
    """
    Return the Lagrange stencils of `order` points around `positions`.

    The result is the index of the first point of each stencil, and the weights,
    one array per point.
    """
    first = np.floor(positions).astype(np.int64) - (order - 1)//2
    offset = positions - first
    nodes = range(order)
    weights = [np.prod([(offset - m)/(k - m) for m in nodes if m != k], axis=0)
               for k in nodes]
    return first, weights


def _difference(values, axis, spacing, order):
    """
    Return the centered first derivative of `values` along `axis`.

    The stencil has order `order`, so the result is `order//2` points shorter at
    each end.
    """
    radius = order//2
    offsets = range(-radius, radius + 1)
    weights = sympy.finite_diff_weights(1, offsets, 0)[1][-1]
    size = values.shape[axis]

    out = 0
    for offset, weight in zip(offsets, weights, strict=True):
        index = [slice(None)]*values.ndim
        index[axis] = slice(radius + offset, size - radius + offset)
        out = out + float(weight)*values[tuple(index)]
    return out/spacing


def _crop(values, radius, axes):
    """Remove `radius` points at each end of the axes `axes` of `values`."""
    return values[tuple(slice(radius, values.shape[a] - radius) if a in axes
                        else slice(None) for a in range(values.ndim))]


class CurvilinearGrid(Grid):

    """
    A grid whose nodes are moved vertically by a CurvilinearMap.

    The shape, spacing, extent and origin are those of the computational grid.
    Loops, halos, domain decomposition and SubDomains work as on a Grid.

    Derivatives along the Dimensions, e.g. `u.dx` or `u.laplace`, are w.r.t. the
    physical coordinates. Derivatives along the `computational_dimensions`, e.g.
    `u.diff(xi)`, are w.r.t. the computational coordinates. Transposes, `.T` and
    the injection of a SparseFunction, are adjoints in the inner product
    `sum(J*u*v)`, where `J` is the Jacobian of the map.

    Parameters
    ----------
    shape : tuple of int
        Shape of the computational domain in grid points.
    mapping : CurvilinearMap
        The map from computational to physical coordinates.
    extent : tuple of float, optional
        Extent of the computational domain, 1 in all Dimensions by default.
    origin : tuple of float, optional
        Computational coordinates of the origin, 0 in all Dimensions by default.
    halo : int, optional
        The halo of the geometric Functions, at least the order of the map, which it
        defaults to. A stencil that reads them further, e.g. a derivative of a
        derivative, needs a deeper one.
    **kwargs
        The other parameters of Grid.

    Notes
    -----
    The geometric terms are computed on first use with collective MPI calls,
    so every rank must use them, as it does when building the same Operator.

    Examples
    --------
    >>> import numpy as np
    >>> from devito import CurvilinearGrid, TerrainFollowing
    >>> x = np.linspace(0., 500., 11)
    >>> grid = CurvilinearGrid(shape=(11, 11), extent=(500., 500.),
    ...                        mapping=TerrainFollowing(-20.*np.sin(x/100.)))
    >>> x, z = grid.dimensions
    >>> xi, eta = grid.computational_dimensions
    >>> sorted(str(m) for m in grid.metrics.values() if not m.is_Function)
    ['0', '1']
    >>> grid.metrics[(x, eta)].name.startswith('eta_x_g')
    True
    """

    is_Curvilinear = True

    def __init__(self, shape, mapping, extent=None, origin=None, halo=None, **kwargs):
        if not isinstance(mapping, CurvilinearMap):
            raise TypeError(f"The mapping must be a CurvilinearMap, not {type(mapping)}")
        halo = mapping.order if halo is None else halo
        if halo < mapping.order:
            raise ValueError(f"The halo of the geometric Functions, {halo}, is less than "
                             f"the order of the map, {mapping.order}")
        super().__init__(shape, extent=extent, origin=origin, **kwargs)
        if self.dim not in _NAMES:
            raise ValueError(f"A CurvilinearGrid has 1 to 3 Dimensions, not {self.dim}")
        self._mapping = mapping
        self._halo = halo
        mapping.validate(self)

        self._computational_dimensions = tuple(
            DerivedDimension(name, d)
            for name, d in zip(_NAMES[self.dim], self.dimensions, strict=True)
        )

        # A suffix for the names of the geometric Functions of this grid
        self._suffix = f'_g{_grid_number()}'

        # The geometric Functions, made by `_term` or `copy_term`
        self._geometric = []
        # The geometric terms of each staggering, computed on first use
        self._metric_cache = {}
        self._curvature_cache = {}
        self._cofactor_cache = {}
        self._laplacian_cache = {}
        # The depths of each staggering, and the geometric terms computed from them,
        # each keyed by its expression
        self._depth_cache = {}
        self._stencil_cache = {}

    @property
    def computational_dimensions(self):
        """
        The computational coordinates, one per Dimension, e.g. `xi` for `x`.

        A derivative along one of them is the derivative of a Grid.
        """
        return self._computational_dimensions

    @property
    def mapping(self):
        """The map from computational to physical coordinates."""
        return self._mapping

    @property
    def halo(self):
        """The halo of the geometric Functions."""
        return self._halo

    @cached_property
    def coordinates(self):
        """The physical coordinates of the nodes, one Function per Dimension."""
        mesh = np.meshgrid(*self._vectors((), self._halo), indexing='ij', sparse=True)
        return tuple(self._function(f'{d.name}_coord', c, ())
                     for d, c in zip(self.dimensions, self._physical(mesh), strict=True))

    def physical_points(self, staggered=()):
        """
        Return the physical coordinates of the points of this rank.

        Parameters
        ----------
        staggered : tuple of Dimension, optional
            The Dimensions along which the points are half a cell off the nodes.
            Empty for the nodes.

        Returns
        -------
        tuple of ndarray
            One array per Dimension, with the local shape of the grid.
        """
        mesh = np.meshgrid(*self._vectors(staggered, 0), indexing='ij', sparse=True)
        return self._physical(mesh)

    @property
    def metrics(self):
        """
        The metric terms `d xi_j/d x_i` at the nodes.

        They are keyed by `(x_i, xi_j)`. For example, `(x, eta)` is `d eta/d x`.
        """
        return self._metric_terms(()).metrics

    @property
    def jacobian(self):
        """The Jacobian `J = det(d x/d xi)` at the nodes."""
        return self._metric_terms(()).jacobian

    def metrics_at(self, location):
        """
        Return the metric terms `d xi_j/d x_i` at a node or a half point.

        They are keyed by `(x_i, xi_j)`, as in `metrics`.

        Parameters
        ----------
        location : dict of {Dimension: expr}
            The point, e.g. `{x: x + h_x/2}`. Along the Dimensions it leaves
            out, the point is at the node.

        Returns
        -------
        dict
            Each term is a Function indexed at `location`, or a number if it is
            constant.
        """
        staggered, shifts = self._staggering(location)
        metrics = self._metric_terms(staggered).metrics
        return {k: _shifted(v, shifts) for k, v in metrics.items()}

    def jacobian_at(self, location):
        """
        Return the Jacobian `J = det(d x/d xi)` at a node or a half point.

        Parameters
        ----------
        location : dict of {Dimension: expr}
            The point (see `metrics_at`).

        Returns
        -------
        Function or number
            The Jacobian indexed at `location`, or a number if it is constant.
        """
        staggered, shifts = self._staggering(location)
        return _shifted(self._metric_terms(staggered).jacobian, shifts)

    def normal_ratios_at(self, location):
        """
        Return the ratios `n_i/n_z` of the normal to the grid rows.

        The normal `n` is the gradient of the last computational coordinate.
        There is one ratio for each lateral Dimension. In the halo, they hold the
        values of the map past the edges of the grid.

        Parameters
        ----------
        location : dict of {Dimension: expr}
            The point (see `metrics_at`).

        Returns
        -------
        dict
            One ratio per lateral Dimension: a Function indexed at `location`,
            or a number if it is constant.
        """
        staggered, shifts = self._staggering(location)
        ratios = self._metric_terms(staggered).normal_ratios
        return {k: _shifted(v, shifts) for k, v in ratios.items()}

    def cofactors_at(self, location):
        """
        Return the metric terms scaled by the Jacobian, `J d xi_j/d x_i`, at a node
        or a half point.

        They are the cofactors of the Jacobian matrix of the map, the weights of
        the transpose of a derivative (see `devito.finite_differences.curvilinear`),
        keyed by `(x_i, xi_j)`, as in `metrics`.

        Parameters
        ----------
        location : dict of {Dimension: expr}
            The point (see `metrics_at`).

        Returns
        -------
        dict
            Each term is a Function indexed at `location`, or a number if it is
            constant.
        """
        staggered, shifts = self._staggering(location)
        cofactors = self._cofactor_terms(staggered)
        return {k: _shifted(v, shifts) for k, v in cofactors.items()}

    def laplacian_coefficients_at(self, location):
        """
        Return the coefficients `J sum_i (d xi_j/d x_i)(d xi_k/d x_i)` of the
        Laplacian along the computational Dimensions, at a node or a half point.

        With them, `div(grad(u)) = 1/J sum_jk d/d xi_j (c_jk d u/d xi_k)`, where every
        derivative is along a computational Dimension.

        Parameters
        ----------
        location : dict of {Dimension: expr}
            The point (see `metrics_at`).

        Returns
        -------
        dict
            The coefficients keyed by `(xi_j, xi_k)`, with both orders of `xi_j` and
            `xi_k`. Each is a Function indexed at `location`, or a number if it is
            constant.
        """
        staggered, shifts = self._staggering(location)
        coefficients = self._laplacian_terms(staggered)
        return {k: _shifted(v, shifts) for k, v in coefficients.items()}

    def curvatures_at(self, location):
        """
        Return the second derivatives `d^2 xi_j/(d x_i d x_l)` at a node or a
        half point.

        Parameters
        ----------
        location : dict of {Dimension: expr}
            The point (see `metrics_at`).

        Returns
        -------
        dict
            The terms keyed by `(x_i, x_l, xi_j)`, with both orders of `x_i` and
            `x_l`. Each is a Function indexed at `location`, or a number if it
            is constant.
        """
        staggered, shifts = self._staggering(location)
        curvatures = self._curvature_terms(staggered)
        return {k: _shifted(v, shifts) for k, v in curvatures.items()}

    @cached_property
    def metric_norms(self):
        """
        The norm of the gradient of each computational coordinate, `|grad xi_j|`,
        at the nodes.

        A wave of speed `c` crosses the computational coordinate `xi_j` at most at
        the speed `c*|grad xi_j|`. Each norm is a Function, or a number if it is
        constant.
        """
        # Computing the metric terms is collective, so every rank does it
        metrics = self.metrics
        norms = []
        for computational in self.computational_dimensions:
            squares = sum(np.asarray(t._data_with_inhalo, dtype=np.float64)**2
                          if t.is_Function else float(t)**2
                          for (_, j), t in metrics.items() if j is computational)
            values = np.broadcast_to(np.sqrt(squares), self._shape_with_halo)
            norms.append(self._term(f'norm_{computational.name}', values, 1, ()))
        return tuple(norms)

    @cached_property
    def cell_spacing(self):
        """
        The physical cell size at each node of this rank, used for the stability
        condition.

        It is `sqrt(d/t)`, where `d` is the number of Dimensions and `t` the trace of
        the metric tensor scaled by the grid spacing, `sum_j |grad xi_j|^2/h_j^2`. On
        a Cartesian grid of unequal spacings, it is the rule `sum_j 1/h_j^2`. The
        cross terms add nothing at the shortest wavelengths, where centered first
        derivatives vanish.
        """
        # Computing the metric terms is collective, so every rank does it
        metrics = self.metrics
        # The metric terms scaled by the spacing, one matrix per node, whose squares
        # sum to the trace of the metric tensor
        matrix = np.empty(self.shape_local + (self.dim, self.dim))
        for (physical, computational), term in metrics.items():
            i = self.dimensions.index(physical)
            j = self.computational_dimensions.index(computational)
            values = np.asarray(term.data, dtype=np.float64) if term.is_Function \
                else float(term)
            matrix[..., j, i] = values/float(self.spacing[j])

        return np.sqrt(self.dim/np.sum(matrix**2, axis=(-2, -1)))

    @cached_property
    def min_spacing(self):
        """The smallest physical cell size (see `cell_spacing`)."""
        spacing = self.cell_spacing
        minimum = spacing.min() if spacing.size else np.inf
        return self.dtype(self._reduce(minimum, MPI.MIN))

    @cached_property
    def curved_rows(self):
        """
        The number of rows, from the first, within which the geometric terms vary.

        Below them, the map shifts the rows of a Cartesian grid, at the nodes and the
        half points, and every geometric term is a constant (see `constant_rows`). It
        is the number of rows of the grid if the map bends the rows down to the last.
        """
        size = self.shape[-1]
        # The range of the shift `z - eta` along each row of this rank, at the nodes
        # (even entries) and the half points (odd entries)
        low, high = np.full(2*size, np.inf), np.full(2*size, -np.inf)
        if not self.distributor.loc_empty:
            rows = 2*np.asarray(self.distributor.glb_numb[-1])
            lateral = tuple(range(self.dim - 1))
            for half, staggered in enumerate(((), self.dimensions)):
                mesh = np.meshgrid(*self._vectors(staggered, 0), indexing='ij',
                                   sparse=True)
                shape = np.broadcast_shapes(*(np.shape(m) for m in mesh))
                shift = np.broadcast_to(self._mapping.forward(self, mesh) - mesh[-1],
                                        shape)
                low[rows + half] = shift.min(axis=lateral)
                high[rows + half] = shift.max(axis=lateral)
        if self.distributor.is_parallel:
            self.comm.Allreduce(MPI.IN_PLACE, low, op=MPI.MIN)
            self.comm.Allreduce(MPI.IN_PLACE, high, op=MPI.MAX)

        # The rows whose shift differs from that of the last row
        last = low[-2]
        scale = max(np.abs(low).max(), np.abs(high).max(), float(self.spacing[-1]))
        tolerance = _CONSTANT_TOLERANCE*scale
        bent = (high - low > tolerance) | (np.abs(low - last) > tolerance) | \
            (np.abs(high - last) > tolerance)
        if not bent.any():
            return 0
        # The geometric terms take differences of the map, and the curvatures
        # differences of those, `order//2` rows away each
        return min(size, int(np.flatnonzero(bent)[-1])//2 + self._mapping.order + 1)

    def constant_rows(self, function):
        """
        Return where a geometric Function of the grid is a constant: the last
        Dimension, the first row from which it is, below `curved_rows`, and the
        constant, or None if it is not.

        An Operator computes those rows in loops of their own, with the constant.

        Parameters
        ----------
        function : Function
            A Function, e.g. a metric term, or a copy of one (see `copy_term`).
        """
        if function not in self._geometric or self.curved_rows >= self.shape[-1]:
            return None
        value = self._constant_value(function, self.curved_rows)
        if value is None:
            return None
        return self.dimensions[-1], self.curved_rows, value

    def copy_term(self, term, name):
        """
        Return a copy of the geometric Function `term`, named `name`, e.g. to change
        its values next to a boundary, a geometric Function of the grid in turn (see
        `constant_rows`).

        Parameters
        ----------
        term : Function
            A geometric Function of the grid, e.g. of `jacobian_at`.
        name : str
            The name of the copy.
        """
        if term not in self._geometric:
            raise ValueError(f"`{term}` is not a geometric Function of the grid")
        left, right = term.halo[-1]
        copy = Function(name=name, grid=self, staggered=term.staggered,
                        space_order=(term.space_order, left, right), dtype=term.dtype)
        copy.data_with_halo[:] = term.data_with_halo
        self._geometric.append(copy)
        return copy

    def _constant_value(self, function, first):
        """
        The value of `function` on the rows from `first`, or None if it varies
        there, up to its roundoff.
        """
        low, high = np.inf, -np.inf
        if not self.distributor.loc_empty:
            rows = np.asarray(self.distributor.glb_numb[-1])
            below = function.data_local[..., rows >= first]
            if below.size:
                low, high = float(below.min()), float(below.max())
        low, high = self._reduce(low, MPI.MIN), self._reduce(high, MPI.MAX)
        # Its roundoff, at the precision of the grid, relative to the largest value
        scale = self._reduce(np.abs(function.data_local).max(initial=0), MPI.MAX)
        tolerance = max(_CONSTANT_TOLERANCE, 8*np.finfo(self.dtype).eps)*max(scale, 1)
        if high - low > tolerance:
            return None
        value = (low + high)/2
        nearest = round(value)
        if abs(value - nearest) <= tolerance:
            return sympy.Integer(nearest)
        return sympy.Float(value)

    def to_computational(self, points):
        """
        Return the computational coordinates of physical points.

        The lateral coordinates do not change. The depth is found along the
        column of each point: a bisection over the rows finds the two rows
        around it, and secant steps on the map refine the depth between them.
        Points above the first row or below the last row are extrapolated.

        Parameters
        ----------
        points : array_like
            The physical points, of shape `(npoint, ndim)`.

        Returns
        -------
        ndarray
            The computational coordinates, of shape `(npoint, ndim)`.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, self.dim)
        *lateral, depth = points.T
        h = float(self.spacing[-1])
        first = float(self.origin[-1])

        def misfit(eta):
            """The depth of the map at `eta` in each column, minus the depth."""
            return self._mapping.forward(self, (*lateral, eta)) - depth

        # The rows `low` and `low + 1` around each point, or the first or last two
        # rows if the point is outside the grid. The depth increases down a column
        low = np.zeros(len(points), dtype=np.int64)
        high = np.full(len(points), self.shape[-1] - 1, dtype=np.int64)
        while np.any(high - low > 1):
            middle = (low + high)//2
            above = misfit(first + h*middle) <= 0
            low = np.where(above, middle, low)
            high = np.where(above, high, middle)

        # Secant steps from the two rows, which converge as the map is smooth. Each
        # point stops on its own, so that its result does not depend on the others
        eta0, eta1 = first + h*low, first + h*(low + 1)
        misfit0, misfit1 = misfit(eta0), misfit(eta1)
        active = misfit1 != misfit0
        for _ in range(_SECANT_STEPS):
            if not np.any(active):
                break
            step = np.where(active, misfit1*(eta1 - eta0) /
                            np.where(active, misfit1 - misfit0, 1), 0)
            eta0, misfit0 = eta1, misfit1
            eta1 = eta1 - step
            misfit1 = misfit(eta1)
            active &= (np.abs(step) > _SECANT_TOLERANCE*h) & (misfit1 != misfit0)
        return np.stack([*lateral, eta1], axis=1)

    def to_physical(self, points):
        """
        Return the physical coordinates of computational points.

        Parameters
        ----------
        points : array_like
            The computational points, of shape `(npoint, ndim)`.

        Returns
        -------
        ndarray
            The physical coordinates, of shape `(npoint, ndim)`.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, self.dim)
        return np.stack(self._physical(tuple(points.T)), axis=1)

    def _physical(self, computational):
        """
        Return the physical coordinates of computational coordinates: the
        lateral coordinates unchanged, and the depth given by the map.
        """
        *lateral, _ = computational
        return np.broadcast_arrays(*lateral, self._mapping.forward(self, computational))

    def _metric_terms(self, staggered):
        """Return the `_MetricTerms` at the points staggered along `staggered`."""
        staggered = tuple(d for d in self.dimensions if d in staggered)
        if staggered in self._metric_cache:
            return self._metric_cache[staggered]

        # The Jacobian matrix `d x_i/d xi_j` of the map, and its inverse, over the
        # halo too
        matrix = self._map_derivatives(staggered, self._halo)
        jacobian = np.linalg.det(matrix)
        self._check_jacobian(self._domain(jacobian))
        inverse = np.linalg.inv(matrix)

        scale = self._reduce(np.abs(self._domain(inverse)).max(initial=0), MPI.MAX)
        metrics = {}
        for i, j in product(range(self.dim), repeat=2):
            physical, computational = self.dimensions[i], self.computational_dimensions[j]
            metrics[(physical, computational)] = self._term(
                f'{computational.name}_{physical.name}', inverse[..., j, i], scale,
                staggered)
        # The normal ratios. Their roundoff is relative to 1
        z = self.dim - 1
        normal_ratios = {self.dimensions[i]: self._term(
            f'n_{self.dimensions[i].name}', inverse[..., z, i]/inverse[..., z, z], 1,
            staggered) for i in range(z)}
        terms = _MetricTerms(metrics, self._term('jacobian', jacobian, 0, staggered),
                             normal_ratios)

        self._metric_cache[staggered] = terms
        return terms

    def _cofactor_terms(self, staggered):
        """
        Return the terms `J d xi_j/d x_i` at the points staggered along `staggered`.
        """
        staggered = tuple(d for d in self.dimensions if d in staggered)
        if staggered in self._cofactor_cache:
            return self._cofactor_cache[staggered]

        matrix = self._map_derivatives(staggered, self._halo)
        cofactors = np.linalg.det(matrix)[..., None, None]*np.linalg.inv(matrix)

        scale = self._reduce(np.abs(self._domain(cofactors)).max(initial=0), MPI.MAX)
        metric_terms = self._metric_terms(staggered)
        terms = {}
        for i, j in product(range(self.dim), repeat=2):
            physical, computational = self.dimensions[i], self.computational_dimensions[j]
            metric = metric_terms.metrics[(physical, computational)]
            if metric.is_Number:
                # A multiple of the Jacobian, which is already stored
                terms[(physical, computational)] = metric*metric_terms.jacobian
                continue
            terms[(physical, computational)] = self._term(
                f'j{computational.name}_{physical.name}', cofactors[..., j, i], scale,
                staggered)

        self._cofactor_cache[staggered] = terms
        return terms

    def _laplacian_terms(self, staggered):
        """
        Return the coefficients of the Laplacian along the computational Dimensions
        at the points staggered along `staggered` (see `laplacian_coefficients_at`).
        """
        staggered = tuple(d for d in self.dimensions if d in staggered)
        if staggered in self._laplacian_cache:
            return self._laplacian_cache[staggered]

        matrix = self._map_derivatives(staggered, self._halo)
        inverse = np.linalg.inv(matrix)
        values = np.linalg.det(matrix)[..., None, None] * \
            np.einsum('...ji,...ki->...jk', inverse, inverse)

        scale = self._reduce(np.abs(self._domain(values)).max(initial=0), MPI.MAX)
        coefficients = {}
        for j, k in combinations_with_replacement(range(self.dim), 2):
            xj, xk = self.computational_dimensions[j], self.computational_dimensions[k]
            term = self._term(f'c_{xj.name}{xk.name}', values[..., j, k], scale,
                              staggered)
            coefficients[(xj, xk)] = coefficients[(xk, xj)] = term

        self._laplacian_cache[staggered] = coefficients
        return coefficients

    def _curvature_terms(self, staggered):
        """
        Return the second derivatives `d^2 xi_j/(d x_i d x_l)` at the points
        staggered along `staggered`.
        """
        staggered = tuple(d for d in self.dimensions if d in staggered)
        if staggered in self._curvature_cache:
            return self._curvature_cache[staggered]

        # The Jacobian matrix `A` of the map, with `radius` extra points so that it
        # can be differentiated again
        radius = self._mapping.order//2
        axes = set(range(self.dim))
        matrix = self._map_derivatives(staggered, radius + self._halo)
        inverse = np.linalg.inv(_crop(matrix, radius, axes))

        # With `M = A^-1`: `d M/d xi_k = -M (d A/d xi_k) M`, so
        # `d^2 xi_j/(d x_i d x_l) = sum_k M_kl (d M/d xi_k)_ji`
        hessian = 0
        for k in range(self.dim):
            derivative = _crop(_difference(matrix, k, float(self.spacing[k]),
                                           self._mapping.order), radius, axes - {k})
            change = -np.einsum('...ja,...ab,...bi->...ji', inverse, derivative, inverse)
            hessian = hessian + inverse[..., k, None, None, :]*change[..., None]

        # The roundoff of the metric terms over one cell
        scale = max(self._reduce(np.abs(self._domain(inverse)).max(initial=0), MPI.MAX) /
                    min(float(h) for h in self.spacing),
                    self._reduce(np.abs(self._domain(hessian)).max(initial=0), MPI.MAX))
        curvatures = {}
        for i, l in combinations_with_replacement(range(self.dim), 2):
            for j in range(self.dim):
                xi, xl = self.dimensions[i], self.dimensions[l]
                computational = self.computational_dimensions[j]
                name = f'{computational.name}_{xi.name}{xl.name}'
                term = self._term(name, hessian[..., j, i, l], scale, staggered)
                curvatures[(xi, xl, computational)] = term
                curvatures[(xl, xi, computational)] = term

        self._curvature_cache[staggered] = curvatures
        return curvatures

    def _map_derivatives(self, staggered, pad):
        """
        Return the Jacobian matrix `d x_i/d xi_j` of the map, by finite
        differences.

        It is computed at the points of this rank staggered along `staggered`,
        plus `pad` points at each end. Entry `[..., i, j]` is `d x_i/d xi_j`.
        """
        radius = self._mapping.order//2
        mesh = np.meshgrid(*self._vectors(staggered, pad + radius), indexing='ij',
                           sparse=True)
        physical = self._physical(mesh)

        axes = set(range(self.dim))
        columns = []
        for coordinate in physical:
            row = [_crop(_difference(coordinate, j, float(h), self._mapping.order),
                         radius, axes - {j})
                   for j, h in enumerate(self.spacing)]
            columns.append(np.stack(row, axis=-1))
        return np.stack(columns, axis=-2)

    def _vectors(self, staggered, pad):
        """
        Return the computational coordinates of the nodes of this rank, one
        vector per Dimension.

        The nodes are staggered by half a cell along `staggered`, with `pad`
        extra nodes at each end. A rank without nodes gets empty vectors.
        """
        if self.distributor.loc_empty:
            return [np.empty(0)]*self.dim

        vectors = []
        for d, numbering, o, h in zip(self.dimensions, self.distributor.glb_numb,
                                      self.origin, self.spacing, strict=True):
            index = np.arange(numbering[0] - pad, numbering[-1] + pad + 1,
                              dtype=np.float64)
            shift = .5 if d in staggered else 0.
            vectors.append(float(o) + float(h)*(index + shift))
        return vectors

    def _check_jacobian(self, jacobian):
        """
        Raise on every rank if the Jacobian is not finite and positive
        somewhere.

        That happens when the map is singular or turns cells inside out.
        """
        valid = bool(np.all(np.isfinite(jacobian)) and np.all(jacobian > 0))
        if not self._reduce(valid, MPI.LAND):
            raise ValueError(f"{type(self._mapping).__name__} has a Jacobian that is not "
                             "finite and positive on the grid: the map is singular or "
                             "turns cells inside out")

    def _term(self, name, values, scale, staggered):
        """
        Return a Function holding `values`, or a number if `values` is constant.

        `values` covers the points of this rank and the halo. It is constant if it
        varies by less than the roundoff relative to `scale` across the points of
        all ranks. This makes, e.g., the zero metric terms of a flat map exactly 0.
        """
        domain = self._domain(values)
        low = self._reduce(domain.min(initial=np.inf), MPI.MIN)
        high = self._reduce(domain.max(initial=-np.inf), MPI.MAX)
        tolerance = _CONSTANT_TOLERANCE*max(scale, abs(low), abs(high))
        if high - low <= tolerance:
            value = (low + high)/2
            nearest = round(value)
            if abs(value - nearest) <= tolerance:
                return sympy.Integer(nearest)
            return sympy.Float(value)

        f = self._function(f'{name}{_staggering_suffix(staggered)}', values, staggered)
        self._geometric.append(f)
        return f

    def _function(self, name, values, staggered, dtype=None):
        """
        Return a Function holding `values`, over the points of this rank and the
        halo, staggered along `staggered`.

        Its halo is that of the grid. Its name ends with the suffix of the grid. Its
        type is `dtype`, that of the grid by default.
        """
        order = self._mapping.order
        f = Function(name=f'{name}{self._suffix}', grid=self,
                     space_order=(order, self._halo, self._halo),
                     staggered=staggered or None, dtype=dtype or self.dtype)
        f._data_with_inhalo[:] = values
        return f

    def _depth(self, location):
        """
        Return the depth of the map at `location`, a node or a half point, as a
        Function in double precision indexed there.
        """
        staggered, shifts = self._staggering(location)
        if staggered not in self._depth_cache:
            mesh = np.meshgrid(*self._vectors(staggered, self._halo), indexing='ij',
                               sparse=True)
            values = np.broadcast_to(self._physical(mesh)[-1], self._shape_with_halo)
            self._depth_cache[staggered] = self._function(
                f'depth{_staggering_suffix(staggered)}', values, staggered, np.float64)
        return _shifted(self._depth_cache[staggered], shifts)

    def _stencil_term(self, name, numerator, denominator, location, fallback):
        """
        Return the geometric term `numerator/denominator` at `location`.

        Each of `numerator` and `denominator` is a product of numbers, geometric
        Functions and finite differences of the depth of the map (see `_depth`),
        evaluated at `location`. The term is computed once, at the points of this
        rank. In the halo, and where the stencils have no weights, it takes the values
        of `fallback`, the same term from the map.
        """
        staggered, shifts = self._staggering(location)
        # The differences at the points of a Function staggered along `staggered`
        back = {d: 2*d - v for d, v in shifts.items()}
        numerator, denominator = (sympy.sympify(e).xreplace(back)
                                  for e in (numerator, denominator))
        key = (name, numerator, denominator, staggered)
        if key not in self._stencil_cache:
            values = np.empty(self._shape_with_halo)
            values[:] = float(fallback) if fallback.is_Number \
                else fallback._data_with_inhalo
            interior = tuple(slice(self._halo, self._halo + n) for n in self.shape_local)
            # Where the stencils have no weights, e.g. on rows that the weights by
            # row leave out, the term multiplies zero and keeps the value of the map
            below = np.broadcast_to(self._stencil_values(denominator), self.shape_local)
            defined = below != 0
            below = np.where(defined, below, 1)
            above = self._stencil_values(numerator)
            values[interior] = np.where(defined, above/below, values[interior])
            # The roundoff of the term is relative to the terms of the differences
            sizes = np.where(defined, self._stencil_values(numerator, True)/np.abs(below),
                             0)
            scale = self._reduce(np.max(sizes, initial=0), MPI.MAX)
            number = len(self._stencil_cache)
            self._stencil_cache[key] = self._term(f'{name}_s{number}', values, scale,
                                                  staggered)
        return _shifted(self._stencil_cache[key], shifts)

    def _stencil_values(self, stencil, absolute=False):
        """
        Return the values of `stencil`, a number or a finite difference of the depth
        of the map, at the points of this rank, or the sums of the absolute values of
        its terms if `absolute`.

        It is a sum of products of numbers, spacings, weights by row (see
        `RowWeights`) and reads of the depth or of other geometric Functions.
        """
        from devito.passes.clusters.rows import _WeightRows

        stencil = sympy.sympify(stencil)
        if stencil.is_Add:
            return sum(self._stencil_values(a, absolute) for a in stencil.args)
        if stencil.is_Mul:
            return math.prod(self._stencil_values(a, absolute) for a in stencil.args)
        if stencil.is_Pow and stencil.exp.is_Number:
            return self._stencil_values(stencil.base, absolute)**float(stencil.exp)
        if absolute:
            return np.abs(self._stencil_values(stencil))
        if getattr(stencil, 'is_RowWeight', False):
            d = stencil.function.dimensions[0]
            k = self.dimensions.index(d.root)
            offset, = self._offsets(stencil, (d,))
            reader = _WeightRows(stencil.indexify())
            rows = np.asarray(self.distributor.glb_numb[k]) + offset
            shape = [1]*self.dim
            shape[k] = len(rows)
            return np.reshape([float(reader.value(r, self.shape[k])) for r in rows],
                              shape)
        if getattr(stencil, 'is_Function', False):
            if stencil.function not in (*self._depth_cache.values(), *self._geometric):
                raise ValueError(f"{stencil} is not a geometric Function of the grid")
            h = self._halo
            read = tuple(slice(h + o, h + o + n) for o, n in
                         zip(self._offsets(stencil, stencil.function.indices),
                             self.shape_local, strict=True))
            return stencil.function._data_with_inhalo[read]
        value = sympy.sympify(stencil.xreplace(self.spacing_map))
        if not value.is_Number:
            raise ValueError(f"{stencil} is not a finite difference of the depth")
        return float(value)

    def _offsets(self, access, natural):
        """
        Return the offsets, in points, of the indices of `access` from `natural`, the
        indices of the points of its Function.
        """
        offsets = []
        for a, n in zip(access.args, natural, strict=True):
            d = next(i for i in self.dimensions if i in sympy.sympify(n).free_symbols)
            offset = sympy.nsimplify((a - n)/d.spacing)
            if not offset.is_Integer:
                raise ValueError(f"{access} is not at a point of its Function")
            offsets.append(int(offset))
        return offsets

    @property
    def _shape_with_halo(self):
        """The local shape of the grid, with the halo of the geometric Functions."""
        return tuple(n + 2*self._halo for n in self.shape_local)

    def _domain(self, values):
        """`values` over the points of this rank and the halo, without the halo."""
        h = self._halo
        if not h:
            return values
        return values[tuple(slice(h, n - h) for n in values.shape[:self.dim])]

    def _staggering(self, location):
        """
        Return the Dimensions along which `location` is staggered, and the shift
        from `location` to the points of a Function staggered that way.
        """
        staggered, shifts = [], {}
        for d in self.dimensions:
            offset = sympy.nsimplify((location.get(d, d) - d)/d.spacing)
            if offset.q not in (1, 2):
                raise ValueError("The geometric terms are only defined at the nodes and "
                                 f"the half points, not at {location[d]}")
            if offset.q == 2:
                staggered.append(d)
                offset = offset - sympy.Rational(1, 2)
            if offset:
                shifts[d] = d + offset*d.spacing
        return tuple(staggered), shifts

    def _arg_values(self, **kwargs):
        # The geometric terms are computed from the spacing and the origin of the
        # grid, so they cannot be overridden when running an Operator
        names = [i.name for i in (*self.origin_map, *self.spacing_map)]
        defaults = self._arg_defaults()
        overridden = [n for n in names if n in kwargs and kwargs[n] != defaults[n]]
        if overridden:
            raise ValueError(f"Cannot override {', '.join(overridden)} on a "
                             "CurvilinearGrid, whose geometric terms depend on them: "
                             "build a new grid instead")
        return super()._arg_values(**kwargs)

    def _reduce(self, value, op):
        """Reduce `value` over the ranks with the MPI operation `op`."""
        if self.distributor.is_parallel:
            return self.comm.allreduce(value, op=op)
        return value

    def __getstate__(self):
        state = super().__getstate__()
        # The geometric terms depend on the ranks, so they are rebuilt from the map
        # when needed, as are the cached properties
        for name in {n for c in type(self).__mro__ for n, v in vars(c).items()
                     if isinstance(v, cached_property)}:
            state.pop(name, None)
        state['_geometric'] = []
        state['_metric_cache'] = {}
        state['_curvature_cache'] = {}
        state['_laplacian_cache'] = {}
        state['_depth_cache'] = {}
        state['_stencil_cache'] = {}
        return state


def _shifted(term, shifts):
    """Return `term`, a number or an expression of Functions, indexed at `shifts`."""
    return term.subs(shifts) if shifts else term


def _staggering_suffix(staggered):
    """Return the name suffix of geometric Functions staggered along `staggered`."""
    return ''.join(f'_{d.name}' for d in staggered)
