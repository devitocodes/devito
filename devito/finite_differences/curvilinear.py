"""
Derivatives on a CurvilinearGrid.

A derivative along a Dimension of a CurvilinearGrid is a derivative w.r.t. a
physical coordinate. Devito computes it with the chain rule. It takes
derivatives along the computational coordinates, which are ordinary finite
differences, and multiplies them by the metric terms of the map:

    d/dx_i = sum_j (d xi_j/d x_i) d/d xi_j,

    d^2/(dx_i dx_l) = sum_jk (d xi_j/d x_i)(d xi_k/d x_l) d^2/(d xi_j d xi_k)
                      + sum_j (d^2 xi_j/(d x_i d x_l)) d/d xi_j.

Higher derivatives nest these formulas. On a flat map, every term but one is
zero, and the result is the derivative of a Grid.

The metric terms of a first derivative are those of its own stencils: ratios of
the finite differences of the depth of the map, taken with the stencil of each
term. A field linear in the physical coordinates then has an exact derivative.

The transpose `.T` is the adjoint in the inner product weighted by the Jacobian
`J` of the grid. For `D = sum_j c_j D_j`, it is `D.T v = J^-1 sum_j D_j^T (J c_j v)`,
with the metric terms of `D`.
"""

from collections import Counter, namedtuple
from collections.abc import Mapping
from itertools import product

import sympy

from .differentiable import Add, Mul
from .interpolation import index, position, written_at
from .tools import centered, direct, transpose

__all__ = ['physical_derivative', 'physical_grid']


def physical_grid(deriv):
    """
    Return the CurvilinearGrid if `deriv` needs the chain rule, else None.

    A derivative needs the chain rule if it is taken along a Dimension of a
    CurvilinearGrid. A derivative along a computational Dimension does not.
    """
    # The argument of a Derivative can be a Dimension, which has no grid
    grid = getattr(deriv.expr, 'grid', None)
    if grid is None or not grid.root.is_Curvilinear:
        return None

    grid = grid.root
    if any(d in grid.computational_dimensions for d in deriv.dims) or \
            not any(d.root in grid.dimensions for d in deriv.dims):
        return None
    return grid


def physical_derivative(deriv, expr, grid, **kwargs):
    """
    Compute a derivative on a CurvilinearGrid with the chain rule.

    Parameters
    ----------
    deriv : Derivative
        The derivative.
    expr : expr-like
        Its argument.
    grid : CurvilinearGrid
        The grid of `expr`.
    **kwargs
        The options of the evaluation, e.g. `expand`.

    Returns
    -------
    expr-like
        The finite-difference approximation of `deriv`.
    """
    if deriv.method == 'RSFD' and deriv.transpose == transpose:
        raise NotImplementedError(f"The transpose of {deriv}, a rotated staggered "
                                  "derivative, is not supported on a CurvilinearGrid")

    # Terms at different points need different metric terms
    parts = _parts(expr, grid)
    if len(parts) > 1:
        return Add(*[physical_derivative(deriv, p, grid, **kwargs) for p in parts])

    factors = _factors(deriv, grid)
    if len(factors) > 1:
        res = _nested(deriv, expr, factors)._evaluate(**kwargs)
    else:
        res = _chain_rule(deriv, expr, grid, factors[0], **kwargs)

    for e in deriv._ppsubs:
        res = res.xreplace(e)
    return res


def _factors(deriv, grid):
    """
    Split `deriv` into derivatives of order at most 2 in space.

    Second derivatives stay whole, so that they keep their compact stencils. For
    example, `u.dx2dy` becomes `d/dy (d^2/dx^2 u)`. Each factor is a tuple of
    `(Dimension, order)` pairs. An interpolation is one empty factor.
    """
    space = [d for d, o in zip(deriv.dims, deriv.deriv_order, strict=True)
             if d.root in grid.dimensions for _ in range(o)]
    others = tuple((d, o) for d, o in zip(deriv.dims, deriv.deriv_order, strict=True)
                   if d.root not in grid.dimensions and o)

    factors = [others] if others else []
    for start in range(0, len(space), 2):
        counts = Counter(space[start:start + 2])
        factors.append(tuple(counts.items()))
    return factors or [()]


def _nested(deriv, expr, factors):
    """
    Write `deriv` as nested Derivatives, one per factor (see `_factors`).

    A transpose nests them in reverse order. The `x0` of a Dimension goes to the
    outermost factor that differentiates along it, and its weights and stencil
    points to the factor that does, which must be the only one.
    """
    if deriv.transpose == transpose:
        factors = factors[::-1]

    per_dimension = isinstance(deriv.weights, Mapping)
    if deriv.weights is not None and not per_dimension:
        weighted = {d for factor in factors for d, _ in factor}
    else:
        weighted = set(deriv.weights or ())
    counts = Counter(d for factor in factors for d, _ in factor)
    if any(counts[d] > 1 for d in weighted | set(deriv.fd_indices)) or \
            (deriv.weights is not None and not per_dimension and len(factors) > 1):
        raise NotImplementedError(f"{deriv} is split into derivatives of lower order, "
                                  "which its weights and fd_indices are not for")

    outermost = {d: k for k, factor in enumerate(factors) for d, _ in factor}
    for k, factor in enumerate(factors):
        dims = tuple(d for d, _ in factor)
        weights = {d: w for d, w in deriv.weights.items() if d in dims} or None \
            if per_dimension else deriv.weights
        expr = deriv.func(expr, *dims, deriv_order=tuple(o for _, o in factor),
                          fd_order=tuple(deriv.fd_order[d] for d in dims),
                          x0={d: v for d, v in deriv.x0.items()
                              if outermost.get(d) == k},
                          fd_indices={d: v for d, v in deriv.fd_indices.items()
                                      if d in dims},
                          weights=weights, subs=())
    return expr


# Where a derivative reads and writes its argument (see `_points`)
_Points = namedtuple('Points', ('dims', 'indexed', 'located', 'at', 'written', 'x0',
                                'moving', 'transposed'))


def _points(deriv, expr, grid):
    """
    Return the `_Points` of `deriv` applied to `expr`: for each space Dimension,
    where `expr` is indexed, where its values are, where the derivative is
    evaluated (`at`) and the points it writes. Also the `x0` of the derivatives
    along the computational Dimensions, and the Dimensions along which `expr` is
    interpolated.
    """
    dims = _space_dimensions(expr, grid)

    # As on a Grid, `x0` is read from where `expr` is indexed along the Dimensions of
    # `deriv`, and is where the Functions of `expr` are interpolated to along the
    # others
    indexed = {d: index(expr, d) for d in dims}
    located = {d: position(expr, d) for d in dims}
    own = {d.root for d in deriv.dims}
    reference = {d: indexed[d] if d.root in own else located[d] for d in dims}
    evaluated = {d: deriv.x0.get(d, reference[d]) for d in dims}

    # The derivatives along the computational Dimensions read their `x0` from where
    # `expr` is indexed, along every Dimension they differentiate or interpolate
    transposed = deriv.transpose == transpose
    if transposed:
        # Devito mirrors a transposed stencil about the node: with `x0`, it writes
        # at `2*d - x0 + located - indexed`. This `x0` makes it write at `written`
        at = located
        written = {d: written_at(deriv, d, evaluated[d], located[d], indexed[d])
                   if d.root in own else evaluated[d] for d in dims}
        x0 = {d: 2*d - written[d] + located[d] - indexed[d] for d in dims}
    else:
        at = {d: evaluated[d] + located[d] - reference[d] for d in dims}
        written = at
        x0 = {d: at[d] - located[d] + indexed[d] for d in dims}
    x0 = {**{d: v for d, v in deriv.x0.items() if d not in dims}, **x0}

    moving = tuple(d for d in dims if evaluated[d] != reference[d])
    return _Points(dims, indexed, located, at, written, x0, moving, transposed)


def _is_first(factor, dims):
    """True if `factor` is a first derivative along a single space Dimension."""
    space = [(d, o) for d, o in factor if d in dims]
    return len(space) == 1 and space[0][1] == 1


def _chain_rule(deriv, expr, grid, factor, **kwargs):
    """
    Compute one factor of a derivative (see `_factors`) with the chain rule.

    The result is `sum_k c_k D_k expr`, where `D_k` are derivatives along the
    computational Dimensions and `c_k` are metric terms. A transpose gives
    `J^-1 sum_k D_k^T (J c_k expr)` instead, with the metric terms of the forward
    derivative.
    """
    points = _points(deriv, expr, grid)
    dims, x0, moving, transposed = points.dims, points.x0, points.moving, \
        points.transposed

    # A first derivative takes its metric terms from its own stencils
    if _is_first(factor, dims):
        terms = _stencil_terms(deriv, grid, points, factor)
    else:
        terms = _terms(grid, dims, factor, points.at, transposed)

    res = []
    for coefficient, term_dims, orders in terms:
        if coefficient == 0:
            continue
        # The term along the derivative's own Dimensions. On a flat map it is the
        # only nonzero term
        own = dict(zip(term_dims, orders, strict=True)) == dict(factor)
        if transposed:
            stencil = _computational(deriv, coefficient*expr, grid, term_dims, orders,
                                     x0, moving, factor, own)
            res.append(stencil._evaluate(**kwargs))
        else:
            stencil = _computational(deriv, expr, grid, term_dims, orders, x0, moving,
                                     factor, own)
            res.append(coefficient*stencil._evaluate(**kwargs))

    if transposed:
        return Add(*res)/grid.jacobian_at(_root(points.written))
    return Add(*res)


def _terms(grid, dims, factor, at, scaled=False):
    """
    Return the terms of the chain rule for `factor`.

    Each term is a tuple `(coefficient, dims, orders)`. The coefficient is a
    metric term at the point `at`, times the Jacobian there if `scaled`. A factor
    along time, or any non-space Dimension, gives a single term with coefficient 1,
    the Jacobian if `scaled`.
    """
    jacobian = grid.jacobian_at(_root(at)) if scaled else 1
    space = [d for d, o in factor for _ in range(o) if d in dims]
    others = tuple((d, o) for d, o in factor if d not in dims)
    if not space:
        return [(jacobian, tuple(d for d, _ in others), tuple(o for _, o in others))]

    roots = {d.root: d for d in dims}
    computational = dict(zip(grid.dimensions, grid.computational_dimensions,
                             strict=True))
    metrics = grid.metrics_at(_root(at))

    # A second derivative needs products of metric terms and second derivatives of
    # the map
    xi, xl = space[0].root, space[1].root
    curvatures = grid.curvatures_at(_root(at))
    terms = [(curvatures[(xi, xl, computational[j])], (roots[j],), (1,)) for j in roots]
    for j, k in product(roots, repeat=2):
        coefficient = metrics[(xi, computational[j])]*metrics[(xl, computational[k])]
        if j == k:
            terms.append((coefficient, (roots[j],), (2,)))
        else:
            terms.append((coefficient, (roots[j], roots[k]), (1, 1)))
    return [(jacobian*c, d, o) for c, d, o in terms]


def _stencil_terms(deriv, grid, points, factor):
    """
    Return the terms of the chain rule for `factor`, a first derivative, with the
    metric terms of its own stencils (see `_terms`).

    The map moves the nodes vertically, so the metric terms are ratios of the
    derivatives of the depth along the computational Dimensions. Each of these is
    taken with the stencil of the term along that Dimension (see
    `_depth_derivative`). A field linear in the physical coordinates then has an
    exact derivative, and the stencils of a boundary row give the metric terms where
    that row is. A transpose takes those of the forward derivative, times the
    Jacobian of the grid, each product stored as one term.
    """
    physical, = [d.root for d, _ in factor if d in points.dims]
    roots = {d.root: d for d in points.dims}
    normal = grid.dimensions[-1]
    location = _root(points.at)
    eta = grid.computational_dimensions[-1]
    scaled = points.transposed
    jacobian = grid.jacobian_at(location) if scaled else 1
    prefix = 'j' if scaled else ''
    metrics = grid.cofactors_at(location) if scaled else grid.metrics_at(location)

    vertical = _depth_derivative(deriv, grid, points, factor, normal)
    if physical is normal:
        coefficient = grid._stencil_term(f'{prefix}{eta.name}_{normal.name}',
                                         jacobian, vertical, location,
                                         metrics[(normal, eta)])
        return [(coefficient, (roots[normal],), (1,))]

    slope = _depth_derivative(deriv, grid, points, factor, physical)
    cross = grid._stencil_term(f'{prefix}{eta.name}_{physical.name}', -jacobian*slope,
                               vertical, location, metrics[(physical, eta)])
    return [(jacobian, (roots[physical],), (1,)), (cross, (roots[normal],), (1,))]


def _depth_derivative(deriv, grid, points, factor, root):
    """
    Return the derivative of the depth of the map along the computational Dimension
    of `root`, with the stencil of the term along it of the forward `deriv` at
    `points`.

    The depth is read at the points the forward derivative reads, and the derivative
    is evaluated where it writes. The geometry is read everywhere, so the stencil
    does not take the SubDomain of a `halo=0` derivative.
    """
    source = points.written if points.transposed else points.located
    at = _root(points.at)
    moving = tuple(d.root for d in points.moving)
    forward = deriv._rebuild(transpose=direct, halo=None, subdomain=None)
    forward = forward.xreplace({d: d.root for d in points.dims if d is not d.root})
    factor = tuple((d.root, o) for d, o in factor)
    own = dict(factor) == {root: 1}
    x0 = {**{d: v for d, v in deriv.x0.items() if d not in points.dims}, **at}
    stencil = _computational(forward, grid._depth(_root(source)), grid, (root,), (1,),
                             x0, moving, factor, own)
    return stencil._evaluate(expand=True)


def _computational(deriv, expr, grid, dims, orders, x0, moving, factor, own):
    """
    Return one derivative along the computational Dimensions.

    The derivative has orders `orders` along `dims` and is evaluated at `x0`. If
    `x0` moves `expr` along a Dimension in `moving` that is not in `dims`, the
    derivative also interpolates `expr` along it.

    The `own` term uses the stencil options of `deriv`. The other terms use
    centered stencils, with the weights `deriv` gives per Dimension, if any, along
    the Dimensions they differentiate. Their interpolations take Taylor weights.
    """
    xi = {d: _computational_dimension(grid, d) for d in (*dims, *x0)}
    fd_indices = {_computational_dimension(grid, d): v
                  for d, v in deriv.fd_indices.items()}
    settings = {'method': deriv.method, 'transpose': deriv.transpose,
                'halo': deriv.halo, 'subdomain': deriv.subdomain,
                'fd_indices': {xi[d]: fd_indices[xi[d]] for d in dims
                               if xi[d] in fd_indices}}
    differentiated = [(xi[d], o) for d, o in zip(dims, orders, strict=True)]

    # Weights given per Dimension apply to every term along that Dimension, other
    # weights to the own term only
    per_dimension = isinstance(deriv.weights, Mapping)
    if per_dimension:
        given = {_computational_dimension(grid, d): w for d, w in deriv.weights.items()}
        weights = {xi[d]: given[xi[d]] for d in dims if xi[d] in given} or None
    else:
        weights = deriv.weights if own else None

    # Forward, the own term is the derivative of a Grid, including its interpolation
    if own and dims and deriv.transpose != transpose:
        return type(deriv)(expr, *differentiated,
                           fd_order=tuple(deriv.fd_order[d] for d in dims),
                           x0={xi[d] if d in dims else d: v for d, v in x0.items()},
                           side=deriv.side, weights=weights, **settings)

    # A rotated stencil is evaluated at `x0` along every Dimension, so it needs no
    # interpolation
    moved = () if deriv.method == 'RSFD' else tuple(d for d in moving if d not in dims)

    # The interpolation order: the order given for a zero-order Dimension of
    # `deriv`, otherwise the default of a Grid for the own term and the stencil
    # order for the others
    fd_order = max((deriv.fd_order[d] for d, _ in factor), default=max(deriv.fd_order))
    asked = {d: o for d, n, o in zip(deriv.dims, deriv.deriv_order, deriv.fd_order,
                                     strict=True) if n == 0}
    default = expr.interp_order if own else fd_order
    interp = {d: asked.get(d, default) for d in moved}
    if not dims and not interp:
        return expr

    if own:
        if interp and ((weights is not None and not per_dimension) or
                       deriv.side not in (None, centered)):
            raise NotImplementedError(f"The transpose of {deriv}, with weights or a "
                                      "side, cannot interpolate along other Dimensions")
        fd_orders = tuple(deriv.fd_order[d] for d in dims)
        stencil = {'side': deriv.side, 'weights': weights}
    else:
        fd_orders = (fd_order,)*len(dims)
        stencil = {'side': centered, 'weights': weights}

    at = x0 if deriv.method == 'RSFD' else {d: x0[d] for d in (*dims, *interp) if d in x0}
    return type(deriv)(expr, *differentiated, *[(xi[d], 0) for d in interp],
                       fd_order=fd_orders + tuple(interp.values()),
                       x0={xi[d]: v for d, v in at.items()}, **stencil, **settings)


def _computational_dimension(grid, dim):
    """
    Return the computational Dimension that matches `dim`.

    For example, `xi` for `x` or for the SubDimension `ix`. A computational
    Dimension, or a non-space Dimension such as time, is returned unchanged.
    """
    if dim.root not in grid.dimensions or dim in grid.computational_dimensions:
        return dim
    return grid.computational_dimensions[grid.dimensions.index(dim.root)]


def _parts(expr, grid):
    """
    Split `expr` into sums of terms that are located at the same point.

    Return `[expr]` if all its terms are already at the same point.
    """
    dims = _space_dimensions(expr, grid)
    if len({_location(t, dims) for t in _terms_of(expr)}) <= 1:
        return [expr]

    groups = {}
    for term in _distributed(expr):
        groups.setdefault(_location(term, dims), []).append(term)
    return [Add(*g) for g in groups.values()]


def _terms_of(expr):
    """Return the terms of `expr` if it is a sum, else `(expr,)`."""
    return expr.args if expr.is_Add else (expr,)


def _distributed(expr):
    """Return the terms of `expr` with its products expanded."""
    if expr.is_Add:
        return [t for a in expr.args for t in _distributed(a)]
    if expr.is_Mul and any(a.is_Add for a in expr.args):
        factors = [_distributed(a) if a.is_Add else [a] for a in expr.args]
        return [Mul(*terms) for terms in product(*factors)]
    return [expr]


def _location(expr, dims):
    """Return the location of `expr` along each Dimension of `dims`."""
    return tuple(position(expr, d) for d in dims)


def _space_dimensions(expr, grid):
    """
    Return the Dimensions that index `expr` along each space Dimension of
    `grid`.

    For a Function on a SubDomain, these are SubDimensions.
    """
    indexed = {d.root: d for d in getattr(expr, 'dimensions', ()) if d.is_Space}
    return tuple(indexed.get(d, d) for d in grid.dimensions)


def _root(location):
    """Replace each SubDimension in `location` with its parent Dimension."""
    return {d.root: sympy.sympify(v).subs(d, d.root) for d, v in location.items()}
