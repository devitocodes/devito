from collections.abc import Iterable, Mapping
from contextlib import suppress

import numpy as np
from sympy import Rational, S, sympify

from devito.logger import warning
from devito.tools import extract_dtype, infer_dtype

from .differentiable import DiffDerivative, EvalDerivative, merge_growth
from .tools import (
    centered, check_input, direct, generate_indices, left, process_weights, right,
    transpose
)
from .weights import RowWeights, TaylorWeights, Weights, fd_weights_registry

__all__ = [
    'centered',
    'cross_derivative',
    'first_derivative',
    'generate_indices',
    'generic_derivative',
    'left',
    'right',
    'transpose',
]

# Nine significant digits keep FP32 code generation deterministic. Twenty
# keep FP64 literals within one ULP. FP16 weights are rounded in _evaluate_weights.
_PRECISION = {np.float32: 9, np.float64: 20, np.complex64: 9, np.complex128: 20}


@check_input
def cross_derivative(expr, dims, fd_order, deriv_order, x0=None, side=None,
                     fd_indices=None, weights=None, **kwargs):
    """
    Arbitrary-order cross derivative of a given expression.

    Parameters
    ----------
    expr : expr-like
        Expression for which the cross derivative is produced.
    dims : tuple of Dimension
        Dimensions w.r.t. which to differentiate.
    fd_order : int, optional, default=expr.space_order
        Coefficient discretization order. Note: this impacts the width of
        the resulting stencil.
    side : Side, optional, default=centered
        Side of the finite difference location, centered (at x), left (at x - 1)
        or right (at x +1).
    matvec : Transpose, optional, default=direct
        Forward (matvec=direct) or transpose (matvec=transpose) mode of the
        finite difference.
    x0 : dict, optional, default=None
        Origin of the finite-difference scheme as a map dim: origin_dim.
    coefficients : string, optional, default='taylor'
        Use taylor or custom coefficients (weights).
    expand : bool, optional, default=True
        If True, the derivative is fully expanded as a sum of products,
        otherwise an IndexSum is returned.
    fd_indices : dict of {Dimension: tuple of numbers}, optional
        The stencil points along each Dimension (see `generic_derivative`).
    weights : tuple of numbers or dict of {Dimension: tuple of numbers}, optional
        The weights along each Dimension (see `weights_along`).

    Returns
    -------
    expr-like
        Cross-derivative of ``expr``.

    Examples
    --------
    >>> from devito import Function, Grid
    >>> grid = Grid(shape=(4, 4))
    >>> x, y = grid.dimensions
    >>> f = Function(name='f', grid=grid, space_order=2)
    >>> g = Function(name='g', grid=grid, space_order=2)
    >>> cross_derivative(f*g, dims=(x, y), fd_order=(2, 2), deriv_order=(1, 1))
    (-1/h_y)*(-f(x, y)*g(x, y)/h_x + f(x + h_x, y)*g(x + h_x, y)/h_x) + \
(-f(x, y + h_y)*g(x, y + h_y)/h_x + f(x + h_x, y + h_y)*g(x + h_x, y + h_y)/h_x)/h_y

    Semantically, this is equivalent to

    >>> (f*g).dxdy
    Derivative(f(x, y)*g(x, y), x, y)

    The only difference is that in the latter case derivatives remain unevaluated.
    The expanded form is obtained via ``evaluate``

    >>> (f*g).dxdy.evaluate
    (-1/h_y)*(-f(x, y)*g(x, y)/h_x + f(x + h_x, y)*g(x + h_x, y)/h_x) + \
(-f(x, y + h_y)*g(x, y + h_y)/h_x + f(x + h_x, y + h_y)*g(x + h_x, y + h_y)/h_x)/h_y

    Finally the x0 argument allows to choose the origin of the finite-difference

    >>> cross_derivative(f*g, dims=(x, y), fd_order=(2, 2), deriv_order=(1, 1), \
    x0={x: x + x.spacing, y: y + y.spacing})
    (-1/h_y)*(-f(x + h_x, y + h_y)*g(x + h_x, y + h_y)/h_x + \
f(x + 2*h_x, y + h_y)*g(x + 2*h_x, y + h_y)/h_x) + \
(-f(x + h_x, y + 2*h_y)*g(x + h_x, y + 2*h_y)/h_x + \
f(x + 2*h_x, y + 2*h_y)*g(x + 2*h_x, y + 2*h_y)/h_x)/h_y
    """
    x0 = x0 or {}
    fd_indices = fd_indices or {}
    for d, fd, dim in zip(deriv_order, fd_order, dims, strict=True):
        expr = generic_derivative(expr, dim=dim, fd_order=fd, deriv_order=d, x0=x0,
                                  side=side, fd_indices=fd_indices.get(dim),
                                  weights=weights_along(weights, dim), **kwargs)

    return expr


def weights_along(weights, dim):
    """
    Return the weights of a derivative along `dim`.

    Weights given as a dict are per Dimension, and a Dimension it leaves out uses
    Taylor weights. Weights given otherwise are used along every Dimension.
    """
    if isinstance(weights, Mapping):
        return weights.get(dim)
    return weights


def indices_at(expr, dim):
    """
    The locations `expr`'s terms sit at along `dim`.

    Terms with no location of their own, a scalar say, contribute none.
    """
    indices = set()
    for i in (expr.args if expr.is_Add else (expr,)):
        try:
            indices.add(i.indices_ref[dim])
        except (AttributeError, KeyError, IndexError, TypeError):
            continue
    return indices


def index_at(expr, dim):
    """
    Where `expr` sits along `dim`, or None if it does not say.
    """
    indices = indices_at(expr, dim)
    return indices.pop() if len(indices) == 1 else None


@check_input
def generic_derivative(expr, dim, fd_order, deriv_order, matvec=direct, x0=None,
                       coefficients='taylor', expand=True, weights=None, side=None,
                       subdomain=None, arithm_mode='default', spacing_map=None,
                       fd_indices=None):
    """
    Arbitrary-order derivative of a given expression.

    Parameters
    ----------
    expr : expr-like
        Expression for which the derivative is produced.
    dim : Dimension
        The Dimension w.r.t. which to differentiate.
    fd_order : int, optional, default=expr.space_order
        Coefficient discretization order. Note: this impacts the width of
        the resulting stencil.
    side : Side, optional, default=centered
        Side of the finite difference location, centered (at x), left (at x - 1)
        or right (at x +1).
    matvec : Transpose, optional, default=direct
        Forward (matvec=direct) or transpose (matvec=transpose) mode of the
        finite difference.
    x0 : dict, optional, default=None
        Origin of the finite-difference scheme as a map dim: origin_dim.
    coefficients : string, optional, default='taylor'
        Use taylor or custom coefficients (weights).
    expand : bool, optional, default=True
        If True, the derivative is fully expanded as a sum of products,
        otherwise an IndexSum is returned.
    subdomain : SubDomain, optional
        If given, `expr` is treated as zero outside `subdomain` (see
        `Derivative`'s `halo`): each stencil tap is multiplied by the
        indicator of `subdomain` at the point it reads.
    arithm_mode : {'default', 'fp16'}, optional
        Use FP32 or FP16 weights, respectively, for half-precision fields.
    spacing_map : dict, optional
        Known spacing values, e.g. `grid.spacing_map`. Other spacings stay symbolic.
    fd_indices : tuple of numbers, optional
        The stencil points, as offsets from `x0` in grid spacings. They replace
        the points given by `fd_order` and `side`.

    Returns
    -------
    expr-like
        ``deriv-order`` derivative of ``expr``.
    """
    # First order derivative with 2nd order FD is strongly discouraged so taking
    # first order fd that is a lot better
    if deriv_order == 1 and fd_order == 2 and side is None:
        fd_order = 1

    # A zeroth-order derivative of `expr` at its own point is `expr` itself,
    # unless the stencil points are given
    if deriv_order == 0 and fd_indices is None and \
            (not x0 or index_at(expr, dim) == x0.get(dim)):
        return expr

    # Enforce stable time coefficients
    coefficients = 'taylor' if dim.is_Time else expr.coefficients

    return make_derivative(expr, dim, fd_order, deriv_order, side,
                           matvec, x0, coefficients, expand, weights, subdomain,
                           arithm_mode=arithm_mode, spacing_map=spacing_map,
                           fd_indices=fd_indices)


# Backward compatibility
def first_derivative(expr, dim, fd_order, **kwargs):
    return generic_derivative(expr, dim, fd_order, 1, **kwargs)


def make_derivative(expr, dim, fd_order, deriv_order, side, matvec, x0, coefficients,
                    expand, weights=None, subdomain=None, arithm_mode='default',
                    spacing_map=None, fd_indices=None):
    """Build an expanded sum or an indexed stencil from the same weights."""
    # Expand short time stencils to simplify buffering and streaming
    expand = True if dim.is_Time else expand

    # A derivative along a Dimension derived from one that indexes `expr`, e.g.
    # along `xi` for `x` on a CurvilinearGrid, is taken along the indexing one
    dimensions = getattr(expr, 'dimensions', ())
    if dim not in dimensions:
        indexed = next((d for d in dimensions if d.root is dim.root), dim)
        x0 = {indexed if d is dim else d: sympify(v).subs(dim, indexed)
              for d, v in (x0 or {}).items()}
        dim = indexed

    # Weights by row, which vary along `dim` as Function-valued weights do
    rows = weights if isinstance(weights, RowWeights) else None
    weights = None if rows is not None else weights
    if rows is not None:
        grid = getattr(expr, 'grid', None)
        if grid is None or dim.root not in grid.dimensions:
            raise ValueError(f"RowWeights are along a Dimension of the Grid, not {dim}")
        if fd_indices is not None and len(fd_indices) != rows.ntaps:
            raise ValueError(f"RowWeights of {rows.ntaps} weights a row, for "
                             f"{len(fd_indices)} fd_indices {fd_indices}")

    # The stencil indices
    nweights, wdim, scale = process_weights(weights, expr, dim)
    if rows is not None:
        nweights = rows.ntaps
    indices, x0 = generate_indices(expr, dim, fd_order, side=side, matvec=matvec,
                                   x0=x0, nweights=nweights, fd_indices=fd_indices)
    # Finite difference weights corresponding to the indices. Computed via the
    # `coefficients` method (`taylor` or `symbolic`)
    if rows is not None:
        factor = dim.spacing**(-deriv_order)
        weights = [factor*w for w in rows.symbols(dim, expr.grid)]
    elif weights is None:
        weights = fd_weights_registry[coefficients](expr, deriv_order, indices, x0)
        _, wdim, _ = process_weights(weights, expr, dim)
    elif isinstance(weights, Iterable) and len(weights) != len(indices):
        warning(f"Number of weights ({len(weights)}) does not match "
                f"number of indices ({len(indices)}), reverting to Taylor")
        scale = False
        wdim = None
        weights = fd_weights_registry['taylor'](expr, deriv_order, indices, x0)

    # A Function-valued stencil supplies one coefficient per index
    if wdim is not None:
        weights = [weights._subs(wdim, i) for i in range(len(indices))]

    if scale:
        factor = dim.spacing**(-deriv_order)
        weights = [factor*w for w in weights]

    if rows is None:
        weights, dtype = _evaluate_weights(weights, expr.dtype, dim.spacing,
                                           arithm_mode, spacing_map)

    # Transpose the FD, if necessary
    if matvec == transpose:
        weights = weights[::-1]
        indices = indices.transpose()

    # Shift index due to staggering, if any
    indices = indices.shift(-(expr.indices_ref[dim] - dim))

    # A weight that varies along `dim` is indexed by the point of the forward
    # stencil, which the transpose reads
    varying = any(sympify(w).has(dim) for w in weights)
    if matvec == transpose and varying:
        weights = [w.subs(dim, i) for w, i in zip(weights, indices, strict=True)]

    # The user may wish to restrict expansion to selected derivatives
    if callable(expand):
        expand = expand(dim)
    # Weights that vary in space are not stencil coefficients
    expand = expand or varying

    # With a `subdomain`, `expr` is treated as zero outside it: every stencil tap
    # is multiplied by the indicator of the point it reads, 1 if `subdomain`
    # spans the whole of `dim`. The derivative then extends past `subdomain` by
    # the stencil radius, on top of the growth of `expr` itself (e.g., the inner
    # derivative of a cross derivative)
    if subdomain is not None:
        growth = merge_growth([expr._growth, {dim.root: indices.radius}])
    else:
        growth = {}
    # Expanded, a single tap is a product, which has no growth to carry
    if growth and len(indices) == 1 and not varying:
        expand = False

    if not expand and indices.expr is not None:
        weights = Weights(name='w', dimensions=indices.free_dim,
                          initvalue=weights, dtype=dtype)

        # Inject the StencilDimension
        # E.g. `x + i*h_x` into `f(x)` s.t. `f(x + i*h_x)`
        expr = expr.shift(dim, indices.expr - dim)
        if subdomain is not None:
            expr = expr * subdomain._indicator(dim.root, indices.offset(indices.expr))

        # Interpolate Functions shifted off the grid
        with suppress(AttributeError):
            expr = expr._evaluate(
                expand=False, arithm_mode=arithm_mode, spacing_map=spacing_map
            )

        deriv = DiffDerivative(
            expr*weights, {dim: indices.free_dim}, deriv_order=deriv_order,
            growth=growth
        )
    else:
        terms = []
        for i, c in zip(indices, weights, strict=True):
            # The FD term
            term = expr.shift(dim, i - dim) * c
            if subdomain is not None:
                term = term * subdomain._indicator(dim.root, indices.offset(i))

            # Interpolate Functions shifted off the grid
            with suppress(AttributeError):
                term = term._evaluate(
                    arithm_mode=arithm_mode, spacing_map=spacing_map
                )

            terms.append(term)

        deriv = EvalDerivative(*terms, base=expr, growth=growth)

    return deriv


def _evaluate_weights(weights, dtype, spacing, arithm_mode, spacing_map):
    """
    Return the stencil coefficients and their storage dtype.

    If the field or spacing is FP16 and `spacing_map` supplies a finite
    numeric spacing, substitute its exact rational value before rounding
    the coefficients. Unspecified spacings remain symbolic.

    Examples
    --------
    For an FP16 field, the default arithmetic mode uses FP32 weights.
    With `arithm_mode='fp16'` and `h = 1`, the coefficient `1/(12*h)`
    rounds to `0.08331298828125`.

    With `h = np.float16(0.3)`, the supplied value is `0.300048828125`.
    Rounding `1/h` to FP16 before dividing by 12 gives `0.277587890625`.
    Rounding `1/(12*h)` only at the end gives `0.27783203125`.

    If `u` is 1 everywhere, computing `u.dx2` simply adds up the stencil
    weights. They must sum to zero because the derivative of a constant is zero.

    For a five-point stencil with `h_x = 10`, rounding each weight to FP16
    independently gives a sum of `1.14e-5`. Changing the center weight alone
    cannot cancel this error in FP16. Devito adjusts the center and the two
    outermost weights so the stored weights sum to exactly zero.

    At runtime, rounding during FP16 addition can still produce a small
    nonzero result.
    """
    values = [sympify(w) for w in weights]

    # In u.dxdy, u.dx can already be FP32 while h_y is still FP16
    if spacing_map and spacing in spacing_map:
        h = sympify(spacing_map[spacing])
        if h.is_Number and \
           h.is_finite and \
           np.float16 in (dtype, extract_dtype(spacing)):
            subs = {spacing: Rational(h)}
            values = [w.xreplace(subs) for w in values]

    # Even integer fields need real coefficients
    if dtype != np.float16 or arithm_mode != 'fp16':
        dtype = infer_dtype([dtype, np.float32])
        precision = _PRECISION.get(dtype, _PRECISION[np.float32])
        return [w.evalf(precision) for w in values], dtype

    # Leave runtime expressions symbolic and preserve out-of-range diagnostics
    limit = float(np.finfo(np.float16).max)
    if not all(w.is_Number and w.is_real and abs(w) <= limit for w in values):
        return values, dtype

    # Round explicit and registered coefficients independently
    rounded = np.asarray(values, dtype=np.float16)
    if isinstance(weights, TaylorWeights) and weights.is_zero_sum:
        _balance_weights(rounded, limit)

    # Keep exact zeros so that stencil lowering can omit those terms
    return [sympify(float(w)) if w else S.Zero for w in rounded], dtype


def _balance_weights(weights, limit):
    """
    Restore the zero sum of rounded derivative weights in place.

    Start with the largest weights and pass any rounding error on to
    smaller weights, whose FP16 spacing is finer. For a symmetric stencil
    `[a, b, c, b, a]`, adjust `c` first, then split the remaining correction
    equally between the two copies of `b` and finally those of `a`.
    """
    residual = weights.sum(dtype=np.float64)
    if residual == 0:
        return

    symmetric = np.array_equal(weights, weights[::-1])
    n = (len(weights) + 1)//2 if symmetric else len(weights)

    for i in np.argsort(-np.abs(weights[:n])):
        j = len(weights) - 1 - i if symmetric else i
        count = 1 if i == j else 2

        # Measure the actual correction after rounding back to FP16
        old = np.float64(weights[i])
        weights[i] = weights[j] = np.clip(old - residual/count, -limit, limit)
        residual += count * (weights[i] - old)
        if residual == 0:
            break
