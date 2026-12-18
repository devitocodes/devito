from collections.abc import Iterable
from contextlib import suppress

import numpy as np
from sympy import Rational, S, sympify

from devito.logger import warning
from devito.tools import extract_dtype, infer_dtype

from .differentiable import DiffDerivative, EvalDerivative, Weights, merge_growth
from .tools import (
    TaylorWeights, centered, check_input, direct, fd_weights_registry, generate_indices,
    left, process_weights, right, transpose
)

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
# keep FP64 literals within one ULP. For FP16, _evaluate_weights rounds
# numeric coefficients to the nearest representable np.float16 value.
_PRECISION = {np.float32: 9, np.float64: 20, np.complex64: 9, np.complex128: 20}


@check_input
def cross_derivative(expr, dims, fd_order, deriv_order, x0=None, side=None, **kwargs):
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
    for d, fd, dim in zip(deriv_order, fd_order, dims, strict=True):
        expr = generic_derivative(expr, dim=dim, fd_order=fd, deriv_order=d, x0=x0,
                                  side=side, **kwargs)

    return expr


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
                       subdomain=None, arithm_mode='default', spacing_map=None):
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

    Returns
    -------
    expr-like
        ``deriv-order`` derivative of ``expr``.
    """
    # First order derivative with 2nd order FD is strongly discouraged so taking
    # first order fd that is a lot better
    if deriv_order == 1 and fd_order == 2 and side is None:
        fd_order = 1

    # Zeroth order is the identity when `expr` already sits at `x0`, not a
    # stencil centred there.
    if deriv_order == 0 and (not x0 or index_at(expr, dim) == x0.get(dim)):
        return expr

    # Enforce stable time coefficients
    coefficients = 'taylor' if dim.is_Time else expr.coefficients

    return make_derivative(expr, dim, fd_order, deriv_order, side,
                           matvec, x0, coefficients, expand, weights, subdomain,
                           arithm_mode=arithm_mode, spacing_map=spacing_map)


# Backward compatibility
def first_derivative(expr, dim, fd_order, **kwargs):
    return generic_derivative(expr, dim, fd_order, 1, **kwargs)


def make_derivative(expr, dim, fd_order, deriv_order, side, matvec, x0, coefficients,
                    expand, weights=None, subdomain=None, arithm_mode='default',
                    spacing_map=None):
    """Build an expanded sum or an indexed stencil from the same weights."""
    # Expand short time stencils to simplify buffering and streaming
    expand = True if dim.is_Time else expand

    # The stencil indices
    nweights, wdim, scale = process_weights(weights, expr, dim)
    indices, x0 = generate_indices(expr, dim, fd_order, side=side, matvec=matvec,
                                   x0=x0, nweights=nweights)
    # Finite difference weights corresponding to the indices. Computed via the
    # `coefficients` method (`taylor` or `symbolic`)
    if weights is None:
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

    weights, dtype = _evaluate_weights(weights, expr.dtype, dim.spacing,
                                       arithm_mode, spacing_map)

    # Transpose the FD, if necessary
    if matvec == transpose:
        weights = weights[::-1]
        indices = indices.transpose()

    # Shift index due to staggering, if any
    indices = indices.shift(-(expr.indices_ref[dim] - dim))

    # The user may wish to restrict expansion to selected derivatives
    if callable(expand):
        expand = expand(dim)

    # With a `subdomain`, `expr` is treated as zero outside it: every stencil tap
    # is multiplied by the indicator of the point it reads, 1 if `subdomain`
    # spans the whole of `dim`. The derivative then extends past `subdomain` by
    # the stencil radius, on top of the growth of `expr` itself (e.g., the inner
    # derivative of a cross derivative)
    if subdomain is not None:
        growth = merge_growth([expr._growth, {dim.root: indices.radius}])
    else:
        growth = {}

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

    A derivative should vanish on a constant field. For a generated stencil
    `[a, b, c, b, a]`, Devito first rounds `a` and `b` to FP16. The center
    that would make the sum zero, `-2*(a + b)`, may lie between two FP16
    values. Choosing the nearest one minimizes the absolute sum for those
    fixed pairs. If the user supplies the weights, Devito rounds `c` as given.

    For the five-point second derivative at spacing 10, independently
    rounding each coefficient to FP16 gives a sum of +1.14e-5. This can
    amplify a constant field over repeated updates. Computing the center
    from the rounded pairs gives -3.81e-6.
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

    # Explicit and registered coefficients retain their supplied center
    if isinstance(weights, TaylorWeights) and weights.has_dependent_center:
        left = np.asarray(values[:len(values)//2], dtype=np.float16)

        # The nearest FP16 center can still leave a residual of either sign
        target = -2 * left.sum(dtype=np.float64)
        center = np.float16(np.clip(target, -limit, limit))
        rounded = [*left, center, *reversed(left)]
    else:
        rounded = np.asarray(values, dtype=np.float16)

    # Keep exact zeros so that stencil lowering can omit those terms
    return [sympify(float(w)) if w else S.Zero for w in rounded], dtype
