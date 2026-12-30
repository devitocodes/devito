from functools import cached_property, partial, wraps
from itertools import product

import numpy as np
from sympy import Expr, Rational, S, cacheit, finite_diff_weights, nsimplify, sympify

from devito.logger import warning
from devito.tools import Tag, as_tuple
from devito.types.dimension import StencilDimension


class Transpose(Tag):
    """
    Utility class to change the sign of a derivative. This is only needed
    for odd order derivatives, which require a minus sign for the transpose.
    """
    pass


direct = Transpose('direct', 1)
transpose = Transpose('transpose', -1)


class Side(Tag):
    """
    Class encapsulating the side of the shift for derivatives.
    """

    def adjoint(self, matvec):
        if matvec is direct:
            return self
        else:
            if self is centered:
                return centered
            elif self is right:
                return left
            elif self is left:
                return right
            else:
                raise ValueError("Unsupported side value")


left = Side('left', -1)
right = Side('right', 1)
centered = Side('centered', 0)


def check_input(func):
    @wraps(func)
    def wrapper(expr, *args, **kwargs):
        try:
            return S.Zero if expr.is_Number else func(expr, *args, **kwargs)
        except Exception as e:
            raise type(e)(f"Error while computing finite-difference for expr={expr}: "
                          f"{e}") from e
    return wrapper


def dim_with_order(dims, orders):
    """
    Create all possible derivative order for each dims
    for example dim_with_order((x, y), 1) outputs:
    [(1, 0), (0, 1), (1, 1)]
    """
    ndim = len(dims)
    max_order = np.min([6, np.max(orders)])
    # Get all combinations and remove (0, 0, 0)
    all_comb = tuple(product(range(max_order+1), repeat=ndim))[1:]
    # Only keep the one with each dimension maximum order
    all_comb = [c for c in all_comb if all(c[k] <= orders[k] for k in range(ndim))]
    return all_comb


def deriv_name(dims, orders):
    name = []
    for d, o in zip(dims, orders, strict=True):
        name_dim = 't' if d.is_Time else d.root.name
        name.append(f'd{name_dim}{o}' if o > 1 else f'd{name_dim}')

    return ''.join(name)


def generate_fd_shortcuts(dims, so, to=0):
    """Create all legal finite-difference derivatives for the given Function."""
    orders = tuple(to if i.is_Time else so for i in dims)

    from devito.finite_differences.derivative import Derivative

    def diff_f(expr, deriv_order, dims, fd_order, side=None, **kwargs):
        # Separate dimensions to always have cross derivatives return nested
        # derivatives. E.g `u.dxdy -> u.dx.dy`
        dims = as_tuple(dims)
        deriv_order = as_tuple(deriv_order)
        fd_order = as_tuple(fd_order)
        expr = Derivative(expr, *dims, deriv_order=deriv_order, fd_order=fd_order,
                          side=side, **kwargs)
        return expr

    all_combs = dim_with_order(dims, orders)

    derivatives = {}

    # All conventional FD shortcuts
    for o in all_combs:
        fd_dims = tuple(d for d, o_d in zip(dims, o, strict=True) if o_d > 0)
        d_orders = tuple(o_d for d, o_d in zip(dims, o, strict=True) if o_d > 0)
        fd_orders = tuple(to if d.is_Time else so for d in fd_dims)
        deriv = partial(diff_f, deriv_order=d_orders, dims=fd_dims, fd_order=fd_orders)
        name_fd = deriv_name(fd_dims, d_orders)
        dname = (d.root.name for d in fd_dims)
        description = f'derivative of order {d_orders} w.r.t dimension {dname}'
        derivatives[name_fd] = (deriv, description)

    # Add non-conventional, non-centered first-order FDs
    for d, o in zip(dims, orders, strict=True):
        name = 't' if d.is_Time else d.root.name
        # Add centered first derivatives
        deriv = partial(diff_f, deriv_order=1, dims=d, fd_order=o, side=centered)
        name_fd = f'd{name}c'
        description = f'centered derivative staggered w.r.t dimension {d.name}'
        derivatives[name_fd] = (deriv, description)
        # Left
        deriv = partial(diff_f, deriv_order=1, dims=d, fd_order=o, side=left)
        name_fd = f'd{name}l'
        description = f'left first order derivative w.r.t dimension {d.name}'
        derivatives[name_fd] = (deriv, description)
        # Right
        deriv = partial(diff_f, deriv_order=1, dims=d, fd_order=o, side=right)
        name_fd = f'd{name}r'
        description = f'right first order derivative w.r.t dimension {d.name}'
        derivatives[name_fd] = (deriv, description)

    # Add RSFD for first order derivatives
    for d, o in zip(dims, orders, strict=True):
        if not d.is_Time:
            name = d.root.name
            deriv = partial(diff_f, deriv_order=1, dims=d, fd_order=o, method='RSFD')
            name_fd = f'd{name}45'
            description = f'Derivative w.r.t {d.name} with rotated 45 degree FD'
            derivatives[name_fd] = (deriv, description)

    return derivatives


class IndexSet(tuple):

    """
    The points of a finite-difference expansion.
    """

    def __new__(cls, dim, indices=None, expr=None, fd=None):
        assert indices is not None or expr is not None

        if fd is None:
            try:
                v = {d for d in expr.free_symbols if isinstance(d, StencilDimension)}
                assert len(v) == 1
                fd = v.pop()
            except AttributeError:
                pass

        if not indices:
            assert expr is not None
            indices = [expr.subs(fd, i) for i in fd.range]

        obj = super().__new__(cls, indices)
        obj.dim = dim
        obj.expr = expr
        obj.free_dim = fd

        return obj

    def __repr__(self):
        return "IndexSet({})".format(", ".join(str(i) for i in self))

    @property
    def spacing(self):
        return self.dim.spacing

    def offset(self, index):
        """
        Offset, in grid points, of the point `index` from `dim`: e.g. 2 for
        `x + 2*h_x`, or `i0` for `x + i0*h_x` in unexpanded form.
        """
        return sympify((index - self.dim) / self.spacing)

    @cached_property
    def radius(self):
        """Largest distance, in grid points, between `dim` and the points."""
        return max(abs(self.offset(i)) for i in self)

    def transpose(self):
        """
        Transpose the IndexSet.
        """
        mapper = {self.spacing: -self.spacing}

        indices = []
        for i in reversed(self):
            try:
                iloc = i.xreplace(mapper)
            except AttributeError:
                # Pure number -> sympify
                iloc = sympify(i).xreplace(mapper)
            indices.append(iloc)

        try:
            free_dim = self.free_dim.transpose()
            mapper.update({self.free_dim: -free_dim})
        except AttributeError:
            free_dim = self.free_dim

        try:
            expr = self.expr.xreplace(mapper)
        except AttributeError:
            expr = None

        return IndexSet(self.dim, indices, expr=expr, fd=free_dim)

    def shift(self, v):
        """
        Construct a new IndexSet with all indices shifted by `v`.
        """
        indices = [i + v for i in self]

        try:
            expr = self.expr + v
        except TypeError:
            expr = None

        return IndexSet(self.dim, indices, expr=expr, fd=self.free_dim)


def make_stencil_dimension(expr, _min, _max):
    """
    Create a StencilDimension for `expr` with unique name.
    """
    n = len(expr.find(StencilDimension))
    return StencilDimension(f'i{n}', _min, _max)


class TaylorWeights(tuple):

    """
    Taylor coefficients generated by Devito.

    Only generated weights may be adjusted to preserve a zero sum during
    rounding. This type distinguishes them from identical user-supplied weights.
    """

    @cached_property
    def is_zero_sum(self):
        """Derivative weights sum to zero, interpolation weights to one."""
        return sum(self) == 0


@cacheit
def _numeric_weights(deriv_order, indices, x0):
    return TaylorWeights(finite_diff_weights(deriv_order, indices, x0)[-1][-1])


def numeric_weights(function, deriv_order, indices, x0):
    # Compute exact weights even for a float `x0`, e.g. `x + 0.5*h_x`
    x0 = nsimplify(x0, rational=True, rational_conversion='exact')
    return _numeric_weights(deriv_order, indices, x0)


fd_weights_registry = {'taylor': numeric_weights, 'standard': numeric_weights,
                       'symbolic': numeric_weights}  # Backward compat for 'symbolic'
coeff_priority = {'taylor': 1, 'standard': 1}


def generate_indices(expr, dim, order, side=None, matvec=None, x0=None, nweights=0,
                     deriv_order=0):
    """
    Indices for the finite-difference scheme.

    Parameters
    ----------
    expr : expr-like
        Expression that is differentiated.
    dim : Dimension
        Dimensions w.r.t which the derivative is taken.
    order : int
        Order of the finite-difference scheme.
    side : Side, optional
        Side of the scheme (centered, left, right).
    matvec : Transpose, optional
        Forward (matvec=direct) or transpose (matvec=transpose) mode of the
        finite difference. Defaults to `direct`.
    x0 : dict of {Dimension: Dimension or Expr or Number}, optional
        Origin of the scheme, ie. `x`, `x + .5 * x.spacing`, ...
    nweights : int, optional
        Number of user-provided weights, if any.
    deriv_order : int, optional
        Order of the derivative. A stencil needs at least `deriv_order + 1`
        points to approximate it, so the stencil is widened, if necessary.

    Returns
    -------
    An IndexSet, representing an ordered list of indices.
    """
    # Check size of input weights
    if nweights > 0:
        do, dw = order + 1 + order % 2, nweights
        if do < dw:
            raise ValueError(f"More weights ({nweights}) provided than the maximum "
                             f"stencil size ({order + 1}) for order {order} scheme")
        elif do > dw:
            order = nweights - nweights % 2
            warning(f"Less weights ({nweights}) provided than the stencil size"
                    f"({order + 1}) for order {order} scheme."
                    f" Reducing order to {order}")
    # Evaluation point
    x0 = sympify((x0 or {}).get(dim) or expr.indices_ref[dim])

    # If provided a pure number, assume it's a valid index
    if x0.is_Number:
        if not nweights:
            # At least `deriv_order + 1` points are needed
            order = max(order, deriv_order + deriv_order % 2)
        d = make_stencil_dimension(expr, -order//2, order//2)
        iexpr = x0 + d * dim.spacing
        return IndexSet(dim, expr=iexpr), x0

    # Normalize x0 `Dimension` to match index if the latter is a `SubDimension` of
    # the former
    x0 = x0.subs({d.root: d for d in expr.dimensions if d.root is dim and d.is_Sub})

    # Evaluation point relative to the expression's grid
    mid = (x0 - expr.indices_ref[dim]).subs({dim: 0, dim.spacing: 1})

    # Shift for side
    side = side or centered

    # Indices range
    r = (nweights or order) / 2
    o_min = int(np.ceil(mid - r)) + side.val
    o_max = int(np.floor(mid + r)) + side.val
    if o_max == o_min:
        if dim.is_Time or not bool(expr.staggered):
            o_max += 1
        else:
            o_min -= 1

    # A stencil with fewer than `deriv_order + 1` points cannot approximate a
    # `deriv_order` derivative, and its weights would all be zero, e.g. a
    # second derivative evaluated half-way between two grid points with
    # `fd_order=2`. In that case, widen the stencil symmetrically about the
    # evaluation point until it is large enough. User-provided weights are
    # left untouched
    while not nweights and o_max - o_min < deriv_order:
        r += S.Half
        o_min = min(o_min, int(np.ceil(mid - r)) + side.val)
        o_max = max(o_max, int(np.floor(mid + r)) + side.val)

    # StencilDimension and expression
    d = make_stencil_dimension(expr, o_min, o_max)
    iexpr = expr.indices_ref[dim] + d * dim.spacing

    return IndexSet(dim, expr=iexpr), x0


def make_shift_x0(shift, ndim):
    """
    Returns a callable that calculates a shifted origin for each derivative
    of an operation derivatives scheme (given by ndim) given a shift object
    which can be a None, a float or a tuple with shape equal to ndim
    """
    if shift is None:
        return lambda s, d, i, j: None
    elif sympify(shift).is_Number:
        return lambda s, d, i, j: d + Rational(s) * d.spacing
    elif type(shift) is tuple and np.shape(shift) == ndim:
        if len(ndim) == 1:
            return lambda s, d, i, j: d + s[j] * d.spacing
        elif len(ndim) == 2:
            return lambda s, d, i, j: d + s[i][j] * d.spacing
        else:
            raise ValueError("ndim length must be equal to 1 or 2")
    raise ValueError("shift parameter must be one of the following options: "
                     f"None, float or tuple with shape equal to {ndim}")


def process_weights(weights, expr, dim):
    from devito.symbolics import retrieve_functions
    if weights is None:
        return 0, None, False
    elif isinstance(weights, Expr):
        w_func = retrieve_functions(weights)
        assert len(w_func) == 1, "Only one function expected in weights"
        weights = w_func[0]
        if len(weights.dimensions) == 1:
            return weights.shape[0], weights.dimensions[0], False
        try:
            # Already a derivative
            wdim = {d for d in weights.dimensions if d not in expr.base.dimensions}
        except AttributeError:
            wdim = {d for d in weights.dimensions if d not in expr.dimensions}
        assert len(wdim) == 1
        wdim = wdim.pop()
        shape = weights.shape
        return shape[weights.dimensions.index(wdim)], wdim, False
    else:
        # Adimensional weight from custom coeffs need to be multiplied by h^order
        scale = all(sympify(w).is_Number for w in weights)
        return len(list(weights)), None, scale
