from collections import ChainMap
from functools import cached_property, singledispatch
from itertools import product

import numpy as np
import sympy
from sympy.core.add import _addsort
from sympy.core.decorators import call_highest_priority
from sympy.core.evalf import evalf_table
from sympy.core.mul import _mulsort

try:
    from sympy.core.core import ordering_of_classes
except ImportError:
    # Moved in 1.13
    from sympy.core.basic import ordering_of_classes

from devito.finite_differences.interpolation import (
    interp_at, interp_mapper, post_x0_indices
)
from devito.finite_differences.tools import coeff_priority, make_shift_x0
from devito.logger import warning
from devito.tools import (
    Pickable, Tag, as_tuple, extract_dtype, filter_ordered, flatten, frozendict,
    infer_dtype, infer_dtype_from_args, is_integer, is_number, memoized_func, split
)
from devito.types import Array, DimensionTuple, Evaluable, StencilDimension
from devito.types.basic import AbstractFunction, Indexed

__all__ = [
    'Conj',
    'DiffDerivative',
    'Differentiable',
    'EvalDerivative',
    'Imag',
    'IndexDerivative',
    'IndexDerivativeProperty',
    'LocalScatter',
    'LocalSum',
    'Real',
    'Weights',
    'WeightsExpr',
]


class Differentiable(sympy.Expr, Evaluable):

    """
    A Differentiable is an algebraic expression involving Functions, which can
    be derived w.r.t. one or more Dimensions.
    """

    # Set the operator priority higher than SymPy (10.0) to force the overridden
    # operators to be used
    _op_priority = sympy.Expr._op_priority + 1.

    __rkwargs__ = ('space_order', 'interp_order', 'time_order', 'indices')

    @cached_property
    def _functions(self):
        return frozenset().union(*[i._functions for i in self._args_diff])

    @cached_property
    def _args_diff(self):
        ret = [i for i in self.args if isinstance(i, Differentiable)]
        ret.extend([i.function for i in self.args if i.is_Indexed])
        return tuple(ret)

    @cached_property
    def space_order(self):
        # Default 100 is for "infinitely" differentiable
        return min([getattr(i, 'space_order', 100) or 100 for i in self._args_diff],
                   default=100)

    @cached_property
    def interp_order(self):
        # Default 2 is a reasonable default for interpolation
        return min([getattr(i, 'interp_order', 2) or 2 for i in self._args_diff],
                   default=2)

    @cached_property
    def time_order(self):
        # Default 100 is for "infinitely" differentiable
        return min([getattr(i, 'time_order', 100) or 100 for i in self._args_diff],
                   default=100)

    @cached_property
    def grid(self):
        grids = {getattr(i, 'grid', None) for i in self._args_diff} - {None}
        grids = {g.root for g in grids}
        if len(grids) > 1:
            warning("Expression contains multiple grids, returning first found")
        try:
            return grids.pop()
        except KeyError:
            return None

    @cached_property
    def dtype(self):
        dtypes = {f.dtype for f in self._functions} - {None}
        return infer_dtype(dtypes)

    @cached_property
    def indices(self):
        if not self._args_diff:
            return DimensionTuple()

        # Get indices of all args and merge them
        mapper = {}
        for a in self._args_diff:
            for d, i in a.indices.getters.items():
                mapper.setdefault(d, []).append(i)

        # Filter unique indices
        mapper = {k: v[0] if len(v) == 1 else tuple(filter_ordered(v))
                  for k, v in mapper.items()}

        return DimensionTuple(*mapper.values(), getters=tuple(mapper.keys()))

    @cached_property
    def dimensions(self):
        if not self._args_diff:
            return DimensionTuple()

        # Use the staggering of the highest priority function
        return highest_priority(self).dimensions

    @cached_property
    def staggered(self):
        if not self._args_diff:
            return None

        # Use the staggering of the highest priority function
        return highest_priority(self).staggered

    @cached_property
    def root_dimensions(self):
        """Tuple of root Dimensions of the physical space Dimensions."""
        return tuple(d.root for d in self.dimensions if d.is_Space)

    @property
    def indices_ref(self):
        """The reference indices of the object (indices at first creation)."""
        if len(self._args_diff) == 1:
            return self._args_diff[0].indices_ref
        elif len(self._args_diff) == 0:
            return DimensionTuple(*self.dimensions, getters=self.dimensions)
        return highest_priority(self).indices_ref

    @cached_property
    def is_TimeDependent(self):
        return any(i.is_Time for i in self.dimensions)

    @cached_property
    def _fd(self):
        # Filter out all args with fd order too high
        fd_args = []
        for f in self._args_diff:
            try:
                if f.space_order <= self.space_order and \
                        (not f.is_TimeDependent or f.time_order <= self.time_order):
                    fd_args.append(f)
            except AttributeError:
                pass
        return dict(ChainMap(*[getattr(i, '_fd', {}) for i in fd_args]))

    @cached_property
    def _symbolic_functions(self):
        return frozenset([i for i in self._functions if i.coefficients == 'symbolic'])

    @cached_property
    def function(self):
        if len(self._functions) == 1:
            return set(self._functions).pop()
        else:
            return None

    @cached_property
    def _uses_symbolic_coefficients(self):
        return bool(self._symbolic_functions)

    @cached_property
    def coefficients(self):
        coefficients = {f.coefficients for f in self._functions}
        # If there is multiple ones, we have to revert to the highest priority
        # i.e we have to remove symbolic
        key = lambda x: coeff_priority.get(x, -1)
        return sorted(coefficients, key=key, reverse=True)[0]

    def _eval_at(self, func, **kwargs):
        return self.func(*[
            getattr(a, '_eval_at', lambda x, **kw: a)(func, **kwargs)  # noqa: B023
            for a in self.args  # false positive: lambda is invoked in-place
        ])

    @cached_property
    def _has_zero_halo(self):
        """True if the expression has derivatives with `halo=0`."""
        return any(a._has_zero_halo for a in self._args_diff)

    @cached_property
    def _growth(self):
        """
        Number of points, per root Dimension, by which the evaluated expression
        extends past the SubDomain that its `halo=0` derivatives restrict their
        argument to: the largest stencil radius of such derivatives. Empty if the
        expression has none.

        For example, with `S` a SubDomain restricting `x` and an 8th-order `g`,
        `g.dx(halo=0)` evaluated in an equation on `S` has a growth of `{x: 4}`:
        the equation must iterate over `S` grown by 4 points along `x` (see
        `DerivedSubDomain`).
        """
        return merge_growth(a._growth for a in self._args_diff)

    def _subs(self, old, new, **hints):
        if old == self:
            return new
        if old == new:
            return self
        args = list(self.args)
        for i, arg in enumerate(args):
            try:
                args[i] = arg._subs(old, new, **hints)
            except AttributeError:
                continue
        return self.func(*args, evaluate=False)

    @property
    def _eval_deriv(self):
        return self.func(*[getattr(a, '_eval_deriv', a) for a in self.args])

    @property
    def _fd_priority(self):
        return .75 if self.is_TimeDependent else .5

    def __hash__(self):
        return super().__hash__()

    def __getattr__(self, name):
        """
        Try calling a dynamically created FD shortcut.

        Notes
        -----
        This method acts as a fallback for __getattribute__
        """
        if name in self._fd:
            return self._fd[name][0](self)
        raise AttributeError(f"{self.__class__!r} object has no attribute {name!r}")

    # Override SymPy arithmetic operators
    @call_highest_priority('__radd__')
    def __add__(self, other):
        return Add(self, other)

    @call_highest_priority('__add__')
    def __iadd__(self, other):
        return Add(self, other)

    @call_highest_priority('__add__')
    def __radd__(self, other):
        return Add(other, self)

    @call_highest_priority('__rsub__')
    def __sub__(self, other):
        return Add(self, -other)

    @call_highest_priority('__sub__')
    def __isub__(self, other):
        return Add(self, -other)

    @call_highest_priority('__sub__')
    def __rsub__(self, other):
        return Add(other, -self)

    @call_highest_priority('__rmul__')
    def __mul__(self, other):
        return Mul(self, other)

    @call_highest_priority('__mul__')
    def __imul__(self, other):
        return Mul(self, other)

    @call_highest_priority('__mul__')
    def __rmul__(self, other):
        return Mul(other, self)

    def __pow__(self, other):
        return Pow(self, other)

    def __rpow__(self, other):
        return Pow(other, self)

    @call_highest_priority('__rdiv__')
    def __div__(self, other):
        return Mul(self, Pow(other, sympy.S.NegativeOne))

    @call_highest_priority('__div__')
    def __rdiv__(self, other):
        return Mul(other, Pow(self, sympy.S.NegativeOne))

    __truediv__ = __div__
    __rtruediv__ = __rdiv__

    def __floordiv__(self, other):
        from .elementary import floor
        return floor(self / other)

    def __rfloordiv__(self, other):
        from .elementary import floor
        return floor(other / self)

    def _inv(self, ref, safe=False):
        if safe:
            return SafeInv(self, ref or self)
        else:
            return 1 / self

    def __mod__(self, other):
        return Mod(self, other)

    def __rmod__(self, other):
        return Mod(other, self)

    def __neg__(self):
        return Mul(sympy.S.NegativeOne, self)

    def __eq__(self, other):
        ret = super().__eq__(other)
        if ret is NotImplemented or not ret:
            # Non comparable or not equal as sympy objects
            return False

        return all(getattr(self, i, None) == getattr(other, i, None)
                   for i in self.__rkwargs__)

    def _hashable_content(self):
        # SymPy computes the hash of all Basic objects as:
        # `hash((type(self).__name__,) + self._hashable_content())`
        # However, our subclasses will be named after the main SymPy classes,
        # for example sympy.Add -> differentiable.Add, so we need to override
        # the hashable content to specify it's our own subclasses
        return super()._hashable_content() + ('differentiable',)

    @property
    def name(self):
        return "".join(f.name for f in self._functions)

    def shift(self, dim, shift):
        """
        Shift  expression by `shift` along the Dimension `dim`.
        For example u.shift(x, x.spacing) = u(x + h_x).

        Every other space Dimension of the expression sharing the root of `dim`
        is shifted too: an expression may mix Functions defined on the Grid,
        e.g. `f(x)`, with Functions defined on a SubDomain, e.g. `p(ix)`.
        """
        from devito.symbolics import retrieve_dimensions  # noqa

        expr = self
        for d in retrieve_dimensions(self, mode='unique'):
            if d is not dim and dim.root in d._defines and not d.is_NonlinearDerived:
                expr = expr._subs(d, d + shift)
        return expr._subs(dim, dim + shift)

    @property
    def laplace(self):
        """
        Generates a symbolic expression for the Laplacian, the second
        derivative w.r.t all spatial Dimensions.
        """
        return self.laplacian()

    def laplacian(self, shift=None, order=None, method='FD', side=None, **kwargs):
        """
        Laplacian of the Differentiable with shifted derivatives and custom
        FD order.

        Each second derivative is left-right (i.e D^T D with D the first derivative ):
        `(self.dx(x0=dim+shift*dim.spacing,
                  fd_order=order)).dx(x0=dim-shift*dim.spacing, fd_order=order)`

        Parameters
        ----------
        shift: Number, optional, default=None
            Shift for the center point of the derivative in number of gridpoints
        order: int, optional, default=None
            Discretization order for the finite differences.
            Uses `func.space_order` when not specified
        method: str, optional, default='FD'
            Discretization method. Options are 'FD' (default) and
            'RSFD' (rotated staggered grid finite-difference).
        side : Side or tuple of Side, optional, default=centered
            Side of the finite difference location, centered (at x), left (at x - 1)
            or right (at x + 1).
        weights/w: list, tuple, or dict, optional, default=None
            Custom weights for the finite difference coefficients.
        """
        w = kwargs.get('weights', kwargs.get('w'))
        order = order or self.space_order
        space_dims = self.root_dimensions
        shift_x0 = make_shift_x0(shift, (len(space_dims),))
        derivs = tuple(f'd{d.name}2' for d in space_dims)
        return Add(*[getattr(self, d)(x0=shift_x0(shift, space_dims[i], None, i),
                                      method=method, fd_order=order, side=side, w=w)
                     for i, d in enumerate(derivs)])

    def div(self, shift=None, order=None, method='FD', side=None, **kwargs):
        """
        Divergence of the input Function.

        Parameters
        ----------
        func : Function or TensorFunction
            Function to take the divergence of
        shift: Number, optional, default=None
            Shift for the center point of the derivative in number of gridpoints
        order: int, optional, default=None
            Discretization order for the finite differences.
            Uses `func.space_order` when not specified
        method: str, optional, default='FD'
            Discretization method. Options are 'FD' (default) and
            'RSFD' (rotated staggered grid finite-difference).
        side : Side or tuple of Side, optional, default=centered
            Side of the finite difference location, centered (at x), left (at x - 1)
            or right (at x + 1).
        weights/w: list, tuple, or dict, optional, default=None
            Custom weights for the finite difference coefficients.
        """
        w = kwargs.get('weights', kwargs.get('w'))
        space_dims = self.root_dimensions
        shift_x0 = make_shift_x0(shift, (len(space_dims),))
        order = order or self.space_order
        return Add(*[getattr(self, f'd{d.name}')(x0=shift_x0(shift, d, None, i),
                                                 fd_order=order, method=method, side=side,
                                                 w=w)
                     for i, d in enumerate(space_dims)])

    def grad(self, shift=None, order=None, method='FD', side=None, **kwargs):
        """
        Gradient of the input Function.

        Parameters
        ----------
        func : Function or TensorFunction
            Function to take the gradient of
        shift: Number, optional, default=None
            Shift for the center point of the derivative in number of gridpoints
        order: int, optional, default=None
            Discretization order for the finite differences.
            Uses `func.space_order` when not specified
        method: str, optional, default='FD'
            Discretization method. Options are 'FD' (default) and
            'RSFD' (rotated staggered grid finite-difference).
        side : Side or tuple of Side, optional, default=centered
            Side of the finite difference location, centered (at x), left (at x - 1)
            or right (at x + 1).
        weights/w: list, tuple, or dict, optional, default=None
            Custom weights for the finite difference coefficients.
        """
        from devito.types.tensor import VectorFunction, VectorTimeFunction
        space_dims = self.root_dimensions
        shift_x0 = make_shift_x0(shift, (len(space_dims),))
        order = order or self.space_order

        w = kwargs.get('weights', kwargs.get('w'))
        comps = [getattr(self, f'd{d.name}')(x0=shift_x0(shift, d, None, i),
                                             fd_order=order, method=method, side=side,
                                             w=w)
                 for i, d in enumerate(space_dims)]
        vec_func = VectorTimeFunction if self.is_TimeDependent else VectorFunction
        return vec_func(name=f'grad_{self.name}', time_order=self.time_order,
                        space_order=self.space_order, components=comps, grid=self.grid)

    def biharmonic(self, weight=1):
        """
        Generates a symbolic expression for the weighted biharmonic operator w.r.t.
        all spatial Dimensions Laplace(weight * Laplace (self))
        """
        space_dims = self.root_dimensions
        derivs = tuple(f'd{d.name}2' for d in space_dims)
        return Add(*[getattr(self.laplace * weight, d) for d in derivs])

    def diff(self, *symbols, **assumptions):
        """
        Like ``sympy.diff``, but return a ``devito.Derivative`` instead of a
        ``sympy.Derivative``.
        """
        from devito.finite_differences.derivative import Derivative
        return Derivative(self, *symbols, **assumptions)

    def has(self, *pattern):
        """
        Unlike generic SymPy use cases, in Devito the majority of calls to `has`
        occur through the finite difference routines passing `sympy.core.symbol.Symbol`
        as `pattern`. Since the generic `_has` can be prohibitively expensive,
        we here quickly handle this special case, while using the superclass' `has`
        as fallback.
        """
        for p in pattern:
            # Following sympy convention, return True if any is found
            if isinstance(p, type) \
                    and issubclass(p, sympy.Symbol) \
                    and any(isinstance(i, p) for i in self.free_symbols):
                # Symbols (and subclasses) are the leaves of an expression, and they
                # are promptly available via `free_symbols`. So this is super quick
                return True
        return super().has(*pattern)

    def has_free(self, *patterns):
        """
        Return True if self has object(s) `patterns` as a free expression,
        False otherwise.

        Notes
        -----
        This is overridden in SymPy 1.10, but not in previous versions.
        """
        try:
            return super().has_free(*patterns)
        except AttributeError:
            return all(i in self.free_symbols for i in patterns)


@memoized_func(scope='build')
def deep_priority(expr):
    """
    The highest `_fd_priority` among the Functions inside `expr`.

    `expr._fd_priority` does not give this: an `Add` or `Mul` falls back on a
    generic value, so `mu*tau_xx` reports .75 rather than `tau_xx`'s 2.1.
    """
    prio = getattr(expr, '_fd_priority', 0)
    return max([prio] + [deep_priority(i)
                         for i in getattr(expr, '_args_diff', ())])


def highest_priority(diff_op, candidates=None):
    """
    The Function whose location a product should be evaluated at.

    `candidates` restricts the choice to a subset of the operands; without it
    the whole expression's differentiable arguments are considered.
    """
    args_diff = diff_op._args_diff if candidates is None else tuple(candidates)
    if not args_diff:
        return diff_op

    # We want to get the object with highest priority
    # We also need to make sure that the object with the largest
    # set of dimensions is used when multiple ones with the same
    # priority appear
    # `deep_priority`, not `_fd_priority`: an `Add` or `Mul` reports a generic
    # fallback, so operands would tie and `sorted` would pick on argument order
    prio = lambda x: (deep_priority(x), len(x.dimensions))
    prio_func = sorted(args_diff, key=prio, reverse=True)[0]

    # The highest priority must be a Function
    if not isinstance(prio_func, AbstractFunction):
        return highest_priority(prio_func)
    return prio_func


def merge_growth(growths):
    """
    Merge the growths `growths`, each a mapping from root Dimension to a number
    of points, keeping the largest per Dimension (see `Differentiable._growth`).
    """
    growth = {}
    for i in growths:
        for d, v in i.items():
            growth[d] = max(growth.get(d, 0), v)
    return frozendict(growth)


class DifferentiableOp(Differentiable):

    __sympy_class__ = None

    def __new__(cls, *args, **kwargs):
        # Do not re-evaluate if any of the args is an EvalDerivative,
        # since the integrity of these objects must be preserved
        if any(isinstance(i, EvalDerivative) for i in args):
            kwargs['evaluate'] = False

        obj = cls.__base__.__new__(cls, *args, **kwargs)

        # Unfortunately SymPy may build new sympy.core objects (e.g., sympy.Add),
        # so here we have to rebuild them as devito.core objects
        if kwargs.get('evaluate', True):
            obj = diffify(obj)

        return obj

    @sympy.cacheit
    def sort_key(self, order=None):
        coefficient, expr = self.as_coeff_Mul()

        base, exponent = expr.as_base_exp() if expr.is_Pow else (expr, sympy.S.One)

        if getattr(base, 'is_AbstractFunction', False):
            # SymPy's Expr.sort_key extracts the coefficient and exponent, then
            # reads the field's args directly. It gives 2*f(x) and 2*g(x) the
            # same key because both Devito fields have args (x,). Work around
            # this by calling the field's own sort_key, which includes its name.
            kind, args, _, _ = base.sort_key(order=order)
            return kind, args, exponent.sort_key(order=order), coefficient

        return super().sort_key(order=order)

    @cached_property
    def dtype(self):
        # Typed operands may carry vector types or casts absent from `_functions`
        return infer_dtype_from_args(self.args)

    def subs(self, *args, **kwargs):
        return self.func(
            *[getattr(a, 'subs', lambda x: a)(*args, **kwargs)  # noqa: B023
                for a in self.args], evaluate=False
        )  # false positive

    _subs = Differentiable._subs

    @property
    def _gather_for_diff(self):
        return self

    # Bypass useless expensive SymPy _eval_ methods, for which we either already
    # know or don't care about the answer, because it'd have ~zero impact on our
    # average expressions. Sign inference may also call `diff`, which here
    # constructs finite differences rather than symbolic derivatives

    def _eval_is_even(self):
        return None

    def _eval_is_odd(self):
        return None

    def _eval_is_integer(self):
        return None

    def _eval_is_negative(self):
        return None

    def _eval_is_extended_negative(self):
        return None

    def _eval_is_extended_nonpositive(self):
        return None

    def _eval_is_positive(self):
        return None

    def _eval_is_extended_positive(self):
        return None

    def _eval_is_extended_nonnegative(self):
        return None

    def _eval_is_zero(self):
        return None


class DifferentiableFunction(DifferentiableOp):

    def __new__(cls, *args, **kwargs):
        return cls.__sympy_class__.__new__(cls, *args, **kwargs)

    @property
    def _fd_priority(self):
        if highest_priority(self) is self:
            return super()._fd_priority
        return highest_priority(self)._fd_priority


class Add(DifferentiableOp, sympy.Add):
    __sympy_class__ = sympy.Add

    def __new__(cls, *args, **kwargs):
        # Here, often we get `evaluate=False` to prevent SymPy evaluation (e.g.,
        # when `cls==EvalDerivative`), but in all cases we at least apply a small
        # set of basic simplifications

        # (a+b)+c -> a+b+c (flattening)
        # TODO: use symbolics.flatten_args; not using it to avoid a circular import
        nested, others = split(args, lambda e: isinstance(e, Add))
        args = flatten(e.args for e in nested) + list(others)

        # a+0 -> a
        args = [i for i in args if i != 0]

        # Reorder for homogeneity with pure SymPy types
        _addsort(args)

        return super().__new__(cls, *args, **kwargs)

    def _eval_at(self, func, subdomain=None, **kwargs):
        """
        Evaluate the sum at the location of `func`.

        The derivatives with `halo=0` extend the sum past `subdomain`, so the
        other terms are restricted to `subdomain` at the evaluation point.
        """
        expr = super()._eval_at(func, subdomain=subdomain, **kwargs)
        if subdomain is None or not expr.is_Add or not expr._has_zero_halo:
            return expr
        halo = {a for a in expr._args_diff if a._has_zero_halo}
        return self.func(*[a if a in halo else subdomain._restrict(a) for a in expr.args])


class Mul(DifferentiableOp, sympy.Mul):
    __sympy_class__ = sympy.Mul

    def __new__(cls, *args, **kwargs):
        # A Mul, being a DifferentiableOp, may not trigger evaluation upon
        # construction (e.g., when an EvalDerivative is present among its
        # arguments), so here we apply a small set of basic simplifications
        # to avoid generating functional, but ugly, code

        # (a*b)*c -> a*b*c (flattening)
        # TODO: use symbolics.flatten_args; not using it to avoid a circular import
        nested, others = split(args, lambda e: isinstance(e, Mul))
        args = flatten(e.args for e in nested) + list(others)

        # Gather all numbers and simplify
        nums, others = split(args, lambda e: is_number(e))
        scalar = sympy.Mul(*nums)

        # a*0 -> 0
        if scalar == 0:
            return sympy.S.Zero

        # a*1 -> a
        args = others if scalar - 1 == 0 else [scalar] + others

        # Reorder for homogeneity with pure SymPy types
        _mulsort(args)

        # `sympy.Mul.flatten(coeff, Add)` flattens out nested Adds within Add,
        # which would destroy `EvalDerivative`s if present. So here we perform
        # a similar thing, but cautiously construct an evaluated Add, which
        # will preserve the integrity of `EvalDerivative`s, if any
        try:
            a, b = args
            if a.is_Rational:
                r, b = b.as_coeff_Mul()
                if r is sympy.S.One and type(b) is Add:
                    return Add(*[cls(a, bi, evaluate=False) for bi in b.args],
                               evaluate=False)
        except (AttributeError, ValueError):
            pass

        return super().__new__(cls, *args, **kwargs)

    @property
    def _gather_for_diff(self):
        """
        We handle Mul arguments by hand in case of staggered inputs
        such as `f(x)*g(x + h_x/2)` that will be transformed into
        f(x + h_x/2)*g(x + h_x/2) and priority  of indexing is applied
        to have single indices as in this example.
        The priority is from least to most:
            - param
            - NODE
            - staggered
        """

        if len(set(f.staggered for f in self._args_diff)) == 1:
            return self

        derivs, other = split(self.args, lambda a: isinstance(a, sympy.Derivative))
        if len(derivs) == 0:
            return self._eval_at(highest_priority(self))
        else:
            other = self.func(*other)._eval_at(highest_priority(self))
            return self.func(other, *derivs)

    @classmethod
    def _off_func(cls, a, func):
        """
        Whether evaluating `a` at `func`'s location takes an interpolation.

        A derivative is where its `x0` puts it, not where the field it
        differentiates lives: `div(v)` of a staggered velocity lands on the
        node, and reading its operand's staggering instead would re-associate a
        product that is already node-centred and interpolate it for nothing.
        A composite is off only if one of its own operands is, which is what
        makes a sum of derivatives -- a divergence, a trace -- read as the
        node-centred quantity it is.
        """
        if isinstance(a, sympy.Derivative):
            source = post_x0_indices(a, func)
        elif isinstance(a, AbstractFunction) or not getattr(a, '_args_diff', ()):
            source = a.indices_ref
        else:
            return any(cls._off_func(i, func) for i in a._args_diff)
        return bool(interp_mapper(source, func.indices_ref, a.dimensions))

    def _eval_at(self, func, interp_mode='direct', **kwargs):
        """
        Evaluate a Mul at the location of `func`.

        Two modes:

        - `interp_mode='direct'` (default): per-arg evaluation; each factor is
          independently evaluated at `func`'s location via
          `Differentiable._eval_at`.

        - `interp_mode='symmetric'`: the product is formed *away* from `func`
          and closed with a single interpolation, the `I * (a * I^T * b)` form:

            1. Pick a `block` location -- the highest-priority staggering
               among the factors that are not already at `func`'s (NODE is the
               highest priority, so coefficient-like NODE factors win, as in
               the `I * C * I^T` elastic stiffness pattern). Each factor not at
               the block is brought there via `I^T` (an explicit 0-order FD
               interpolation operator). Derivatives additionally set `x0` on
               their own derivative dimensions to `func`'s indices.
            2. The product is formed at `block`'s location.
            3. The whole product is interpolated to `func` via `I` (an
               explicit 0-order FD operator).

          It takes *two* factors away from `func` to have something to
          re-associate. With one, the single interpolation `direct` puts on it
          is already the transpose-consistent form -- it is what makes the
          `i, j` entry of a stiffness matrix the transpose of its `j, i` entry
          -- so we fall back. With two, `direct` would interpolate each of them
          separately, and `I(a)*I(b)` is not `I(a*b)`: the discretized operator
          stops being the transpose of itself, which is invisible in a forward
          simulation and shows up as a first-order gradient in an adjoint one.

          Which factors count is the other half of it. A derivative is where
          its `x0` puts it, not where its operand lives, so a product around a
          `div(v)` of a staggered velocity -- node-centred however its operands
          are staggered -- is left alone rather than re-associated onto the
          operands' location, which would replace a compact stencil with an
          interpolated one twice as wide.
        """
        if interp_mode != 'symmetric':
            return super()._eval_at(func, **kwargs)

        diff, other = split(self.args, lambda a: isinstance(a, Differentiable))

        # A single factor cannot be re-associated, and with everything already
        # on `func` there is no interpolation to place.  The mode still has to
        # travel down: a product that cannot itself be re-associated is
        # routinely wrapped around one that can (a `dt` scaling, a sum of
        # per-component contractions), and dropping the mode here would silently
        # evaluate all of that in `direct`.
        off_func = [a for a in diff if self._off_func(a, func)]
        if len(off_func) < 2:
            return super()._eval_at(func, interp_mode=interp_mode, **kwargs)

        block_indices = highest_priority(self, candidates=off_func).indices_ref

        # Bring each factor to block's location (I^T where needed)
        new_factors = list(other)
        for a in diff:
            if isinstance(a, sympy.Derivative):
                source = post_x0_indices(a, func)
                a = a._rebuild(x0={dim: func.indices_ref[dim] for dim in a.dims
                                   if dim in func.indices_ref.getters})
            else:
                source = a.indices_ref
            new_factors.append(interp_at(a, source, block_indices,
                                         self.interp_order))

        # Final I from block's location to func
        return interp_at(self.func(*new_factors), block_indices,
                         func.indices_ref, self.interp_order)


class Pow(DifferentiableOp, sympy.Pow):
    _fd_priority = 0
    __sympy_class__ = sympy.Pow


class Mod(DifferentiableOp, sympy.Mod):
    __sympy_class__ = sympy.Mod


class SafeInv(Differentiable, sympy.core.function.Application):
    _fd_priority = 0

    @property
    def base(self):
        return self.args[1]

    @property
    def val(self):
        return self.args[0]

    @property
    def is_commutative(self):
        return self.val.is_commutative and self.base.is_commutative

    def __str__(self):
        return Pow(self.args[0], -1).__str__()

    __repr__ = __str__


class ComplexPart(Differentiable, sympy.core.function.Application):
    """Abstract class for `Real`, `Imag`, or `Conj` of an expression"""
    _name = None

    def __new__(cls, *args, **kwargs):
        if len(args) != 1:
            raise ValueError(f"{cls.__name__} expects exactly one arg;"
                             f" {len(args)} were supplied instead.")

        return super().__new__(cls, *args, **kwargs)

    def __str__(self):
        return f"{self.__class__.__name__}({self.args[0]})"

    __repr__ = __str__


class RealComplexPart(ComplexPart):

    @cached_property
    def dtype(self):
        dtype = extract_dtype(self.args[0])
        return dtype(0).real.__class__


class Real(RealComplexPart):
    """Get the real part of an expression"""
    _name = 'real'


class Imag(RealComplexPart):
    """Get the imaginary part of an expression"""
    _name = 'imag'


class Conj(ComplexPart):
    """Get the complex conjugate of an expression"""
    _name = 'conj'


class IndexSum(sympy.Expr, Evaluable):

    """
    Represent the summation over a multiindex, that is a collection of
    Dimensions, of an indexed expression.
    """

    __rargs__ = ('expr', 'dimensions')

    is_commutative = True

    def __new__(cls, expr, dimensions, **kwargs):
        dimensions = as_tuple(dimensions)
        if not dimensions:
            return expr
        for d in dimensions:
            try:
                if d.is_Dimension and is_integer(d.symbolic_size):
                    continue
            except AttributeError:
                pass
            raise ValueError("Expected Dimension with numeric size, "
                             f"got `{d}` instead")

        # TODO: `has_free` only available with SymPy v>=1.10
        # We should start using `not expr.has_free(*dimensions)` once we drop
        # support for SymPy 1.8<=v<1.0
        if not all(d in expr.free_symbols for d in dimensions):
            raise ValueError(f"All Dimensions `{str(dimensions)}` must appear in `expr` "
                             "as free variables")

        for i in expr.find(IndexSum):
            for d in dimensions:
                if d in i.dimensions:
                    raise ValueError(f"Dimension `{d}` already appears in a "
                                     "nested tensor contraction")

        obj = sympy.Expr.__new__(cls, expr)
        obj._expr = expr
        obj._dimensions = dimensions

        return obj

    def __repr__(self):
        return "{}({}, ({}))".format(
            self.__class__.__name__,
            self.expr,
            ', '.join(d.name for d in self.dimensions)
        )

    __str__ = __repr__

    def _sympystr(self, printer):
        return str(self)

    _latex = _sympystr

    def _hashable_content(self):
        return super()._hashable_content() + (self.dimensions,)

    @property
    def expr(self):
        return self._expr

    @property
    def dimensions(self):
        return self._dimensions

    def _evaluate(self, **kwargs):
        try:
            expr = self.expr._evaluate(**kwargs)
        except AttributeError:
            # There are rare circumstances in which `self.expr` is a plain
            # SymPy object rather than an Evaluable
            expr = Evaluable._evaluate_maybe_nested(self.expr, **kwargs)

        if not kwargs.get('expand', True):
            return self._rebuild(expr)

        values = product(*[list(d.range) for d in self.dimensions])
        terms = []
        for i in values:
            mapper = dict(zip(self.dimensions, i, strict=True))
            terms.append(expr.xreplace(mapper))
        return sum(terms)

    @property
    def bound_symbols(self):
        return set(self.dimensions)

    @property
    def free_symbols(self):
        return super().free_symbols - self.bound_symbols

    func = DifferentiableOp._rebuild


class LocalSum(IndexSum, Pickable):

    """
    A zero-initialized sum over guarded local dimensions.

    `cdims` are guarded ConditionalDimensions, retained with their original
    parents and conditions. `dimensions` exposes the parent iteration dimensions.
    Masked points contribute zero. The sum remains symbolic until Cluster lowering
    chooses its implementation.

    The producer may mark the coefficient group with a WeightsExpr. `weights`
    finds that expression without duplicating its operands as metadata.

    Examples
    --------
    For bilinear interpolation, `posx` and `posy` are the grid indices of sparse
    point `p`, and `wx` and `wy` hold its interpolation weights::

        i = CustomDimension('i', 0, 1, 2)
        j = CustomDimension('j', 0, 1, 2)
        ci = ConditionalDimension('i', i, indirect=True,
            condition=And(posx + i >= x_m, posx + i <= x_M))
        cj = ConditionalDimension('j', j, indirect=True,
            condition=And(posy + j >= y_m, posy + j <= y_M))
        weights = WeightsExpr(wx[p, ci]*wy[p, cj])
        value = LocalSum(weights*f[posx + ci, posy + cj], cdims=(ci, cj))
        Eq(rcv[p], value)

    The scalar lowering has the following semantics (pseudocode)::

        acc = 0
        for i in range(2):
            for j in range(2):
                if x_m <= posx + i <= x_M and y_m <= posy + j <= y_M:
                    acc += wx[p, i]*wy[p, j]*f[posx + i, posy + j]
        rcv[p] = acc

    The guarded indices and their parents are local to the sum; `p` remains an
    outer iteration dimension.
    If every tap is masked, `rcv[p]` receives zero.
    """

    __rargs__ = ('expr',)
    __rkwargs__ = ('cdims', 'dtype')

    def __new__(cls, expr, cdims=(), dtype=None, **kwargs):
        obj = sympy.Expr.__new__(cls, expr)

        obj._expr = expr
        obj._cdims = as_tuple(cdims)
        obj._dtype = dtype

        return obj

    def _hashable_content(self):
        return super()._hashable_content() + (self.cdims, self.dtype)

    @property
    def cdims(self):
        return self._cdims

    @cached_property
    def dtype(self):
        if self._dtype is None:
            return extract_dtype(self.expr)
        return self._dtype

    @cached_property
    def dimensions(self):
        return tuple(d.parent for d in self.cdims)

    @cached_property
    def conditionals(self):
        return frozendict({d: d.condition for d in self.cdims})

    @cached_property
    def weights(self):
        return next(iter(self.expr.find(WeightsExpr)), None)

    @property
    def bound_symbols(self):
        return super().bound_symbols | set(self.cdims)

    @property
    def free_symbols(self):
        symbols = self.expr.free_symbols.union(*[d.free_symbols for d in self.cdims])
        return symbols - self.bound_symbols

    def _evaluate(self, **kwargs):
        return self._rebuild(*self._evaluate_args(**kwargs))

    def _xreplace(self, rule):
        # Avoid the differentiable/symbolics import cycle
        from devito.symbolics.manipulation import _uxreplace

        return _uxreplace(self, rule)

    __reduce_ex__ = Pickable.__reduce_ex__


class LocalScatter(sympy.Expr, Evaluable, Pickable):

    """
    A contribution to an indexed increment over a sparse footprint.

    `dimensions` lists the sparse point axis followed by the support axes.
    The enclosing increment provides the destination, iteration space and guards.
    """

    __rargs__ = ('expr',)
    __rkwargs__ = ('dimensions',)

    is_commutative = True

    def __new__(cls, expr, dimensions, **kwargs):
        obj = sympy.Expr.__new__(cls, expr)
        obj._dimensions = as_tuple(dimensions)
        return obj

    @property
    def expr(self):
        return self.args[0]

    @property
    def dimensions(self):
        return self._dimensions

    @cached_property
    def dtype(self):
        return extract_dtype(self.expr)

    def _hashable_content(self):
        return super()._hashable_content() + (self.dimensions,)

    func = Evaluable._rebuild
    __reduce_ex__ = Pickable.__reduce_ex__


class WeightsExpr(sympy.Expr):

    """
    A coefficient expression marked by its producer for local-sum lowering.

    Its scalar value is `base`. Reads stay visible through the sole argument,
    and printing adds no operation. Each coefficient access depends on at most
    one local tap axis and outer indices, and covers the full tap range
    independently of field guards. Lowering may therefore reuse these reads
    outside the guards, within the original sum evaluation.

    E.g., `WeightsExpr(wx[p, i]*wy[p, j])` retains the coefficient group in
    `LocalSum(weights*field[posx + i, posy + j], cdims=(i, j))`.
    """

    is_commutative = True

    def __new__(cls, base, **kwargs):
        return sympy.Expr.__new__(cls, sympy.sympify(base))

    @property
    def base(self):
        return self.args[0]

    @cached_property
    def dtype(self):
        return extract_dtype(self.base)

    def _eval_derivative(self, symbol):
        return self.base.diff(symbol)

    def _ccode(self, printer):
        return f'({printer._print(self.base)})'

    _cxxcode = _ccode


class WeightsIndexed(Indexed):

    @property
    def dimension(self):
        return self.function.dimension


class Weights(Array):

    """
    The weights (or coefficients) of a finite-difference expansion.
    """

    # Use IndexedWeights for the underlying Indexed objects because they
    # are guaranteed to appear at the end on an expression's .args.
    # This makes it dramatically easier to implement substutions. It also makes
    # it easier to visually parse IndexDerivatives when looking at them
    _indexed_cls = WeightsIndexed

    def __init_finalize__(self, *args, **kwargs):
        dimensions = as_tuple(kwargs.get('dimensions'))
        weights = kwargs.get('initvalue')

        assert len(dimensions) == 1
        d = dimensions[0]
        assert isinstance(d, StencilDimension) and d.symbolic_size == len(weights)
        assert isinstance(weights, (list, tuple, np.ndarray))

        # Normalize `weights`
        from devito.symbolics import pow_to_mul
        weights = tuple(pow_to_mul(sympy.sympify(i)) for i in weights)

        kwargs['scope'] = kwargs.get('scope', 'stack')
        kwargs['initvalue'] = weights

        super().__init_finalize__(*args, **kwargs)

    @classmethod
    def class_key(cls):
        # Ensure Weights appear before any other AbstractFunction
        p, v, _ = Array.class_key()
        return p, v - 1, cls.__name__

    def __eq__(self, other):
        return (isinstance(other, Weights) and
                self.name == other.name and
                self.dimension == other.dimension and
                self.indices == other.indices and
                self.dtype is other.dtype and
                self.weights == other.weights)

    __hash__ = sympy.Basic.__hash__

    def _hashable_content(self):
        return (self.name, self.dimension, str(self.weights), self.scope,
                np.dtype(self.dtype).name)

    @property
    def dimension(self):
        return self.dimensions[0]

    weights = Array.initvalue

    @cached_property
    def symmetry(self):
        """
        The sign relating mirrored coefficients: `1` for symmetric weights,
        `-1` for antisymmetric weights, or `None` otherwise.

        An odd antisymmetric sequence must have a zero center coefficient.
        """
        weights = self.weights
        if not weights:
            return None

        middle = len(weights) // 2
        pairs = tuple(zip(weights[:middle],
                          reversed(weights[middle + len(weights) % 2:]),
                          strict=True))

        if all(left.equals(right) is True for left, right in pairs):
            return sympy.S.One
        if all(left.equals(-right) is True for left, right in pairs) and \
           (len(weights) % 2 == 0 or weights[middle].equals(0) is True):
            return sympy.S.NegativeOne

        return None

    @cached_property
    def coefficient_span(self):
        """
        Paired weights and their offset within the original stencil.

        Symmetric or antisymmetric weights retain their full span, including
        symmetric zero padding. Otherwise, trim known zeros at both ends and
        return rebuilt weights together with their starting offset. The
        resulting weights may still have no symmetry.
        """
        if self.symmetry is not None:
            return self, 0

        weights = self.weights
        first, last = 0, len(weights)
        while first < last and weights[first].is_zero is True:
            first += 1
        while last > first and weights[last - 1].is_zero is True:
            last -= 1

        if first == 0 and last == len(weights):
            return self, 0

        d = self.dimension
        dimension = d._rebuild(_min=d._min + first, _max=d._min + last - 1)
        return self._rebuild(dimensions=dimension, initvalue=weights[first:last]), first

    def _xreplace(self, rule):
        if self in rule:
            return rule[self], True
        elif not rule:
            return self, False
        else:
            try:
                weights, flags = zip(
                    *[i._xreplace(rule) for i in self.weights], strict=True
                )
                if any(flags):
                    return self.func(initvalue=weights, function=None), True
            except AttributeError:
                # `float` weights
                pass
            return super()._xreplace(rule)

    @cached_property
    def _npweights(self):
        # NOTE: `self.weights` cannot just be an array or SymPy will fail
        # internally at `__eq__` since numpy arrays requite .all, not ==,
        # for equality comparison
        return np.array(self.weights)

    def value(self, idx):
        try:
            v = self.weights[idx]
        except TypeError:
            # E.g., `idx` is a tuple
            v = self._npweights[idx]
        if v.is_Number or v.is_Indexed:
            return sympy.sympify(v)
        else:
            return self[idx]


class IndexDerivativeProperty(Tag):

    """A property controlling how an `IndexDerivative` is lowered."""


class IndexDerivative(IndexSum):

    __rargs__ = ('expr', 'mapper')
    __rkwargs__ = IndexSum.__rkwargs__ + ('deriv_order', 'properties')

    def __new__(cls, expr, mapper, deriv_order=None, properties=(), **kwargs):
        dimensions = as_tuple(set(mapper.values()))

        properties = frozenset(as_tuple(properties))
        if not all(isinstance(i, IndexDerivativeProperty) for i in properties):
            raise ValueError("Expected IndexDerivative properties")

        # Detect the Weights among the arguments
        weightss = []
        for a in expr.args:
            try:
                f = a.function
            except AttributeError:
                continue
            if isinstance(f, Weights):
                weightss.append(a)

        # Sanity check
        if not (expr.is_Mul and len(weightss) == 1):
            raise ValueError(f"Expect `expr*weights`, got `{str(expr)}` instead")
        weights = weightss.pop()

        obj = super().__new__(cls, expr, dimensions)
        obj._weights = weights
        obj._mapper = frozendict(mapper)

        obj._deriv_order = deriv_order
        obj._properties = properties

        return obj

    def _hashable_content(self):
        properties = tuple(sorted(map(str, self.properties)))
        return super()._hashable_content() + (self.mapper, properties)

    def compare(self, other):
        if self is other:
            return 0
        n1 = self.__class__
        n2 = other.__class__
        if n1.__name__ == n2.__name__:
            p1 = tuple(sorted(map(str, self.properties)))
            p2 = tuple(sorted(map(str, other.properties)))
            return (self.weights.compare(other.weights) or
                    self.base.compare(other.base) or
                    (p1 > p2) - (p1 < p2))
        else:
            return super().compare(other)

    @cached_property
    def base(self):
        return self.expr.func(*[a for a in self.expr.args if a is not self.weights])

    @cached_property
    def pivot(self):
        return self.base.subs({d: 0 for d in self.dimensions})

    @cached_property
    def dtype(self):
        return extract_dtype(self.expr)

    @property
    def weights(self):
        return self._weights

    @property
    def mapper(self):
        return self._mapper

    @property
    def deriv_order(self):
        return self._deriv_order

    @property
    def properties(self):
        return self._properties

    @property
    def depth(self):
        iderivs = self.expr.find(IndexDerivative)
        return 1 + max([i.depth for i in iderivs], default=0)

    def _evaluate(self, **kwargs):
        expr = super()._evaluate(**kwargs)

        if not kwargs.get('expand', True):
            return expr

        w = self.weights
        f = w.function
        d = w.dimension
        mapper = {w.subs(d, i): f.weights[n] for n, i in enumerate(d.range)}
        expr = expr.xreplace(mapper)

        return EvalDerivative(*expr.args, base=self.base)

    def _subs(self, old, new, **hints):
        # We have to work around SymPy's weak implementation of `subs` when
        # it gets to replacing sub-operations such as `a*b*c` (i.e., potentially
        # `self`'s `base`) within say `a*b*c*w[i0]` (i.e., the corresponding
        # `self.expr`), because depending on the complexity of `a/b/c`, SymPy
        # may fail to identify the sub-expression to be replaced (note: if
        # `a/b/c` are atoms or Indexeds, it's generally fine)

        if not old.is_Mul or \
           old is not self.base:
            return super()._subs(old, new, **hints)

        return self._rebuild(new * self.weights)


class DiffDerivative(IndexDerivative, DifferentiableOp):

    """
    A Derivative evaluated in unexpanded form.

    Parameters
    ----------
    growth : dict of {Dimension: int}, optional
        For a derivative with `halo=0`, its stencil radius per root Dimension
        (see `Differentiable._growth`).
    *args, **kwargs
        As for IndexDerivative.
    """

    __rkwargs__ = IndexDerivative.__rkwargs__ + ('growth',)

    def __new__(cls, *args, growth=None, **kwargs):
        obj = super().__new__(cls, *args, **kwargs)
        obj._growth = frozendict(growth or {})
        return obj

    @property
    def growth(self):
        """For a derivative with `halo=0`, its stencil radius per root Dimension."""
        return self._growth

    def _eval_at(self, func, **kwargs):
        # Like EvalDerivative, a DiffDerivative must have already been evaluated
        # at a valid x0 and should not be re-evaluated at a different location
        return self


# SymPy args ordering is the same for Derivatives and IndexDerivatives
for i in ('DiffDerivative', 'IndexDerivative'):
    ordering_of_classes.insert(ordering_of_classes.index('Derivative') + 1, i)


class EvalDerivative(DifferentiableOp, sympy.Add):

    """
    A Derivative evaluated in expanded form, as the sum of its stencil taps.

    Parameters
    ----------
    *args : expr-like
        The stencil taps.
    base : expr-like, optional
        The expression the derivative was taken of.
    growth : dict of {Dimension: int}, optional
        For a derivative with `halo=0`, its stencil radius per root Dimension
        (see `Differentiable._growth`).
    """

    is_commutative = True

    __rkwargs__ = ('base', 'growth')

    def __new__(cls, *args, base=None, growth=None, **kwargs):
        kwargs['evaluate'] = False

        # a+0 -> a
        args = [i for i in args if i != 0]

        # Reorder for homogeneity with pure SymPy types
        _addsort(args)

        obj = super().__new__(cls, *args, **kwargs)

        try:
            if base is obj:
                # In some rare cases (rebuild?) base may be obj itself
                base = base.base
            obj.base = base
            obj._growth = frozendict(growth or {})
        except AttributeError:
            # This might happen if e.g. one attempts a (re)construction with
            # one sole argument. The (re)constructed EvalDerivative degenerates
            # to an object of different type, in classic SymPy style. That's
            # fine -- and a single argument that is itself a sum is the same
            # story: a zero-order derivative whose weights collapse to one is
            # the identity, so it comes back as the sum it was applied to.
            assert len(args) <= 1
            return obj

        return obj

    @property
    def growth(self):
        """For a derivative with `halo=0`, its stencil radius per root Dimension."""
        return self._growth

    func = DifferentiableOp._rebuild

    # Since obj.base = base, then Differentiable.__eq__ leads to infinite recursion
    # as it checks obj.base == other.base
    __eq__ = sympy.Add.__eq__
    __hash__ = sympy.Add.__hash__

    def _new_rawargs(self, *args, **kwargs):
        kwargs.pop('is_commutative', None)
        return self.func(*args, **kwargs)

    def _eval_at(self, func, **kwargs):
        # An EvalDerivative must have already been evaluated at a valid x0
        # and should not be re-evaluated at a different location
        return self

    @property
    def indices_ref(self):
        return self.base.indices_ref


class diffify:

    """
    Helper class based on single dispatch to reconstruct all nodes in a sympy
    tree such they are all of type Differentiable.

    Notes
    -----
    The name "diffify" stems from SymPy's "simplify", which has an analogous task --
    converting all arguments into SymPy core objects.
    """

    def __new__(cls, obj):
        args = [diffify._doit(i) for i in obj.args]
        obj = diffify._doit(obj, args)
        return obj

    def _doit(obj, args=None):
        cls = diffify._cls(obj)
        args = args or obj.args

        if cls is obj.__class__:
            # Try to just update the args if possible (Add, Mul)
            try:
                return obj._new_rawargs(*args, is_commutative=obj.is_commutative)
            # Or just return the object (Float, Symbol, Function, ...)
            except AttributeError:
                return obj

        # Create object directly from args, avoid any rebuild
        return cls(*args, evaluate=False)

    @singledispatch
    def _cls(obj):
        return obj.__class__

    @_cls.register(sympy.Add)
    def _(obj):
        return Add

    @_cls.register(sympy.Mul)
    def _(obj):
        return Mul

    @_cls.register(sympy.Pow)
    def _(obj):
        return Pow

    @_cls.register(sympy.Mod)
    def _(obj):
        return Mod

    @_cls.register(Add)
    @_cls.register(Mul)
    @_cls.register(Pow)
    @_cls.register(Mod)
    @_cls.register(EvalDerivative)
    def _(obj):
        return obj.__class__


def diff2sympy(expr):
    """
    Translate a Differentiable expression into a SymPy expression.
    """

    def _diff2sympy(obj):
        flag = False
        args = []
        for a in obj.args:
            ax, af = _diff2sympy(a)
            args.append(ax)
            flag |= af

        # Handle special objects
        if isinstance(obj, DiffDerivative):
            return IndexDerivative(*args, obj.mapper,
                                   deriv_order=obj.deriv_order,
                                   properties=obj.properties), True

        # Handle generic objects such as arithmetic operations
        try:
            return obj.__sympy_class__(*args, evaluate=False), True
        except AttributeError:
            # Not of type DifferentiableOp
            pass
        except TypeError:
            # Won't lower (e.g., EvalDerivative)
            pass
        if flag:
            try:
                return obj.func(*args, evaluate=False), True
            except TypeError:
                # In case of indices using other Function, evaluate
                # may not be a supported argument.
                return obj.func(*args), True
        else:
            return obj, False

    return _diff2sympy(expr)[0]


# Make sure `sympy.evalf` knows how to evaluate the inherited classes
# Without these, `evalf` would rely on a much slower, much more generic, and
# thus much more time-inefficient fallback routine. This would hit us
# pretty badly when taking derivatives (see `finite_difference.py`), where
# `evalf` is used systematically
evalf_table[Add] = evalf_table[sympy.Add]
evalf_table[Mul] = evalf_table[sympy.Mul]
evalf_table[Pow] = evalf_table[sympy.Pow]


# Interpolation for finite differences
@singledispatch
def interp_for_fd(expr, x0, **kwargs):
    return expr


@interp_for_fd.register(sympy.Derivative)
def _(expr, x0, **kwargs):
    x0_expr = {d: v for d, v in x0.items() if d not in expr.dims}
    return expr.func(interp_for_fd(expr.expr, x0_expr, **kwargs))


@interp_for_fd.register(Mul)
def _(expr, x0, **kwargs):
    # For a Mul expression, we interpolate the whole expression
    # Do we actually need interpolation
    if all(expr.indices[d] is i for d, i in x0.items()):
        return expr

    # Split args between those that need interp and those that don't
    def test0(a):
        return all(a.indices[d] is i for d, i in x0.items() if d in a.dimensions)

    oa, ia = split(expr._args_diff,
                   lambda a: isinstance(a, sympy.Derivative) or test0(a))
    oa = oa + tuple(a for a in expr.args if a not in expr._args_diff)

    # Interpolate the necessary args
    d_dims = tuple((d, 0) for d in x0)
    fd_order = tuple(expr.interp_order for d in x0)
    iexpr = expr.func(*ia).diff(*d_dims, fd_order=fd_order, x0=x0, **kwargs)

    return expr.func(iexpr, *oa)


@interp_for_fd.register(sympy.Expr)
def _(expr, x0, **kwargs):
    if expr.args:
        return expr.func(*[interp_for_fd(i, x0, **kwargs) for i in expr.args])
    else:
        return expr


@interp_for_fd.register(AbstractFunction)
def _(expr, x0, **kwargs):
    x0_expr = {d: v for d, v in x0.items() if v.has(d)
               and expr.indices.get(d, v) is not v}
    if x0_expr:
        return expr.subs({expr.indices[d]: v for d, v in x0_expr.items()})
    else:
        return expr
