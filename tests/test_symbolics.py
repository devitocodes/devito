import pickle
from ctypes import c_uint64, c_void_p
from itertools import permutations

import numpy as np
import pytest
import sympy
from sympy import And, Expr, Implies, Number, Symbol, true
from sympy.core.mul import _keep_coeff

from devito import (  # noqa
    Abs, Conj, Constant, Dimension, Eq, Function, Ge, Grid, Gt, Imag, Le, Lt, Max, Min,
    Operator, Real, SubDimension, SubDomain, TimeDimension, TimeFunction, configuration,
    cos, norm, sin, solve, switchconfig
)
from devito.finite_differences.differentiable import Mul, SafeInv, Weights
from devito.ir import Expression, FindNodes, Interval, IterationSpace, ccode
from devito.ir.support.guards import GuardExpr, pairwise_or, simplify_and
from devito.mpi.halo_scheme import HaloTouch
from devito.passes.iet.languages.C import CPrinter
from devito.passes.iet.languages.CXX import CXXPrinter
from devito.passes.iet.languages.openacc import AccPrinter
from devito.symbolics import (  # noqa
    INT, BaseCast, CallFromComposite, CallFromPointer, Cast, DefFunction,
    FieldFromComposite, FieldFromPointer, IndexedPointer, IntDiv, ListInitializer,
    Namespace, ReservedWord, RoundUp, Rvalue, SizeOf, VectorAccess, cast, evalrel,
    has_integer_args, pow_to_mul, q_negative, q_positive, retrieve_derivatives,
    retrieve_functions, retrieve_indexed, subs_if_composite, subs_op_args, unevaluate,
    uxreplace, xreplace_indices
)
from devito.symbolics.unevaluation import Add as UnevalAdd
from devito.symbolics.unevaluation import Mul as UnevalMul
from devito.tools import (
    CustomDtype, as_tuple, dtypes_vector_mapper, extract_dtype, frozendict
)
from devito.types import (
    Array, Bundle, ComponentAccess, CustomDimension, FIndexed, LocalObject, Object,
    StencilDimension
)
from devito.types import Symbol as dSymbol
from devito.types import Temp
from devito.types.basic import AbstractSymbol


def test_guard_expr_dependencies():
    y = Dimension(name='y')
    thickness = dSymbol(name='thickness')
    predicate = And(y >= y.symbolic_min + thickness, y <= y.symbolic_max)
    flag = GuardExpr('is_writer', initvalue=predicate)

    assert flag.free_symbols == {y, y.symbolic_min, y.symbolic_max, thickness}
    assert flag.func(*flag.args) == flag
    restored = pickle.loads(pickle.dumps(flag))
    assert restored.name == flag.name
    assert str(restored.initvalue) == str(predicate)
    assert {str(i) for i in restored.free_symbols} == {'y', 'y_m', 'y_M', 'thickness'}

    mapper = {y: y + 1, thickness: 0}
    expected = predicate.xreplace(mapper)
    for rebuilt in (flag.xreplace(mapper), flag.subs(mapper), uxreplace(flag, mapper)):
        assert rebuilt.name == flag.name
        assert rebuilt.initvalue == expected
        assert thickness not in rebuilt.free_symbols
    assert flag.initvalue == predicate


@pytest.mark.parametrize('printer', [CPrinter, CXXPrinter, AccPrinter])
@pytest.mark.parametrize('cls,expected', [(And, 'value > 0 && value < 10'),
                                          (Implies, 'value <= 0 || value < 10')])
def test_guard_expr_printing(printer, cls, expected):
    value = dSymbol(name='value')
    flag = GuardExpr('is_writer', initvalue=cls(value > 0, value < 10))

    assert ccode(flag, printer=printer) == f'is_writer({expected})'


def test_powered_function_factor_order():
    grid = Grid(shape=(10,))
    left = Function(name='a', grid=grid)
    right = Function(name='b', grid=grid)

    assert left._hashable_content()[-3:] == (left.name, left.indices, id(left.function))
    left_power, right_power = left**2, right**2
    assert Mul(right_power, left_power).args == (left_power, right_power)


@pytest.mark.parametrize('coefficient,power', [(2.0, 1), (1.0, 2), (2.0, 2)])
def test_named_field_order_in_sums(coefficient, power):
    grid = Grid(shape=(10,))
    left = Function(name='a', grid=grid)
    right = Function(name='b', grid=grid)
    left_sum = 1.0 + coefficient * left**power
    right_sum = 1.0 + coefficient * right**power

    assert left_sum.sort_key() < right_sum.sort_key()


def test_float_indices():
    """
    Test that indices only contain Integers.
    """
    grid = Grid((10,))
    x = grid.dimensions[0]
    x0 = x + 1.0 * x.spacing
    u = Function(name="u", grid=grid, space_order=2)
    indices = u.subs({x: x0}).indexify().indices[0]
    assert len(indices.atoms(sympy.Float)) == 0
    assert indices == x + 1

    indices = u.subs({x: 1.0}).indexify().indices[0]
    assert len(indices.atoms(sympy.Float)) == 0
    assert indices == 1


def test_func_of_indices():
    """
    Test that origin is correctly processed with functions
    """
    grid = Grid((10,))
    x = grid.dimensions[0]
    u = Function(name="u", grid=grid, space_order=2, staggered=x)
    us = u.subs({u.indices[0]: INT(Abs(u.indices[0]))})
    assert us.indices[0] == INT(Abs(x + x.spacing/2))
    assert us.indexify().indices[0] == INT(Abs(x))


@pytest.mark.parametrize('dtype,expected', [
    (np.float32, "const float r0 = 1.0F/h_x;"),
    (np.float64, "const double r0 = 1.0/h_x;")
])
def test_floatification_issue_1627(dtype, expected):
    """
    MFE for issue #1627.
    """
    grid = Grid(shape=(10, 10), dtype=dtype)
    x, y = grid.dimensions

    u = TimeFunction(name='u', grid=grid)

    eq = Eq(u.forward, ((u/x.spacing) + 2.0)/x.spacing)

    op = Operator(eq, opt=('advanced', {'linearize': False}))

    exprs = FindNodes(Expression).visit(op)
    assert len(exprs) == 2
    assert str(exprs[0]) == expected


def test_sympy_assumptions():
    """
    Ensure that AbstractSymbol assumptions are set correctly and
    preserved during rebuild.
    """
    s0 = AbstractSymbol('s')
    s1 = AbstractSymbol('s', nonnegative=True, integer=False, real=True)

    assert s0.is_negative is None
    assert s0.is_positive is None
    assert s0.is_integer is None
    assert s0.is_real is True
    assert s1.is_negative is False
    assert s1.is_positive is True
    assert s1.is_integer is False
    assert s1.is_real is True

    s0r = s0._rebuild()
    s1r = s1._rebuild()

    assert s0.assumptions0 == s0r.assumptions0
    assert s0 == s0r

    assert s1.assumptions0 == s1r.assumptions0
    assert s1 == s1r


def test_modified_sympy_assumptions():
    """
    Check that sympy assumptions can be changed during a rebuild.
    """
    s0 = AbstractSymbol('s')
    s1 = AbstractSymbol('s', nonnegative=True, integer=False, real=True)

    s2 = s0._rebuild(nonnegative=True, integer=False, real=True)

    assert s2.assumptions0 == s1.assumptions0
    assert s2 == s1


def test_real():
    for dtype in [np.float32, np.complex64]:
        c = Constant(name='c', dtype=dtype)
        assert c.is_real is not np.iscomplexobj(dtype(0))
        assert c.is_imaginary is np.iscomplexobj(dtype(0))
        f = Function(name='f', dtype=dtype, grid=Grid((11,)))
        assert f.is_real is not np.iscomplexobj(dtype(0))
        assert f.is_imaginary is np.iscomplexobj(dtype(0))
        s = dSymbol(name='s', dtype=dtype)
        assert s.is_real is not np.iscomplexobj(dtype(0))
        assert s.is_imaginary is np.iscomplexobj(dtype(0))


@pytest.mark.parametrize('spacing, extent, shape, expected, broken', [
    ((0.5, 0.5), None, (11, 11), ((0.5, 0.5), (5.0, 5.0)), False),
    (None, (5.0, 5.0), (11, 11), ((0.5, 0.5), (5.0, 5.0)), False),
    ((0.5, 0.5), (5.0, 5.0), (11, 11), ((0.5, 0.5), (5.0, 5.0)), False),
    (None, (.3, .3), (151, 146), ((0.002, 0.002), (.3, .3)), 'spacing'),
    ((.002, .002), (.3, .3), (151, 146), ((0.002, 0.002), (.3, .3)), False),
    ((.002, .002), None, (151, 146), ((0.002, 0.002), (.3, .3)), 'extent'),
    (None, None, (11, 11), ((.1, .1), (1.0, 1.0)), False),
])
def test_grid_inputs(spacing, extent, shape, expected, broken):
    grid = Grid(shape=shape, spacing=spacing, extent=extent)
    sp, ex = expected
    sp = np.array(sp).astype(grid.dtype)
    ex = np.array(ex).astype(grid.dtype)
    assert np.allclose(grid.spacing, sp, atol=0, rtol=0) is (broken != 'spacing')
    assert np.allclose(grid.extent, ex, atol=0, rtol=0) is (broken != 'extent')


def test_constant():
    c = Constant(name='c')

    assert c.free_symbols == {c}
    assert c.bound_symbols == set()


def test_dimension():
    d = Dimension(name='d')

    assert d.free_symbols == {d}
    assert d.bound_symbols == {d.symbolic_min, d.symbolic_max, d.symbolic_size}


def test_subdimension():
    d = Dimension(name='d')

    di = SubDimension.middle(name='di', parent=d, thickness_left=4, thickness_right=4)
    assert di.free_symbols == {di}
    assert di.bound_symbols == {d.symbolic_min, d.symbolic_max} | set(di.thickness)

    dl = SubDimension.left(name='dl', parent=d, thickness=4)
    assert dl.free_symbols == {dl}
    assert dl.bound_symbols == {d.symbolic_min, dl.thickness.left}

    dr = SubDimension.right(name='dr', parent=d, thickness=4)
    assert dr.free_symbols == {dr}
    assert dr.bound_symbols == {d.symbolic_max, dr.thickness.right}


def test_timefunction():
    grid = Grid(shape=(4, 4))
    x, y = grid.dimensions
    t = grid.stepping_dim

    f = TimeFunction(name='f', grid=grid)

    assert f.free_symbols == {t, x, y}
    assert f.bound_symbols == ({f.indexed, f._C_symbol} |
                               t.bound_symbols | x.bound_symbols | y.bound_symbols)


def test_indexed():
    grid = Grid(shape=(10, 10))
    x, y = grid.dimensions

    u = Function(name='u', grid=grid)

    assert u.free_symbols == {x, y}
    assert u.indexed.free_symbols == {u.indexed}

    # Test reconstruction
    assert u.indexed.func() == u.indexed
    ru = u.indexed.func(*u.indexed.args)
    assert ru is not u.indexed
    assert ru == u.indexed
    assert ru.function is u

    ub = Array(name='ub', dtype=u.dtype, dimensions=u.dimensions)

    assert ub.free_symbols == {x, y}
    assert ub.indexed.free_symbols == {ub.indexed}


def test_indexed_staggered():
    grid = Grid(shape=(10, 10))
    x, y = grid.dimensions
    hx, hy = x.spacing, y.spacing

    u = Function(name='u', grid=grid, staggered=(x, y))
    u0 = u.subs({x: 1, y: 2})
    assert u0.indices == (1 + hx / 2, 2 + hy / 2)
    assert u0.indexify().indices == (1, 2)


def test_bundle():
    grid = Grid(shape=(4, 4))

    f = Function(name='f', grid=grid)
    g = Function(name='g', grid=grid)

    fg = Bundle(name='fg', components=(f, g))

    # Test reconstruction
    assert fg._rebuild().components == fg.components


def test_pointer_cast_dtype():
    dimension = CustomDimension(name='d', symbolic_size=4)
    table = Array(name='table', dimensions=dimension, dtype=np.uint32)
    dtype = dtypes_vector_mapper[np.float32, 2]
    pointer = cast(dtype, '*')(table.indexed, reinterpret=True)
    access = IndexedPointer(pointer, dimension)
    assert access.dtype == extract_dtype(access) == dtype


def test_call_from_pointer():
    s = Symbol('s')

    # Test construction
    cfp0 = CallFromPointer('foo', 's')
    cfp1 = CallFromPointer('foo', s)
    assert str(cfp0) == str(cfp1) == 's->foo()'
    assert cfp0 != cfp1  # As `cfc0`'s underlying Symbol is a types.Symbol
    cfp2 = CallFromPointer('foo', s, [0])
    assert str(cfp2) == 's->foo(0)'
    cfp3 = CallFromPointer('foo', s, [0, 'a'])
    assert str(cfp3) == 's->foo(0, a)'

    # Test hashing
    assert hash(cfp0) != hash(cfp1)  # Same reason as above
    assert hash(cfp0) != hash(cfp2)
    assert hash(cfp2) != hash(cfp3)

    # Test reconstruction
    cfp4 = cfp3.func(*cfp3.args)
    assert cfp3 == cfp4

    # Free symbols
    a = cfp3.args[2][1]
    assert str(a) == 'a'
    assert cfp3.free_symbols == {s, a}


def test_field_from_pointer():
    s = Symbol('s')

    # Test construction
    ffp0 = FieldFromPointer('foo', 's')
    ffp1 = FieldFromPointer('foo', s)
    assert str(ffp0) == str(ffp1) == 's->foo'
    assert ffp0 != ffp1  # As `ffc0`'s underlying Symbol is a types.Symbol
    ffp2 = FieldFromPointer('bar', 's')
    assert ffp0 != ffp2

    # Test hashing
    assert hash(ffp0) != hash(ffp1)  # Same reason as above
    assert hash(ffp0) != hash(ffp2)

    # Test reconstruction
    ffp3 = ffp0.func(*ffp0.args)
    assert ffp0 == ffp3

    # Free symbols
    assert ffp1.free_symbols == {s}


def test_field_from_composite():
    s = Symbol('s')

    # Test construction
    ffc0 = FieldFromComposite('foo', 's')
    ffc1 = FieldFromComposite('foo', s)
    assert str(ffc0) == str(ffc1) == 's.foo'
    assert ffc0 != ffc1  # As `ffc0`'s underlying Symbol is a types.Symbol
    ffc2 = FieldFromComposite('bar', 's')
    assert ffc0 != ffc2

    # Test hashing
    assert hash(ffc0) != hash(ffc1)  # Same reason as above
    assert hash(ffc0) != hash(ffc2)

    # Test reconstruction
    ffc3 = ffc0.func(*ffc0.args)
    assert ffc0 == ffc3
    assert ffc1.as_dummy() == ffc1

    # Free symbols
    assert ffc1.free_symbols == {s}


@pytest.mark.parametrize('dtype, expected', [
    (np.int32, True), (c_uint64, True), (np.float32, False),
    (CustomDtype('size_t'), False)
])
def test_integer_args(dtype, expected):
    s = dSymbol('s', dtype=dtype)

    assert has_integer_args(s) == expected
    assert has_integer_args(s, 1) == expected


def test_extended_sympy_arithmetic():
    # NOTE: `s` gets turned into a devito.Symbol, whose dtype
    # defaults to np.int32
    cfp = CallFromPointer('foo', 's')
    ffp = FieldFromPointer('foo', 's')
    ffc = FieldFromComposite('foo', 's')

    assert ccode(cfp + 1) == 's->foo() + 1'
    assert ccode(ffp + 1) == 's->foo + 1'
    assert ccode(ffc + 1) == 's.foo + 1'

    grid = Grid(shape=(4, 4))
    u = Function(name='u', grid=grid)
    foo = FieldFromPointer('foo', u._C_symbol)
    assert ccode(-1 + foo) == 'u_vec->foo - 1'

    # Now wrapping an object whose dtype is not numeric, hence
    # noncommutative
    o = Object(name='o', dtype=c_void_p)
    bar = FieldFromPointer('bar', o)
    assert ccode(-1 + bar) == '-1 + o->bar'


@pytest.mark.parametrize('term', ['f*g', 'Mul(f, s, 1/s, evaluate=False)',
                                  'f.dx.evaluate'])
def test_distributed_mul(term):
    """
    A Rational distributed over an Add keeps the Differentiable type of each
    resulting product, and its arguments as they are
    """
    grid = Grid(shape=(4,))
    f = Function(name='f', grid=grid, space_order=2)
    g = Function(name='g', grid=grid)  # noqa
    s = Symbol('s')  # noqa
    term = eval(term)

    expr = (term + 1)/2
    distributed, = [i for i in expr.args if i.has(f)]
    assert isinstance(distributed, Mul)
    assert distributed.args == _keep_coeff(sympy.S.Half, term).args


@pytest.mark.parametrize('cls, regular, separator', [
    (UnevalAdd, sympy.Add, ' + '),
    (UnevalMul, sympy.Mul, '*')
])
def test_lowered_arithmetic_printing(cls, regular, separator):
    a, b, c = [dSymbol(i, dtype=np.float32) for i in ('a', 'b', 'c')]

    # Lowering retains ordinary canonical printing
    assert ccode(cls(c, a, b)) == separator.join(('a', 'b', 'c'))
    renamed = uxreplace(cls(c, a, b), {c: a, a: c})
    assert ccode(renamed) == separator.join(('a', 'b', 'c'))

    # Ordinary index arithmetic retains its usual printing inside lowered math
    grid = Grid(shape=(8,))
    x, = grid.dimensions
    f = Function(name='f', grid=grid)
    assert ccode(cls(c, f.indexed[x + 1], a)) == \
        ccode(regular(c, f.indexed[x + 1], a, evaluate=False))
    assert ccode(x + 1) == 'x + 1'

    # Nested sums retain main's printing policy
    assert ccode(UnevalMul(b, UnevalAdd(c, a))) == 'b*(a + c)'
    assert ccode(cls(b, cls(c, a))) == \
        ccode(regular(b, regular(c, a, evaluate=False), evaluate=False))
    assert ccode(UnevalAdd(b, sympy.Add(c, a, evaluate=False))) == 'b + a + c'


@pytest.mark.parametrize('coefficient', [-2, sympy.Float(-2), sympy.Rational(-1, 2)])
@pytest.mark.parametrize('position', [0, 1, 3])
def test_lowered_negative_product(coefficient, position):
    a, b, c = [dSymbol(i, dtype=np.float32) for i in ('a', 'b', 'c')]
    args = [c, a, b]
    args.insert(position, coefficient)

    assert ccode(UnevalMul(*args)) == ccode(coefficient*a*b*c)
    expr = coefficient*c*a*b
    assert ccode(unevaluate(expr)) == ccode(expr)


@pytest.mark.parametrize('coefficient', [-1, -2, sympy.Float(-2), sympy.Rational(-1, 2)])
def test_lowered_product_sign(coefficient):
    a, b, c = [dSymbol(i, dtype=np.float32) for i in ('a', 'b', 'c')]
    expr = UnevalMul(-1, coefficient, c, a, b)

    assert ccode(expr) == ccode(-coefficient*a*b*c)


def test_lowered_sign_identity():
    assert ccode(UnevalMul(-1, -1)) == '1'


def test_lowered_reciprocal_product():
    h, k = [dSymbol(i, dtype=np.float32) for i in ('h', 'k')]

    assert ccode(unevaluate(pow_to_mul(1/h**2))) == '1.0F/(h*h)'
    assert ccode(unevaluate(pow_to_mul(-2.0/h**2))) == '-2.0F/(h*h)'
    assert ccode(unevaluate(pow_to_mul(-2.0/(h*k**2)))) == '-2.0F/(h*(k*k))'
    assert ccode(unevaluate(pow_to_mul(-2.0/(h**2*k**2)))) == '-2.0F/(h*h*(k*k))'


def test_product_math_macro():
    assert ccode(-sympy.pi/2) == '-M_PI_2'


@pytest.mark.parametrize('cls, lowered', [
    (sympy.Add, UnevalAdd),
    (sympy.Mul, UnevalMul)
])
def test_freeze_grouping(cls, lowered):
    a, b, c = [Temp(name=n, dtype=np.float32) for n in ('r9', 'r10', 'r11')]
    expr = cls(c, cls(b, a, evaluate=False), evaluate=False)

    frozen = unevaluate(expr)

    assert frozen.args == (c, lowered(b, a))
    assert ccode(frozen) == ccode(expr)
    assert unevaluate(frozen) is frozen


def test_freeze_derivative():
    grid = Grid(shape=(8, 8))

    f = Function(name='f', grid=grid, space_order=4)

    derivative = f.dx._evaluate(expand=False)

    assert unevaluate(derivative) is derivative


def test_freeze_equal_instances():
    a = Symbol.__xnew__(Symbol, 'equal_frozen_operand')
    b = Symbol.__xnew__(Symbol, 'equal_frozen_operand')
    expr = sympy.Add(a, b, evaluate=False)

    frozen = unevaluate(expr)

    assert a == b and a is not b
    assert frozen.args[0] is a
    assert frozen.args[1] is b


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
@pytest.mark.parametrize('offset, expected', [(-1, ' - 1'), (1, ' + 1')])
def test_lowered_integer_offset(dtype, offset, expected):
    size = dSymbol('bx_size', dtype=dtype)
    other = dSymbol('a_size', dtype=dtype)

    expr = size + offset
    lowered = unevaluate(expr)
    assert lowered.args == (size, offset)
    assert ccode(lowered) == 'bx_size' + expected

    # Renaming preserves the tree, while printing remains canonical
    lowered = unevaluate(size + other + offset)
    renamed = uxreplace(lowered, {size: other, other: size})
    assert ccode(renamed) == 'a_size + bx_size' + expected

    # Result types do not affect how the arithmetic order is frozen
    value = dSymbol('value', dtype=np.float32)
    for addend in (value, sympy.sin(size)):
        expr = size + addend + offset
        assert ccode(unevaluate(expr)) == ccode(expr)


@pytest.mark.parametrize('cls', [sympy.Add, sympy.Mul])
@pytest.mark.parametrize('names', [('r9', 'r10', 'r11'), ('r21', 'r20', 'r19'),
                                   ('later', 'middle', 'earlier')])
def test_noop_temporary_order(cls, names):
    grid = Grid(shape=(4,))
    f, g, h, out = [Function(name=n, grid=grid) for n in ('f', 'g', 'h', 'out')]
    a, b, c = [Temp(name=n, dtype=np.float32) for n in names]
    rhs = cls(a, b, c)
    op = Operator([Eq(a, cos(f)), Eq(b, sin(g)), Eq(c, cos(h)),
                   Eq(out, rhs)], opt='noop')
    expr, = [i for i in FindNodes(Expression).visit(op) if i.write == out]

    assert tuple(i.name for i in expr.expr.rhs.args) == tuple(i.name for i in rhs.args)
    assert ccode(expr.expr.rhs) == ccode(rhs)


def test_integer_abs():
    i1 = Dimension(name="i1")
    assert ccode(Abs(i1 - 1)) == "abs(i1 - 1)"
    assert ccode(Abs(i1 - .5)) == "fabsf(i1 - 5.0e-1F)"
    assert ccode(
        Abs(i1 - Constant('half', dtype=np.float64, default_value=0.5))
    ) == "fabs(i1 - half)"


def test_cos_vs_cosf():
    a = dSymbol('a', dtype=np.float32)
    assert ccode(cos(a)) == "cosf(a)"

    b = dSymbol('b', dtype=np.float64)
    assert ccode(cos(b)) == "cos(b)"

    # Doesn't make much sense, but it's legal
    c = dSymbol('c', dtype=np.int32)
    assert ccode(cos(c)) == "cos(c)"


def test_intdiv():
    a = Symbol('a')
    b = Symbol('b')

    # IntDiv by 1 automatically simplified
    v = IntDiv(a, 1)
    assert v is a

    v = IntDiv(a, 2)
    assert ccode(v) == 'a / 2'

    # Within larger expressions -> parentheses
    v = b*IntDiv(a, 2)
    assert ccode(v) == 'b*(a / 2)'
    v = 3*IntDiv(a, 2)
    assert ccode(v) == '3*(a / 2)'
    v = b*IntDiv(a, 2) + 3
    assert ccode(v) == 'b*(a / 2) + 3'

    # IntDiv by zero or non-integer fails
    with pytest.raises(ValueError):
        IntDiv(a, 0)
    with pytest.raises(ValueError):
        IntDiv(a, 3.5)

    v = b*IntDiv(a + b, 2) + 3
    assert ccode(v) == 'b*((a + b) / 2) + 3'


def test_mod_printing():
    a = dSymbol('a', dtype=np.int32)
    b = dSymbol('b', dtype=np.int32)
    p = Symbol('p', integer=True, nonnegative=True)

    assert ccode(sympy.Mod(a - b + 3, 4)) == '((a - b + 3) & 3)'
    assert ccode(sympy.Mod(a, 8)) == '(a & 7)'

    # Keep the existing remainder for known nonnegative dividends and other divisors
    assert ccode(sympy.Mod(p, 4)) == '(p)%(4)'
    assert ccode(sympy.Mod(a, 3)) == '(a)%(3)'
    assert ccode(sympy.Mod(a, b)) == '(a)%(b)'


def test_mod_time_printing():
    time = TimeDimension(name='time')
    shift = dSymbol('shift', dtype=np.int32)

    assert time.is_nonnegative is True
    assert time.is_positive is None
    assert ccode(sympy.Mod(time, 2)) == '(time)%(2)'
    assert ccode(sympy.Mod(time + 1, 2)) == '(time + 1)%(2)'

    # A shifted time index may still be negative
    assert ccode(sympy.Mod(time - shift, 4)) == '((time - shift) & 3)'


@pytest.mark.parametrize('divisor', [4, 8])
def test_mod_negative(divisor):
    grid = Grid(shape=(65,))
    x, = grid.dimensions

    f = Function(name='f', grid=grid, space_order=0, dtype=np.int32)
    shift = Constant(name='shift', dtype=np.int32, value=32)

    # Also exercise precedence when Mod is nested in arithmetic
    eq = Eq(f, 3*sympy.Mod(x - shift, divisor) + 1)

    op = Operator(eq, name='mod_negative', opt='noop')
    op.apply()

    expected = 3*((np.arange(65) - 32) % divisor) + 1
    np.testing.assert_array_equal(np.asarray(f.data), expected)


def test_sign_queries():
    for v in (sympy.S.One, sympy.Rational(1, 2), sympy.Float(0.5)):
        assert q_positive(v)
        assert q_negative(-v)
        assert not q_positive(-v)
        assert not q_negative(v)

    assert not q_positive(sympy.S.Zero)
    assert not q_negative(sympy.S.Zero)

    a = dSymbol('a', dtype=np.int32)
    r = sympy.Mod(a, 4)

    assert q_positive(8 - r)
    assert q_positive(4 - r)
    assert q_negative(r - 8)
    # Zero and unknown signs must not be classified as strictly positive
    assert not q_positive(3 - r)
    assert not q_positive(r)
    assert not q_positive(a)
    assert not q_negative(a)


def test_safeinv():
    grid = Grid(shape=(11, 11))
    x, y = grid.dimensions

    u1 = Function(name='u', grid=grid)
    u2 = Function(name='u', grid=grid, dtype=np.float64)

    op1 = Operator(Eq(u1, SafeInv(u1, u1)))
    op2 = Operator(Eq(u2, SafeInv(u2, u2)))

    assert 'SAFEINV' in str(op1)
    assert 'SAFEINV' in str(op2)

    # Ensure .subs leaves the caller unchanged if no substitutions occur.
    # We used to have a bug where passing SafeInv to .subs would result
    # in the construction of weird, nonsensical objects due to the _subs
    # stub in types.AbstractSymbol
    f = Function(name='f', grid=grid)
    ui = u1.indexify()
    safeinv = SafeInv(ui, ui)
    v = ui._subs(safeinv, f.indexify())
    assert str(v) == 'u[x, y]'


def test_roundup():
    grid = Grid(shape=(11, 11))
    u = Function(name='u', grid=grid)
    a = dSymbol('a', dtype=np.int32)

    expr = RoundUp(a, 16)
    with switchconfig(platform='bdw', language='openmp'):
        op = Operator(Eq(u, u + expr))

    assert expr.is_integer is True
    assert (16*expr) % 16 == 0
    assert ccode(expr) == 'ROUND_UP(a, 16)'
    assert '#define ROUND_UP(a,b)' in str(op)
    assert 'ROUND_UP(a, 16)' in str(op)


def test_def_function():
    foo0 = DefFunction('foo', arguments=['a', 'b'], template=['int'])
    foo1 = DefFunction('foo', arguments=['a', 'b'], template=['int'])
    foo2 = DefFunction('foo', arguments=['a', 'b'])
    foo3 = DefFunction('foo', arguments=['a'])

    # Code generation
    assert str(foo0) == 'foo<int>(a, b)'
    assert str(foo3) == 'foo(a)'

    # Hashing and equality
    assert hash(foo0) == hash(foo1)
    assert foo0 == foo1
    assert hash(foo0) != hash(foo2)
    assert hash(foo2) != hash(foo3)

    # Reconstruction
    assert foo0 == foo0._rebuild()
    assert str(foo0._rebuild('bar', template=['float'])) == 'bar<float>(a, b)'


def test_namespace():
    ns0 = Namespace(['std', 'algorithms', 'parallel'])
    assert str(ns0) == 'std::algorithms::parallel'

    ns1 = Namespace(['std'])
    ns2 = Namespace(['std', 'algorithms', 'parallel'])

    # Test hashing and equality
    assert hash(ns0) != hash(ns1)  # Same reason as above
    assert ns0 != ns1
    assert hash(ns0) == hash(ns2)
    assert ns0 == ns2

    # Free symbols
    assert not ns0.free_symbols


def test_list_initializer():
    # Legacy interface
    init0 = ListInitializer((1, 2, 3))
    assert str(init0) == '{1, 2, 3}'

    init1 = ListInitializer(1, 2, 3)
    assert str(init1) == '{1, 2, 3}'

    # Test hashing and equality
    assert init0 == init1
    assert hash(init0) == hash(init1)
    init2 = ListInitializer(1, 2)
    assert init0 != init2
    assert hash(init0) != hash(init2)
    assert hash(init0) == hash(init1)

    # Reconstruction
    assert init0 == init0._rebuild()
    assert init1 == init1._rebuild()
    assert str(init1._rebuild(4, 5)) == '{4, 5}'

    # Accept `evaluate` but gently ignore it
    assert str(ListInitializer((1, 2), evaluate=True)) == '{1, 2}'


def test_rvalue():
    ctype = ReservedWord('dummytype')
    ns = Namespace(['my', 'namespace'])
    init = ListInitializer(())

    assert str(Rvalue(ctype, ns, init)) == 'my::namespace::dummytype{}'


def test_basecast():
    s = Symbol(name='s', dtype=np.float32)

    class BarCast(BaseCast):
        _dtype = 'bar'

    v = BarCast(s, '**')
    assert ccode(v) == '(bar**)s'

    # Reconstruction
    assert ccode(v.func(*v.args)) == '(bar**)s'

    v1 = BarCast(s, '****')
    assert v != v1


def test_str_cast():
    s = Symbol(name='s', dtype=np.float32)

    v = Cast(s, 'foo')
    assert not v.stars
    assert v.dtype == 'foo'
    assert v._op == '(foo)'
    assert ccode(v) == '(foo)s'

    v = Cast(s, 'foo*')
    assert v.stars == '*'
    assert v.dtype == 'foo'
    assert v._op == '(foo*)'
    assert ccode(v) == '(foo*)s'

    v = Cast(s, 'foo **')
    assert v.stars == '**'
    assert v.dtype == 'foo'
    assert v._op == '(foo**)'
    assert ccode(v) == '(foo**)s'


def test_findexed():
    grid = Grid(shape=(3, 3, 3))
    x, y, z = grid.dimensions

    f = Function(name='f', grid=grid)

    strides_map = {x: 1, y: 2, z: 3}
    fi = FIndexed(f.base, x+1, y, z-2, strides_map=strides_map)
    assert ccode(fi) == 'f(x + 1, y, z - 2)'

    # Binding
    _, fi1 = fi.bind('fL')
    assert fi1.base is f.base
    assert ccode(fi1) == 'fL(x + 1, y, z - 2)'

    # Reconstruction
    strides_map = {x: 3, y: 2, z: 1}
    new_fi = fi.func(strides_map=strides_map, accessor=fi1.accessor)

    assert new_fi.name == fi.name == 'f'
    assert new_fi.accessor == fi1.accessor
    assert new_fi.accessor.name == 'fL'
    assert new_fi.indices == fi.indices
    assert new_fi.strides_map == strides_map


def test_component_access():
    grid = Grid(shape=(3, 3, 3))
    x, y, z = grid.dimensions

    f = Function(name='f', grid=grid)

    cf0 = ComponentAccess(f.indexify(), 0)
    cf1 = ComponentAccess(f.indexify(), 1)

    assert ccode(cf0) == 'f[x][y][z].x'
    assert ccode(cf1) == 'f[x][y][z].y'

    # Reconstruction
    cf2 = cf1.func(*cf1.args)
    assert cf2.index == cf1.index
    assert cf2 == cf1


def test_component_access_symbol_printing():
    acc = dSymbol(name='acc', dtype=dtypes_vector_mapper[(np.float32, 4)])
    expr = ComponentAccess(acc, 0)

    assert ccode(1.25*expr, dtype=expr.dtype) == '1.250F*acc.x'


def test_vector_access():
    grid = Grid(shape=(3, 3, 3))

    f = Function(name='f', grid=grid)
    g = Function(name='g', grid=grid)

    v = VectorAccess(f.indexify())

    assert v.base == f.indexify()
    assert v.function is f

    # Code generation
    assert ccode(v) == 'VL<f[x, y, z]>'

    # Reconstruction
    v1 = v.func(g.indexify())
    assert ccode(v1) == 'VL<g[x, y, z]>'


def test_halo_touch():
    grid = Grid(shape=(3, 3))
    x, y = grid.dimensions
    space = IterationSpace([Interval(x), Interval(y)])

    f = Function(name='f', grid=grid)
    g = Function(name='g', grid=grid)

    # Hashing and equality
    ht0 = HaloTouch(reads=(f[x, y], g[x, y]), ispace=space)
    ht1 = HaloTouch(reads=(f[x, y], g[x, y]), ispace=space)
    ht2 = HaloTouch(reads=(f[x, y], g[x + 1, y + 1]), ispace=space)
    assert hash(ht0) == hash(ht1)
    assert ht0 == ht1
    assert ht0 != ht2
    assert hash(ht0) != hash(ht2)

    # Reconstruction
    assert ht0 == ht0._rebuild()
    assert ht0.compare(ht0._rebuild()) == 0
    assert hash(ht0) == hash(ht0._rebuild())

    # Equal points can have different bounds
    ht3 = HaloTouch(reads=(f[x, y],), consumer_writes=(g[x, y],), ispace=space)
    assert ht3 != ht3._rebuild(ispace=space[:1])
    restored, bounds = pickle.loads(pickle.dumps((ht3, space)))
    assert restored.ispace == bounds


def test_guard_expr_Le():
    grid = Grid(shape=(3, 3, 3))
    _, y, z = grid.dimensions

    y_M = y.symbolic_max
    z_M = z.symbolic_max

    g0 = GuardExpr('g0', initvalue=And(y <= y_M + 3, z <= z_M + 3))
    g1 = GuardExpr('g1', initvalue=And(y <= y_M + 3, z <= z_M + 4))

    v0 = simplify_and(g0, g1)
    v1 = simplify_and(g1, g0)
    assert v0 is g0
    assert v0 is v1

    v2 = simplify_and(And(g0, g1), g0)
    assert v2 is g0

    g3 = GuardExpr('g3', initvalue=And(y <= y_M + 2, z <= z_M + 3))
    v3 = simplify_and(g0, g3)
    v4 = simplify_and(g3, g0)
    assert v3 is g3
    assert v4 is v3

    g4 = GuardExpr('g4', initvalue=And(y <= y_M + 4, z <= z_M + 2))
    v5 = simplify_and(g0, g4)
    assert v5 == And(g0, g4)

    g5 = GuardExpr('g5', initvalue=And(y <= y_M))
    g6 = GuardExpr('g6', initvalue=And(z <= z_M))
    v6 = simplify_and(g0, g5)
    v7 = simplify_and(g0, g6)
    v8 = simplify_and(g5, g6)
    assert v6 == And(g0, g5)
    assert v7 == And(g0, g6)
    assert v8 == And(g5, g6)


def test_guard_expr_Ge():
    grid = Grid(shape=(3, 3, 3))
    _, y, z = grid.dimensions

    y_m = y.symbolic_min
    z_m = z.symbolic_min

    g0 = GuardExpr('g0', initvalue=And(y >= y_m - 3, z >= z_m - 3))
    g1 = GuardExpr('g1', initvalue=And(y >= y_m - 3, z >= z_m - 4))
    v0 = simplify_and(g0, g1)
    v1 = simplify_and(g1, g0)
    assert v0 is g0
    assert v0 is v1

    v2 = simplify_and(And(g0, g1), g0)
    assert v2 is g0

    g3 = GuardExpr('g3', initvalue=And(y >= y_m - 2, z >= z_m - 3))
    v3 = simplify_and(g0, g3)
    v4 = simplify_and(g3, g0)
    assert v3 is g3
    assert v4 is v3

    g4 = GuardExpr('g4', initvalue=And(y >= y_m - 4, z >= z_m - 2))
    v5 = simplify_and(g0, g4)
    assert v5 == And(g0, g4)
    g5 = GuardExpr('g5', initvalue=And(y >= y_m))
    g6 = GuardExpr('g6', initvalue=And(z >= z_m))
    v6 = simplify_and(g0, g5)
    v7 = simplify_and(g0, g6)
    v8 = simplify_and(g5, g6)
    assert v6 == And(g0, g5)
    assert v7 == And(g0, g6)
    assert v8 == And(g5, g6)

    g7 = GuardExpr('g7', initvalue=And(y >= -2, z >= -2))
    v9 = simplify_and(g0, g7)
    assert v9 == And(g0, g7)


def test_guard_expr_Le_Ge_mixed():
    grid = Grid(shape=(3, 3, 3))
    _, y, z = grid.dimensions

    y_m = y.symbolic_min
    y_M = y.symbolic_max
    z_m = z.symbolic_min
    z_M = z.symbolic_max

    g0 = GuardExpr('g0', initvalue=And(y <= y_M + 3, z <= z_M + 3))
    g1 = GuardExpr('g1', initvalue=And(y >= y_m - 3, z >= z_m - 3))
    v0 = simplify_and(g0, g1)
    v1 = simplify_and(g1, g0)
    assert v0 == And(g0, g1)
    assert v1 == And(g0, g1)

    g2 = GuardExpr('g2', initvalue=And(y <= y_M + 2, z >= z_m - 2))
    v2 = simplify_and(g0, g2)
    v3 = simplify_and(g2, g0)
    assert v2 == And(g0, g2)
    assert v3 == And(g0, g2)

    g3 = GuardExpr('g3', initvalue=And(y >= y_m - 2, z <= z_M + 2))
    v4 = simplify_and(g0, g3)
    v5 = simplify_and(g3, g0)
    assert v4 == And(g0, g3)
    assert v5 == And(g0, g3)

    g4 = GuardExpr('g4', initvalue=And(y <= y_M + 2, z >= z_m, z <= z_M + 2))
    v6 = simplify_and(g0, g4)
    v7 = simplify_and(g4, g0)
    assert v6 is g4
    assert v7 is g4

    g5 = GuardExpr('g5', initvalue=And(y >= y_m - 2, y <= y_M + 2,
                                       z >= z_m - 2, z <= z_M + 2))
    v8 = simplify_and(g0, g5)
    v9 = simplify_and(g5, g0)
    assert v8 is g5
    assert v9 is g5

    g6 = GuardExpr('g6', initvalue=And(y >= y_m, y <= y_M,
                                       z >= z_m - 3, z <= z_M))
    v10 = simplify_and(g5, g6)
    v11 = simplify_and(g6, g5)
    assert v10 is And(g5, g6)
    assert v11 is And(g5, g6)


def test_guard_pairwise_or():
    grid = Grid(shape=(3, 3, 3))
    x, y, z = grid.dimensions

    flag = GuardExpr('flag', initvalue=And(x >= 4, x <= 14))

    g0 = And(flag, z >= 8, z <= 39)
    g1 = And(z >= 8, z <= 40)
    g2 = y >= 9
    v0 = pairwise_or(g0, g1, g2)
    assert v0 is true

    g3 = And(z >= 7, z <= 40)
    g4 = And(z >= 8, z <= 42, y >= 9)
    v1 = pairwise_or(g0, g3, g4)
    assert v1 == And(z >= 7, z <= 42)

    # Some unsupported cases
    g5 = And(flag, z >= 9, x >= 5)
    g6 = x >= 3
    with pytest.raises(NotImplementedError):
        pairwise_or(g5, g6)
    g7 = And(z <= y)
    with pytest.raises(NotImplementedError):
        pairwise_or(g0, g7)


def test_canonical_ordering_of_weights():
    grid = Grid(shape=(3, 3, 3))
    x, y, z = grid.dimensions

    f = Function(name='f', grid=grid)

    i = StencilDimension('i0', 0, 2)
    w = Weights(name='w0', dimensions=i, initvalue=[1.0, 2.0, 3.0])

    fi = f[x, y + i, z]
    wi = w[i]
    cf = ComponentAccess(fi, 0)
    safeinv = SafeInv(f, f)

    assert (ccode(1.0*f[x, y, z] + 2.0*f[x, y + 1, z] + 3.0*f[x, y + 2, z]) ==
            '1.0F*f[x][y][z] + 2.0F*f[x][y + 1][z] + 3.0F*f[x][y + 2][z]')
    assert ccode(fi*wi) == 'f[x][y + i0][z]*w0[i0]'
    assert ccode(cf*wi) == 'f[x][y + i0][z].x*w0[i0]'
    assert ccode(safeinv*wi) == 'SAFEINV(f(x, y, z), f(x, y, z))*w0[i0]'

    assert str(safeinv*wi) == 'SafeInv(f(x, y, z), f(x, y, z))*w0[i0]'


def test_ideriv_subs_complex():
    grid = Grid(shape=(3, 3))
    x, _ = grid.dimensions

    f = Function(name='f', grid=grid, space_order=4)
    g = f.func(name='g')
    h = f.func(name='h')
    b = f.func(name='b')

    ideriv = (f*g*h).dx._evaluate(expand=False)

    i0, = ideriv.dimensions
    base = ideriv.base

    v = ideriv._subs(base, b._subs(x, x + i0))

    assert str(v) == 'DiffDerivative(w(i0)*b(x + i0, y), (i0))'


def test_symbolic_printing():
    b = Symbol('b')

    v = CallFromPointer('foo', 's') + b
    assert str(v) == 'b + s->foo()'

    class MyLocalObject(LocalObject, Expr):
        pass

    lo = MyLocalObject(name='lo')
    assert str(lo + 2) == '2 + lo'

    grid = Grid((10,))
    f = Function(name="f", grid=grid)
    fi = FIndexed(f.base, grid.dimensions[0])
    df = DefFunction('aaa', arguments=[fi])
    assert ccode(df) == 'aaa(f(x))'


def test_is_on_grid():
    grid = Grid((10,))
    x = grid.dimensions[0]
    x0 = x + .5 * x.spacing
    u = Function(name="u", grid=grid, space_order=2)

    assert u._grid_map == {}
    assert u.subs({x: x0})._grid_map == {x: x0, 'subs': {}}
    assert all(uu._grid_map == {} for uu in retrieve_functions(u.subs({x: x0}).evaluate))


def test_retrieve_functions_mixed_carriers():
    grid = Grid((10,))
    x = grid.dimensions[0]

    f = Function(name='f', grid=grid)
    g = Function(name='g', grid=grid)

    expr = f + FIndexed(g.base, x)

    assert retrieve_functions(expr, mode='unique') == {f, g}


@pytest.mark.parametrize('expr,expected', [
    ('f[x+2]*g[x+4] + f[x+3]*g[x+5] + f[x+4] + f[x+1]',
     ['f[x+2]', 'g[x+4]', 'f[x+3]', 'g[x+5]', 'f[x+1]', 'f[x+4]']),
    ('f[x]*g[x+2] + f[x+1]*g[x+3]', ['f[x]', 'g[x+2]', 'f[x+1]', 'g[x+3]']),
])
def test_canonical_ordering(expr, expected):
    """
    Test that the `expr.args` are stored in canonical ordering.
    """
    grid = Grid(shape=(10,))
    x, = grid.dimensions  # noqa

    f = Function(name='f', grid=grid)  # noqa
    g = Function(name='g', grid=grid)  # noqa

    expr = eval(expr)
    for n, i in enumerate(list(expected)):
        expected[n] = eval(i)

    assert retrieve_indexed(expr) == expected


def test_solve_time():
    """
    Tests that solves only evaluate the time derivative.
    """
    grid = Grid(shape=(11, 11))
    u = TimeFunction(name="u", grid=grid, time_order=2, space_order=4)
    m = Function(name="m", grid=grid, space_order=4)
    dt = grid.time_dim.spacing
    eq = m * u.dt2 + u.dx
    sol = solve(eq, u.forward)
    # Check u.dx is not evaluated. Need to simplify because the solution
    # contains some Dummy in the Derivative subs that make equality break.
    assert len(retrieve_derivatives(sol)) == 1
    assert sympy.simplify(u.dx - retrieve_derivatives(sol)[0]) == 0
    assert sympy.simplify(sympy.expand(sol - (-dt**2*u.dx/m + 2.0*u - u.backward))) == 0


class TestUxreplace:

    @pytest.mark.parametrize('expr,subs,expected', [
        ('f', '{f: g}', 'g'),
        ('x + y', '{x: 0}', 'y'),
        ('f[x, y+1]', '{f.indexed: g.indexed}', 'g[x, y+1]'),
        ('cos(f)', '{cos: sin}', 'sin(f)'),
        ('cos(f + sin(g))', '{cos: sin, sin: cos}', 'sin(f + cos(g))'),
        ('FIndexed(f.indexed, x, y)', '{x: 0}', 'FIndexed(f.indexed, 0, y)'),
    ])
    def test_expressions(self, expr, subs, expected):
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions  # noqa

        f = Function(name='f', grid=grid)  # noqa
        g = Function(name='g', grid=grid)  # noqa

        assert uxreplace(eval(expr), eval(subs)) == eval(expected)

    def test_uxreplace_reuses_empty_substitution(self):
        grid = Grid(shape=(4, 4))
        f = Function(name='f', grid=grid)
        expr = f.indexify() + 1

        assert uxreplace(expr, {}) is expr

    def test_subs_if_composite_reuses_untouched_sequence(self):
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid)

        exprs = (Eq(f[x, y], f[x, y] + 1),)

        assert subs_if_composite(exprs, {}) is exprs
        assert subs_if_composite(exprs, {g[x, y]: f[x, y]}) is exprs
        assert subs_if_composite(exprs, {g[x, y] + 1: f[x, y]}) is exprs

        processed = subs_if_composite(exprs, {f[x, y]: g[x, y]})

        assert processed is not exprs
        assert processed[0] is not exprs[0]

    def test_pow_to_mul_reuses_untouched_sequence(self):
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        f = Function(name='f', grid=grid)

        exprs = (Eq(f[x, y], f[x, y] + 1),)

        assert pow_to_mul(exprs) is exprs
        assert pow_to_mul([exprs[0]])[0] is exprs[0]

        processed = pow_to_mul((Eq(f[x, y], f[x, y]**2),))

        assert processed is not exprs

    def test_xreplace_indices_reuses_untouched_sequence(self):
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        z = Dimension(name='z')
        f = Function(name='f', grid=grid)

        exprs = (Eq(f[x, y], f[x, y] + 1),)

        assert xreplace_indices(exprs, {z: z + 1}) is exprs
        assert xreplace_indices(exprs, {x: x + 1}) is not exprs

    @pytest.mark.parametrize('mapping_type', [dict, frozendict])
    def test_custom_reconstructable(self, mapping_type):

        class MyDefFunction(DefFunction):
            __rargs__ = ('name', 'arguments')
            __rkwargs__ = ('p0', 'p1', 'p2', 'p3')

            def __new__(cls, name=None, arguments=None, p0=None, p1=None, p2=None,
                        p3=None):
                obj = super().__new__(cls, name=name, arguments=arguments)
                obj.p0 = p0
                obj.p1 = as_tuple(p1)
                obj.p2 = p2
                obj.p3 = p3
                return obj

        grid = Grid(shape=(4, 4))

        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid)

        func = MyDefFunction(name='foo', arguments=f.indexify(),
                             p0=f, p1=f, p2='bar', p3=mapping_type({'field': f}))

        mapper = {f: g, f.indexify(): g.indexify()}
        func1 = uxreplace(func, mapper)

        assert func1.arguments == (g.indexify(),)
        assert func1.p0 is g
        assert func1.p1 == (g,)
        assert func1.p2 == 'bar'
        assert type(func1.p3) is mapping_type
        assert func1.p3['field'] is g
        assert func.p3['field'] is f
        assert uxreplace(func1, mapper) is func1

    def test_custom_def_function_reconstruction_no_aliasing(self):

        class MyDefFunction(DefFunction):
            __rargs__ = ('name', 'arguments')
            __rkwargs__ = ('p0',)

            def __new__(cls, name=None, arguments=None, p0=None):
                obj = super().__new__(cls, name=name, arguments=arguments)
                obj.p0 = p0
                return obj

            def _hashable_content(self):
                return super()._hashable_content() + (self.p0,)

        grid = Grid(shape=(4, 4))

        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid)

        func0 = MyDefFunction(name='foo', arguments=f.indexify(), p0=f)
        h0 = hash(func0)

        func1 = func0.func(p0=g)

        assert func1 is not func0
        assert func1 != func0
        assert hash(func0) == h0
        assert func0.p0 is f
        assert func1.p0 is g

    def test_reduce_to_number(self):
        grid = Grid(shape=(4, 4))
        x, _ = grid.dimensions
        h_x = x.spacing

        # Emulate lowered coefficient
        w = -0.0354212/(h_x*h_x)
        w_lowered = pow_to_mul(w)

        w_sub = uxreplace(w_lowered, {h_x: Number(3)})

        assert np.isclose(float(w_sub), -0.003935689)
        assert not w_sub.is_Mul
        assert w_sub.is_Number

    def test_halo_touch(self):
        grid = Grid(shape=(3, 3))
        x, y = grid.dimensions

        f = Function(name='f', grid=grid)
        g = Function(name='g', grid=grid)

        space = IterationSpace([Interval(x), Interval(y)])
        ht0 = HaloTouch(reads=(f[x, y],), consumer_writes=(g[x, y],), ispace=space)
        assert set(retrieve_indexed(ht0)) == {f[x, y], g[x, y]}

        ht1 = uxreplace(ht0, {f.indexed: g.indexed, g.indexed: f.indexed})
        assert ht1.reads == (g[x, y],)
        assert ht1.consumer_writes == (f[x, y],)

    @pytest.mark.parametrize('op', [UnevalAdd, UnevalMul])
    def test_lowered_arithmetic_order(self, op):
        a, b, c = [Temp(name=f'r{i}') for i in (9, 10, 11)]
        x, y, z = [Temp(name=f'r{i}') for i in (0, 1, 2)]
        expr = op(c, op(b, a))

        rebuilt = uxreplace(expr, {a: x, b: y, c: z})

        assert rebuilt.args == (z, op(y, x))

    @pytest.mark.parametrize('cls,converted', [(CallFromPointer, CallFromComposite),
                                               (CallFromComposite, CallFromPointer),
                                               (FieldFromPointer, FieldFromComposite),
                                               (FieldFromComposite, FieldFromPointer)])
    def test_bound_member_names(self, cls, converted):
        a, b = [dSymbol(name=f'r{i}') for i in (9, 0)]
        p, q = [dSymbol(name=f'p{i}') for i in (9, 0)]
        expr = cls(a, p, [a])

        assert uxreplace(expr, {a: b, p: q}) == cls(a, q, [b])
        assert uxreplace(expr, {expr: cls(b, q, [b])}) == cls(b, q, [b])
        assert uxreplace(expr, {cls: converted, a: b, p: q}) == converted(a, q, [b])

        bound = cls(a, p)
        assert uxreplace(bound, {a: b}) is bound

    def test_findexed_strides(self):
        grid = Grid(shape=(4, 4))
        x, y = grid.dimensions
        f = Function(name='f', grid=grid)
        a, b = [dSymbol(name=f'y_stride{i}') for i in (9, 0)]
        expr = FIndexed(f.indexed, x, y, strides_map={y: a})

        rebuilt = uxreplace(expr, {a: b})

        assert rebuilt.strides == (b,)
        assert expr.strides == (a,)

    @pytest.mark.parametrize('op, separator', [(UnevalAdd, ' + '), (UnevalMul, '*')])
    @pytest.mark.parametrize('dtype', [np.float16, np.float32])
    def test_uxreplace_order(self, op, separator, dtype):
        a, b, c, z = [dSymbol(name=n, dtype=dtype) for n in 'abcz']
        expr = op(c, b, a)
        assert expr.args == (c, b, a)
        assert ccode(expr) == separator.join(('a', 'b', 'c'))

        rebuilt = uxreplace(expr, {a: z})

        assert rebuilt.args == (c, b, z)
        assert ccode(rebuilt) == separator.join(('b', 'c', 'z'))
        assert uxreplace(rebuilt, {z: a, b: z, c: b}).args == (b, z, a)
        assert uxreplace(expr, {z: a}) is expr

    @pytest.mark.parametrize('op, result', [(UnevalAdd, 5), (UnevalMul, 6)])
    def test_uxreplace_reconstruction(self, op, result):
        a, b, c, z = [dSymbol(name=n) for n in 'abcz']
        nested = op(b, c)
        expr = op(a, nested)

        assert uxreplace(expr, {a: z}).args == (z, nested)
        assert uxreplace(op(a, b), {a: Number(2), b: Number(3)}) == result

    @pytest.mark.parametrize('op', [UnevalAdd, UnevalMul])
    def test_uxreplace_compound_order(self, op):
        a, b, c, d, t, z = [dSymbol(name=n) for n in 'abcdtz']
        expr = op(a, b, c, d)

        rebuilt = uxreplace(expr, {expr: {c: t, d: None}, b: z})

        assert rebuilt.args == (a, z, t)

    def test_unevaluated_factorization(self):
        grid = Grid(shape=(8,))

        a, b, c, z, out, ref = [Function(name=n, grid=grid, space_order=0)
                                for n in ('a', 'b', 'c', 'z', 'out', 'ref')]

        eq = uxreplace(Eq(out, UnevalAdd(UnevalMul(a, b), UnevalMul(a, c))), {a: z})
        eq0 = Eq(ref, z*b + z*c)

        reference = Operator(eq0, opt='noop')
        candidate = Operator(eq, opt='advanced')

        z.data[:] = (np.arange(8) + 1)*.125
        b.data[:] = np.arange(8) + 1
        c.data[:] = -np.arange(8)*.03125

        assert 'b[x]*z[x] + c[x]*z[x]' in str(candidate)
        reference.apply()
        candidate.apply()
        assert np.allclose(out.data, ref.data)


@pytest.mark.parametrize('func, values, expected', [
    (Max, (3, 8), 8),
    (Max, (0, 8), 8),
    (Max, (-3, 0), 0),
    (Max, (-3, 0, 2, 8), 8),
    (Max, (1.5, 2.5), 2.5),
    (Min, (3, 8), 3),
    (Min, (0, 8), 0),
    (Min, (-3, 0), -3),
    (Min, (-3, 0, 2, 8), -3),
    (Min, (1.5, 2.5), 1.5),
])
def test_minmax_numbers(func, values, expected):
    """Min/Max of numbers is the smallest/largest one, whatever the order."""
    for args in permutations(values):
        assert func(*args) == expected


def test_minmax_mixed():
    """Only the numbers are compared when there also are symbolic arguments."""
    x = Dimension(name='x')

    assert Max(x, 3, 8) == Max(x, 8)
    assert Min(x, 3, 8) == Min(x, 3)
    assert isinstance(Max(x, 3, 8), Max)
    assert isinstance(Min(x, 3, 8), Min)


def test_minmax_numbers_operator():
    """The generated code uses the correct Min/Max of two numbers."""
    grid = Grid(shape=(4,))
    f = Function(name='f', grid=grid)
    g = Function(name='g', grid=grid)

    Operator([Eq(f, Max(3, 8)), Eq(g, Min(3, 8))]).apply()

    assert np.all(f.data == 8)
    assert np.all(g.data == 3)


def test_minmax_differentiable():
    """Min/Max are differentiable, and remain so after a substitution."""
    grid = Grid(shape=(4, 4))
    u = Function(name='u', grid=grid, space_order=2)
    v = Function(name='v', grid=grid, space_order=2)
    w = Function(name='w', grid=grid, space_order=2)

    for func in (Min, Max):
        expr = func(u, v).subs(u, w)
        assert expr == func(w, v)
        assert isinstance(expr, func)
        assert expr.dx == func(w, v).dx


@pytest.mark.parametrize('expr, expected', [
    ('x_M - x_m + 1', 9),
    ('Min(x_M, x_m)', 2),
    ('Max(x_M, x_m)', 10),
    ('8*Max(x_M - x_m, 0)', 64),
    ('8*Max(x_m - x_M, 0)', 0),
    ('Min(x_M, Max(x_m, 3)) + 1', 4),
])
def test_subs_op_args(expr, expected):
    """Substituting all of the arguments gives a number."""
    x = Dimension(name='x')
    expr = eval(expr, {'Min': Min, 'Max': Max,
                       'x_m': x.symbolic_min, 'x_M': x.symbolic_max})

    value = subs_op_args(expr, {'x_m': 2, 'x_M': 10})

    assert value.is_Number
    assert value == expected


def test_subs_op_args_partial():
    """The symbols without a corresponding argument are left untouched."""
    x = Dimension(name='x')
    y = Dimension(name='y')
    expr = Min(x.symbolic_min, x.symbolic_max, y.symbolic_max)

    value = subs_op_args(expr, {'x_m': 2, 'x_M': 10})

    assert value == Min(2, y.symbolic_max)


def test_minmax():
    grid = Grid(shape=(5, 5))
    x, y = grid.dimensions

    f = Function(name="f", grid=grid)
    s = dSymbol(name="s")

    eqns = [Eq(s, 2),
            Eq(f, Max(y, s, 4))]

    op = Operator(eqns)

    op.apply()
    assert np.all(f.data == 4)


@pytest.mark.parametrize('dtype,expected', [
    (np.float32, ("fmaxf(", "fminf(")),
    (np.float64, ("fmax(", "fmin(")),
])
def test_minmax_precision(dtype, expected):
    grid = Grid(shape=(5, 5), dtype=dtype)

    f = Function(name="f", grid=grid)
    g = Function(name="g", grid=grid)

    eqn = Eq(f, Min(g, 4.0) + Max(g, 2.0))

    op = Operator(eqn)

    g.data[:] = 3.0

    op.apply()

    # Check generated code -- ensure it's using the fp64 versions of min/max,
    # that is fminf/fmaxf
    if 'CXX' in configuration['language']:
        expected = [f"std::{e.replace('f(', '(')}" for e in expected]
    assert all(i in str(op) for i in expected)

    assert np.all(f.data == 6.0)


@pytest.mark.parametrize('dtype,expected', [
    (np.float32, "powf("),
    (np.float64, "pow("),
])
def test_pow_precision(dtype, expected):
    grid = Grid(shape=(5, 5), dtype=dtype)

    f = Function(name="f", grid=grid)
    g = Function(name="g", grid=grid)

    eqn = Eq(f, g**1.5)

    op = Operator(eqn)

    g.data[:] = 4.0

    op.apply()

    if 'CXX' in configuration['language']:
        expected = "std::pow"

    assert expected in str(op)
    assert np.allclose(f.data, 8.0, rtol=np.finfo(dtype).eps)


@pytest.mark.parametrize('dtype,expected', [
    (np.float32, "fabsf("),
    (np.float64, "fabs("),
])
def test_abs_precision(dtype, expected):
    grid = Grid(shape=(5, 5), dtype=dtype)

    f = Function(name="f", grid=grid)
    g = Function(name="g", grid=grid)

    eqn = Eq(f, abs(g))

    op = Operator(eqn)

    g.data[:] = -1.0

    op.apply()

    if 'CXX' in configuration['language']:
        expected = "std::fabs"

    assert expected in str(op)
    assert np.all(f.data == 1.0)


class TestRelationsWithAssumptions:

    def test_multibounds_op(self):
        """
        Tests evalrel function on a simple example.
        """

        grid = Grid(shape=(16, 16, 16))

        a = Function(name='a', grid=grid)
        b = Function(name='b', grid=grid)
        c = Function(name='c', grid=grid)
        d = Function(name='d', grid=grid)
        a.data[:] = 5

        b = pow(a, 2)
        c = a + 10
        d = 2*a

        f = TimeFunction(name='f', grid=grid, space_order=2)

        f.data[:] = 0.1
        eqns = [Eq(f.forward, f.laplace + f * evalrel(min, [f, b, c, d]))]

        op = Operator(eqns, opt=('advanced'))
        op.apply(time_M=5)
        fnorm = norm(f)

        c2 = Function(name='c2', grid=grid)
        d2 = Function(name='d2', grid=grid)

        f.data[:] = 0.1
        eqns = [Eq(f.forward, f.laplace + f * evalrel(min, [f, b, c2, d2], [Ge(d, c)]))]
        op = Operator(eqns, opt=('advanced'))
        op.apply(time_M=5)
        fnorm2 = norm(f)

        assert fnorm == fnorm2

    @pytest.mark.parametrize('op, expr, assumptions, expected', [
        ([min, '[a, b, c, d]', '[]', 'Min(a, Min(b, Min(c, d)))']),
        ([max, '[a, b, c, d]', '[]', 'Max(a, Max(b, Max(c, d)))']),
        ([min, '[a]', '[]', 'a']),
        ([min, '[a, b]', '[Le(d, a), Ge(c, b)]', 'Min(a, b)']),
        ([min, '[a, b, c]', '[]', 'Min(a, Min(b, c))']),
        ([min, '[a, b, c, d]', '[Le(d, a), Ge(c, b)]', 'Min(b, d)']),
        ([min, '[a, b, c, d]', '[Ge(a, b), Ge(d, a), Ge(b, c)]', 'c']),
        ([max, '[a]', '[Le(a, a)]', 'a']),
        ([max, '[a, b]', '[Le(a, b)]', 'b']),
        ([max, '[a, b, c]', '[Le(c, b), Le(c, a)]', 'Max(a, b)']),
        ([max, '[a, b, c, d]', '[Ge(a, b), Ge(d, a), Ge(b, c)]', 'd']),
        ([max, '[a, b, c, d]', '[Ge(a, b), Le(b, c)]', 'Max(a, Max(c, d))']),
        ([max, '[a, b, c, d]', '[Ge(a, b), Le(c, b)]', 'Max(a, d)']),
        ([max, '[a, b, c, d]', '[Ge(b, a), Ge(a, b)]', 'Max(a, Max(c, d))']),
        ([min, '[a, b, c, d]', '[Ge(b, a), Ge(a, b), Le(c, b), Le(b, a)]', 'Min(c, d)']),
        ([min, '[a, b, c, d]', '[Ge(b, a), Ge(a, b), Le(c, b), Le(b, d)]', 'c']),
        ([min, '[a, b, c, d]', '[Ge(b, a + d)]', 'Min(a, Min(c, d))']),
        ([min, '[a, b, c, d]', '[Lt(b + a, d)]', 'Min(a, Min(b, c))']),
        ([max, '[a, b, c, d]', '[Lt(b + a, d)]', 'Max(c, d)']),
        ([max, '[a, b, c, d]', '[Gt(a, b + c + d)]', 'a']),
    ])
    def test_relations_w_complex_assumptions(self, op, expr, assumptions, expected):
        """
        Tests evalmin/evalmax with multiple args and assumptions"""
        a = Symbol('a', positive=True)  # noqa
        b = Symbol('b', positive=True)  # noqa
        c = Symbol('c', positive=True)  # noqa
        d = Symbol('d', positive=True)  # noqa

        eqn = eval(expr)
        assumptions = eval(assumptions)
        assert str(evalrel(op, eqn, assumptions)) == expected

    @pytest.mark.parametrize('op, expr, assumptions, expected', [
        ([min, '[a, b, c, d]', '[Ge(b, a), Ge(a, b), Le(c, b), Le(b, d)]', 'c']),
        ([min, '[a, b, c, d]', '[Ge(b, a + d)]', 'Min(a, Min(b, Min(c, d)))']),
        ([min, '[a, b, c, d]', '[Ge(c, a + d)]', 'Min(a, b)']),
        ([max, '[a, b, c, d]', '[Ge(c, a + d), Gt(b, a + d)]', 'Max(b, d)']),
        ([max, '[a, b, c, d]', '[Ge(a + d, b), Gt(b, a + d)]',
         'Max(a, Max(b, Max(c, d)))']),
        ([max, '[a, b, c, d]', '[Le(c, a + d)]', 'Max(a, Max(b, Max(c, d)))']),
        ([max, '[a, b, c, d]', '[Le(c, d), Le(a, b)]', 'Max(b, d)']),
        ([max, '[a, b, c, d]', '[Le(c, d), Le(d, c)]', 'Max(a, Max(b, c))']),
        ([min, '[a, b, c, d]', '[Le(c, d).negated, Le(a, b).negated]', 'Min(b, d)']),
        ([min, '[a, b, c, d]', '[Le(c, d).negated, Le(a, b).negated]', 'Min(b, d)']),
        ([min, '[a, b, c, d]', '[Gt(c, d).negated, Ge(a, b).negated]', 'Min(a, c)']),
        ([min, '[a, b, c, d]', '[Gt(c, d).reversed, Ge(a, b).reversed]', 'Min(b, d)']),
        ([min, '[a, b, c, d]', '[Le(c, d).negated, Le(a, b).negated]', 'Min(b, d)']),
        ([max, '[a, b, c, d]', '[Le(c, d).negated, Le(a, b).negated]', 'Max(a, c)']),
        ([max, '[a, b, c, d]', '[Gt(c, d).negated, Ge(a, b).negated]', 'Max(b, d)']),
        ([max, '[a, b, c, d]', '[Gt(c, d).reversed, Ge(a, b).reversed]', 'Max(a, c)']),
        ([max, '[a, b, c, d]', '[Lt(c, d).reversed, Le(a, b).reversed]', 'Max(b, d)']),
        ([max, '[a, b, c, d]', '[Gt(c, d + a).negated]', 'Max(a, Max(b, Max(c, d)))']),
        ([max, '[a, b, c, d]', '[Lt(c, d + a).negated]', 'Max(b, d)']),
        ([max, '[a, b, c, d]', '[Le(c, d + a).negated]', 'Max(b, d)']),
        ([max, '[a, b, c, d]', '[Le(c + b, d + a).negated]',
          'Max(a, Max(b, Max(c, d)))']),
        ([max, '[a, b, c, d, e]', '[Gt(a, b + c + e)]',
          'Max(a, Max(b, Max(c, Max(d, e))))']),
        ([max, '[a, b, c, d, e]', '[Ge(c, a), Ge(b, a), Ge(a, c), Ge(e, c), Ge(d, e)]',
          'Max(b, d)']),
    ])
    def test_relations_w_complex_assumptions_II(self, op, expr, assumptions, expected):
        """
        Tests evalmin/evalmax with multiple args and assumptions"""
        a = Symbol('a', positive=False)  # noqa
        b = Symbol('b', positive=False)  # noqa
        c = Symbol('c', positive=True)  # noqa
        d = Symbol('d', positive=True)  # noqa
        e = Symbol('e', positive=True)  # noqa

        eqn = eval(expr)
        assumptions = eval(assumptions)
        assert str(evalrel(op, eqn, assumptions)) == expected

    @pytest.mark.parametrize('op, expr, assumptions, expected', [
        ([min, '[a, b, c, d]', '[Ge(b, a)]', 'a']),
        ([min, '[a, b, c, d]', '[Ge(b, d)]', 'Min(a, d)']),
        ([min, '[a, b, c, d]', '[Ge(c, a + d)]', 'Min(a, b)']),
        ([max, '[a, b, c, d, e]', 'None', 'Max(e, d)']),
    ])
    def test_assumptions(self, op, expr, assumptions, expected):
        """
        Tests evalmin/evalmax with multiple args and assumptions"""
        a = Symbol('a', positive=False)
        b = Symbol('b', positive=False)
        c = Symbol('c', positive=True)
        d = Symbol('d', positive=True)
        e = Symbol('e', positive=True)

        c = a + 9  # noqa
        d = b + 10  # noqa
        e = c + 1  # noqa
        eqn = eval(expr)
        assumptions = eval(assumptions)
        expected = eval(expected)
        assert evalrel(op, eqn, assumptions) == expected


def test_issue_2577a():
    u = TimeFunction(name='u', grid=Grid((2,)))
    x = u.grid.dimensions[0]
    expr = Mul(-1, -1., x, u)
    assert expr.args == (x, u)
    eq = Eq(u.forward, expr)
    op = Operator(eq)

    assert '--' not in str(op.ccode)


def test_issue_2577b():
    class SD0(SubDomain):
        name = 'sd0'

        def define(self, dimensions):
            x, = dimensions
            return {x: ('middle', 1, 1)}

    grid = Grid(shape=(11,))

    sd0 = SD0(grid=grid)

    u = Function(name='u', grid=grid, space_order=2)

    eq_u = Eq(u, -(u*u).dxc, subdomain=sd0)

    op = Operator(eq_u)
    assert '--' not in str(op.ccode)


def test_print_div():
    a = SizeOf(np.int32)
    b = SizeOf(np.int64)
    cstr = ccode(a / b)
    assert cstr == 'sizeof(int)/sizeof(long)'


def test_sizeof():
    sizeof_ctype = SizeOf(c_uint64)
    str_pointer0 = SizeOf('float', stars='*')
    str_pointer1 = SizeOf('float', '*')
    str_simple = SizeOf('int')
    complex_size = SizeOf(np.complex64)

    assert sizeof_ctype.arguments == (ReservedWord('unsigned long'), ReservedWord(''))
    assert str_pointer0.arguments == (ReservedWord('float'), ReservedWord('*'))
    assert complex_size.arguments == (ReservedWord('c_complex'), ReservedWord(''))

    # Printing
    assert ccode(sizeof_ctype) == 'sizeof(unsigned long)'
    assert ccode(str_pointer0) == ccode(str_pointer1) == 'sizeof(float*)'
    assert ccode(str_simple) == 'sizeof(int)'
    assert str(complex_size) == 'sizeof(c_complex)'
    assert ccode(complex_size) == 'sizeof(float _Complex)'

    # Reconstruction
    assert ccode(str_pointer0.func(*str_pointer0.args)) == 'sizeof(float*)'
    assert ccode(str_pointer0.func('int', stars='**')) == 'sizeof(int**)'
    assert ccode(complex_size.func(*complex_size.args)) == 'sizeof(float _Complex)'


def test_customdtype_complex():
    """
    Test that `CustomDtype` doesn't brak is_imag
    """
    grid = Grid(shape=(4, 4))

    f = Function(name='f', grid=grid, dtype=CustomDtype('notnumpy'))

    assert not f.is_imaginary
    assert f.is_real


class TestComplexParts:
    def setup_basic(self, dtype):
        grid = Grid(shape=(5,), extent=(4.,))
        f = Function(name='f', grid=grid, dtype=dtype)
        f.data_with_halo[:] = np.arange(7) + 1j*np.arange(7, 14)[::-1]

        f_real = Function(name='f_real', grid=grid)
        f_imag = Function(name='f_imag', grid=grid)
        return f, f_real, f_imag

    def test_devito_print(self):
        f, _, _ = self.setup_basic(np.complex64)

        assert str(Real(f)) == 'Real(f(x))'
        assert str(Imag(f)) == 'Imag(f(x))'

    def test_printing(self):
        f, f_real, f_imag = self.setup_basic(np.complex64)

        eq_re = Eq(f_real, Real(f))
        eq_im = Eq(f_imag, Imag(f))

        op = Operator([eq_re, eq_im])

        if configuration['language'] in ('CXX', 'CXXopenmp'):
            assert "f_real[x + 1] = std::real(f[x + 1])" in str(op.ccode)
            assert "f_imag[x + 1] = std::imag(f[x + 1])" in str(op.ccode)

        else:
            assert "f_real[x + 1] = crealf(f[x + 1])" in str(op.ccode)
            assert "f_imag[x + 1] = cimagf(f[x + 1])" in str(op.ccode)

    @pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
    def test_trivial(self, dtype):
        f, f_real, f_imag = self.setup_basic(dtype)

        eq_re = Eq(f_real, Real(f+1.))
        eq_im = Eq(f_imag, Imag(f+1.))

        Operator([eq_re, eq_im])()

        rcheck = np.array([2., 3., 4., 5., 6.])
        icheck = np.array([12., 11., 10., 9., 8.])
        assert np.all(np.isclose(f_real.data, rcheck))
        assert np.all(np.isclose(f_imag.data, icheck))

    @pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
    def test_trivial_imag(self, dtype):
        f, f_real, f_imag = self.setup_basic(dtype)

        eq_re = Eq(f_real, Real(f+1j))
        eq_im = Eq(f_imag, Imag(f+1j))

        Operator([eq_re, eq_im])()

        rcheck = np.array([1., 2., 3., 4., 5.])
        icheck = np.array([13., 12., 11., 10., 9.])
        assert np.all(np.isclose(f_real.data, rcheck))
        assert np.all(np.isclose(f_imag.data, icheck))

    def test_deriv(self):
        f, f_real, f_imag = self.setup_basic(np.complex64)

        eq_re = Eq(f_real, Real(f.dx))
        eq_im = Eq(f_imag, Imag(f.dx))

        Operator([eq_re, eq_im])()

        assert np.all(np.isclose(f_real.data, 1.))
        assert np.all(np.isclose(f_imag.data, -1.))

    def test_outer_deriv(self):
        f, f_real, f_imag = self.setup_basic(np.complex64)

        eq_re = Eq(f_real, Real(f).dx)
        eq_im = Eq(f_imag, Imag(f).dx)

        Operator([eq_re, eq_im])()

        assert np.all(np.isclose(f_real.data, 1.))
        assert np.all(np.isclose(f_imag.data, -1.))

    def test_mul(self):
        grid = Grid(shape=(5,))

        f = Function(name='f', grid=grid, dtype=np.complex64)
        g = Function(name='g', grid=grid)
        h = Function(name='h', grid=grid, dtype=np.complex64)
        f.data[:] = 1 + 1j
        g.data[:] = 2
        h.data[:] = 2j

        fg_re = Function(name='fg_re', grid=grid)
        fg_im = Function(name='fg_im', grid=grid)
        fh_re = Function(name='fh_re', grid=grid)
        fh_im = Function(name='fh_im', grid=grid)

        eq_fg_re = Eq(fg_re, Real(f*g))
        eq_fg_im = Eq(fg_im, Imag(f*g))
        eq_fh_re = Eq(fh_re, Real(f*h))
        eq_fh_im = Eq(fh_im, Imag(f*h))

        Operator([eq_fg_re, eq_fg_im, eq_fh_re, eq_fh_im])()

        assert np.all(np.isclose(fg_re.data, 2.))
        assert np.all(np.isclose(fg_im.data, 2.))

        assert np.all(np.isclose(fh_re.data, -2.))
        assert np.all(np.isclose(fh_im.data, 2.))

    def test_conj(self):
        grid = Grid(shape=(5,))
        f = Function(name='f', grid=grid, dtype=np.complex64)
        g = Function(name='g', grid=grid, dtype=np.complex64)

        f.data[:] = np.arange(5) + 1j*np.arange(5)[::-1]

        Operator([Eq(g, Conj(f))])()

        assert np.all(np.isclose(g.data, np.conj(f.data)))
