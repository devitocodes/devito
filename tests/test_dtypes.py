import ctypes
import pickle
from pathlib import Path

import numpy as np
import pytest
import sympy

try:
    from ..conftest import skipif
except ImportError:
    from conftest import skipif

from devito import Constant, Eq, Function, Grid, Operator, configuration, exp, log, sin
from devito.arch.compiler import CustomCompiler, GNUCompiler
from devito.exceptions import InvalidOperator
from devito.ir.cgen.printer import BasePrinter, get_printer
from devito.passes.iet.langbase import LangBB
from devito.passes.iet.languages.C import CBB, CPrinter
from devito.passes.iet.languages.CXX import CXXPrinter
from devito.passes.iet.languages.openacc import AccBB, AccPrinter
from devito.passes.iet.languages.openmp import CXXOmpBB, OmpBB
from devito.symbolics import DefFunction, sympy_dtype
from devito.symbolics.extended_dtypes import ctypes_vector_mapper
from devito.tools import dtype_to_cstr, dtypes_vector_mapper, extract_dtype, infer_dtype
from devito.types import Array, ComponentAccess, Pointer
from devito.types.basic import Basic, Scalar, Symbol
from devito.types.dense import TimeFunction
from devito.types.sparse import SparseTimeFunction

# Mappers for language-specific types and headers
_languages: dict[str, type[LangBB]] = {
    'C': CBB,
    'openmp': OmpBB,
    'CXXopenmp': CXXOmpBB,
    'openacc': AccBB
}

_printers: dict[str, type[BasePrinter]] = {
    'C': CPrinter,
    'openmp': CPrinter,
    'CXXopenmp': CXXPrinter,
    'openacc': AccPrinter
}


def _get_language(language: str, **_) -> type[LangBB]:
    """
    Gets the language building block type from parametrized kwargs.
    """
    return _languages[language]


def _get_printer(language: str, **_) -> type[BasePrinter]:
    """
    Gets the printer building block type from parametrized kwargs.
    """
    return _printers[language]


def _config_kwargs(platform: str, language: str) -> dict[str, str]:
    """
    Generates kwargs for Operator to test language-specific behavior.
    """
    return {
        'platform': platform,
        'language': language,
    }


# List of pararmetrized operator kwargs for testing language-specific behavior
_configs: list[dict[str, str]] = [
    _config_kwargs(*cfg) for cfg in [
        ('cpu64', 'C'),
        ('cpu64', 'openmp'),
        ('nvidiaX', 'openacc')
    ]
]


def kw_id(kwargs):
    # For more readable log
    return "-".join(f'{k}' for k in kwargs.values())


def test_vector_inference():
    dtype = dtypes_vector_mapper[np.float32, 2]
    v = Symbol(name='v', dtype=dtype)
    a = Symbol(name='a', dtype=np.float32)
    expr = 2*v + a

    assert extract_dtype(expr) == dtype
    assert extract_dtype(ComponentAccess(v, 0)) == np.float32
    assert sympy_dtype(expr) == np.float32
    assert infer_dtype([dtype, np.float32]) == np.float32
    assert infer_dtype([pickle.loads(pickle.dumps(dtype))], vector=True) == dtype
    assert (infer_dtype([dtype, np.float64], vector=True) ==
            dtypes_vector_mapper[np.float64, 2])
    assert infer_dtype([dtype, np.complex64], vector=True) == np.complex64

    f = Function(name='f', grid=Grid(shape=(4,)))
    for expr in (f + v, f*v, (f + v)**2):
        assert expr.dtype == extract_dtype(expr) == dtype
    assert (f + ComponentAccess(v, 0)).dtype == np.float32


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_array_components(dtype):
    grid = Grid(shape=(4,))
    x, = grid.dimensions
    vector = dtypes_vector_mapper[dtype, 2]
    array = Array(name='a', dimensions=x, dtype=vector)
    assert ComponentAccess(array[x], 0).dtype == dtype
    assert extract_dtype(ComponentAccess(array[x], 1)) == dtype


def test_pointer_stars():
    p = Pointer(name='p', dtype=ctypes.c_float, stars='*')
    q = Pointer(name='p', dtype=ctypes.c_float, stars='**')

    assert p != q


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
@pytest.mark.parametrize('kwargs', _configs, ids=kw_id)
def test_dtype_mapping(dtype: np.dtype[np.inexact], kwargs: dict[str, str],
                       expected=None) -> None:
    """
    Tests that half and complex floats' dtypes result in the correct type
    strings in generated code.
    """
    # Set up an operator
    grid = Grid(shape=(3, 3))
    x, y = grid.dimensions

    c = Constant(name='c', dtype=dtype)
    u = Function(name='u', grid=grid, dtype=dtype)
    eq = Eq(u, c * x * y)
    op = Operator(eq, **kwargs)

    # Check ctypes of the mapped parameters
    params: dict[str, Basic] = {p.name: p for p in op.parameters}
    _u, _c = params['u'], params['c']
    assert isinstance(_u.indexed._C_ctype._type_(), ctypes_vector_mapper[dtype])
    assert _c._C_ctype == expected or ctypes_vector_mapper[dtype]


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
@pytest.mark.parametrize('kwargs', _configs, ids=kw_id)
def test_cse_ctypes(dtype: np.dtype[np.inexact], kwargs: dict[str, str]) -> None:
    """
    Tests that variables introduced by CSE have the correct type strings in
    the generated code.
    """
    # Retrieve the language-specific type mapping
    printer: type[BasePrinter] = _get_printer(**kwargs)

    # Set up an operator
    grid = Grid(shape=(3, 3))
    x, y = grid.dimensions

    c = Constant(name='c', dtype=dtype)
    u = Function(name='u', grid=grid, dtype=dtype)
    # sin(c) should be CSE'd
    eq = Eq(u, x * x.spacing + y * y.spacing * sympy.sin(c))
    op = Operator(eq, **kwargs)

    # Ensure the CSE'd variable has the correct type
    assert f'{printer()._print(ctypes_vector_mapper[dtype])} r0' in str(op)


@pytest.mark.parametrize('dtype', [np.float32, np.complex64, np.complex128])
@pytest.mark.parametrize('kwargs', _configs, ids=kw_id)
def test_complex_headers(dtype: np.dtype[np.inexact], kwargs: dict[str, str]) -> None:
    _ = np.dtype
    """
    Tests that the correct complex headers are included when complex dtypes
    are present in the operator, and omitted otherwise.
    """
    # Set up an operator
    grid = Grid(shape=(3, 3))
    x, y = grid.dimensions

    c = Constant(name='c', dtype=dtype)
    u = Function(name='u', grid=grid, dtype=dtype)
    eq = Eq(u, c * x * y)
    op = Operator(eq, **kwargs)

    # Check that the complex header is included <=> complex dtypes are present
    header: str = _get_language(**kwargs).get('includes-complex')
    if np.issubdtype(dtype, np.complexfloating):
        assert header in op._includes
    else:
        assert header not in op._includes


@pytest.mark.parametrize('kwargs', _configs + [_config_kwargs('cpu64', 'CXXopenmp')],
                         ids=kw_id)
def test_complex_arith_header(kwargs: dict[str, str]) -> None:
    """
    Tests that the extra complex arithmetic definitions some languages need are
    saved in full to a language-specific header the operator includes.
    """
    langbb = _get_language(**kwargs)
    code = langbb.get('def-complex')
    if code is None:
        pytest.skip(f"`{kwargs['language']}` needs no complex arithmetic header")

    # Set up an operator
    grid = Grid(shape=(3, 3))
    x, y = grid.dimensions

    u = Function(name='u', grid=grid, dtype=np.complex64)
    op = Operator(Eq(u, x*y + 1j), **kwargs)

    hfile, = [Path(i) for i in op._includes if 'complex_arith' in i]
    assert hfile.name == f"{langbb['name'].lower()}_complex_arith.h"
    assert hfile.read_text() == str(code)


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
@pytest.mark.parametrize('kwargs', _configs, ids=kw_id)
def test_imag_unit(dtype: np.complexfloating, kwargs: dict[str, str]) -> None:
    """
    Tests that the correct literal is used for the imaginary unit.
    """
    # Determine the expected imaginary unit string
    unit_str: str
    if kwargs['platform'] == 'cpu64':
        # In C we multiply by the _Complex_I macro constant
        unit_str = '_Complex_I'
    else:
        # C++ provides imaginary literals
        unit_str = '1if' if dtype == np.complex64 else '1i'

    # Set up an operator
    s = Symbol(name='s', dtype=dtype)
    eq = Eq(s, 2.0 + 3.0j)
    op = Operator(eq, **kwargs)

    # Check that the correct imaginary unit is used
    assert unit_str in str(op)


@pytest.mark.parametrize('dtype', [np.float32, np.float64,
                                   np.complex64, np.complex128])
@pytest.mark.parametrize(['sym', 'fun'], [(exp, np.exp),
                                          (log, np.log),
                                          (sin, np.sin)])
def test_math_functions(dtype: np.dtype[np.inexact],
                        sym: sympy.Function, fun: np.ufunc) -> None:
    """
    Tests that the correct math functions are used, and their results cast
    and assigned appropriately for different float precisions and for
    complex floats/doubles.
    """
    # Get the expected function call string
    call_str = str(sym)
    if 'CXX' not in configuration['language']:
        if np.issubdtype(dtype, np.complexfloating):
            # Complex functions have a 'c' prefix
            call_str = f'c{call_str}'
        if dtype(0).real.itemsize <= 4:
            # Single precision have an 'f' suffix (half is promoted to single)
            call_str = f'{call_str}f'

    # Operator setup
    a = Symbol(name='a', dtype=dtype)
    b = Scalar(name='b', dtype=dtype)

    eq = Eq(a, sym(b))
    op = Operator(eq)

    # Ensure the generated function call has the correct form
    assert call_str in str(op)


def test_printer_registry() -> None:
    default = get_printer(CPrinter, np.float32)

    assert get_printer(CPrinter, np.float32) is default

    float64 = get_printer(CPrinter, np.float64)
    assert get_printer(CPrinter, np.float64) is float64

    float16 = get_printer(CPrinter, np.float16)
    assert get_printer(CPrinter, np.float16) is float16


@pytest.mark.parametrize('cls', [CPrinter, CXXPrinter])
@pytest.mark.parametrize('dtype,suffix', [(np.float32, 'F'), (np.float64, '')])
def test_vector_operand_precision(cls, dtype, suffix):
    printer = cls({'dtype': dtypes_vector_mapper[dtype, 2]})
    a = Symbol(name='a', dtype=dtype)
    expr = DefFunction('make_float2', [a + sympy.Float('0.1'), sympy.Float('0.2')])
    assert printer.doprint(expr) == f'make_float2(a + 1.0e-1{suffix},2.0e-1{suffix})'


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_complex_override(dtype: np.dtype[np.complexfloating]) -> None:
    """
    Tests overriding complex values in op.apply().
    """
    grid = Grid(shape=(5, 5))
    x, y = grid.dimensions

    c = Constant(name='c', dtype=dtype, value=1.0 + 0.0j)
    u = Function(name='u', grid=grid, dtype=dtype)
    eq = Eq(u, x * x.spacing + c * y * y.spacing)
    op = Operator(eq)
    op.apply(c=2.0 + 1.0j)

    # Check against numpy result
    dx, dy = grid.spacing_map.values()
    xx, yy = np.meshgrid(np.linspace(0, 4, 5, dtype=dtype),
                         np.linspace(0, 4, 5, dtype=dtype))
    expected = xx * dx + yy * dy * dtype(2.0 + 1.0j)
    assert np.allclose(u.data.T, expected)


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_complex_time_deriv(dtype: np.dtype[np.complexfloating]) -> None:
    """
    Tests taking the time derivative of a complex-valued function.
    """
    grid = Grid(shape=(5, 5))
    x, y = grid.dimensions
    t = grid.time_dim

    f = TimeFunction(name='f', grid=grid, space_order=2, dtype=dtype)
    g = Function(name='g', grid=grid, dtype=dtype)
    eqns = [Eq(f.forward, t * x * x.spacing * (1.0 + 0.0j) +
               t * y * y.spacing * (0.0 + 1.0j)),
            Eq(g, f.dt)]
    op = Operator(eqns)
    op.apply(time=10, dt=1.0)

    # Check against expected result
    dx, dy = grid.spacing_map.values()
    xx, yy = np.meshgrid(np.linspace(0, 4, 5, dtype=dtype),
                         np.linspace(0, 4, 5, dtype=dtype))
    expected = xx * dx + yy * dy * dtype(0.0 + 1.0j)
    assert np.allclose(g.data.T, expected)


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_complex_space_deriv(dtype: np.dtype[np.complexfloating]) -> None:
    """
    Tests taking the space derivative of a complex-valued function, with
    respect to the real and imaginary axes.
    """
    grid = Grid(shape=(7, 7), dtype=dtype)
    x, y = grid.dimensions

    # Operator setup
    f = Function(name='f', grid=grid, space_order=2)
    g = Function(name='g', grid=grid)
    h = Function(name='h', grid=grid)
    eqns = [Eq(f, x * x.spacing + y * y.spacing),
            Eq(g, f.dx, subdomain=grid.interior),
            Eq(h, f.dy, subdomain=grid.interior)]
    op = Operator(eqns)

    dx = 1.0 + 0.0j
    dy = 0.0 + 1.0j
    op.apply(h_x=dx, h_y=dy)

    # Check against expected result (1 within the interior)
    dfdx = g.data.T[1:-1, 1:-1]
    dfdy = h.data.T[1:-1, 1:-1]
    assert np.allclose(dfdx, np.ones((5, 5), dtype=dtype))
    assert np.allclose(dfdy, np.ones((5, 5), dtype=dtype))


@skipif(['noomp', 'device'])
@pytest.mark.parametrize('dtypeu', [np.float32, np.complex64, np.complex128])
def test_complex_reduction(dtypeu: np.dtype[np.complexfloating]) -> None:
    """
    Tests reductions over complex-valued functions.
    """
    grid = Grid((11, 11))

    u = TimeFunction(name="u", grid=grid, space_order=2, time_order=1, dtype=dtypeu)
    for dtypes in [dtypeu, dtypeu(0).real.__class__]:
        u.data.fill(0)
        s = SparseTimeFunction(name="s", grid=grid, npoint=1, nt=10, dtype=dtypes)
        if np.issubdtype(dtypes, np.complexfloating):
            s.data[:] = 1 + 2j
            expected = 8. + 16.j
        else:
            s.data[:] = 1
            expected = 8.
        s.coordinates.data[:] = [.5, .5]

        # s complex and u real should error
        if np.issubdtype(dtypeu, np.floating) and \
           np.issubdtype(dtypes, np.complexfloating):
            with pytest.raises(InvalidOperator):
                op = Operator([Eq(u.forward, u)] + s.inject(u.forward, expr=s))
            continue
        else:
            op = Operator([Eq(u.forward, u)] + s.inject(u.forward, expr=s))
        op()

        if op._options['linearize']:
            ustr = 'uL0(t1, rp_sx + posx + 2, rp_sy + posy + 2)'
        else:
            ustr = 'u[t1][rp_sx + posx + 2][rp_sy + posy + 2]'

        compiler = configuration['compiler']
        gnu = isinstance(compiler, GNUCompiler) or \
            (isinstance(compiler, CustomCompiler) and compiler._base is GNUCompiler)
        if gnu and np.issubdtype(dtypeu, np.complexfloating):
            if 'CXX' in op._language:
                rd = dtype_to_cstr(dtypeu(0).real.__class__)
                fu = f'reinterpret_cast<{rd}*>(&{ustr})'
                assert f'{fu}[0] += std::real(r0)' in str(op)
                assert f'{fu}[1] += std::imag(r0)' in str(op)
            else:
                ext = '' if dtypeu == np.complex128 else 'f'
                assert f'__real__ {ustr} += creal{ext}(r0)' in str(op)
                assert f'__imag__ {ustr} += cimag{ext}(r0)' in str(op)
        else:
            assert f'{ustr} += r0' in str(op)

        assert np.isclose(u.data[0, 5, 5], expected)
