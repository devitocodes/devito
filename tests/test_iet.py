from ctypes import POINTER, c_void_p

import cgen
import numpy as np
import pytest
import sympy

from devito import (  # noqa
    Dimension, Eq, Function, Grid, Operator, SubDimension, TimeFunction, switchconfig
)
from devito.data import FULL
from devito.ir import IMask, SymbolRegistry
from devito.ir.iet import (
    Call, Callable, CGen, Conditional, Definition, Dereference, DeviceCall,
    DeviceFunction, DummyExpr, ElementalFunction, EntryFunction, FindApplications,
    FindNodes, FindSymbols, Iteration, KernelLaunch, Lambda, List, Switch, Transformer,
    Uxreplace, filter_iterations, make_callable, make_efunc, retrieve_iteration_tree
)
from devito.ir.iet.visitors import sorted_efuncs
from devito.ir.support import GuardExpr
from devito.passes.iet.engine import Graph, reuse_efuncs
from devito.passes.iet.languages.C import CDataManager
from devito.passes.iet.misc import abridge_dim_names
from devito.passes.iet.parpragma import PragmaTransfer
from devito.symbolics import (
    FLOAT, Byref, Class, FieldFromComposite, IndexedPointer, InlineIf, ListInitializer,
    Macro, SizeOf, String
)
from devito.symbolics.extended_dtypes import c_complex
from devito.tools import CustomDtype, as_tuple, dtype_to_ctype
from devito.types import (
    Array, Bundle, CustomDimension, LocalObject, Object, Pointer, Symbol, Temp
)
from devito.types.misc import FunctionMap


def test_guard_expr_parameters():
    y = Dimension(name='y')
    thickness = Symbol(name='thickness')
    flag = GuardExpr('is_writer', initvalue=y >= y.symbolic_min + thickness)
    body = Iteration(Conditional(flag, List()), y, (y.symbolic_min, y.symbolic_max, 1))

    efunc = make_efunc('compute', body)
    assert set(efunc.parameters) == {y.symbolic_min, y.symbolic_max, thickness}
    assert FindApplications(GuardExpr).visit(efunc) == {flag}
    assert FindApplications(GuardExpr).visit(Conditional(True, body)) == {flag}

    # The predicate becomes explicit at lowering; no high-level flag remains
    symbol = Symbol(name=flag.name, dtype=flag.dtype)
    lowered = Uxreplace({flag: symbol}).visit(body)
    lowered = List(body=(DummyExpr(symbol, flag.initvalue), lowered))
    assert not FindApplications(GuardExpr).visit(lowered)


@pytest.fixture
def grid():
    return Grid((3, 3, 3))


@pytest.fixture
def fc(grid):
    return Array(name='fc', dimensions=(grid.dimensions[0], grid.dimensions[1]),
                 shape=(3, 5)).indexed


def test_conditional(fc, grid):
    x, y, _ = grid.dimensions
    then_body = DummyExpr(fc[x, y], fc[x, y] + 1)
    else_body = DummyExpr(fc[x, y], fc[x, y] + 2)
    conditional = Conditional(x < 3, then_body, else_body)
    assert str(conditional) == """\
if (x < 3)
{
  fc[x][y] = fc[x][y] + 1;
}
else
{
  fc[x][y] = fc[x][y] + 2;
}"""


@pytest.mark.parametrize("exprs,nfuncs,ntimeiters,nests", [
    (('Eq(v[t+1,x,y], v[t,x,y] + 1)',), (1,), (2,), ('xy',)),
    (('Eq(v[t,x,y], v[t,x-1,y] + 1)', 'Eq(v[t,x,y], v[t,x+1,y] + u[x,y])'),
     (1, 2), (1, 1), ('xy', 'xy'))
])
@switchconfig(language='C')
def test_make_efuncs(exprs, nfuncs, ntimeiters, nests):
    """Test construction of ElementalFunctions."""
    exprs = list(as_tuple(exprs))

    grid = Grid(shape=(10, 10))
    t = grid.stepping_dim  # noqa
    x, y = grid.dimensions  # noqa

    u = Function(name='u', grid=grid)  # noqa
    v = TimeFunction(name='v', grid=grid)  # noqa

    # List comprehension would need explicit locals/globals mappings to eval
    for i, e in enumerate(list(exprs)):
        exprs[i] = eval(e)

    op = Operator(exprs)

    # We create one ElementalFunction for each Iteration nest over space dimensions
    efuncs = []
    for n, tree in enumerate(retrieve_iteration_tree(op)):
        root = filter_iterations(tree, key=lambda i: i.dim.is_Space)[0]
        efuncs.append(make_efunc(f'f{n}', root))

    assert len(efuncs) == len(nfuncs) == len(ntimeiters) == len(nests)

    for efunc, nf, nt, nest in zip(efuncs, nfuncs, ntimeiters, nests, strict=True):
        # Check the `efunc` parameters
        assert all(i in efunc.parameters for i in (x.symbolic_min, x.symbolic_max))
        assert all(i in efunc.parameters for i in (y.symbolic_min, y.symbolic_max))
        functions = FindSymbols().visit(efunc)
        assert len(functions) == nf
        assert all(i in efunc.parameters for i in functions)
        timeiters = [i for i in FindSymbols('basics').visit(efunc)
                     if isinstance(i, Dimension) and i.is_Time]
        assert len(timeiters) == nt
        assert all(i in efunc.parameters for i in timeiters)
        assert len(efunc.parameters) == 4 + len(functions) + len(timeiters)

        # Check the loop nest structure
        trees = retrieve_iteration_tree(efunc)
        assert len(trees) == 1
        tree = trees[0]
        assert all(i.dim.name == j for i, j in zip(tree, nest, strict=True))

        assert efunc.make_call()


def test_nested_calls_cgen():
    call = Call('foo', [
        Call('bar', [])
    ])

    code = CGen().visit(call)

    assert str(code) == 'foo(bar());'


def test_uxreplace_dereference_offset():
    d = CustomDimension(name='d', symbolic_size=4)
    array = Array(name='a0', dimensions=(d,), shape=(4,), scope='shared')
    pointer = Pointer(name='sm7')
    old, new = Symbol(name='off7'), Symbol(name='off0')
    node = Dereference(array, pointer, offset=old + 32)

    replaced = Uxreplace({old: new}).visit(node)

    assert replaced.offset == new + 32
    assert replaced.pointee is array
    assert replaced.pointer is pointer


@pytest.mark.parametrize('as_range', [False, True])
def test_uxreplace_transfer_mask(as_range):
    x, y = Grid(shape=(4, 4)).dimensions
    array = Array(name='a', dimensions=(x, y), shape=(4, 4))
    renamed = array._rebuild(name='b')
    old, new = Symbol(name='slot9'), Symbol(name='slot0')
    section = (old, 1) if as_range else old
    imask = IMask(section, FULL, getters=(x, y), function=array,
                  findex=old + 1, mode='out')
    node = PragmaTransfer('#pragma acc update self(%s%s)', array, imask=imask)

    replaced = Uxreplace({old: new, array: renamed}).visit(node)

    assert isinstance(replaced.imask, IMask)
    assert replaced.imask[x] == ((new, 1) if as_range else new)
    assert replaced.imask[y] is FULL
    assert replaced.function is replaced.imask.function is renamed
    assert replaced.imask.findex == new + 1
    assert replaced.imask.mode == 'out'


@pytest.mark.parametrize('mode,expected', [
    ('basics', '["x"]'),
    ('symbolics', '["f"]')
])
def test_find_symbols_nested(mode, expected):
    grid = Grid(shape=(4, 4, 4))
    call = Call('foo', [
        Call('bar', [
            Symbol(name='x'),
            Call('baz', [Function(name='f', grid=grid)])
        ])
    ])

    found = FindSymbols(mode).visit(call)

    assert [f.name for f in found] == eval(expected)


def test_find_symbols_natural_numbering():
    temporaries = [Temp(name=f'r{i}') for i in range(12)]
    call = Call('foo', temporaries[::-1])

    found = FindSymbols('basics').visit(call)

    assert [i.name for i in found] == [i.name for i in temporaries]


def test_list_denesting():
    l0 = List(header=cgen.Line('a'), body=List(header=cgen.Line('b')))
    l1 = l0._rebuild(body=List(header=cgen.Line('c')))
    assert len(l0.body) == 0
    assert len(l1.body) == 0
    assert str(l1) == "a\nb\nc"

    l2 = l1._rebuild(l1.body)
    assert len(l2.body) == 0
    assert str(l2) == str(l1)

    l3 = l2._rebuild(l2.body, **l2.args_frozen)
    assert len(l3.body) == 0
    assert str(l3) == str(l2)


def test_lambda():
    grid = Grid(shape=(4, 4, 4))
    x, y, z = grid.dimensions

    u = Function(name='u', grid=grid)

    e0 = DummyExpr(u.indexed, 1)
    e1 = DummyExpr(u.indexed, 2)

    body = List(body=[e0, e1])
    lam = Lambda(body, ['='], [u.indexed], attributes=['my_attr'])

    assert str(lam) == """\
[=](float *restrict u) [[my_attr]]
{
  u = 1;
  u = 2;
}"""


def test_make_cpp_parfor():
    """
    Test construction of a C++ parallel for. This excites the IET construction
    machinery in several ways, in particular by using Lambda nodes (to generate
    C++ lambda functions) and nested Calls.
    """

    class STDVectorThreads(LocalObject):

        dtype = type('std::vector<std::thread>', (c_void_p,), {})

        def __init__(self):
            super().__init__('threads')

    class STDThread(LocalObject):

        dtype = type('std::thread&', (c_void_p,), {})

    class FunctionType(LocalObject):

        dtype = type('FuncType&&', (c_void_p,), {})

    # Basic symbols
    nthreads = Symbol(name='nthreads', is_const=True)
    threshold = Symbol(name='threshold', is_const=True)
    last = Symbol(name='last', is_const=True)
    first = Symbol(name='first', is_const=True)
    portion = Symbol(name='portion', is_const=True)

    # Composite symbols
    threads = STDVectorThreads()

    # Iteration helper symbols
    begin = Symbol(name='begin')
    l = Symbol(name='l')
    end = Symbol(name='end')

    # Functions
    stdmax = sympy.Function('std::max')

    # Construct the parallel-for body
    func = FunctionType('func')
    i = Dimension(name='i')
    threadobj = Call('std::thread', Lambda(
        Iteration(Call(func.name, i), i, (begin, end-1, 1)),
        ['=', Byref(func.name)],
    ))
    threadpush = Call(FieldFromComposite('push_back', threads), threadobj)
    it = Dimension(name='it')
    iteration = Iteration([
        DummyExpr(begin, it, init=True),
        DummyExpr(l, it + portion, init=True),
        DummyExpr(end, InlineIf(l > last, last, l), init=True),
        threadpush
    ], it, (first, last, portion))
    thread = STDThread('x')
    waitcall = Call('std::for_each', [
        Call(FieldFromComposite('begin', threads)),
        Call(FieldFromComposite('end', threads)),
        Lambda(Call(FieldFromComposite('join', thread.name)), [], [thread])
    ])
    body = [
        DummyExpr(threshold, 1, init=True),
        DummyExpr(portion, stdmax(threshold, (last - first) / nthreads), init=True),
        Call(FieldFromComposite('reserve', threads), nthreads),
        iteration,
        waitcall
    ]

    parfor = ElementalFunction('parallel_for', body,
                               parameters=[first, last, func, nthreads])

    assert str(parfor) == """\
static \
void parallel_for(const int first, const int last, FuncType&& func, const int nthreads)
{
  const int threshold = 1;
  const int portion = std::max(threshold, (-first + last)/nthreads);
  threads.reserve(nthreads);
  for (int it = first; it <= last; it += portion)
  {
    int begin = it;
    int l = it + portion;
    int end = (l > last) ? last : l;
    threads.push_back(std::thread([=, &func]()
    {
      for (int i = begin; i <= end - 1; i += 1)
      {
        func(i);
      }
    }));
  }
  std::for_each(threads.begin(),threads.end(),[](std::thread& x)
  {
    x.join();
  });
}"""


def test_make_cuda_stream():

    class CudaStream(LocalObject):

        dtype = type('cudaStream_t', (c_void_p,), {})

        @property
        def _C_init(self):
            return Call('cudaStreamCreate', Byref(self))

        @property
        def _C_free(self):
            return Call('cudaStreamDestroy', self)

    stream = CudaStream('stream')

    iet = Call('foo', stream)
    iet = ElementalFunction('foo', iet, parameters=())
    dm = CDataManager(sregistry=None)
    iet = CDataManager.place_definitions.__wrapped__(dm, iet)[0]

    assert str(iet) == """\
static void foo()
{
  cudaStream_t stream;
  cudaStreamCreate(&stream);

  foo(stream);

  cudaStreamDestroy(stream);
}"""


def test_make_cuda_tensor_map():

    class CUTensorMap(FunctionMap):

        dtype = CustomDtype('CUtensorMap')

        @property
        def _C_init(self):
            symsizes = list(reversed(self.tensor.symbolic_shape))
            sizeof_dtype = SizeOf(self.tensor.dmap._C_typedata)

            sizes = ListInitializer(symsizes)
            strides = ListInitializer([
                np.prod(symsizes[:i])*sizeof_dtype for i in range(1, len(symsizes))
            ])

            arguments = [
                Byref(self),
                Macro('CU_TENSOR_MAP_DATA_TYPE_FLOAT32'),
                4, self.tensor.dmap, sizes, strides,
            ]
            call = Call('cuTensorMapEncodeTiled', arguments)

            return call

    grid = Grid(shape=(10, 10, 10))

    u = TimeFunction(name='u', grid=grid)

    tmap = CUTensorMap('tmap', u)

    iet = Call('foo', tmap)
    iet = ElementalFunction('foo', iet, parameters=())
    dm = CDataManager(sregistry=None)
    iet = CDataManager.place_definitions.__wrapped__(dm, iet)[0]

    assert str(iet) == """\
static void foo()
{
  CUtensorMap tmap;
  cuTensorMapEncodeTiled(&tmap,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,4,d_u,{u_vec->size[3], u_vec->size[2], u_vec->size[1], u_vec->size[0]},{sizeof(float)*u_vec->size[3], sizeof(float)*u_vec->size[2]*u_vec->size[3], sizeof(float)*u_vec->size[1]*u_vec->size[2]*u_vec->size[3]});

  foo(tmap);
}"""  # noqa


def test_cpp_local_object():
    """
    Test C++ support for LocalObjects.
    """

    class MyObject(LocalObject):
        dtype = CustomDtype('dummy')

    # Locally-scoped objects are declared in the function body
    lo0 = MyObject('obj0')

    # Globally-scoped objects must not be declared in the function body
    lo1 = MyObject('obj1', scope='global')

    # A LocalObject using both a template and a modifier
    class SpecialObject(LocalObject):
        dtype = CustomDtype('bar', template=('int', 'float'), modifier='&')

    lo2 = SpecialObject('obj2')

    # A LocalObject instantiated and subsequently assigned a value
    lo3 = MyObject('obj3', initvalue=Macro('meh'))

    # A LocalObject instantiated calling its 2-args constructor and subsequently
    # assigned a value
    lo4 = MyObject('obj4', cargs=(1, 2), initvalue=Macro('meh'))

    # A LocalObject with generic sympy exprs used as constructor args
    expr = sympy.Function('ceil')(FLOAT(Symbol(name='s'))**-1)
    lo5 = MyObject('obj5', cargs=(expr,), initvalue=Macro('meh'))

    # A LocalObject with class-level initvalue and numeric dtype
    class SpecialObject2(LocalObject):
        dtype = dtype_to_ctype(np.float32)
        default_initvalue = Macro('meh')

    lo6 = SpecialObject2('obj6')

    iet = Call('foo', [lo0, lo1, lo2, lo3, lo4, lo5, lo6])
    iet = ElementalFunction('foo', iet, parameters=())

    dm = CDataManager(sregistry=None)
    iet = CDataManager.place_definitions.__wrapped__(dm, iet)[0]

    assert 'dummy obj0;' in str(iet)
    assert 'dummy obj1;' not in str(iet)
    assert 'bar<int,float>& obj2;' in str(iet)
    assert 'dummy obj3 = meh;' in str(iet)
    assert 'dummy obj4(1,2) = meh;' in str(iet)
    assert 'dummy obj5(ceil(1.0F/(float)s)) = meh;' in str(iet)
    assert 'float obj6 = meh;' in str(iet)


def test_call_indexed():
    grid = Grid(shape=(10, 10))

    u = Function(name='u', grid=grid)

    foo = Callable('foo', DummyExpr(u, 1), 'void', parameters=[u, u.indexed])
    call = Call(foo.name, [u, u.indexed])

    assert str(call) == "foo(u_vec,u);"
    assert str(foo) == """\
void foo(struct dataobj *restrict u_vec, float *restrict u)
{
  u(x, y) = 1;
}"""


@pytest.mark.parametrize('pointer', [False, True])
def test_call_retobj_indexed(pointer):
    grid = Grid(shape=(10, 10))

    u = Function(name='u', grid=grid)
    v = Function(name='v', grid=grid)

    retobj = IndexedPointer(v.indexed, grid.dimensions) if pointer else v.indexify()
    call = Call('foo', [u], retobj=retobj)

    assert str(call) == "v[x][y] = foo(u_vec);"

    assert not call.defines
    assert set(grid.dimensions).issubset(call.expr_symbols)


def test_call_lambda_transform():
    grid = Grid(shape=(10, 10))
    x, y = grid.dimensions

    u = Function(name='u', grid=grid)

    e0 = DummyExpr(x, 1)
    e1 = DummyExpr(y, 1)

    body = List(body=[e0, e1])
    call = Call('foo', [u, Lambda(body)])

    subs = {e0: DummyExpr(x, 2), e1: DummyExpr(y, 2)}

    assert str(Transformer(subs).visit(call)) == """\
foo(u_vec,[]()
{
  x = 2;
  y = 2;
});"""


def test_null_init():
    grid = Grid(shape=(10, 10))

    u = Function(name='u', grid=grid)

    expr = DummyExpr(u.indexed, Macro('NULL'), init=True)

    assert str(expr) == "float * u = NULL;"
    assert expr.defines == (u.indexed,)


def test_templates_callable():
    grid = Grid(shape=(10, 10))
    x, y = grid.dimensions

    u = Function(name='u', grid=grid)

    foo = Callable('foo', DummyExpr(u, 1), 'void', parameters=[u],
                   templates=[x, y])

    assert str(foo) == """\
template <int x, int y>
void foo(struct dataobj *restrict u_vec)
{
  u(x, y) = 1;
}"""


@pytest.mark.parametrize('cls', [Call, DeviceCall])
def test_templates_call(cls):
    grid = Grid(shape=(10, 10))
    x, y = grid.dimensions

    u = Function(name='u', grid=grid)

    foo = cls('foo', u, templates=[Class('a'), Class('b')])

    assert str(foo) == "foo<class a, class b>(u_vec);"


def test_kernel_launch():
    grid = Grid(shape=(10, 10))

    u = Function(name='u', grid=grid)
    s = Symbol(name='s')

    class Dim3(LocalObject):
        dtype = type('dim3', (c_void_p,), {})

    kl = KernelLaunch('mykernel', Dim3('mygrid'), Dim3('myblock'),
                      arguments=(u.indexed,), templates=[s])

    assert str(kl) == 'mykernel<s><<<mygrid,myblock,0>>>(d_u);'


def test_codegen_quality0():
    grid = Grid(shape=(4, 4, 4))
    _, y, z = grid.dimensions

    a = Array(name='a', dimensions=grid.dimensions)

    expr = DummyExpr(a.indexed, 1)
    foo = Callable('foo', expr, 'void',
                   parameters=[a, y.symbolic_size, z.symbolic_size])

    # Emulate what the compiler would do
    graph = Graph(foo)

    CDataManager(sregistry=SymbolRegistry()).process(graph)

    foo1 = graph.root

    assert len(foo.parameters) == 3
    assert len(foo1.parameters) == 1
    assert foo1.parameters[0] is a


def test_const_pointer_parameter():
    class ConstPointer(Symbol):
        _C_modifier = ' const'

    p = ConstPointer(name='p', dtype=POINTER(dtype_to_ctype(np.float32)))
    foo = Callable('foo', Call('external', (p,)), 'void', parameters=(p,))

    assert 'void foo(float * const p)' in str(foo)


@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('collision', [False, True])
def test_graph_parameters(local, collision):
    x, y, a, b, c, d, p = [Symbol(name=n) for n in 'xyabcdp']
    inner = Callable('inner', Call('external', (x, y)), 'void', parameters=(x, y))
    calls = [Call('inner', (a + 1, b)),
             Call('inner', (p if collision else b, a + 2))]
    body = [DummyExpr(p, a + b, init=True), *calls] if local else calls
    middle = Callable('middle', body, 'void', parameters=(a, b))
    root = Callable('root', [Call('middle', (c + 1, d)),
                             Call('middle', (d, c + 2))],
                    'void', parameters=(c, d))
    graph = Graph(root)
    graph.efuncs.update({i.name: i for i in (middle, inner)})

    def transform(iet):
        if iet.name != 'inner':
            return iet, {}
        return iet._rebuild(body=Call('external', (x, p))), {}

    graph.apply(transform)

    assert graph.efuncs['inner'].parameters == (x, p)
    middle = graph.efuncs['middle']
    if local:
        assert middle.parameters == (a, b)
        expected = [(c + 1, d), (d, c + 2)]
    elif collision:
        assert middle.parameters == (a, p)
        expected = [(c + 1, p), (d, p)]
    else:
        assert middle.parameters == (a, b, p)
        expected = [(c + 1, d, p), (d, c + 2, p)]
    assert [i.arguments for i in FindNodes(Call).visit(middle)] == [
        (a + 1, p), (p if collision else b, p)
    ]
    assert graph.root.parameters == ((c, d) if local else (c, d, p))
    assert [i.arguments for i in FindNodes(Call).visit(graph.root)] == expected


def test_graph_argument_bindings():
    x, y, a, b, p, q = [Symbol(name=n) for n in 'xyabpq']
    inner = Callable('inner', Call('external', (x, y)), 'void', parameters=(x, y))
    calls = [Call('inner', (a, b)), Call('inner', (p, a))]
    graph = Graph(make_callable('root', calls))
    graph.efuncs[inner.name] = inner

    def transform(iet):
        if iet.name != 'inner':
            return iet, {}
        return iet._rebuild(body=Call('external', (x, p, q))), {'args': {p: x + y}}

    graph.apply(transform)

    # Only the new parameter `p` is bound to an expression. The second Call
    # already passes `p` for `x` and must keep doing so.
    assert graph.efuncs['inner'].parameters == (x, p, q)
    assert [i.arguments for i in FindNodes(Call).visit(graph.root)] == [
        (a, a + b, q), (p, p + a, q)
    ]


def test_entry_local_parameters():
    class LocalHandle(Object):
        is_LocalType = True

    handle = LocalHandle('handle', c_void_p)
    other = Object('other', c_void_p)
    helper = Callable('helper', Call('use', (handle, other)), 'void')
    graph = Graph(EntryFunction('entry', Call('helper'), 'void'))
    graph.efuncs[helper.name] = helper

    graph.apply(lambda iet: (iet, {}))

    assert graph.efuncs['helper'].parameters == (handle, other)
    assert graph.root.parameters == (other,)


@pytest.mark.parametrize('ftype', [EntryFunction, DeviceFunction])
@pytest.mark.parametrize('pointer', [False, True])
@pytest.mark.parametrize('clash', [False, True])
def test_abridge_pointer_dimensions(ftype, pointer, clash):
    x = Dimension(name='x')
    xi = SubDimension.left(name='xi', parent=x, thickness=4)
    a = Array(name='a', dimensions=(x,), shape=(16,))
    index = xi + x if clash else xi
    access = IndexedPointer(a, index) if pointer else a[index]
    loop = Iteration(DummyExpr(access, access + 1), xi,
                     (xi.symbolic_min, xi.symbolic_max, 1))
    body = Iteration(loop, x, (0, 15, 1)) if clash else loop
    foo = ftype('foo', body, 'void', parameters=(a,))

    foo = abridge_dim_names(foo)

    inner = FindNodes(Iteration).visit(foo)[-1]
    assert inner.dim.name == ('xi' if clash else 'x')
    assert inner.limits == loop.limits


@pytest.mark.parametrize('copy_symbols', [False, True])
def test_reuse_efuncs_natural_numbering(copy_symbols):

    def make_foo(name, start, copies=False):
        pointers = [Pointer(name=f'p{i}') for i in range(start, start + 3)]
        aliases = [p._rebuild() for p in pointers] if copies else pointers
        return make_callable(name, List(body=[Call('bar', pointers),
                                              Call('bar', aliases)]))

    foo0 = make_foo('foo0', 0)
    foo1 = make_foo('foo1', 9, copies=copy_symbols)

    root = make_callable('root', List(body=[
        Call(foo0.name, foo0.parameters),
        Call(foo1.name, foo1.parameters)
    ]))
    efuncs = {i.name: i for i in (root, foo0, foo1)}

    efuncs = reuse_efuncs(root, efuncs)

    assert set(efuncs) == {'root', 'foo0'}
    calls = FindNodes(Call).visit(efuncs[root.name])
    assert [i.name for i in calls] == ['foo0', 'foo0']


@pytest.mark.parametrize('shared', [False, True])
def test_reuse_efuncs_constant_arrays(shared):
    d = Dimension(name='d')
    a = Array(name='a', dimensions=d, shape=(2,), scope='constant',
              initvalue=(1, 2))
    b = a if shared else a._rebuild(name='b')
    foo0 = make_callable('foo0', Call('consume', (a,)))
    foo1 = make_callable('foo1', Call('consume', (b,)))
    root = make_callable('root', List(body=[Call('foo0'), Call('foo1')]))
    efuncs = reuse_efuncs(root, {i.name: i for i in (root, foo0, foo1)})

    assert len(efuncs) == (2 if shared else 3)
    assert FindNodes(Call).visit(efuncs['foo0'])[0].arguments == (a,)


def test_sorted_efuncs_natural_numbering():
    names = ['kernel3', 'foo0', 'kernel11', 'kernel1', 'kernel2']
    efuncs = [make_callable(name, List()) for name in names]

    assert [i.name for i in sorted_efuncs(efuncs)] == [
        'foo0', 'kernel1', 'kernel2', 'kernel3', 'kernel11'
    ]


def test_complex_array():
    grid = Grid(shape=(4, 4, 4))
    _, y, z = grid.dimensions

    a = Array(name='a', dimensions=grid.dimensions, dtype=POINTER(c_complex))

    assert str(Definition(a)) == \
        "float _Complex **restrict a_vec __attribute__ ((aligned (64)));"


def test_special_array_definition():

    class MyArray(Array):
        is_extern = True
        _data_alignment = False

    dim = CustomDimension(name='d', symbolic_size=String(''))
    a = MyArray(name='a', dimensions=dim, scope='shared', dtype=np.uint8)

    assert str(Definition(a)) == "extern  unsigned char a[];"


@pytest.mark.parametrize('left,right,expected', [
    ([0], [0], ((0, 0),)),
    ([1, 2], [3], ((1, 3), (2, 0))),
    (None, [4], ((0, 4),)),
    (None, None, None),
])
def test_bundle_initializer(left, right, expected):
    d = CustomDimension(name='d', symbolic_size=4)

    a = Array(name='a', dimensions=d, scope='stack', initvalue=left)
    b = Array(name='b', dimensions=d, scope='stack', initvalue=right)
    ab = Bundle(name='ab', components=(a, b))

    code = str(Definition(ab))
    if expected is None:
        assert ab.initvalue is None
        assert ' = ' not in code
    else:
        assert tuple(i.params for i in ab.initvalue) == expected
        initializer = ', '.join('{' + ', '.join(map(str, i)) + '}' for i in expected)
        assert code.endswith(f' = {{{initializer}}};')


def test_bundle_initializer_symbols():
    d = CustomDimension(name='d', symbolic_size=4)
    s = Symbol(name='s')

    a = Array(name='a', dimensions=d, scope='stack', initvalue=[s])
    b = Array(name='b', dimensions=d, scope='stack', initvalue=[sympy.Float(0.5)])
    ab = Bundle(name='ab', components=(a, b))

    definition = Definition(ab)
    assert definition.expr_symbols == (s,)
    assert str(definition).endswith(' = {{s, 5.0e-1F}};')


def test_bundle_initializer_multidimensional():
    x = CustomDimension(name='x', symbolic_size=2)
    y = CustomDimension(name='y', symbolic_size=2)

    a = Array(name='a', dimensions=(x, y), scope='stack', initvalue=[1, 2, 3])
    b = Array(name='b', dimensions=(x, y), scope='stack', initvalue=[4, 5])
    ab = Bundle(name='ab', components=(a, b))

    assert str(Definition(ab)).endswith(' = {{{1, 4}, {2, 5}}, {{3, 0}}};')


def test_list_inline():
    expr0 = DummyExpr(Symbol(name='a'), 1)
    expr1 = DummyExpr(Symbol(name='b'), 2)

    lst = List(body=[expr0, expr1], inline=True)
    assert str(lst) == """a = 1; b = 2;"""


def test_dereference_base_plus_off():
    ptr = Pointer(name='p', dtype=np.float32)
    off = Symbol(name='offs', dtype=np.int32)

    dim0 = CustomDimension(name='d0', symbolic_size=2)
    dim1 = CustomDimension(name='d1', symbolic_size=3)
    x = Array(name='x', dimensions=(dim0, dim1), dtype=np.float32)

    deref = Dereference(x, ptr, offset=off)

    assert str(deref) == "float (*restrict x)[3] = (float (*)[3]) (p + offs);"


def test_switch_case():
    flag = Symbol(name='flag')
    a = Symbol(name='a')

    cases = [0, 1]
    nodes = [DummyExpr(a, 1), DummyExpr(a, 2)]
    default = DummyExpr(a, 0)

    switch = Switch(flag, cases, nodes, default=default)

    assert str(switch) == """\
switch (flag)
{
  case 0: {
    a = 1;
    break;
  }
  case 1: {
    a = 2;
    break;
  }
  default: {
    a = 0;
    break;
  }
}"""
