import os
import shutil
import stat
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import pytest
from sympy.abc import a, b, c, d, e

from devito import Eq, Operator, switchenv
from devito.tools import (
    CacheInstances, DefaultFrozenDict, UnboundedMultiTuple, UnboundTuple, atomic_write,
    ctypes_to_cstr, filter_ordered, make_tempdir, memoized_meth, toposort,
    transitive_closure
)
from devito.types.basic import Symbol


@pytest.mark.parametrize('elements, expected', [
    ([[a, b, c], [c, d, e]], [a, b, c, d, e]),
    ([[e, d, c], [c, b, a]], [e, d, c, b, a]),
    ([[a, b, c], [b, d, e]], [a, b, d, c, e]),
    ([[a, b, c], [d, b, c]], [a, d, b, c]),
    ([[a, b, c], [c, d, b]], None),
])
def test_toposort(elements, expected):
    try:
        ordering = toposort(elements)
        assert ordering == expected
    except ValueError:
        assert expected is None


def test_sorting():
    key = lambda x: x

    # Need predictable random sequence or test will
    # have inconsistent behaviour results between tests.
    np.random.seed(0)
    array = np.random.randint(-1000, 1000, 10000)

    t0 = time.time()
    for _ in range(100):
        sort_key = filter_ordered(array, key=key)
    t1 = time.time()
    for _ in range(100):
        sort_nokey = filter_ordered(array)
    t2 = time.time()

    assert t2 - t1 < 0.8 * (t1 - t0)
    assert sort_key == sort_nokey


def test_transitive_closure():
    a = Symbol('a')
    b = Symbol('b')
    c = Symbol('c')
    d = Symbol('d')
    e = Symbol('e')
    f = Symbol('f')

    mapper = {a: b, b: c, c: d, f: e}
    mapper = transitive_closure(mapper)
    assert mapper == {a: d, b: d, c: d, f: e}


def test_memoized_meth():

    class Obj:

        def __init__(self):
            self.calls = 0

        @memoized_meth
        def f(self, x=None):
            self.calls += 1
            return x

    obj = Obj()

    assert obj.f(1) == 1
    assert obj.f(1) == 1
    assert obj.calls == 1

    assert obj.f(x=2) == 2
    assert obj.f(x=2) == 2
    assert obj.calls == 2

    assert obj.f([3]) == [3]
    assert obj.f([3]) == [3]
    assert obj.calls == 4


def test_default_frozen_dict():
    mapper = DefaultFrozenDict({'a': 'b'}, default='c')

    assert mapper['a'] == 'b'
    assert mapper['d'] == 'c'
    assert mapper.get('d') is None
    assert mapper.get('d', 'e') == 'e'

    copied = mapper.copy(c='d')
    assert copied['c'] == 'd'
    assert copied['e'] == 'c'


def test_default_frozen_dict_factory():
    mapper = DefaultFrozenDict(default=lambda: [])

    v0 = mapper[a]
    v1 = mapper[b]

    assert v0 == []
    assert v1 == []
    assert v0 is not v1


def test_loops_in_transitive_closure():
    a = Symbol('a')
    b = Symbol('b')
    c = Symbol('c')
    d = Symbol('d')
    e = Symbol('e')

    mapper = {a: b, b: c, c: d, d: e, e: b}
    mapper = transitive_closure(mapper)
    assert mapper == {a: b, b: c, c: d, d: e, e: b}


@pytest.mark.parametrize('mapper, expected', [
    ([{a: b, b: a, c: d, d: e, e: c}, [a, a, c, c, c]]),
    ([{a: b, b: c, c: b, d: e, e: d}, [b, b, b, d, d]]),
    ([{a: c, b: a, c: a, d: e, e: d}, [a, a, a, d, d]]),
    ([{c: a, b: a, a: c, e: c, d: e}, [a, a, a, c, c]]),
    ([{a: b, b: c, c: d, d: e, e: b}, [b, b, b, b, b]]),
])
def test_sympy_subs_symmetric(mapper, expected):
    a = Symbol('a')
    b = Symbol('b')
    c = Symbol('c')
    d = Symbol('d')
    e = Symbol('e')

    input = [a, b, c, d, e]
    input = [i.subs(mapper) for i in input]
    assert input == expected


@pytest.mark.parametrize('dtype, expected', [
    (np.float32, 'float'),
    (np.float64, 'double'),
    (np.int32, 'int'),
    (np.int64, 'long'),
    (np.uint64, 'unsigned long'),
    (np.int8, 'char'),
    (np.uint8, 'unsigned char'),
])
def test_ctypes_to_cstr(dtype, expected):
    a = Symbol(name='a', dtype=dtype)
    assert ctypes_to_cstr(a._C_ctype) == expected


def test_unbounded_multi_tuple():
    ub = UnboundedMultiTuple([1, 2], [3, 4])
    with pytest.raises(StopIteration):
        ub.next()

    with pytest.raises(StopIteration):
        assert ub.curitem()

    ub.iter()
    assert ub.curitem() == (1, 2)
    assert ub.next() == 1
    assert ub.next() == 2

    with pytest.raises(StopIteration):
        ub.next()

    ub.iter()
    assert ub.next() == 3
    assert ub.next() == 4

    with pytest.raises(StopIteration):
        ub.next()

    ub.iter()
    assert ub.next() == 3

    assert ub.nextitem() == (3, 4)


def test_unbound_tuple():
    # Make sure we don't drop needed None for 2.5d
    ub = UnboundTuple(None, None)
    assert len(ub) == 2
    assert ub[10] is None

    ub = UnboundTuple(1, 2, 3)
    assert len(ub) == 3
    assert ub[10] == 3
    assert ub[1:4] == (2, 3, 3)
    assert ub.next() == 1
    assert ub.next() == 2
    ub.iter()
    assert ub.next() == 1


class TestCacheInstances:

    def test_caching(self):
        """
        Tests basic functionality of cached instances.
        """
        class Object(CacheInstances):
            def __init__(self, value: int):
                self.value = value

        obj1 = Object(1)
        obj2 = Object(1)
        obj3 = Object(2)

        assert obj1 is obj2
        assert obj1 is not obj3

    def test_cache_size(self):
        """
        Tests specifying the size of the instance cache.
        """
        class Object(CacheInstances):
            _instance_cache_size = 2

            def __init__(self, value: int):
                self.value = value

        obj1 = Object(1)
        obj2 = Object(2)
        obj3 = Object(3)
        obj4 = Object(1)
        obj5 = Object(3)

        # obj1 should have been evicted before obj4 was created
        assert obj1 is not obj4
        assert obj1 is not obj2
        assert obj3 is obj5

        hits, _, _, cursize = Object._instance_cache.cache_info()
        assert hits == 1  # obj5 hit the cache
        assert cursize == 2

    def test_cleared_after_build(self):
        """
        Tests that instance caches are cleared after building an Operator.
        """
        class Object(CacheInstances):
            def __init__(self, value: int):
                self.value = value

        obj1 = Object(1)
        cache_size = Object._instance_cache.cache_info()[-1]
        assert cache_size == 1

        x = Symbol('x')
        Operator(Eq(x, obj1.value))

        # Cache should be cleared after Operator construction
        cache_size = Object._instance_cache.cache_info()[-1]
        assert cache_size == 0

    def test_uncached_subclass_bypasses_parent_preprocess(self):
        """
        Tests that an uncached subclass does not inherit its parent's
        preprocessing contract.
        """
        class Parent(CacheInstances):
            @classmethod
            def _preprocess_args(cls, value):
                return (value + 1,), {}

            def __init__(self, value: int):
                self.value = value

        class Child(Parent):
            _instance_cache_size = 0

            def __init__(self, left: int, right: int):
                self.value = (left, right)

        obj0 = Child(1, 2)
        obj1 = Child(1, 2)

        assert obj0.value == (1, 2)
        assert obj0 is not obj1


def test_switchenv():
    # Save previous environment
    previous_environ = dict(os.environ)

    # Check a temporary variable is set inside the context manager
    with switchenv({'TEST_VAR': 'foo'}):
        assert os.environ['TEST_VAR'] == 'foo'

    # Check a temporary variable is unset inside the context manager
    assert os.environ.get('TEST_VAR') is None

    # Check an existing variable can be temporarily unset inside the context manager
    with switchenv({'TEST_VAR_UNSET': 'foo'}):
        with switchenv({'TEST_VAR_UNSET': None}):
            assert os.environ.get('TEST_VAR_UNSET') is None
        assert os.environ['TEST_VAR_UNSET'] == 'foo'

    # Make sure the switchenv does not persist to verify switchenv works as intended
    assert dict(os.environ) == previous_environ


def test_switchenv_reuse():
    # Save previous environment
    previous_environ = dict(os.environ)

    try:
        # A switchenv is constructed once, when the decorator is applied, and then
        # reused on every call of the decorated function
        @switchenv({'TEST_VAR': 'foo'})
        def foo():
            return os.environ['TEST_VAR']

        # Set after the decorator has been applied, so it is not visible to an
        # environment snapshot taken at construction time
        os.environ['TEST_VAR_LATE'] = 'bar'

        assert foo() == 'foo'
        assert os.environ.get('TEST_VAR') is None
        assert os.environ['TEST_VAR_LATE'] == 'bar'

        # Same story for a switchenv reused as a context manager
        cm = switchenv({'TEST_VAR': 'foo'})
        os.environ['TEST_VAR_LATER'] = 'baz'
        with cm:
            assert os.environ['TEST_VAR'] == 'foo'
        assert os.environ['TEST_VAR_LATER'] == 'baz'
    finally:
        os.environ.clear()
        os.environ.update(previous_environ)


def test_atomic_write(tmp_path):
    path = tmp_path.joinpath('data.txt')

    assert atomic_write(path, 'foo') == path
    assert path.read_text() == 'foo'

    # A failed write leaves the previous file untouched and no temporary file behind
    with pytest.raises(TypeError):
        atomic_write(path, 1)
    assert path.read_text() == 'foo'
    assert list(tmp_path.iterdir()) == [path]

    assert atomic_write(path, 'bar') == path
    assert path.read_text() == 'bar'


def test_atomic_write_exclusive(tmp_path):
    target = tmp_path/'nested'/'file'
    assert atomic_write(target, b'first', mode='wb', overwrite=False) == target
    assert atomic_write(str(target), b'second', mode='wb', overwrite=False) == target
    assert target.read_bytes() == b'first'
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize('operation', ['fsync', 'link'])
def test_atomic_write_failure(tmp_path, monkeypatch, operation):
    def fail(*args):
        raise OSError('Publication failed')

    monkeypatch.setattr(os, operation, fail)
    with pytest.raises(OSError, match='Publication failed'):
        atomic_write(tmp_path/'file', b'contents', mode='wb', overwrite=False)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def prefix():
    """
    A unique prefix for `make_tempdir`, so that the tests can use the actual
    OS temporary directory without clashing with anything else in there.
    """
    prefix = f'test-{uuid.uuid4().hex}'
    yield prefix
    for path in Path(tempfile.gettempdir()).glob(f'devito-{prefix}-*'):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def test_make_tempdir(prefix):
    tmpdir = make_tempdir(prefix)

    # Created private, with a deterministic name, and reused if already there
    assert tmpdir.name == f'devito-{prefix}-uid{os.getuid()}'
    assert stat.S_IMODE(tmpdir.lstat().st_mode) == 0o700
    assert make_tempdir(prefix) == tmpdir


@pytest.mark.parametrize('plant', ['writable', 'symlink', 'file'])
def test_make_tempdir_untrusted(tmp_path, prefix, plant):
    """
    The directory name is predictable, so whatever another user may have
    planted under that name must not be used.
    """
    target = Path(tempfile.gettempdir())/f'devito-{prefix}-uid{os.getuid()}'

    if plant == 'writable':
        target.mkdir()
        target.chmod(0o777)
    elif plant == 'symlink':
        target.symlink_to(tmp_path, target_is_directory=True)
    else:
        target.touch()

    # A fresh private directory is used instead
    tmpdir = make_tempdir(prefix)
    assert tmpdir not in (target, tmp_path)
    assert tmpdir.is_dir() and not tmpdir.is_symlink()
    assert stat.S_IMODE(tmpdir.lstat().st_mode) == 0o700
    assert not list(tmp_path.iterdir())

    # Reused for the lifetime of the process
    assert make_tempdir(prefix) == tmpdir
