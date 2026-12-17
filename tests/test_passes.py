from concurrent.futures import ThreadPoolExecutor

import pytest

from devito.ir import cluster_pass
from devito.passes import Pass, iet_pass, iet_visit, step
from devito.tools import timed_pass, timed_region


def test_observe_pass():
    calls = []

    @step
    def append(items, *, value):
        items.append(value)
        return len(items)

    def pre(items, *, value):
        return tuple(items)

    def post(result, before, items, *, value):
        calls.append((result, before, tuple(items), value))
        return 999

    items = []
    with Pass.observe({'append': (pre, post)}):
        assert append(items, value=1) == 1
        assert append(items, value=2) == 2

    assert append(items, value=3) == 3
    assert calls == [(1, (), (1,), 1), (2, (1,), (1, 2), 2)]


def test_observer_scope():
    calls = []

    @step(name='change')
    def run(i):
        if i < 0:
            raise ValueError
        return i

    def before(i):
        calls.append(('before', i))

    def after(result, state, i):
        assert state is None
        calls.append(('after', i))

    with Pass.observe({'change': (before, None)}):
        with pytest.raises(ValueError), Pass.observe({'change': (None, after)}):
            run(1)
            run(-1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(run, 2).result() == 2
        run(3)
    run(4)
    assert calls == [('after', 1), ('before', 3)]


def test_nested_step():
    calls = []

    @step
    def increment(value):
        return value + 1

    @cluster_pass(mode='all')
    def transform(c):
        return increment(c)

    def before(c):
        calls.append(('before', c))

    def after(result, state, c):
        calls.append(('after', result))

    observers = {'transform': (before, after), 'increment': (calls.append, None)}
    with timed_region('build') as region, Pass.observe(observers):
        assert transform([1, 2]) == [2, 3]

    assert calls == [('before', 1), 1, ('after', 2), ('before', 2), 2, ('after', 3)]
    assert set(region.timings['transform']) == {'total'}


def test_stacked_decorators():
    @cluster_pass
    def transform(c):
        return c

    with pytest.raises(TypeError, match='Cannot stack'):
        step(transform)


def test_dynamic_pass():
    calls = []

    @timed_pass(name='transform')
    def callback(value):
        return value + 1

    assert Pass.bind(callback) is callback
    with timed_region('dispatch'), Pass.observe({'transform': (calls.append, None)}):
        assert Pass.bind(callback)(3) == 4
    assert calls == [3]


def test_cluster_pass():
    calls = []

    @cluster_pass(mode='all', name='expand')
    def duplicate(c):
        return [c, c]

    def post(result, state, c):
        calls.append((c, result))

    with Pass.observe({'expand': (None, post)}):
        assert duplicate([1, 2]) == [1, 1, 2, 2]
    assert calls == [(1, [1, 1]), (2, [2, 2])]


def test_iet_pass():
    calls = []

    class Graph:
        def apply(self, func, **kwargs):
            self.iet, _ = func(1, **kwargs)

        def visit(self, func, **kwargs):
            return func(self.iet, **kwargs)

    class Visitor:
        @iet_pass
        def change(self, iet, **kwargs):
            return iet + 1, {}

        @iet_visit
        def read(self, iet):
            return iet

    def post(result, state, owner, iet, **kwargs):
        assert owner is visitor
        calls.append((iet, result))

    graph = Graph()
    visitor = Visitor()
    with Pass.observe({'change': (None, post), 'read': (None, post)}):
        visitor.change(graph, options={'change': False})
        visitor.change(graph)
        assert visitor.read(graph) == 2
    assert calls == [(1, (2, {})), (2, 2)]
