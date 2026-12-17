from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, update_wrapper, wraps
from types import MethodType

from devito.tools import timed_pass

__all__ = ['Pass', 'step']


def _pass_name(func):
    if isinstance(func, timed_pass):
        if func.name:
            return func.name
        func = func.func
    return getattr(func, '__name__', None)


class Pass(ABC):

    """
    Common base for observable compiler passes and their steps.

    Use a decorator such as `@cluster_pass` or `@iet_pass` for traversal.
    Mark an individual helper called within that pass with `@step`.
    A step adds no timing entry of its own.
    See :meth:`observe` for an example of tracking a pass during compilation.
    """

    _observers = ContextVar('pass_observers', default=None)

    def __new__(cls, func=None, *args, **kwargs):
        if func is None:
            return partial(cls, **kwargs)
        return super().__new__(cls)

    def __init__(self, func, *, name=None):
        if isinstance(func, Pass):
            raise TypeError("Cannot stack pass decorators on the same function")
        update_wrapper(self, func, updated=())
        self.func = func
        self.name = name or _pass_name(func)

    def __get__(self, obj, objtype=None):
        return self if obj is None else MethodType(self, obj)

    @abstractmethod
    def __call__(self, *args, **kwargs):
        """Apply the transformation, resolving `self.callback` once per traversal."""

    @classmethod
    @contextmanager
    def observe(cls, callbacks):
        """
        Observe passes and steps within the current context, keyed by name.

        Each value is a pair of optional callbacks. `pre(*args, **kwargs)`
        can snapshot mutable inputs. After a successful call, the observer
        receives `post(result, snapshot, *args, **kwargs)`. The snapshot
        defaults to None. Inputs and results are borrowed, read-only objects.

        Inner registrations shadow the corresponding outer ones until exit.
        If a pass raises, its post callback is skipped.

        Examples
        --------
        Count the equations in each Cluster before and after common
        subexpression elimination (CSE). Here CSE introduces one temporary
        for the shared expression `u**2`.

        >>> from devito import Eq, Function, Grid, Operator, cos, sin
        >>> from devito.passes import Pass
        >>> def pre(cluster, *args, **kwargs):
        ...     return len(cluster.exprs)
        >>> def post(result, before, cluster, *args, **kwargs):
        ...     print(f'{before} -> {len(result.exprs)}')
        >>> u = Function(name='u', grid=Grid(shape=(8,)))
        >>> with Pass.observe({'cse': (pre, post)}):
        ...     op = Operator(Eq(u, sin(u**2) + cos(u**2)), opt='cse')
        1 -> 2
        """
        previous = cls._observers.get() or {}
        token = cls._observers.set({**previous, **callbacks})
        try:
            yield
        finally:
            cls._observers.reset(token)

    @property
    def callback(self):
        return self.bind(self.func, self.name)

    @classmethod
    def bind(cls, func, name=None):
        """Resolve observers once for a dynamically selected transformation."""
        callbacks = cls._observers.get()
        if not callbacks or isinstance(func, Pass):
            return func

        hooks = callbacks.get(name or _pass_name(func))
        if hooks is None:
            return func
        pre, post = hooks

        @wraps(func)
        def observed(*args, **kwargs):
            state = pre(*args, **kwargs) if pre is not None else None
            result = func(*args, **kwargs)
            if post is not None:
                post(result, state, *args, **kwargs)
            return result

        return observed


class step(Pass):

    """
    Observe one invocation of a helper within a compiler pass.

    The caller controls traversal and timing. For example, a pass can call
    a step once per group of Clusters and observe each result separately.
    """

    def __call__(self, *args, **kwargs):
        return self.callback(*args, **kwargs)
