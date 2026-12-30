import abc
from collections import OrderedDict
from contextlib import suppress
from ctypes import POINTER, c_int, c_void_p, sizeof
from functools import reduce
from itertools import product
from operator import mul

import numpy as np
from sympy import Integer, Max

from devito.data import CENTER, HALO, LEFT, NOPAD, OWNED, RIGHT
from devito.ir.equations import DummyEq, OpInc, OpMax, OpMin
from devito.ir.iet import (
    AugmentedExpression, Call, Callable, CommCallable, Conditional, ElementalCall,
    ElementalFunction, Expression, ExpressionBundle, FindNodes, Iteration, List, Prodder,
    Return, Transformer, Uxreplace, make_efunc
)
from devito.mpi import MPI
from devito.mpi.halo_scheme import HasNeighbor
from devito.symbolics import (
    Byref, CondNe, FieldFromComposite, FieldFromPointer, IndexedPointer, IntDiv, Macro,
    cast, subs_op_args
)
from devito.tools import (
    as_mapper, dtype_len, dtype_to_mpitype, flatten, frozendict, generator,
    infer_datasize, is_integer
)
from devito.types import (
    Array, Bag, BundleView, CompositeObject, CustomDimension, Dimension, Eq, LocalObject,
    Region, Symbol
)

__all__ = ['HaloExchangeBuilder', 'ReductionBuilder', 'make_nrounds', 'mpi_registry']

MPI_COMM_NULL = Macro('MPI_COMM_NULL')
MPI_PROC_NULL = Macro('MPI_PROC_NULL')


def make_nrounds(f, hse):
    """
    The rounds of halo exchanges of `f` for its halo to be up to date, as
    read at runtime from the neighborhood of the decomposition in use: more
    than one if a rank holds fewer points than the halo, as each round
    reaches a rank further. See `Distributor.narrowest`.
    """
    distributor = f.grid.distributor
    nb = distributor._obj_neighborhood
    rounds = []
    for d in f.dimensions:
        width = max(f._size_halo[d])
        if d in hse.loc_indices or d not in distributor.dimensions or width <= 0:
            continue
        # The cast types the field for the integer division
        narrowest = cast(np.int32)(FieldFromPointer(nb.narrowest_field(d), nb))
        rounds.append(1 + IntDiv(Integer(width - 1), narrowest))
    return Max(*rounds) if rounds else Integer(1)


# The number of rounds of an exchange, and their iteration
NROUNDS = Symbol(name='nrounds')
ROUND = Dimension(name='ir')


class HaloExchangeBuilder:

    """
    Build IET routines to generate MPI halo exchanges.
    """

    def __new__(cls, mpimode, generators=None, rcompile=None, sregistry=None,
                **kwargs):
        obj = object.__new__(mpi_registry[mpimode])

        obj.rcompile = rcompile
        obj.sregistry = sregistry

        # Unique name generators
        generators = generators or {}
        obj._gen_msgkey = generators.get('msg', generator())
        obj._gen_commkey = generators.get('comm', generator())
        obj._gen_compkey = generators.get('comp', generator())

        obj._regions = OrderedDict()
        obj._msgs = OrderedDict()
        obj._efuncs = []

        return obj

    def finalize(self, iet, metadata):
        """Place any entry-level lifetime operations for the built exchanges."""
        return iet, metadata

    @property
    def efuncs(self):
        return self._efuncs

    @property
    def msgs(self):
        return [i for i in self._msgs.values() if i is not None]

    @property
    def regions(self):
        return [i for i in self._regions.values() if i is not None]

    def make(self, hs):
        """
        Construct Callables and Calls implementing distributed-memory halo
        exchange for the HaloSpot ``hs``.
        """
        # Sanity check
        assert all(f.is_Function and f.grid is not None for f in hs.fmapper)

        # Pack-up Functions into Bundles. Worst case scenario, we have Bundles
        # with just one components each. This is to maximize the likelihood of
        # packed sends/recvs
        hs = self._make_bundles(hs)

        mapper = {}
        for f, hse in hs.fmapper.items():
            # Build an MPIMsg, a data structure to be propagated across the
            # various halo exchange routines
            try:
                msg = self._msgs[(f, hse)]
            except KeyError:
                key = self._gen_msgkey()
                msg = self._msgs.setdefault((f, hse), self._make_msg(f, hse, key))

            # Callables for send/recv/wait
            mapper[(f, hse)] = self._make_all(f, hse, msg)

        msgs = [self._msgs[(f, hse)] for f, hse in hs.fmapper.items()]

        # Callable for poking the asynchronous progress engine
        key = self._gen_compkey()
        poke = self._make_poke(hs, key, msgs)
        if isinstance(poke, Callable):
            self._efuncs.append(poke)

        region = self._make_region(hs, key)
        region = self._regions.setdefault(hs, region)

        # Callable for compute over the CORE region
        callpoke = self._call_poke(poke)
        compute = self._make_compute(hs, key, region, msgs, callpoke)
        if isinstance(compute, Callable):
            self._efuncs.append(compute)

        # Callable for compute over the OWNED region
        callcompute = self._call_compute(hs, compute, region, msgs)
        remainder = self._make_remainder(hs, key, callcompute, region)
        if isinstance(remainder, Callable):
            self._efuncs.append(remainder)

        # Now build up the HaloSpot body, with explicit Calls to the constructed
        # Callables
        haloupdates = []
        halowaits = []
        for f, hse in hs.fmapper.items():
            msg = self._msgs[(f, hse)]
            haloupdate, halowait = mapper[(f, hse)]
            haloupdates.append(self._call_haloupdate(haloupdate.name, f, hse, msg))
            if halowait is not None:
                halowaits.append(self._call_halowait(halowait.name, f, hse, msg))

        body = self._make_body(callcompute, remainder, haloupdates, halowaits)

        return body

    @abc.abstractmethod
    def _make_bundles(self, hs):
        """
        Create Bundles from the Functions in `hs` to minimize the total number
        of communications.
        """
        return

    @abc.abstractmethod
    def _make_region(self, hs, key):
        """
        Construct an MPIRegion describing the HaloSpot's CORE and OWNED regions.
        """
        return

    @abc.abstractmethod
    def _make_msg(self, f, hse, key):
        """
        Construct an MPIMsg, to propagate information such as buffers, sizes,
        offsets, ..., across the MPI Call stack.
        """
        return

    @abc.abstractmethod
    def _make_all(self, f, hse, msg):
        """
        Construct the Callables required to perform a halo update given a
        DiscreteFunction and a set of halo requirements.
        """
        return

    @abc.abstractmethod
    def _make_copy(self, f, hse, key, swap=False):
        """
        Construct a Callable performing a copy of:

            * an arbitrary convex region of ``f`` into a contiguous Array, OR
            * if ``swap=True``, a contiguous Array into an arbitrary convex
              region of ``f``.
        """
        return

    @abc.abstractmethod
    def _make_sendrecv(self, f, hse, key, **kwargs):
        """
        Construct a Callable performing, for a given DiscreteFunction, a halo exchange
        along given Dimension and DataSide.
        """
        return

    @abc.abstractmethod
    def _call_sendrecv(self, name, *args, **kwargs):
        """
        Construct a Call to ``sendrecv``, the Callable produced by
        :meth:`_make_sendrecv`.
        """
        return

    @abc.abstractmethod
    def _make_haloupdate(self, f, hse, key, **kwargs):
        """
        Construct a Callable performing, for a given DiscreteFunction, a halo exchange.
        """
        return

    @abc.abstractmethod
    def _call_haloupdate(self, name, f, hse, *args):
        """
        Construct a Call to ``haloupdate``, the Callable produced by
        :meth:`_make_haloupdate`.
        """
        return

    @abc.abstractmethod
    def _make_compute(self, hs, key, *args):
        """
        Construct a Callable performing computation over the CORE region, that is
        the region that does *not* require up-to-date halo values. The Callable
        body will essentially coincide with the HaloSpot body.
        """
        return

    @abc.abstractmethod
    def _call_compute(self, hs, *args):
        """
        Construct a Call to ``compute``, the Callable produced by :meth:`_make_compute`.
        """
        return

    @abc.abstractmethod
    def _make_poke(self, hs, key, msgs):
        """
        Construct a Callable poking the MPI engine for asynchronous progress (e.g.,
        by calling MPI_Test)
        """
        return

    @abc.abstractmethod
    def _call_poke(self, poke):
        """
        Construct a Call to ``poke``, the Callable produced by :meth:`_make_poke`.
        """
        return

    @abc.abstractmethod
    def _make_wait(self, f, hse, key, **kwargs):
        """
        Construct a Callable performing, for a given DiscreteFunction, a wait on
        a halo exchange along given Dimension and DataSide.
        """
        return

    @abc.abstractmethod
    def _make_halowait(self, f, hse, key, **kwargs):
        """
        Construct a Callable performing, for a given DiscreteFunction, a wait on
        a halo exchange.
        """
        return

    @abc.abstractmethod
    def _call_halowait(self, name, f, hse, *args):
        """
        Construct a Call to ``halowait``, the Callable produced by :meth:`_make_halowait`.
        """
        return

    @abc.abstractmethod
    def _make_remainder(self, hs, key, callcompute, *args):
        """
        Construct a Callable performing computation over the OWNED region, that is
        the region requiring up-to-date halo values.
        """
        return

    @abc.abstractmethod
    def _call_remainder(self, remainder):
        """
        Construct a Call to ``remainder``, the Callable produced by
        :meth:`_make_remainder`.
        """
        return

    @abc.abstractmethod
    def _make_body(self, callcompute, remainder, haloupdates, halowaits):
        """
        Chain together the `compute`, `remainder`, `haloupdate`, and `halowait`
        Calls.
        """
        return


class BasicHaloExchangeBuilder(HaloExchangeBuilder):

    """
    A HaloExchangeBuilder making use of synchronous MPI routines only.

    Generates:

        haloupdate()
        compute()
    """

    def _make_bundles(self, hs):
        halo_scheme = hs.halo_scheme

        mapper = as_mapper(halo_scheme.fmapper, lambda i: halo_scheme.fmapper[i])
        for hse, components in mapper.items():
            halo_scheme = halo_scheme.drop(components)

            # Existing Bundles are preserved
            if hse.bundle:
                if set(components) == set(hse.bundle.components):
                    halo_scheme = halo_scheme.add(hse.bundle, hse)
                else:
                    name = f'bundleview_{hse.bundle.name}'
                    bundle_view = BundleView(
                        name=name, components=components, parent=hse.bundle
                    )
                    halo_scheme = halo_scheme.add(bundle_view, hse)
                continue

            # We recast everything else as Bags for simplicity -- worst case
            # scenario all Bags only have one component.
            try:
                name = "bag_{}".format("".join(f.name for f in components))
                bag = Bag(name=name, components=components)
                halo_scheme = halo_scheme.add(bag, hse)
            except ValueError:
                for i in components:
                    name = f"bag_{i.name}"
                    bag = Bag(name=name, components=i)
                    halo_scheme = halo_scheme.add(bag, hse)

        hs = hs._rebuild(halo_scheme=halo_scheme)

        return hs

    def _make_msg(self, f, hse, key):
        return

    def _make_all(self, f, hse, msg):
        key = self._gen_commkey()

        sendrecv = self._make_sendrecv(f, hse, key, msg=msg)
        gather = self._make_copy(f, hse, key)
        wait = self._make_wait(f, hse, key, msg=msg)
        scatter = self._make_copy(f, hse, key, swap=True)
        haloupdate = self._make_haloupdate(f, hse, key, sendrecv, wait=wait, msg=msg)
        halowait = self._make_halowait(f, hse, key, wait, msg=msg)

        self._efuncs.append(haloupdate)
        if halowait is not None:
            self._efuncs.append(halowait)
        if wait is not None:
            self._efuncs.append(wait)
        if sendrecv is not None:
            self._efuncs.append(sendrecv)
        self._efuncs.extend([gather, scatter])

        return haloupdate, halowait

    def _make_copy(self, f, hse, key, swap=False):
        dims = [d.root for d in f.dimensions if d not in hse.loc_indices]
        ofs = [Symbol(name=f'o{d.root}', is_const=True) for d in f.dimensions]

        bshape = [Symbol(name=f'b{d.symbolic_size}') for d in dims]
        bdims = [
            CustomDimension(name=d.name, parent=d, symbolic_size=s)
            for d, s in zip(dims, bshape, strict=True)
        ]

        eqns = []
        eqns.extend([Eq(d.symbolic_min, 0) for d in bdims])
        eqns.extend([Eq(d.symbolic_max, d.symbolic_size - 1) for d in bdims])

        vd = CustomDimension(name='vd', symbolic_size=f.ncomp)
        buf = Array(name='buf', dimensions=[vd] + bdims, dtype=f.c0.dtype)

        mapper = dict(zip(dims, bdims, strict=True))
        findices = [
            o - h + mapper.get(d.root, 0)
            for d, o, h in zip(f.dimensions, ofs, f._size_nodomain.left, strict=True)
        ]

        if swap is False:
            swap = lambda i, j: (i, j)
            name = f'gather{key}'
        else:
            swap = lambda i, j: (j, i)
            name = f'scatter{key}'

        if isinstance(f, Bag):
            for i, c in enumerate(f.components):
                eqns.append(Eq(*swap(buf[[i] + bdims], c[findices])))
        elif isinstance(f, BundleView):
            assert f.parent is hse.bundle
            for i, c in enumerate(f.components):
                indices = [f.parent.components.index(c), *findices]
                eqns.append(Eq(*swap(buf[[i] + bdims], f.parent[indices])))
        else:
            assert f.is_Bundle
            for i in range(f.ncomp):
                eqns.append(Eq(*swap(buf[[i] + bdims], f[[i] + findices])))

        # Compile `eqns` into an IET via recursive compilation
        irs, _ = self.rcompile(eqns, options={'mpi': False})

        parameters = [buf] + bshape + list(f.handles) + ofs

        return CopyBuffer(name, irs.uiet, parameters)

    def _make_sendrecv(self, f, hse, key, **kwargs):
        comm = f.grid.distributor._obj_comm

        dims = [d.root for d in f.dimensions if d not in hse.loc_indices]
        bdims = [CustomDimension(name='vd', symbolic_size=f.ncomp)] + dims

        bufg = Array(name='bufg', dimensions=bdims, dtype=f.c0.dtype,
                     liveness='eager')
        bufs = Array(name='bufs', dimensions=bdims, dtype=f.c0.dtype,
                     liveness='eager')

        ofsg = [Symbol(name=f'og{d.root}') for d in f.dimensions]
        ofss = [Symbol(name=f'os{d.root}') for d in f.dimensions]

        fromrank = Symbol(name='fromrank')
        torank = Symbol(name='torank')

        shape = [d.symbolic_size for d in dims]

        arguments = [bufg] + shape + list(f.handles) + ofsg
        gather = Gather(f'gather{key}', arguments)
        arguments = [bufs] + shape + list(f.handles) + ofss
        scatter = Scatter(f'scatter{key}', arguments)

        # The `gather` is unnecessary if sending to MPI.PROC_NULL
        gather = Conditional(CondNe(torank, MPI_PROC_NULL), gather)
        # The `scatter` must be guarded as we must not alter the halo values along
        # the domain boundary, where the sender is actually MPI.PROC_NULL
        scatter = Conditional(CondNe(fromrank, MPI_PROC_NULL), scatter)

        count = reduce(mul, bufs.shape, 1)
        rrecv = MPIRequestObject(name='rrecv', liveness='eager')
        rsend = MPIRequestObject(name='rsend', liveness='eager')
        recv = IrecvCall([bufs, count, Macro(dtype_to_mpitype(f.dtype)),
                         fromrank, Integer(13), comm, Byref(rrecv)])
        send = IsendCall([bufg, count, Macro(dtype_to_mpitype(f.dtype)),
                         torank, Integer(13), comm, Byref(rsend)])

        waitrecv = Call('MPI_Wait', [Byref(rrecv), Macro('MPI_STATUS_IGNORE')])
        waitsend = Call('MPI_Wait', [Byref(rsend), Macro('MPI_STATUS_IGNORE')])

        iet = List(body=[recv, gather, send, waitsend, waitrecv, scatter])

        parameters = (list(f.handles) + shape + ofsg + ofss +
                      [fromrank, torank, comm])

        return SendRecv(f'sendrecv{key}', iet, parameters, bufg, bufs)

    def _call_sendrecv(self, name, *args, **kwargs):
        args = list(args[0].handles) + flatten(args[1:])
        return Call(name, args)

    def _make_haloupdate(self, f, hse, key, sendrecv, wait=None, **kwargs):
        distributor = f.grid.distributor
        nb = distributor._obj_neighborhood
        comm = distributor._obj_comm

        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        # Build a mapper `(dim, side, region) -> (size, ofs)` for `f`. `size` and
        # `ofs` are symbolic objects. This mapper tells what data values should be
        # sent (OWNED) or received (HALO) given dimension and side
        mapper = {}
        for d0, side, region in product(f.dimensions, (LEFT, RIGHT), (OWNED, HALO)):
            if d0 in fixed:
                continue
            sizes = []
            ofs = []
            for d1 in f.dimensions:
                if d1 in fixed:
                    ofs.append(fixed[d1])
                else:
                    meta = f._C_get_field(region if d0 is d1 else NOPAD, d1, side)
                    ofs.append(meta.offset)
                    sizes.append(meta.size)
            mapper[(d0, side, region)] = (sizes, ofs)

        body = []
        for d in f.dimensions:
            if d in fixed:
                continue

            name = ''.join('r' if i is d else 'c' for i in distributor.dimensions)
            rpeer = FieldFromPointer(name, nb)
            name = ''.join('l' if i is d else 'c' for i in distributor.dimensions)
            lpeer = FieldFromPointer(name, nb)

            exchange = []
            if (d, LEFT) in hse.halos:
                # Sending to left, receiving from right
                lsizes, lofs = mapper[(d, LEFT, OWNED)]
                rsizes, rofs = mapper[(d, RIGHT, HALO)]
                args = [f, lsizes, lofs, rofs, rpeer, lpeer, comm]
                exchange.append(self._call_sendrecv(sendrecv.name, *args, **kwargs))

            if (d, RIGHT) in hse.halos:
                # Sending to right, receiving from left
                rsizes, rofs = mapper[(d, RIGHT, OWNED)]
                lsizes, lofs = mapper[(d, LEFT, HALO)]
                args = [f, rsizes, rofs, lofs, lpeer, rpeer, comm]
                exchange.append(self._call_sendrecv(sendrecv.name, *args, **kwargs))

            # Repeated, each round reaching a rank further
            if exchange:
                body.append(Iteration(exchange, ROUND, NROUNDS - 1))

        iet = List(body=body)

        parameters = list(f.handles) + [comm, nb] + list(fixed.values()) + [NROUNDS]

        return HaloUpdate(f'haloupdate{key}', iet, parameters)

    def _call_haloupdate(self, name, f, hse, *args):
        comm = f.grid.distributor._obj_comm
        nb = f.grid.distributor._obj_neighborhood
        args = list(f.handles) + [comm, nb] + list(hse.loc_indices.values())
        args.append(make_nrounds(f, hse))
        return HaloUpdateCall(name, flatten(args))

    def _make_compute(self, *args):
        return

    def _make_poke(self, *args):
        return

    def _call_poke(self, *args):
        return

    def _call_compute(self, hs, *args):
        return hs.body

    def _make_halowait(self, *args, **kwargs):
        return

    def _call_halowait(self, *args, **kwargs):
        return

    def _make_remainder(self, *args):
        return

    def _call_remainder(self, *args):
        return

    def _make_body(self, callcompute, remainder, haloupdates, halowaits):
        body = []

        body.append(HaloUpdateList(body=haloupdates))
        if callcompute is not None:
            body.append(callcompute)
        body.append(HaloWaitList(body=halowaits))
        if remainder is not None:
            body.append(self._call_remainder(remainder))

        return List(body=body)


class DiagHaloExchangeBuilder(BasicHaloExchangeBuilder):

    """
    Similar to a BasicHaloExchangeBuilder, but communications to diagonal
    neighbours are performed explicitly.

    Generates:

        haloupdate()
        compute()
    """

    def _make_haloupdate(self, f, hse, key, sendrecv, wait=None, **kwargs):
        distributor = f.grid.distributor
        comm = distributor._obj_comm
        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        # Repeated, each round reaching a rank further
        body = self._make_exchanges(f, hse, sendrecv, **kwargs)
        iet = Iteration(body, ROUND, NROUNDS - 1)

        parameters = list(f.handles) + [comm, distributor._obj_neighborhood]
        parameters += list(fixed.values()) + [NROUNDS]

        return HaloUpdate(f'haloupdate{key}', iet, parameters)

    def _make_exchanges(self, f, hse, sendrecv, **kwargs):
        """The Calls to `sendrecv` of a round, one per neighbor."""
        distributor = f.grid.distributor
        nb = distributor._obj_neighborhood
        comm = distributor._obj_comm

        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        # Only retain the halos required by the Diag scheme
        # Note: `sorted` is only for deterministic code generation
        halos = sorted(i for i in hse.halos if isinstance(i.dim, tuple))

        body = []
        for dims, tosides in halos:
            mapper = OrderedDict(zip(dims, tosides, strict=True))

            sizes = [f._C_get_field(OWNED, d, s).size for d, s in mapper.items()]

            torank = FieldFromPointer(''.join(i.name[0] for i in mapper.values()), nb)
            ofsg = [fixed.get(d, f._C_get_field(OWNED, d, mapper.get(d)).offset)
                    for d in f.dimensions]

            mapper = OrderedDict(zip(dims, [i.flip() for i in tosides], strict=True))
            fromrank = FieldFromPointer(''.join(i.name[0] for i in mapper.values()), nb)
            ofss = [fixed.get(d, f._C_get_field(HALO, d, mapper.get(d)).offset)
                    for d in f.dimensions]

            kwargs['haloid'] = len(body)

            body.append(self._call_sendrecv(sendrecv.name, f, sizes, ofsg, ofss,
                                            fromrank, torank, comm, **kwargs))

        return body


class ComputeCall(ElementalCall):
    pass


class ComputeFunction(ElementalFunction):
    _Call_cls = ComputeCall


class OverlapHaloExchangeBuilder(DiagHaloExchangeBuilder):

    """
    A DiagHaloExchangeBuilder making use of asynchronous MPI routines to implement
    computation-communication overlap.

    Generates:

        haloupdate()
        compute_core()
        halowait()
        remainder()
    """

    def _make_region(self, hs, key):
        if hs.body.is_Call:
            # Preserve the region layout of an existing compute helper
            region = hs.body.region.function
            arguments, pname = region.arguments, region.pname
        else:
            arguments = hs.arguments
            # Reuse the first C type registered for each layout to share compute helpers
            mapper = frozendict({r.pfields: r.pname for r in reversed(self.regions)})
            pname = mapper.get(Region.__pfields_setup__(arguments), f'region{key}')

        omapper = hs.omapper
        regions = (omapper.core, *(r for _, r in omapper.owned))
        return MPIRegion(f'reg{key}', pname, arguments, regions)

    def _make_msg(self, f, hse, key):
        # Only retain the halos required by the Diag scheme
        halos = sorted(i for i in hse.halos if isinstance(i.dim, tuple))
        return MPIMsg(f'msg{key}', f, halos)

    def _make_sendrecv(self, f, hse, key, msg=None):
        fcast = cast(f.c0.dtype, '*')
        comm = f.grid.distributor._obj_comm

        bufg = FieldFromPointer(msg._C_field_bufg, msg)
        bufs = FieldFromPointer(msg._C_field_bufs, msg)

        ofsg = [Symbol(name=f'og{d.root}') for d in f.dimensions]

        fromrank = Symbol(name='fromrank')
        torank = Symbol(name='torank')

        sizes = [
            FieldFromPointer(f'{msg._C_field_sizes}[{i}]', msg)
            for i in range(len(f._dist_dimensions))
        ]

        arguments = [fcast(bufg)] + sizes + list(f.handles) + ofsg
        gather = Gather(f'gather{key}', arguments)
        # The `gather` is unnecessary if sending to MPI.PROC_NULL
        gather = Conditional(CondNe(torank, MPI_PROC_NULL), gather)

        count = reduce(mul, sizes, 1)*dtype_len(f.dtype)
        rrecv = Byref(FieldFromPointer(msg._C_field_rrecv, msg))
        rsend = Byref(FieldFromPointer(msg._C_field_rsend, msg))
        recv = IrecvCall([bufs, count, Macro(dtype_to_mpitype(f.dtype)),
                         fromrank, Integer(13), comm, rrecv])
        send = IsendCall([bufg, count, Macro(dtype_to_mpitype(f.dtype)),
                         torank, Integer(13), comm, rsend])

        iet = List(body=[recv, gather, send])

        parameters = list(f.handles) + ofsg + [fromrank, torank, comm, msg]

        return SendRecv(f'sendrecv{key}', iet, parameters, bufg, bufs)

    def _call_sendrecv(self, name, *args, msg=None, haloid=None):
        # Drop `sizes` as this HaloExchangeBuilder conveys them through `msg`
        # Drop `ofss` as this HaloExchangeBuilder only needs them in `wait()`,
        # to collect and scatter the result of an MPI_Irecv
        f, _, ofsg, _, fromrank, torank, comm = args
        msg = Byref(IndexedPointer(msg, haloid))
        return Call(name, list(f.handles) + ofsg + [fromrank, torank, comm, msg])

    def _make_haloupdate(self, f, hse, key, sendrecv, wait=None, msg=None):
        distributor = f.grid.distributor
        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        # All rounds but the last are completed here, the last by `halowait`
        exchanges = self._make_exchanges(f, hse, sendrecv, msg=msg)
        waits = self._make_waits(f, hse, wait, msg)
        body = [Iteration(exchanges + waits, ROUND, NROUNDS - 2), *exchanges]

        parameters = list(f.handles) + [distributor._obj_comm,
                                        distributor._obj_neighborhood]
        parameters += list(fixed.values()) + [NROUNDS, msg]

        return HaloUpdate(f'haloupdate{key}', List(body=body), parameters)

    def _call_haloupdate(self, name, f, hse, msg):
        call = super()._call_haloupdate(name, f, hse)
        call = call._rebuild(arguments=call.arguments + (msg,))
        return call

    def _make_compute(self, hs, key, region, *args):
        if hs.body.is_Call:
            return None
        else:
            return make_efunc(f'compute{key}', hs.body, region,
                              efunc_type=ComputeFunction)

    def _call_compute(self, hs, compute, region, *args):
        if compute is None:
            assert hs.body.is_Call
            call = hs.body
        else:
            call = compute.make_call()

        return Uxreplace({call.region: Byref(IndexedPointer(region, 0))}).visit(call)

    def _make_wait(self, f, hse, key, msg=None):
        fcast = cast(f.c0.dtype, '*')

        bufs = FieldFromPointer(msg._C_field_bufs, msg)

        ofss = [Symbol(name=f'os{d.root}') for d in f.dimensions]

        fromrank = Symbol(name='fromrank')

        sizes = [
            FieldFromPointer(f'{msg._C_field_sizes}[{i}]', msg)
            for i in range(len(f._dist_dimensions))
        ]
        arguments = [fcast(bufs)] + sizes + list(f.handles) + ofss
        scatter = Scatter(f'scatter{key}', arguments)

        # The `scatter` must be guarded as we must not alter the halo values along
        # the domain boundary, where the sender is actually MPI.PROC_NULL
        scatter = Conditional(CondNe(fromrank, MPI_PROC_NULL), scatter)

        rrecv = Byref(FieldFromPointer(msg._C_field_rrecv, msg))
        waitrecv = Call('MPI_Wait', [rrecv, Macro('MPI_STATUS_IGNORE')])
        rsend = Byref(FieldFromPointer(msg._C_field_rsend, msg))
        waitsend = Call('MPI_Wait', [rsend, Macro('MPI_STATUS_IGNORE')])

        iet = List(body=[waitsend, waitrecv, scatter])

        parameters = (list(f.handles) + ofss + [fromrank, msg])

        return Callable(f'wait_{key}', iet, 'void', parameters, ('static',))

    def _make_halowait(self, f, hse, key, wait, msg=None):
        nb = f.grid.distributor._obj_neighborhood

        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        iet = List(body=self._make_waits(f, hse, wait, msg))

        parameters = list(f.handles) + list(fixed.values()) + [nb, msg]

        return HaloWait(f'halowait{key}', iet, parameters)

    def _make_waits(self, f, hse, wait, msg):
        """The Calls to `wait` completing a round, one per neighbor."""
        nb = f.grid.distributor._obj_neighborhood

        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        # Only retain the halos required by the Diag scheme
        # Note: `sorted` is only for deterministic code generation
        halos = sorted(i for i in hse.halos if isinstance(i.dim, tuple))

        body = []
        for dims, tosides in halos:
            mapper = OrderedDict(zip(dims, [i.flip() for i in tosides], strict=True))
            fromrank = FieldFromPointer(''.join(i.name[0] for i in mapper.values()), nb)
            ofss = [fixed.get(d, f._C_get_field(HALO, d, mapper.get(d)).offset)
                    for d in f.dimensions]

            msgi = Byref(IndexedPointer(msg, len(body)))

            arguments = list(f.handles) + ofss + [fromrank, msgi]
            body.append(Call(wait.name, arguments))

        return body

    def _call_halowait(self, name, f, hse, msg):
        nb = f.grid.distributor._obj_neighborhood
        arguments = list(f.handles) + list(hse.loc_indices.values()) + [nb, msg]
        return HaloWaitCall(name, arguments)

    def _make_remainder(self, hs, key, callcompute, region):
        assert callcompute.is_Call

        body = []
        for i in range(1, region.nregions):
            region_i = Byref(IndexedPointer(region, i))
            call = Uxreplace({callcompute.region: region_i}).visit(callcompute)
            body.append(call)

        return Remainder.make(f'remainder{key}', body)

    def _call_remainder(self, remainder):
        efunc = remainder.make_call()
        call = RemainderCall(efunc.name, efunc.arguments)
        return call


class Overlap2HaloExchangeBuilder(OverlapHaloExchangeBuilder):

    """
    A OverlapHaloExchangeBuilder with reduced Call overhead and increased code
    readability, achieved by supplying more values via Python-land-produced
    structs, which replace explicit Call arguments.

    Generates:

        haloupdate()
        compute_core()
        halowait()
        remainder()
    """

    def _make_msg(self, f, hse, key):
        # Only retain the halos required by the Diag scheme
        halos = sorted(i for i in hse.halos if isinstance(i.dim, tuple))
        return MPIMsgEnriched(f'msg{key}', f, halos)

    def _make_sendrecv(self, *args, **kwargs):
        return

    def _call_sendrecv(self, *args):
        return

    def _make_haloupdate(self, f, hse, key, *args, msg=None, **kwargs):
        comm = f.grid.distributor._obj_comm

        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        # All rounds but the last are completed here, the last by `halowait`
        posts = self._make_posts(f, hse, key, msg)
        completions = self._make_completions(f, hse, key, msg)
        body = [Iteration([posts, completions], ROUND, NROUNDS - 2), posts]

        ncomms = Symbol(name='ncomms')
        parameters = f.handles + (comm, msg, ncomms) + tuple(fixed.values())
        parameters += (NROUNDS,)
        return HaloUpdate(f'haloupdate{key}', List(body=body), parameters)

    def _make_posts(self, f, hse, key, msg):
        """The Irecvs and Isends of a round, over all neighbors."""
        fcast = cast(f.c0.dtype, '*')
        comm = f.grid.distributor._obj_comm

        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        dim = Dimension(name='i')

        msgi = IndexedPointer(msg, dim)

        bufg = FieldFromComposite(msg._C_field_bufg, msgi)
        bufs = FieldFromComposite(msg._C_field_bufs, msgi)

        fromrank = FieldFromComposite(msg._C_field_from, msgi)
        torank = FieldFromComposite(msg._C_field_to, msgi)

        sizes = [
            FieldFromComposite(f'{msg._C_field_sizes}[{i}]', msgi)
            for i in range(len(f._dist_dimensions))
        ]
        ofsg = [
            FieldFromComposite(f'{msg._C_field_ofsg}[{i}]', msgi)
            for i in range(len(f._dist_dimensions))
        ]
        ofsg = [fixed.get(d) or ofsg.pop(0) for d in f.dimensions]

        # The `gather` is unnecessary if sending to MPI.PROC_NULL
        arguments = [fcast(bufg)] + sizes + list(f.handles) + ofsg
        gather = Gather(f'gather{key}', arguments)
        gather = Conditional(CondNe(torank, MPI_PROC_NULL), gather)

        # Make Irecv/Isend
        count = reduce(mul, sizes, 1)*dtype_len(f.dtype)
        rrecv = Byref(FieldFromComposite(msg._C_field_rrecv, msgi))
        rsend = Byref(FieldFromComposite(msg._C_field_rsend, msgi))
        recv = IrecvCall([bufs, count, Macro(dtype_to_mpitype(f.dtype)),
                          fromrank, Integer(13), comm, rrecv])
        send = IsendCall([bufg, count, Macro(dtype_to_mpitype(f.dtype)),
                         torank, Integer(13), comm, rsend])

        # The -1 below is because an Iteration, by default, generates <=
        ncomms = Symbol(name='ncomms')
        return Iteration([recv, gather, send], dim, ncomms - 1)

    def _call_haloupdate(self, name, f, hse, msg):
        comm = f.grid.distributor._obj_comm
        args = f.handles + (comm, msg, msg.npeers) + tuple(hse.loc_indices.values())
        args += (make_nrounds(f, hse),)
        return HaloUpdateCall(name, args)

    def _make_halowait(self, f, hse, key, *args, msg=None):
        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        iet = self._make_completions(f, hse, key, msg)
        ncomms = Symbol(name='ncomms')
        parameters = f.handles + tuple(fixed.values()) + (msg, ncomms)
        return HaloWait(f'halowait{key}', iet, parameters)

    def _make_completions(self, f, hse, key, msg):
        """The waits and scatters completing a round, over all neighbors."""
        fcast = cast(f.c0.dtype, '*')

        fixed = {d: Symbol(name=f"o{d.root}") for d in hse.loc_indices}

        dim = Dimension(name='i')

        msgi = IndexedPointer(msg, dim)

        bufs = FieldFromComposite(msg._C_field_bufs, msgi)

        fromrank = FieldFromComposite(msg._C_field_from, msgi)

        sizes = [
            FieldFromComposite(f'{msg._C_field_sizes}[{i}]', msgi)
            for i in range(len(f._dist_dimensions))
        ]
        ofss = [
            FieldFromComposite(f'{msg._C_field_ofss}[{i}]', msgi)
            for i in range(len(f._dist_dimensions))
        ]
        ofss = [fixed.get(d) or ofss.pop(0) for d in f.dimensions]

        # The `scatter` must be guarded as we must not alter the halo values along
        # the domain boundary, where the sender is actually MPI.PROC_NULL
        arguments = [fcast(bufs)] + sizes + list(f.handles) + ofss
        scatter = Scatter(f'scatter{key}', arguments)
        scatter = Conditional(CondNe(fromrank, MPI_PROC_NULL), scatter)

        rrecv = Byref(FieldFromComposite(msg._C_field_rrecv, msgi))
        waitrecv = Call('MPI_Wait', [rrecv, Macro('MPI_STATUS_IGNORE')])
        rsend = Byref(FieldFromComposite(msg._C_field_rsend, msgi))
        waitsend = Call('MPI_Wait', [rsend, Macro('MPI_STATUS_IGNORE')])

        # The -1 below is because an Iteration, by default, generates <=
        ncomms = Symbol(name='ncomms')
        return Iteration([waitsend, waitrecv, scatter], dim, ncomms - 1)

    def _call_halowait(self, name, f, hse, msg):
        args = f.handles + tuple(hse.loc_indices.values()) + (msg, msg.npeers)
        return HaloWaitCall(name, args)

    def _make_wait(self, *args, **kwargs):
        return

    def _call_wait(self, *args):
        return

    def _make_remainder(self, hs, key, callcompute, region):
        assert callcompute.is_Call

        dim = Dimension(name='i')
        record = IndexedPointer(region, dim + 1)
        call = Uxreplace({callcompute.region: Byref(record)}).visit(callcompute)
        body = self._make_remainder_body(call, region, record)

        # Skip the CORE record, retaining a zero-based loop over OWNED regions
        iet = Iteration(body, dim, region.nregions - 2)

        return Remainder.make(f'remainder{key}', iet)

    def _make_remainder_body(self, call, region, record):
        return call


class Diag2HaloExchangeBuilder(Overlap2HaloExchangeBuilder):

    """
    A DiagHaloExchangeBuilder which uses preallocated buffers for comms
    as in Overlap2HaloExchange builder.

    Generates:

        haloupdate()
        halowait()
        compute()
    """

    def _make_region(self, hs, key):
        return

    def _make_compute(self, hs, key, *args):
        return

    def _call_compute(self, hs, compute, *args):
        return

    def _make_remainder(self, hs, key, callcompute, region):
        # Just a dummy value, other than a Callable, so that we enter `_call_remainder`
        return hs.body

    def _call_remainder(self, remainder):
        return remainder


class FullHaloExchangeBuilder(Overlap2HaloExchangeBuilder):

    """
    An Overlap2HaloExchangeBuilder which generates explicit Calls to MPI_Test
    poking the MPI runtime to advance communication while computing.

    Generates:

        haloupdate()
        compute_core()
        halowait()
        remainder()
    """

    def _make_compute(self, hs, key, region, msgs, callpoke):
        if hs.body.is_Call:
            return None
        else:
            mapper = {i: List(body=[callpoke, i]) for i in
                      FindNodes(ExpressionBundle).visit(hs.body)}
            iet = Transformer(mapper).visit(hs.body)
            return make_efunc(f'compute{key}', iet, region,
                              efunc_type=ComputeFunction)

    def _make_poke(self, hs, key, msgs):
        lflag = Symbol(name='lflag')
        gflag = Symbol(name='gflag')

        # Init flags
        body = [Expression(DummyEq(lflag, 0)),
                Expression(DummyEq(gflag, 1))]

        # For each msg, build an Iteration calling MPI_Test on all peers
        for msg in msgs:
            dim = Dimension(name='i')
            msgi = IndexedPointer(msg, dim)

            rrecv = Byref(FieldFromComposite(msg._C_field_rrecv, msgi))
            testrecv = Call('MPI_Test', [rrecv, Byref(lflag), Macro('MPI_STATUS_IGNORE')])

            rsend = Byref(FieldFromComposite(msg._C_field_rsend, msgi))
            testsend = Call('MPI_Test', [rsend, Byref(lflag), Macro('MPI_STATUS_IGNORE')])

            update = AugmentedExpression(DummyEq(gflag, lflag), operation='&')

            body.append(Iteration([testsend, update, testrecv, update],
                                  dim, msg.npeers - 1))

        body.append(Return(gflag))

        return make_efunc(
            f'pokempi{key}',
            List(body=body),
            retval='int'
        )

    def _call_poke(self, poke):
        return Prodder(poke.name, poke.parameters, single_thread=True, periodic=True)


mpi_registry = {
    'basic': BasicHaloExchangeBuilder,
    'diag': DiagHaloExchangeBuilder,
    'diag2': Diag2HaloExchangeBuilder,
    'overlap': OverlapHaloExchangeBuilder,
    'overlap2': Overlap2HaloExchangeBuilder,
    'overlap3': Overlap2HaloExchangeBuilder,
    'full': FullHaloExchangeBuilder,
}


# Callable sub-hierarchy


class MPICallable(CommCallable):

    def __init__(self, name, body, parameters):
        super().__init__(name, body, 'void', parameters, ('static',))


class CopyBuffer(MPICallable):
    pass


class SendRecv(MPICallable):

    def __init__(self, name, body, parameters, bufg, bufs):
        super().__init__(name, body, parameters)
        self.bufg = bufg
        self.bufs = bufs


class HaloUpdate(MPICallable):
    pass


class HaloWait(MPICallable):
    pass


class Remainder(ElementalFunction):
    pass


# Call sub-hierarchy

class Gather(Call):
    pass


class Scatter(Call):
    pass


class IsendCall(Call):

    def __init__(self, arguments, **kwargs):
        super().__init__('MPI_Isend', arguments)


class IrecvCall(Call):

    def __init__(self, arguments, **kwargs):
        super().__init__('MPI_Irecv', arguments)


class AllreduceCall(Call):

    def __init__(self, arguments, **kwargs):
        super().__init__('MPI_Allreduce', arguments, **kwargs)


class MPICall(Call):

    @property
    def ncomps(self):
        """
        The number of components this MPICall was constructed for.
        """
        return len([f for f in self.functions if f.is_DiscreteFunction])


class HaloUpdateCall(MPICall):
    pass


class HaloWaitCall(MPICall):
    pass


class RemainderCall(MPICall):
    pass


class MPIList(List):
    pass


class HaloUpdateList(MPIList):
    pass


class HaloWaitList(MPIList):
    pass


# Types sub-hierarchy


class MPIStatusObject(LocalObject):

    dtype = type('MPI_Status', (c_void_p,), {})


class MPIRequestObject(LocalObject):

    dtype = type('MPI_Request', (c_void_p,), {})


class MPIMsg(CompositeObject):

    _C_field_bufs = 'bufs'
    _C_field_bufg = 'bufg'
    _C_field_sizes = 'sizes'
    _C_field_rrecv = 'rrecv'
    _C_field_rsend = 'rsend'

    if MPI._sizeof(MPI.Request) == sizeof(c_int):
        c_mpirequest_p = type('MPI_Request', (c_int,), {})
    else:
        c_mpirequest_p = type('MPI_Request', (c_void_p,), {})

    fields = [
        (_C_field_bufs, c_void_p),
        (_C_field_bufg, c_void_p),
        (_C_field_sizes, POINTER(c_int)),
        (_C_field_rrecv, c_mpirequest_p),
        (_C_field_rsend, c_mpirequest_p),
    ]

    __rargs__ = ('name', 'target', 'halos')

    def __init__(self, name, target, halos):
        self._target = target
        self._halos = halos

        super().__init__(name, 'msg', self.fields)

        # Required for buffer allocation/deallocation before/after jumping/returning
        # to/from C-land
        self._allocator = None
        self._memfree_args = []

    def __del__(self):
        self._C_memfree()

    def _C_memfree(self):
        # Deallocate the MPI buffers
        for i in self._memfree_args:
            self._allocator.free(*i)
        self._memfree_args[:] = []

    def __value_setup__(self, dtype, value):
        # We eventually produce an array of `struct msg` that is as big as
        # the number of peers we have to communicate with
        return (dtype._type_*self.npeers)()

    @property
    def target(self):
        return self._target

    @property
    def halos(self):
        return self._halos

    @property
    def npeers(self):
        return len(self._halos)

    def _as_number(self, v, args):
        """
        Turn a sympy.Symbol into a number. In doing so, perform a number of
        sanity checks to ensure we get a Symbol iff the Msg is for an Array.
        """
        if is_integer(v):
            return int(v)
        else:
            assert self.target.c0.is_Array
            assert args is not None
            return int(subs_op_args(v, args))

    def _arg_defaults(self, payload, args=None):
        # `allocator` is lazily initialized as it is not known until an Operator
        # is constructed
        self._allocator = allocator = args.allocator

        f = payload or self.target.c0
        for i, halo in enumerate(self.halos):
            entry = self.value[i]

            # Buffer shape for this peer
            shape = []
            for dim, side in zip(*halo, strict=True):
                try:
                    shape.append(getattr(f._size_owned[dim], side.name))
                except AttributeError:
                    assert side == CENTER
                    shape.append(self._as_number(f._size_domain[dim], args))
            entry.sizes = (c_int*len(shape))(*shape)

            # Allocate the send/recv buffers
            ctype, datasize = infer_datasize(f.dtype, shape)
            size = datasize * dtype_len(self.target.dtype)
            entry.bufg, bufg_memfree_args = allocator._alloc_C_libcall(size, ctype)
            entry.bufs, bufs_memfree_args = allocator._alloc_C_libcall(size, ctype)

            # The `memfree_args` will be used to deallocate the buffer upon
            # returning from C-land
            self._memfree_args.extend([bufg_memfree_args, bufs_memfree_args])

        return {self.name: self.value}

    def _arg_payload(self, **kwargs):
        # Since the components are by construction homogeneous, any will do
        v = self.target
        if isinstance(v, BundleView):
            # NOTE: This is a tricky one: think about a BundleView with just K
            # components, while its parent has N (clearly N > K). There could be
            # an override for one of the N-K parent's components, but not for any
            # of the K BundleView's components. So we need to check the parent
            # for the override, and not the BundleView itself
            v = v.parent
        for f in v.components:
            try:
                payload = kwargs[f.name]
                break
            except KeyError:
                pass
        else:
            payload = f

        return payload

    def _arg_values(self, args=None, **kwargs):
        return self._arg_defaults(payload=self._arg_payload(**kwargs), args=args)

    def _arg_apply(self, *args, **kwargs):
        self._C_memfree()


class MPIMsgEnriched(MPIMsg):

    _C_field_ofss = 'ofss'
    _C_field_ofsg = 'ofsg'
    _C_field_from = 'fromrank'
    _C_field_to = 'torank'
    _C_field_components = 'components'

    fields = MPIMsg.fields + [
        (_C_field_ofss, POINTER(c_int)),
        (_C_field_ofsg, POINTER(c_int)),
        (_C_field_from, c_int),
        (_C_field_to, c_int),
        (_C_field_components, POINTER(c_int)),
    ]

    def _arg_defaults(self, payload=None, args=None, neighborhood=None):
        super()._arg_defaults(payload, args=args)

        f = payload or self.target.c0
        neighborhood = neighborhood or f.grid.distributor.neighborhood

        for i, halo in enumerate(self.halos):
            entry = self.value[i]

            # `torank` peer + gather offsets
            entry.torank = neighborhood[halo.side]
            ofsg = []
            for dim, side in zip(*halo, strict=True):
                try:
                    v = getattr(f._offset_owned[dim], side.name)
                    ofsg.append(self._as_number(v, args))
                except AttributeError:
                    assert side == CENTER
                    ofsg.append(f._offset_owned[dim].left)
            entry.ofsg = (c_int*len(ofsg))(*ofsg)

            # `fromrank` peer + scatter offsets
            entry.fromrank = neighborhood[tuple(i.flip() for i in halo.side)]
            ofss = []
            for dim, side in zip(*halo, strict=True):
                try:
                    v = getattr(f._offset_halo[dim], side.flip().name)
                    ofss.append(self._as_number(v, args))
                except AttributeError:
                    assert side == CENTER
                    # Note `_offset_owned`, and not `_offset_halo`, is *not* a bug
                    # here. If it's the CENTER we need, we can't just use
                    # `_offset_halo[d].left` as otherwise we would pick the corner
                    ofss.append(f._offset_owned[dim].left)
            entry.ofss = (c_int*len(ofss))(*ofss)

            # Track the component accesses for packing/unpacking as numbers
            # representing the field being accessed (that is: .x -> 0, .y -> 1,
            # .z -> 2, .w -> 3), if any
            if isinstance(self.target, BundleView):
                ncomp = self.target.ncomp
                component_indices = self.target.component_indices
                entry.components = (c_int*ncomp)(*component_indices)
            elif self.target.is_Bundle:
                ncomp = self.target.ncomp
                entry.components = (c_int*ncomp)(*range(ncomp))

        return {self.name: self.value}

    def _arg_values(self, args=None, **kwargs):
        payload = self._arg_payload(**kwargs)

        # Neighbors as per the Grid or SubDomain provided at apply time, as
        # `payload` may be a compiler-generated Array with no override
        name = payload.grid.distributor._obj_neighborhood.name
        neighborhood = None
        for i in args.discretizations:
            if i.distributor.comm and i.distributor._obj_neighborhood.name == name:
                neighborhood = i.distributor.neighborhood
                break

        return self._arg_defaults(payload=payload, args=args, neighborhood=neighborhood)


class MPIRegion(Region):

    """
    Runtime records for the CORE, followed by the OWNED regions. Empty OWNED
    records come last so a remainder loop can stop at the first empty one.
    """

    __rargs__ = ('name', 'pname', 'arguments', 'regions')

    def __init__(self, name, pname, arguments, regions):
        self.regions = tuple(regions)
        super().__init__(name, pname, arguments)

    def __value_setup__(self, dtype, value):
        return (dtype._type_*self.nregions)()

    @property
    def nregions(self):
        return len(self.regions)

    def _arg_values(self, args=None, **kwargs):
        # Localize scalar controls such as SubDomain thicknesses.
        values = self._arg_defaults()
        for a in self.arguments:
            if not a.is_Dimension:
                values.update(a._arg_values(args=args, **kwargs))

        # Overlapped axes inherit the face neighbors of the common runtime Grid
        grid = getattr(args, 'grid', None)
        neighborhood = {}
        if grid is not None:
            neighborhood = grid.distributor._obj_neighborhood.face_neighbors

        # Retain nominal OWNED widths for unknown faces
        dims = [d for d in self.arguments if d.is_Dimension]
        peers = {}
        for d in dims:
            root = d.root
            neighbors = neighborhood.get(root.name, {})
            for bound, side in ((root.symbolic_min, LEFT), (root.symbolic_max, RIGHT)):
                peers[HasNeighbor(bound)] = int(
                    side not in neighbors or neighbors[side] != MPI.PROC_NULL
                )

        # Evaluate the symbolic bounds and scalar controls in each record.
        bounds = {**args, **values}
        names = self.fields
        records = []
        for region in self.regions:
            row = {}
            fields = flatten(region[a] for a in self.arguments)
            for name, value in zip(names, fields, strict=True):
                with suppress(AttributeError):
                    value = subs_op_args(value.xreplace(peers), bounds)
                row[name] = value
            records.append(row)

        # CORE is read directly. The remainder can stop at the first empty row.
        records[1:] = sorted(
            records[1:], key=lambda r: any(r[d.min_name] > r[d.max_name] for d in dims)
        )

        # Pack the records in C struct field order.
        self.value[:] = [tuple(r.values()) for r in records]
        return values

    def _arg_check(self, args, *_args, **kwargs):
        for a in self.arguments:
            if not a.is_Dimension:
                a._arg_check(args, **kwargs)


class ReductionBuilder:

    """
    Build IET routines performing MPI reductions.
    """

    mapper = {
        OpInc: 'MPI_SUM',
        OpMax: 'MPI_MAX',
        OpMin: 'MPI_MIN',
    }

    def make(self, dr):
        """
        Construct Callables and Calls implementing distributed-memory reductions.
        """
        f = dr.var
        comm = dr.grid.distributor._obj_comm

        inplace = Macro('MPI_IN_PLACE')
        mpitype = Macro(dtype_to_mpitype(f.dtype))
        op = self.mapper[dr.op]

        arguments = [inplace, Byref(f), Integer(1), mpitype, op, comm]
        allreduce = AllreduceCall(arguments, writes=f)

        return allreduce
