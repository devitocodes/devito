from collections import namedtuple
from functools import cached_property

import cgen as c
import numpy as np

import devito.logger
from devito.ir.iet import (
    Call, CallableBody, Dereference, DummyExpr, Expression, FindNodes, FindSymbols,
    HaloSpot, Iteration, List, MapNodes, Section, Transformer, Uxreplace
)
from devito.passes.iet.engine import iet_pass
from devito.passes.iet.linearization import Tracker, linearize_accesses
from devito.petsc.config import core_metadata, petsc_languages
from devito.petsc.iet.builder import make_builder_cls, make_core_petsc_calls
from devito.petsc.iet.callbacks import (
    get_user_struct_fields, make_callback_builder_cls, populate_matrix_context
)
from devito.petsc.iet.logging import PetscLogger
from devito.petsc.iet.nodes import (
    MgPopulateCall, PETScCallable, PetscMetaData, petsc_call
)
from devito.petsc.iet.solve import make_solver_cls
from devito.petsc.iet.time_dependence import TimeDependent, TimeIndependent
from devito.petsc.iet.type_builder import make_type_builder_cls, objs
from devito.petsc.solve import localinfo
from devito.petsc.types import (
    ArgvSymbol, CallbackUserStruct, CoarseningFactorScalar, CoarseThickness, Finalize,
    FineGlobalStartScalar, GlobalStartScalar, Initialize, MainUserStruct,
    MultipleFieldData, SubGridScalar
)
from devito.petsc.types.dimension import SpaceDimMax, SpaceDimMin, SubDimMax, SubDimMin
from devito.petsc.types.macros import petsc_func_begin_user
from devito.symbolics import Byref, FieldFromComposite, FieldFromPointer, Macro, Null
from devito.tools import filter_ordered
from devito.types.basic import DataSymbol, LocalType
from devito.types.dense import Function
from devito.types.dimension import DefaultDimension, Thickness
from devito.types.grid import Border
from devito.types.misc import FIndexed


@iet_pass
def lower_petsc(iet, **kwargs):
    # Check if `petscsolve` was used
    inject_solve_mapper = MapNodes(Iteration, PetscMetaData,
                                   'groupby').visit(iet)

    if not inject_solve_mapper:
        return iet, {}

    if kwargs['language'] not in petsc_languages:
        raise ValueError(
            f"Expected 'language' to be one of "
            f"{petsc_languages}, but got '{kwargs['language']}'"
        )

    data = FindNodes(PetscMetaData).visit(iet)

    if any(filter(lambda i: isinstance(i.expr.rhs, Initialize), data)):
        return initialize(iet), core_metadata()

    if any(filter(lambda i: isinstance(i.expr.rhs, Finalize), data)):
        return finalize(iet), core_metadata()

    unique_grids = {i.expr.rhs.grid for (i,) in inject_solve_mapper.values()}
    # Assumption is that all solves are on the same `Grid`
    if len(unique_grids) > 1:
        raise ValueError(
            "All `petscsolve` calls must use the same `Grid`, "
            "but multiple `Grid`s were found."
        )
    grid = unique_grids.pop()

    # `lower_petsc` runs before `mpiize`, replacing `PetscMetaData` (an
    # `Expression` subclass whose `.write` reveals the target function) with
    # `Call` nodes to run the PETSc solver.  Once that happens,
    # `_drop_if_unwritten` can no longer see the target as written and
    # incorrectly discards its `HaloSpot`. So we compose `dist-drop-unwritten`
    # with a guard that always returns False for `petsc_targets`.
    options = kwargs['options']
    petsc_targets = {n.write for n in data if n.write is not None}
    if petsc_targets:
        options['dist-drop-unwritten'] = lambda f: f not in petsc_targets

    devito_mpi = options.get('mpi', False)
    comm = grid.distributor._obj_comm if devito_mpi else 'PETSC_COMM_WORLD'

    # Create core PETSc calls (not specific to each `petscsolve`)
    core = make_core_petsc_calls(objs, comm)

    setup = []
    subs = {}
    efuncs = {}

    # Map each `PetscMetaData` to its Section (for logging)
    section_mapper = MapNodes(Section, PetscMetaData, 'groupby').visit(iet)

    # Prefixes within the same `Operator` should not be duplicated
    prefixes = [d.expr.rhs.user_prefix for d in data if d.expr.rhs.user_prefix]
    duplicates = {p for p in prefixes if prefixes.count(p) > 1}

    if duplicates:
        dup_list = ", ".join(repr(p) for p in sorted(duplicates))
        raise ValueError(
            "The following `options_prefix` values are duplicated "
            f"among your `petscsolve` calls. Ensure each one is unique: {dup_list}"
        )

    # List of `Call`s to clear options from the global PETSc options database,
    # executed at the end of the Operator.
    clear_options = []

    extra_includes = []
    for iters, (inject_solve,) in inject_solve_mapper.items():

        solver = BuildSolver(inject_solve, iters, comm, section_mapper, **kwargs)

        setup.extend(solver.builder.calls)

        # Transform the spatial iteration loop with the calls to execute the solver
        subs.update({solver.solve.spatial_body: solver.calls})

        efuncs.update(solver.callback_builder.efuncs)

        clear_options.extend((petsc_call(
            solver.callback_builder._clear_options_efunc.name, []
        ),))

        extra_includes.extend(solver.required_headers)

    populate_matrix_context(efuncs)

    # Strip HaloSpots from PETSc callback efuncs before returning them.
    for name, efunc in list(efuncs.items()):
        if isinstance(efunc, PETScCallable):
            halos = FindNodes(HaloSpot).visit(efunc)
            if halos:
                mapper = {hs: hs.body for hs in halos}
                efuncs[name] = Transformer(mapper).visit(efunc)

    iet = Transformer(subs).visit(iet)
    body = core + tuple(setup) + iet.body.body + tuple(clear_options)
    body = iet.body._rebuild(body=body)
    iet = iet._rebuild(body=body)
    metadata = {**core_metadata(tuple(extra_includes)), 'efuncs': tuple(efuncs.values())}
    return iet, metadata


def lower_petsc_symbols(iet, **kwargs):
    """
    The `place_definitions` and `place_casts` passes may introduce new
    symbols, which must be incorporated into
    the relevant PETSc structs. To update the structs, this method then
    applies two additional passes: `rebuild_child_user_struct` and
    `rebuild_parent_user_struct`.
    """
    callback_struct_mapper = {}
    # Rebuild `CallbackUserStruct` and update iet accordingly
    rebuild_child_user_struct(iet, mapper=callback_struct_mapper)
    # Rebuild `MainUserStruct` and update iet accordingly
    rebuild_parent_user_struct(iet, mapper=callback_struct_mapper)

    linear_indices(iet, **kwargs)

    # Lower multigrid struct symbols on each grid level
    fix_mg_populate_calls(iet, **kwargs)


def fix_mg_populate_calls(graph, **kwargs):
    """
    After `lower_petsc_symbols` has finalised `PopulateUserContext`'s parameter
    list, rebuild each `MgPopulateCall` in the Kernel with correctly scaled
    arguments for the given grid level.

    The callback is compiled once against the fine grid's symbols and reused
    at every level; this rewrites each level's call-site arguments to the
    coarse-level equivalent. Dimension bounds (`x_M`/`x_size`) and spacing
    (`h_x`) already have a native per-level symbol on the SubGrid itself
    (it's a real Grid), so those are used directly. Only Thickness (SubDomain
    boundary width) needs actual coarsening arithmetic, since it isn't
    something a Grid generates on its own.
    """
    mg_calls = FindNodes(MgPopulateCall).visit(graph.root)
    if not mg_calls:
        return

    populate_efunc = graph.efuncs[mg_calls[0].name]
    field_params = populate_efunc.parameters[1:]

    def _param(f, call):
        if call.level == 0 or call.hierarchy is None:
            return f
        subgrid = call.hierarchy.coarse_levels[call.level - 1]
        # Every level's distributor/Dimensions are keyed by that SubGrid's
        # own coarse Dimensions, not the fine grid's - map fine -> coarse.
        coarse_dim_map = dict(
            zip(subgrid.parent.dimensions, subgrid.dimensions, strict=True)
        )

        if isinstance(f, (SubDimMax, SubDimMin)):
            return type(f)(
                f'{f.name}_d{subgrid.coarsening_depth}',
                subdim=_coarse_subdim(f.subdim, subgrid, coarse_dim_map),
                distributor=subgrid.distributor,
            )
        elif isinstance(f, (SpaceDimMax, SpaceDimMin)):
            return type(f)(
                f'{f.name}_d{subgrid.coarsening_depth}',
                space_dim=coarse_dim_map[f.space_dim],
                distributor=subgrid.distributor,
            )
        elif isinstance(f, Function) and f.name.startswith('_stagger_border_'):
            # Handle Border coarsening
            target_name = f.name[len('_stagger_border_'):]
            target = next(t for t in field_params
                          if getattr(t, 'name', None) == target_name)
            grid_dim_set = set(subgrid.parent.dimensions)
            translated_dims = {
                coarse_dim_map[d]: ('right' if s > 0 else 'left')
                for d, s in zip(target.dimensions, target.staggered, strict=True)
                if s != 0 and d in grid_dim_set
            }
            coarse_border = Border(
                subgrid, border=1, dims=translated_dims,
                name=f'{f.name}_d{subgrid.coarsening_depth}', corners='nooverlap'
            )
            return coarse_border.subfunction
        elif isinstance(f, Thickness):
            if f.root is None:
                # Identifies a MultiSubDimension's (e.g.
                # Border's) Thickness - its value is always overwritten
                # with a predefined array before being read
                return f
            return _coarse_thickness(f, subgrid, coarse_dim_map)
        elif isinstance(f, FineGlobalStartScalar):
            return f
        elif isinstance(f, GlobalStartScalar):
            return GlobalStartScalar(
                name=f'{f.root.name}_d{subgrid.coarsening_depth}',
                dim=coarse_dim_map[f._dim], distributor=subgrid.distributor,
                root=f.root,
            )
        elif isinstance(f, CoarseningFactorScalar):
            return CoarseningFactorScalar(
                name=f'factor_d{subgrid.coarsening_depth}',
                depth=subgrid.coarsening_depth,
            )

        for i, (fine_dim, coarse_dim) in enumerate(coarse_dim_map.items()):
            if f is fine_dim.spacing:
                return SubGridScalar(coarse_dim.spacing.name,
                                     value=subgrid.spacing[i],
                                     dtype=coarse_dim.spacing.dtype)
            elif f.name == fine_dim.min_name:
                return SubGridScalar(coarse_dim.min_name, value=0, dtype=np.int32)
            elif f.name == fine_dim.max_name:
                return SubGridScalar(coarse_dim.max_name,
                                     value=subgrid.shape_local[i] - 1,
                                     dtype=np.int32)
            elif f.name == fine_dim.size_name:
                return SubGridScalar(coarse_dim.size_name,
                                     value=subgrid.shape_local[i],
                                     dtype=np.int32)
        return f

    mapper = {
        call: call._rebuild(
            arguments=[call.arguments[0]] + [
                _param(f, call) for f in field_params
            ]
        )
        for call in mg_calls
    }
    root_name = graph.root.name
    graph.efuncs[root_name] = Transformer(mapper).visit(graph.efuncs[root_name])


def _coarse_thickness(f, subgrid, coarse_dim_map):
    """
    Build the coarse-level Thickness token for a coarse multigrid level.
    """
    factor = 2 ** subgrid.coarsening_depth
    coarse_val = (f.value + factor - 1) // factor
    return CoarseThickness(
        name=f'{f.name}_d{subgrid.coarsening_depth}',
        root=coarse_dim_map[f.root], side=f.side, local=f.local,
        value=coarse_val, distributor=subgrid.distributor
    )


_CoarseSubDim = namedtuple('_CoarseSubDim', ('rtkn', 'ltkn', 'parent', 'dtype'))


# TODO: rethink the coarse SubDim implementation - it is a bit of a hack
def _coarse_subdim(subdim, subgrid, coarse_dim_map):
    """
    A lightweight stand-in for a coarse-level SubDimension, exposing just the
    `.rtkn`/`.ltkn`/`.parent`/`.dtype` that `SubDimMax`/`SubDimMin` read - a
    real coarse SubDimension is never actually built.
    """
    def _coarsen(tkn):
        return tkn if tkn.value is None else _coarse_thickness(
            tkn, subgrid, coarse_dim_map
        )

    return _CoarseSubDim(
        rtkn=_coarsen(subdim.rtkn),
        ltkn=_coarsen(subdim.ltkn),
        parent=coarse_dim_map[subdim.parent],
        dtype=subdim.dtype,
    )


@iet_pass
def linear_indices(iet, **kwargs):
    """
    Convert multidimensional grid accesses in the callback `SetPointBCs` to flat
    linear indices. DMDASetPointBC expects BC points as 1D offsets (e.g. i*ny + j).
    """
    if not iet.name.startswith("SetPointBCs"):
        return iet, {}

    dtype = np.int32 if kwargs['options']['index-mode'] == 'int32' else np.int64

    tracker = Tracker('basic', dtype, kwargs['sregistry'])

    # TODO: Rethink - bit of a hack to only linearise the relevant index accesses
    indexeds = [
        i for i in FindSymbols('indexeds').visit(iet)
        if not isinstance(i.function, LocalType)
        and not any(isinstance(d, DefaultDimension) for d in i.function.dimensions)
    ]
    candidates = {i.function.name for i in indexeds}
    key = lambda f: f.name in candidates
    functions = filter_ordered(i.function for i in indexeds)

    iet = linearize_accesses(iet, key0=key, tracker=tracker)

    fsz_vals = {}
    for f in functions:
        fields = [
            FieldFromComposite(f'g{d.name}m', localinfo) for d in f.space_dimensions
        ][::-1]
        for i, d in enumerate(f.space_dimensions):
            try:
                fsz = tracker.get_size(f, d)
            except KeyError:
                continue
            fsz_vals[fsz] = fields[i]

    if fsz_vals:
        mapper = {
            e: DummyExpr(e.output, fsz_vals[e.output], init=True)
            for e in FindNodes(Expression).visit(iet)
            if e.output in fsz_vals
        }
        iet = Transformer(mapper).visit(iet)

    indexeds = [
        i for i in FindSymbols('indexeds').visit(iet)
        if i.function.name in candidates
    ]
    mapper_findexeds = {i: linear_index(i) for i in indexeds}

    return Uxreplace(mapper_findexeds).visit(iet), {}


def linear_index(i):
    if isinstance(i, FIndexed):
        return i.linear_index
    # 1D case
    assert len(i.indices) == 1
    return i.indices[0]


@iet_pass
def rebuild_child_user_struct(iet, mapper, **kwargs):
    """
    Rebuild each `CallbackUserStruct` (the child struct) to include any
    new fields introduced by the `place_definitions` and `place_casts` passes.
    Also, update the iet accordingly (e.g., dereference the new fields).
    - `CallbackUserStruct` is used to access information
    in PETSc callback functions via `DMGetApplicationContext`.
    """
    old_struct = set([
        i for i in FindSymbols().visit(iet) if isinstance(i, CallbackUserStruct)
    ])

    if not old_struct:
        return iet, {}

    # There is a unique `CallbackUserStruct` in each callback
    assert len(old_struct) == 1
    old_struct = old_struct.pop()

    # Collect any new fields that have been introduced since the struct was
    # previously built
    new_fields = [
        f for f in get_user_struct_fields(iet) if f not in old_struct.fields
    ]
    all_fields = old_struct.fields + new_fields

    # Rebuild the struct
    new_struct = old_struct._rebuild(fields=all_fields)
    mapper[old_struct] = new_struct

    # Replace old struct with the new one
    new_body = Uxreplace(mapper).visit(iet.body)

    # Dereference the new fields and insert them as `standalones` at the top of
    # the body. This ensures they are defined before any casts/allocs etc introduced
    # by the `place_definitions` and `place_casts` passes.
    derefs = tuple([Dereference(i, new_struct) for i in new_fields])
    new_body = new_body._rebuild(standalones=new_body.standalones + derefs)

    return iet._rebuild(body=new_body), {}


@iet_pass
def rebuild_parent_user_struct(iet, mapper, **kwargs):
    """
    Rebuild each `MainUserStruct` (the parent struct) so that it stays in sync
    with its corresponding `CallbackUserStruct` (the child struct). Any IET that
    references a parent struct is also updated — either the `PopulateUserContext`
    callback or the main Kernel, where the parent struct is registered
    via `DMSetApplicationContext`.
    """
    if not mapper:
        return iet, {}

    parent_struct_mapper = {
        v.parent: v.parent._rebuild(fields=v.fields) for v in mapper.values()
    }

    if not iet.name.startswith("PopulateUserContext"):
        new_body = Uxreplace(parent_struct_mapper).visit(iet.body)
        return iet._rebuild(body=new_body), {}

    old_struct = [i for i in iet.parameters if isinstance(i, MainUserStruct)]
    assert len(old_struct) == 1
    old_struct = old_struct.pop()

    new_struct = parent_struct_mapper[old_struct]

    new_body = [
        DummyExpr(FieldFromPointer(i._C_symbol, new_struct), i._C_symbol)
        for i in new_struct.callback_fields
    ]
    new_body = iet.body._rebuild(body=new_body)
    return iet._rebuild(body=new_body, parameters=(new_struct,)), {}


def initialize(iet):
    # should be int because the correct type for argc is a C int
    # and not a int32
    argc = DataSymbol(name='argc', dtype=np.int32)
    argv = ArgvSymbol(name='argv')
    Help = Macro('help')

    help_string = c.Line(r'static char help[] = "This is help text.\n";')

    init_body = petsc_call('PetscInitialize', [Byref(argc), Byref(argv), Null, Help])
    init_body = CallableBody(
        body=(petsc_func_begin_user, help_string, init_body),
        retstmt=(Call('PetscFunctionReturn', arguments=[0]),)
    )
    return iet._rebuild(body=init_body)


def finalize(iet):
    finalize_body = petsc_call('PetscFinalize', [])
    finalize_body = CallableBody(
        body=(petsc_func_begin_user, finalize_body),
        retstmt=(Call('PetscFunctionReturn', arguments=[0]),)
    )
    return iet._rebuild(body=finalize_body)


class BuildSolver:
    """
    This class is designed to support future extensions, enabling
    different combinations of solver types, preconditioning methods,
    and other functionalities as needed.
    The class will be extended to accommodate different solver types by
    returning subclasses of the objects initialised in __init__,
    depending on the properties of `inject_solve`.
    """
    def __init__(self, inject_solve, iters, comm, section_mapper, **kwargs):
        self.inject_solve = inject_solve
        self.solver_metadata = self.inject_solve.expr.rhs
        self.objs = objs
        self.iters = iters
        self.comm = comm
        self.section_mapper = section_mapper
        self.get_info = self.solver_metadata.get_info
        self.kwargs = kwargs
        field_data = self.solver_metadata.field_data

        # Solver properties
        self.is_coupled = isinstance(field_data, MultipleFieldData)
        self.is_constrained_bc = bool(field_data.constrain_bc)
        # TODO: support initial guess callback for coupled solvers..
        self.is_initial_guess = (
            not self.is_coupled and bool(field_data.initial_guess.exprs)
        )
        self.is_multigrid = self.solver_metadata.multigrid_metadata is not None
        # Always generate the diagonal for single field solves, so that Jacobi
        # (and Jacobi smoothers) can be chosen at run time.
        self.is_diagonal = not self.is_coupled or self.solver_metadata.needs_diagonal

        self.common_kwargs = {
            'inject_solve': self.inject_solve,
            'objs': self.objs,
            'iters': self.iters,
            'comm': self.comm,
            'section_mapper': self.section_mapper,
            **self.kwargs
        }
        self.common_kwargs['solver_objs'] = self.type_builder.solver_objs
        self.common_kwargs['time_dependence'] = self.time_dependence
        self.common_kwargs['callback_builder'] = self.callback_builder
        self.common_kwargs['logger'] = self.logger

    @cached_property
    def type_builder(self):
        cls = make_type_builder_cls(
            is_coupled=self.is_coupled,
            is_multigrid=self.is_multigrid,
            is_constrained_bc=self.is_constrained_bc,
        )
        return cls(**self.common_kwargs)

    @cached_property
    def time_dependence(self):
        mapper = self.inject_solve.expr.rhs.time_mapper
        time_class = TimeDependent if mapper else TimeIndependent
        return time_class(**self.common_kwargs)

    @cached_property
    def callback_builder(self):
        cls = make_callback_builder_cls(
            is_coupled=self.is_coupled,
            is_multigrid=self.is_multigrid,
            is_initial_guess=self.is_initial_guess,
            is_constrained_bc=self.is_constrained_bc,
            is_diagonal=self.is_diagonal,
        )
        return cls(**self.common_kwargs)

    @cached_property
    def builder(self):
        cls = make_builder_cls(
            is_coupled=self.is_coupled,
            is_multigrid=self.is_multigrid,
            is_constrained_bc=self.is_constrained_bc
        )
        return cls(**self.common_kwargs)

    @cached_property
    def solve(self):
        return make_solver_cls(self.is_coupled, self.is_multigrid)(**self.common_kwargs)

    @cached_property
    def logger(self):
        log_level = devito.logger.logger.level
        return PetscLogger(
            log_level, get_info=self.get_info, **self.common_kwargs
        )

    @cached_property
    def calls(self):
        return List(body=self.solve.calls+self.logger.calls)

    @cached_property
    def required_headers(self):
        headers = []
        if self.is_constrained_bc:
            headers.append('petscsection.h')
        if self.is_multigrid:
            headers.append('petscdmshell.h')
        return tuple(headers)
