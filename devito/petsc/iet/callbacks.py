from collections import OrderedDict

from devito.ir.iet import (
    BlankLine, Call, Callable, CallableBody, Conditional, Definition, Dereference,
    DummyExpr, FindSymbols, Iteration, List, PointerCast, Uxreplace
)
from devito.passes.iet.linearization import Stride
from devito.petsc.iet.nodes import MatShellSetOp, PETScCallable, PetscCallback, petsc_call
from devito.petsc.iet.type_builder import objs
from devito.petsc.types import (
    CallbackShellStruct, CallbackUserStruct, DMCast, MainUserStruct, PETScGlobalArray,
    PetscInt, PetscObjectCast, PointerDM, ProlongCtx, ShellStruct, UserCtxArray
)
from devito.petsc.types.equation import ZeroRow
from devito.petsc.types.macros import petsc_func_begin_user
from devito.petsc.types.modes import InsertMode
from devito.petsc.types.multigrid import GlobalStartScalar
from devito.symbolics import (
    VOID, Byref, Deref, FieldFromPointer, IndexedPointer, IntDiv, Mod, Null, String
)
from devito.symbolics.unevaluation import Mul
from devito.tools import filter_ordered
from devito.types import Dimension, Temp, TempArray
from devito.types.basic import AbstractFunction
from devito.types.equation import Eq
from devito.types.grid import SubDomainSet
from devito.types.misc import PostIncrementIndex


class BaseCallbackBuilder:
    """
    Build IET routines to generate PETSc callback functions.
    """
    def __init__(self, **kwargs):

        self.rcompile = kwargs.get('rcompile')
        self.sregistry = kwargs.get('sregistry')
        self.options = kwargs.get('options', {})
        self.concretize_mapper = kwargs.get('concretize_mapper', {})
        self.time_dependence = kwargs.get('time_dependence')
        self.objs = kwargs.get('objs')
        self.solver_objs = kwargs.get('solver_objs')
        self.inject_solve = kwargs.get('inject_solve')
        self.solve_expr = self.inject_solve.expr.rhs
        self._struct_params = list(self.field_data.targets)

        self._efuncs = OrderedDict()
        self._set_options_efunc = None
        self._clear_options_efunc = None
        self._main_matvec_efunc = None
        self._user_struct_efunc = None
        self._F_efunc = None
        self._b_efunc = None
        self._count_bc_efunc = None
        self._set_point_bc_efunc = None
        self._J_efuncs = []
        self._initial_guess_efuncs = []

        self._make_core()
        self._efuncs = self._uxreplace_efuncs()

    @property
    def efuncs(self):
        return self._efuncs

    @property
    def struct_params(self):
        return self._struct_params

    @property
    def filtered_struct_params(self):
        return filter_ordered(self.struct_params, key=lambda f: getattr(f, 'name', f))

    @property
    def main_matvec_efunc(self):
        """
        The matrix-vector callback for the full Jacobian.
        This is the function set in the main Kernel via:
            PetscCall(MatShellSetOperation(J, MATOP_MULT, (void (*)(void))...));
        The callback has the signature `(Mat, Vec, Vec)`.
        """
        return self._J_efuncs[0]

    @property
    def J_efuncs(self):
        """
        List of matrix-vector callbacks.
        Each callback has the signature `(Mat, Vec, Vec)`. Typically, this list
        contains a single element, but in mixed systems it can include multiple
        callbacks, one for each subblock.
        """
        return self._J_efuncs

    @property
    def user_struct_efunc(self):
        return self._user_struct_efunc

    @property
    def solver_parameters(self):
        return self.solve_expr.solver_parameters

    @property
    def field_data(self):
        return self.solve_expr.field_data

    @property
    def formatted_prefix(self):
        return self.solve_expr.formatted_prefix

    @property
    def arrays(self):
        return self.field_data.arrays

    @property
    def target(self):
        return self.field_data.target

    def _make_core(self):
        self._make_options_callback()
        # Make the mat-vec callback to form the matfree Jacobian
        self._make_matvec(self.field_data.jacobian)
        # Make the residual callback
        self._make_formfunc()
        # Make the RHS callback, if the constant part is kept separate
        if self.field_data.residual.b_exprs:
            self._make_formrhs()
        self._make_optional_callbacks()
        self._make_user_struct_efunc()

    def _make_optional_callbacks(self):
        """
        Hook for mixins to add optional callbacks.
        """
        pass

    def _make_petsc_callable(self, prefix, body, parameters=()):
        return PETScCallable(
            self.sregistry.make_name(prefix=prefix),
            body,
            retval=self.objs['err'],
            parameters=parameters
        )

    def _make_callable_body(self, body, standalones=(), stacks=(), casts=()):
        return CallableBody(
            List(body=body),
            init=(petsc_func_begin_user,),
            standalones=standalones,
            stacks=stacks,
            casts=casts,
            retstmt=(Call('PetscFunctionReturn', arguments=[0]),)
        )

    def _make_options_callback(self):
        """
        Create two callbacks: one to set PETSc options and one
        to clear them.
        Options are only set/cleared if they were not specified via
        command line arguments.
        """
        params = self.solver_parameters
        prefix = self.inject_solve.expr.rhs.formatted_prefix

        set_body, clear_body = [], []

        for k, v in params.items():
            option = f'-{prefix}{k}'

            # TODO: Revisit use of a global variable here.
            # Consider replacing this with a call to `PetscGetArgs`, though
            # initial attempts failed, possibly because the argv pointer is
            # created in Python?..
            import devito.petsc.initialize
            if option in devito.petsc.initialize._petsc_clargs:
                # Ensures that the command line args take priority
                continue

            option_name = String(option)
            # For options without a value e.g `ksp_view`, pass Null
            option_value = Null if v is None else String(str(v))
            set_body.append(
                petsc_call('PetscOptionsSetValue', [Null, option_name, option_value])
            )
            clear_body.append(
                petsc_call('PetscOptionsClearValue', [Null, option_name])
            )

        set_body = self._make_callable_body(set_body)
        clear_body = self._make_callable_body(clear_body)

        set_callback = self._make_petsc_callable('SetPetscOptions', set_body)
        clear_callback = self._make_petsc_callable('ClearPetscOptions', clear_body)

        self._set_options_efunc = set_callback
        self._efuncs[set_callback.name] = set_callback
        self._clear_options_efunc = clear_callback
        self._efuncs[clear_callback.name] = clear_callback

    def _make_matvec(self, jacobian, prefix='JacobianMult'):
        # Compile `matvecs` into an IET via recursive compilation
        matvecs = jacobian.matvecs
        irs, _ = self.rcompile(
            matvecs, options={'mpi': False}, sregistry=self.sregistry,
            concretize_mapper=self.concretize_mapper
        )
        body = self._create_matvec_body(
            List(body=irs.uiet.body), jacobian
        )
        objs = self.objs
        cb = self._make_petsc_callable(
            prefix, body, parameters=(objs['J'], objs['X'], objs['Y'])
        )
        self._J_efuncs.append(cb)
        self._efuncs[cb.name] = cb

    def _create_matvec_body(self, body, jacobian):
        linsolve_expr = self.inject_solve.expr.rhs
        objs = self.objs
        sobjs = self.solver_objs

        dmda = sobjs['callbackdm']
        ctx = objs['dummyctx']
        xlocal = objs['xloc']
        ylocal = objs['yloc']
        y_matvec = self.arrays[jacobian.row_target]['y']
        x_matvec = self.arrays[jacobian.col_target]['x']

        body = self.time_dependence.uxreplace_time(body)

        fields = get_user_struct_fields(body)

        op_dm = self._operational_dm
        extra_decls, ctx_calls = self._ctx_preamble(dmda, ctx)

        mat_get_dm = petsc_call('MatGetDM', [objs['J'], Byref(dmda)])

        # The output of an uncoupled Jacobian without constrained BCs is written
        # straight into the owned part of the global vector `Y`
        # (see `PETScGlobalArray`), so no local vector or copy is needed for it.
        # Otherwise, a single Jacobian writes every owned entry of `Y` through
        # its local vector, so the result is copied in with INSERT_VALUES (no
        # messages, and no need to zero `Y`). The blocks of a coupled Jacobian
        # accumulate into a shared sub-vector and keep ADD_VALUES
        global_y = isinstance(y_matvec, PETScGlobalArray)
        zero_y_memory = zero_vector(objs['Y']) if global_y else None
        l2g_mode = insert_values if jacobian.zero_memory else add_values
        yvec = objs['Y'] if global_y else ylocal

        dm_get_local_xvec = petsc_call(
            'DMGetLocalVector', [op_dm, Byref(xlocal)]
        )

        global_to_local_begin = petsc_call(
            'DMGlobalToLocalBegin', [op_dm, objs['X'], insert_values, xlocal]
        )

        global_to_local_end = petsc_call('DMGlobalToLocalEnd', [
            op_dm, objs['X'], insert_values, xlocal
        ])

        dm_get_local_yvec = None if global_y else petsc_call(
            'DMGetLocalVector', [op_dm, Byref(ylocal)]
        )

        zero_ylocal_memory = None if global_y else zero_vector(ylocal)

        vec_get_array_y = petsc_call(
            'VecGetArray', [yvec, Byref(y_matvec._C_symbol)]
        )

        vec_get_array_x = petsc_call(
            'VecGetArray', [xlocal, Byref(x_matvec._C_symbol)]
        )

        dm_get_local_info = petsc_call(
            'DMDAGetLocalInfo', [op_dm, Byref(linsolve_expr.localinfo)]
        )

        vec_restore_array_y = petsc_call(
            'VecRestoreArray', [yvec, Byref(y_matvec._C_symbol)]
        )

        vec_restore_array_x = petsc_call(
            'VecRestoreArray', [xlocal, Byref(x_matvec._C_symbol)]
        )

        dm_local_to_global_begin = None if global_y else petsc_call(
            'DMLocalToGlobalBegin', [op_dm, ylocal, l2g_mode, objs['Y']]
        )

        dm_local_to_global_end = None if global_y else petsc_call(
            'DMLocalToGlobalEnd', [op_dm, ylocal, l2g_mode, objs['Y']]
        )

        dm_restore_local_xvec = petsc_call(
            'DMRestoreLocalVector', [op_dm, Byref(xlocal)]
        )

        dm_restore_local_yvec = None if global_y else petsc_call(
            'DMRestoreLocalVector', [op_dm, Byref(ylocal)]
        )

        # TODO: Some of the calls are placed in the `stacks` argument of the
        # `CallableBody` to ensure that they precede the `cast` statements. The
        # 'casts' depend on the calls, so this order is necessary. By doing this,
        # you avoid having to manually construct the `casts` and can allow
        # Devito to handle their construction. This is a temporary solution and
        # should be revisited

        body = body._rebuild(
            body=body.body + tuple(i for i in (
                vec_restore_array_y,
                vec_restore_array_x,
                dm_local_to_global_begin,
                dm_local_to_global_end,
                dm_restore_local_xvec,
                dm_restore_local_yvec
            ) if i is not None)
        )

        stacks = (
            zero_y_memory,
            dm_get_local_xvec,
            global_to_local_begin,
            global_to_local_end,
            dm_get_local_yvec,
            zero_ylocal_memory,
            vec_get_array_y,
            vec_get_array_x,
            dm_get_local_info
        )

        # Dereference function data in struct
        derefs = dereference_funcs(ctx, fields)

        # Force the struct definition to appear at the very start, since
        # stacks, allocs etc may rely on its information
        struct_definition = (
            [Definition(ctx), Definition(dmda)] + extra_decls + [mat_get_dm] + ctx_calls
        )

        body = self._make_callable_body(
            body, standalones=struct_definition, stacks=stacks+derefs
        )

        # Replace non-function data with pointer to data in struct
        subs = {i._C_symbol: FieldFromPointer(i._C_symbol, ctx) for i in fields}
        body = Uxreplace(subs).visit(body)

        self._struct_params.extend(fields)
        return body

    def _make_formfunc(self):
        objs = self.objs
        F_exprs = self.field_data.residual.F_exprs
        # Compile `F_exprs` into an IET via recursive compilation
        irs, _ = self.rcompile(
            F_exprs, options={'mpi': False}, sregistry=self.sregistry,
            concretize_mapper=self.concretize_mapper
        )
        body_formfunc = self._create_formfunc_body(
            List(body=irs.uiet.body)
        )
        parameters = (objs['snes'], objs['X'], objs['F'], objs['dummyptr'])
        cb = self._make_petsc_callable('FormFunction', body_formfunc, parameters)

        self._F_efunc = cb
        self._efuncs[cb.name] = cb

    def _create_formfunc_body(self, body):
        linsolve_expr = self.inject_solve.expr.rhs
        objs = self.objs
        sobjs = self.solver_objs
        arrays = self.arrays
        target = self.target

        dmda = sobjs['callbackdm']
        ctx = objs['dummyctx']

        body = self.time_dependence.uxreplace_time(body)

        fields = get_user_struct_fields(body)
        self._struct_params.extend(fields)

        f_formfunc = arrays[target]['f']
        x_formfunc = arrays[target]['x']

        op_dm = self._operational_dm
        dm_init = self._formfunc_dm_init(dmda, objs)
        extra_decls, ctx_calls = self._ctx_preamble(dmda, ctx)

        zero_f_memory = zero_vector(objs['F'])

        dm_get_local_xvec = petsc_call(
            'DMGetLocalVector', [op_dm, Byref(objs['xloc'])]
        )

        global_to_local_begin = petsc_call(
            'DMGlobalToLocalBegin', [op_dm, objs['X'], insert_values, objs['xloc']]
        )

        global_to_local_end = petsc_call(
            'DMGlobalToLocalEnd', [op_dm, objs['X'], insert_values, objs['xloc']]
        )

        dm_get_local_yvec = petsc_call(
            'DMGetLocalVector', [op_dm, Byref(objs['floc'])]
        )

        vec_get_array_y = petsc_call(
            'VecGetArray', [objs['floc'], Byref(f_formfunc._C_symbol)]
        )

        vec_get_array_x = petsc_call(
            'VecGetArray', [objs['xloc'], Byref(x_formfunc._C_symbol)]
        )

        dm_get_local_info = petsc_call(
            'DMDAGetLocalInfo', [op_dm, Byref(linsolve_expr.localinfo)]
        )

        vec_restore_array_y = petsc_call(
            'VecRestoreArray', [objs['floc'], Byref(f_formfunc._C_symbol)]
        )

        vec_restore_array_x = petsc_call(
            'VecRestoreArray', [objs['xloc'], Byref(x_formfunc._C_symbol)]
        )

        dm_local_to_global_begin = petsc_call('DMLocalToGlobalBegin', [
            op_dm, objs['floc'], add_values, objs['F']
        ])

        dm_local_to_global_end = petsc_call('DMLocalToGlobalEnd', [
            op_dm, objs['floc'], add_values, objs['F']
        ])

        dm_restore_local_xvec = petsc_call(
            'DMRestoreLocalVector', [op_dm, Byref(objs['xloc'])]
        )

        dm_restore_local_yvec = petsc_call(
            'DMRestoreLocalVector', [op_dm, Byref(objs['floc'])]
        )

        body = body._rebuild(
            body=body.body +
            (vec_restore_array_y,
             vec_restore_array_x,
             dm_local_to_global_begin,
             dm_local_to_global_end,
             dm_restore_local_xvec,
             dm_restore_local_yvec)
        )

        stacks = (
            zero_f_memory,
            dm_get_local_xvec,
            global_to_local_begin,
            global_to_local_end,
            dm_get_local_yvec,
            vec_get_array_y,
            vec_get_array_x,
            dm_get_local_info
        )

        # Dereference function data in struct
        derefs = dereference_funcs(ctx, fields)

        # Force the struct definition to appear at the very start, since
        # stacks, allocs etc may rely on its information
        struct_definition = [Definition(ctx)] + dm_init + extra_decls + ctx_calls

        body = self._make_callable_body(
            body, standalones=struct_definition, stacks=stacks+derefs
        )
        # Replace non-function data with pointer to data in struct
        subs = {i._C_symbol: FieldFromPointer(i._C_symbol, ctx) for i in fields}

        return Uxreplace(subs).visit(body)

    @property
    def _operational_dm(self):
        return self.solver_objs['callbackdm']

    def _ctx_preamble(self, callbackdm, ctx):
        dm_get_app_context = petsc_call(
            'DMGetApplicationContext', [callbackdm, Byref(ctx._C_symbol)]
        )
        return [], [dm_get_app_context]

    def _formfunc_dm_init(self, callbackdm, objs):
        return [DummyExpr(callbackdm, DMCast(objs['dummyptr']), init=True)]

    def _make_formrhs(self):
        b_exprs = self.field_data.residual.b_exprs
        sobjs = self.solver_objs

        # Compile `b_exprs` into an IET via recursive compilation
        irs, _ = self.rcompile(
            b_exprs, options={'mpi': False}, sregistry=self.sregistry,
            concretize_mapper=self.concretize_mapper
        )
        body = self._create_form_rhs_body(
            List(body=irs.uiet.body)
        )
        objs = self.objs
        cb = self._make_petsc_callable(
            'FormRHS', body, parameters=(sobjs['callbackdm'], objs['B'])
        )
        self._b_efunc = cb
        self._efuncs[cb.name] = cb

    def _create_form_rhs_body(self, body):
        linsolve_expr = self.inject_solve.expr.rhs
        objs = self.objs
        sobjs = self.solver_objs
        target = self.target

        dmda = sobjs['callbackdm']
        ctx = objs['dummyctx']

        op_dm = self._operational_dm
        extra_decls, ctx_calls = self._ctx_preamble(dmda, ctx)

        dm_get_local = petsc_call(
            'DMGetLocalVector', [op_dm, Byref(sobjs['blocal'])]
        )

        dm_global_to_local_begin = petsc_call(
            'DMGlobalToLocalBegin', [op_dm, objs['B'], insert_values, sobjs['blocal']]
        )

        dm_global_to_local_end = petsc_call(
            'DMGlobalToLocalEnd', [op_dm, objs['B'], insert_values, sobjs['blocal']]
        )

        b_arr = self.field_data.arrays[target]['b']

        vec_get_array = petsc_call(
            'VecGetArray', [sobjs['blocal'], Byref(b_arr._C_symbol)]
        )

        dm_get_local_info = petsc_call(
            'DMDAGetLocalInfo', [op_dm, Byref(linsolve_expr.localinfo)]
        )

        body = self.time_dependence.uxreplace_time(body)

        fields = get_user_struct_fields(body)
        self._struct_params.extend(fields)

        dm_local_to_global_begin = petsc_call('DMLocalToGlobalBegin', [
            op_dm, sobjs['blocal'], insert_values, objs['B']
        ])

        dm_local_to_global_end = petsc_call('DMLocalToGlobalEnd', [
            op_dm, sobjs['blocal'], insert_values, objs['B']
        ])

        vec_restore_array = petsc_call(
            'VecRestoreArray', [sobjs['blocal'], Byref(b_arr._C_symbol)]
        )

        dm_restore_local_bvec = petsc_call(
            'DMRestoreLocalVector', [op_dm, Byref(sobjs['blocal'])]
        )

        body = body._rebuild(body=body.body + (
            dm_local_to_global_begin, dm_local_to_global_end, vec_restore_array,
            dm_restore_local_bvec
        ))

        stacks = (
            dm_get_local,
            dm_global_to_local_begin,
            dm_global_to_local_end,
            vec_get_array,
            dm_get_local_info
        )

        # Dereference function data in struct
        derefs = dereference_funcs(ctx, fields)

        # Force the struct definition to appear at the very start, since
        # stacks, allocs etc may rely on its information
        struct_definition = [Definition(ctx)] + extra_decls + ctx_calls

        body = self._make_callable_body(
            [body], standalones=struct_definition, stacks=stacks+derefs
        )

        # Replace non-function data with pointer to data in struct
        subs = {i._C_symbol: FieldFromPointer(i._C_symbol, ctx) for
                i in fields if not isinstance(i.function, AbstractFunction)}

        return Uxreplace(subs).visit(body)

    def _make_user_struct_efunc(self):
        """
        This is the struct initialised inside the main kernel and
        attached to the DM via DMSetApplicationContext.
        """
        mainctx = self.solver_objs['userctx'] = MainUserStruct(
            name=self.sregistry.make_name(prefix='ctx'),
            pname=self.sregistry.make_name(prefix='UserCtx'),
            fields=self.filtered_struct_params,
            liveness='lazy',
            modifier=None
        )
        body = [
            DummyExpr(FieldFromPointer(i._C_symbol, mainctx), i._C_symbol)
            for i in mainctx.callback_fields
        ]
        struct_callback_body = self._make_callable_body(body)
        cb = Callable(
            self.sregistry.make_name(prefix='PopulateUserContext'),
            struct_callback_body, self.objs['err'],
            parameters=[mainctx]
        )
        self._efuncs[cb.name] = cb
        self._user_struct_efunc = cb

    def _uxreplace_efuncs(self):
        sobjs = self.solver_objs
        callback_user_struct = CallbackUserStruct(
            name=sobjs['userctx'].name,
            pname=sobjs['userctx'].pname,
            fields=self.filtered_struct_params,
            liveness='lazy',
            modifier=' *',
            parent=sobjs['userctx']
        )
        mapper = {}
        visitor = Uxreplace({self.objs['dummyctx']: callback_user_struct})
        for k, v in self._efuncs.items():
            mapper.update({k: visitor.visit(v)})
        return mapper


class InitialGuessCallbackMixin:
    """
    Mixin that adds the `FormInitialGuess` callback.
    """
    def _make_optional_callbacks(self):
        super()._make_optional_callbacks()
        self._make_initial_guess()

    def _make_initial_guess(self):
        exprs = self.field_data.initial_guess.exprs
        sobjs = self.solver_objs
        objs = self.objs

        irs, _ = self.rcompile(
            exprs, options={'mpi': False}, sregistry=self.sregistry,
            concretize_mapper=self.concretize_mapper
        )
        body = self._create_initial_guess_body(List(body=irs.uiet.body))
        cb = self._make_petsc_callable(
            'FormInitialGuess', body, parameters=(sobjs['callbackdm'], objs['xloc'])
        )
        self._initial_guess_efuncs.append(cb)
        self._efuncs[cb.name] = cb

    def _create_initial_guess_body(self, body):
        linsolve_expr = self.inject_solve.expr.rhs
        objs = self.objs
        sobjs = self.solver_objs
        target = self.target

        dmda = sobjs['callbackdm']
        ctx = objs['dummyctx']

        op_dm = self._operational_dm
        extra_decls, ctx_calls = self._ctx_preamble(dmda, ctx)

        x_arr = self.field_data.arrays[target]['x']

        vec_get_array = petsc_call(
            'VecGetArray', [objs['xloc'], Byref(x_arr._C_symbol)]
        )
        dm_get_local_info = petsc_call(
            'DMDAGetLocalInfo', [op_dm, Byref(linsolve_expr.localinfo)]
        )

        body = self.time_dependence.uxreplace_time(body)

        fields = get_user_struct_fields(body)
        self._struct_params.extend(fields)

        vec_restore_array = petsc_call(
            'VecRestoreArray', [objs['xloc'], Byref(x_arr._C_symbol)]
        )

        body = body._rebuild(body=body.body + (vec_restore_array,))

        derefs = dereference_funcs(ctx, fields)
        struct_definition = [Definition(ctx)] + extra_decls + ctx_calls

        body = self._make_callable_body(
            body, standalones=struct_definition,
            stacks=(vec_get_array, dm_get_local_info) + derefs
        )
        subs = {i._C_symbol: FieldFromPointer(i._C_symbol, ctx) for
                i in fields if not isinstance(i.function, AbstractFunction)}

        return Uxreplace(subs).visit(body)


class ConstrainedBCCallbackMixin:
    """
    Mixin that adds the `CountBCs` and `SetPointBCs` callbacks for solvers
    with constrained essential boundary conditions applied via PetscSection.
    This means that the constrained nodes are removed from the global solver - only
    present in the local space.
    """
    def _make_optional_callbacks(self):
        super()._make_optional_callbacks()
        self._make_constrain_bc()

    def _make_constrain_bc(self):
        constrain_bc_dict = self.field_data.constrain_bc
        sobjs = self.solver_objs

        targets = list(constrain_bc_dict.keys())

        all_increment_exprs = [
            e for t in targets for e in constrain_bc_dict[t].increment_exprs
        ]
        irs0, _ = self.rcompile(
            all_increment_exprs, options={'mpi': False},
            sregistry=self.sregistry, concretize_mapper=self.concretize_mapper
        )
        all_point_bc_exprs = [
            e for t in targets for e in constrain_bc_dict[t].point_bc_exprs
        ]
        irs1, _ = self.rcompile(
            all_point_bc_exprs, options={'mpi': False},
            sregistry=self.sregistry, concretize_mapper=self.concretize_mapper
        )

        pairs = [
            (sobjs[f'numBCPtr_{t.name}'], constrain_bc_dict[t].counter)
            for t in targets
        ]
        count_bc_body = self._create_count_bc_body(List(body=irs0.uiet.body), pairs)
        set_point_bc_body = self._create_set_point_bc_body(
            List(body=irs1.uiet.body), constrain_bc_dict
        )

        numBCPtr_params = tuple(sobjs[f'numBCPtr_{t.name}'] for t in targets)
        numBC_params = tuple(sobjs[f'numBC_{t.name}'] for t in targets)

        cb0 = self._make_petsc_callable(
            'CountBCs', count_bc_body,
            parameters=(sobjs['callbackdm'],) + numBCPtr_params
        )
        cb1 = self._make_petsc_callable(
            'SetPointBCs', set_point_bc_body,
            parameters=(sobjs['callbackdm'],) + numBC_params
        )
        self._count_bc_efunc = cb0
        self._set_point_bc_efunc = cb1
        self._efuncs[cb0.name] = cb0
        self._efuncs[cb1.name] = cb1

    def _create_count_bc_body(self, body, pairs):
        objs = self.objs
        sobjs = self.solver_objs

        dmda = sobjs['callbackdm']
        ctx = objs['dummyctx']

        body = self.time_dependence.uxreplace_time(body)

        fields = get_user_struct_fields(body)
        self._struct_params.extend(fields)

        dm_get_app_context = petsc_call(
            'DMGetApplicationContext', [dmda, Byref(ctx._C_symbol)]
        )

        deref_ptrs = tuple(
            DummyExpr(counter, Deref(numBCPtr)) for numBCPtr, counter in pairs
        )
        move_ptrs = tuple(
            DummyExpr(Deref(numBCPtr), counter) for numBCPtr, counter in pairs
        )

        struct_definition = [Definition(ctx), dm_get_app_context]

        body = body._rebuild(body.body + move_ptrs)

        body = self._make_callable_body(
            body, standalones=struct_definition,
            stacks=deref_ptrs + dereference_funcs(ctx, fields)
        )
        subs = {i._C_symbol: FieldFromPointer(i._C_symbol, ctx) for
                i in fields if not isinstance(i.function, AbstractFunction)}

        return Uxreplace(subs).visit(body)

    def _create_set_point_bc_body(self, body, constrain_bc_dict):
        targets = list(constrain_bc_dict.keys())
        nfields = len(targets)
        linsolve_expr = self.inject_solve.expr.rhs
        objs = self.objs
        sobjs = self.solver_objs
        dmda = sobjs['callbackdm']
        ctx = objs['dummyctx']

        dm_get_local_info = petsc_call(
            'DMDAGetLocalInfo', [dmda, Byref(linsolve_expr.localinfo)]
        )
        dm_get_app_context = petsc_call(
            'DMGetApplicationContext', [dmda, Byref(ctx._C_symbol)]
        )
        petsc_obj_comm = Call('PetscObjectComm', arguments=[PetscObjectCast(dmda)])

        body = self.time_dependence.uxreplace_time(body)
        fields = get_user_struct_fields(body)
        self._struct_params.extend(fields)

        bcPointsIS = sobjs['bcPointsIS']
        bcCompsIS = sobjs['bcCompsIS']

        is_array_mallocs = (
            petsc_call('PetscCalloc1', [nfields, Byref(bcPointsIS._C_symbol)]),
            petsc_call('PetscCalloc1', [nfields, Byref(bcCompsIS._C_symbol)]),
        )
        bc_arr_mallocs = tuple(
            petsc_call('PetscMalloc1',
                       [sobjs[f'numBC_{t.name}'],
                        Byref(sobjs[f'bcPointsArr_{t.name}']._C_symbol)])
            for t in targets
        )

        is_creates, comp_creates = [], []
        for i, t in enumerate(targets):
            tname = t.name
            is_creates.append(petsc_call(
                'ISCreateGeneral',
                [petsc_obj_comm, sobjs[f'numBC_{tname}'],
                 sobjs[f'bcPointsArr_{tname}'],
                 'PETSC_OWN_POINTER', Byref(bcPointsIS.indexed[i])]
            ))
            comp_arr = PetscInt(name=f'comp{i}', initvalue=i)
            comp_creates.append(petsc_call(
                'ISCreateGeneral',
                [petsc_obj_comm, 1, Byref(comp_arr),
                 'PETSC_COPY_VALUES', Byref(bcCompsIS.indexed[i])]
            ))

        set_point_bc = petsc_call(
            'DMDASetPointBC', [dmda, nfields, bcPointsIS, bcCompsIS]
        )

        body = body._rebuild(body=(
            is_array_mallocs
            + bc_arr_mallocs
            + body.body
            + tuple(is_creates)
            + tuple(comp_creates)
            + (set_point_bc,)
        ))

        derefs = dereference_funcs(ctx, fields)
        k_defs = [Definition(sobjs[f'k_iter_{t.name}']) for t in targets]
        comp_defs = [
            Definition(PetscInt(name=f'comp{i}', initvalue=i))
            for i in range(nfields)
        ]
        standalones = [Definition(ctx), dm_get_app_context] + k_defs + comp_defs

        body = self._make_callable_body(
            body, standalones=standalones,
            stacks=(dm_get_local_info,) + derefs
        )

        subs = {i._C_symbol: FieldFromPointer(i._C_symbol, ctx) for
                i in fields if not isinstance(i.function, AbstractFunction)}
        for t in targets:
            tname = t.name
            subs[constrain_bc_dict[t].counter._C_symbol] = \
                sobjs[f'bcPointsArr_{tname}'].indexed[sobjs[f'k_iter_{tname}']]

        return Uxreplace(subs).visit(body)


class GetDiagonalCallbackMixin:
    """
    Mixin that adds the `GetDiagonal` callback
    """

    def _make_optional_callbacks(self):
        super()._make_optional_callbacks()
        self._make_get_diagonal()

    def _make_get_diagonal(self):
        diag_exprs = self.field_data.diagonal.diag_exprs
        irs, _ = self.rcompile(
            diag_exprs, options={'mpi': False}, sregistry=self.sregistry,
            concretize_mapper=self.concretize_mapper
        )
        objs = self.objs
        body = self._create_get_diagonal_body(List(body=irs.uiet.body))
        cb = self._make_petsc_callable(
            'GetDiagonal', body, parameters=(objs['J'], objs['Y'])
        )
        self._get_diagonal_efunc = cb
        self._efuncs[cb.name] = cb

    def _create_get_diagonal_body(self, body):
        linsolve_expr = self.inject_solve.expr.rhs
        objs = self.objs
        sobjs = self.solver_objs
        target = self.target

        dmda = sobjs['callbackdm']
        ctx = objs['dummyctx']
        op_dm = self._operational_dm
        d_arr = self.field_data.arrays[target]['d']

        body = self.time_dependence.uxreplace_time(body)
        fields = get_user_struct_fields(body)
        self._struct_params.extend(fields)

        extra_decls, ctx_calls = self._ctx_preamble(dmda, ctx)

        mat_get_dm = petsc_call('MatGetDM', [objs['J'], Byref(dmda)])
        dm_get_local_vec = petsc_call('DMGetLocalVector', [op_dm, Byref(objs['yloc'])])
        zero_diag_local = zero_vector(objs['yloc'])
        dm_get_local_info = petsc_call(
            'DMDAGetLocalInfo', [op_dm, Byref(linsolve_expr.localinfo)]
        )
        vec_get_array = petsc_call('VecGetArray', [objs['yloc'], Byref(d_arr._C_symbol)])
        vec_restore_array = petsc_call(
            'VecRestoreArray', [objs['yloc'], Byref(d_arr._C_symbol)]
        )
        dm_local_to_global_begin = petsc_call(
            'DMLocalToGlobalBegin', [op_dm, objs['yloc'], insert_values, objs['Y']]
        )
        dm_local_to_global_end = petsc_call(
            'DMLocalToGlobalEnd', [op_dm, objs['yloc'], insert_values, objs['Y']]
        )
        dm_restore_local_vec = petsc_call(
            'DMRestoreLocalVector', [op_dm, Byref(objs['yloc'])]
        )

        body = body._rebuild(body=body.body + (
            vec_restore_array,
            dm_local_to_global_begin,
            dm_local_to_global_end,
            dm_restore_local_vec,
        ))

        stacks = (dm_get_local_vec, zero_diag_local, vec_get_array, dm_get_local_info)
        derefs = dereference_funcs(ctx, fields)
        struct_definition = (
            [Definition(ctx), Definition(dmda), Definition(objs['yloc'])]
            + extra_decls + [mat_get_dm] + ctx_calls
        )

        body = self._make_callable_body(
            body, standalones=struct_definition, stacks=stacks + derefs
        )
        subs = {i._C_symbol: FieldFromPointer(i._C_symbol, ctx) for i in fields}
        return Uxreplace(subs).visit(body)

    @property
    def get_diagonal_efunc(self):
        return self._get_diagonal_efunc


class CoupledCallbackBuilder(BaseCallbackBuilder):
    def __init__(self, **kwargs):
        self._submatrices_callback = None
        self._destroy_submat_callback = None
        super().__init__(**kwargs)

    @property
    def submatrices_callback(self):
        return self._submatrices_callback

    @property
    def jacobian(self):
        return self.inject_solve.expr.rhs.field_data.jacobian

    @property
    def main_matvec_efunc(self):
        """
        This is the matrix-vector callback associated with the whole Jacobian i.e
        is set in the main kernel via
        `PetscCall(MatShellSetOperation(J,MATOP_MULT,(void (*)(void))MyMatShellMult));`
        """
        return self._main_matvec_efunc

    def _make_core(self):
        for sm in self.field_data.jacobian.nonzero_submatrices:
            self._make_matvec(sm, prefix=f'{sm.name}_JacobianMult')

        self._make_options_callback()
        self._make_whole_matvec()
        self._make_whole_formfunc()
        self._make_optional_callbacks()
        self._make_user_struct_efunc()
        self._create_destroy_submatrix()
        self._create_submatrices()
        self._efuncs['PopulateMatContext'] = self.objs['dummyefunc']

    def _make_whole_matvec(self):
        objs = self.objs
        body = self._whole_matvec_body()

        parameters = (objs['J'], objs['X'], objs['Y'])
        cb = self._make_petsc_callable(
            'WholeJacobianMult', List(body=body), parameters=parameters
        )
        self._main_matvec_efunc = cb
        self._efuncs[cb.name] = cb

    def _whole_matvec_body(self):
        objs = self.objs
        sobjs = self.solver_objs

        jctx = objs['ljacctx']
        ctx_main = petsc_call('MatShellGetContext', [objs['J'], Byref(jctx)])

        nonzero_submats = self.jacobian.nonzero_submatrices

        zero_y_memory = zero_vector(objs['Y'])

        calls = ()
        for sm in nonzero_submats:
            name = sm.name
            ctx = sobjs[f'{name}ctx']
            X = sobjs[f'{name}X']
            Y = sobjs[f'{name}Y']
            rows = objs['rows'].base
            cols = objs['cols'].base
            sm_indexed = objs['Submats'].indexed[sm.linear_idx]

            calls += (
                DummyExpr(sobjs[name], FieldFromPointer(sm_indexed, jctx)),
                petsc_call('MatShellGetContext', [sobjs[name], Byref(ctx)]),
                petsc_call(
                    'VecGetSubVector',
                    [objs['X'], Deref(FieldFromPointer(cols, ctx)), Byref(X)]
                ),
                petsc_call(
                    'VecGetSubVector',
                    [objs['Y'], Deref(FieldFromPointer(rows, ctx)), Byref(Y)]
                ),
                petsc_call('MatMult', [sobjs[name], X, Y]),
                petsc_call(
                    'VecRestoreSubVector',
                    [objs['X'], Deref(FieldFromPointer(cols, ctx)), Byref(X)]
                ),
                petsc_call(
                    'VecRestoreSubVector',
                    [objs['Y'], Deref(FieldFromPointer(rows, ctx)), Byref(Y)]
                ),
            )
        body = (ctx_main, zero_y_memory, BlankLine) + calls
        return self._make_callable_body(body)

    def _make_whole_formfunc(self):
        objs = self.objs
        F_exprs = self.field_data.residual.F_exprs
        # Compile `F_exprs` into an IET via recursive compilation
        irs, _ = self.rcompile(
            F_exprs, options={'mpi': False}, sregistry=self.sregistry,
            concretize_mapper=self.concretize_mapper
        )
        body = self._whole_formfunc_body(List(body=irs.uiet.body))

        parameters = (objs['snes'], objs['X'], objs['F'], objs['dummyptr'])
        cb = self._make_petsc_callable(
            'WholeFormFunc', body, parameters=parameters
        )

        self._F_efunc = cb
        self._efuncs[cb.name] = cb

    def _whole_formfunc_body(self, body):
        linsolve_expr = self.inject_solve.expr.rhs
        objs = self.objs
        sobjs = self.solver_objs

        dmda = sobjs['callbackdm']
        ctx = objs['dummyctx']

        body = self.time_dependence.uxreplace_time(body)

        fields = get_user_struct_fields(body)
        self._struct_params.extend(fields)

        # Process body with bundles for residual callback
        bundles = sobjs['bundles']
        fbundle = bundles['f']
        xbundle = bundles['x']

        body = self.residual_bundle(body, bundles)

        dm_cast = DummyExpr(dmda, DMCast(objs['dummyptr']), init=True)

        dm_get_app_context = petsc_call(
            'DMGetApplicationContext', [dmda, Byref(ctx._C_symbol)]
        )

        zero_f_memory = zero_vector(objs['F'])

        dm_get_local_xvec = petsc_call(
            'DMGetLocalVector', [dmda, Byref(objs['xloc'])]
        )

        global_to_local_begin = petsc_call('DMGlobalToLocalBegin', [
            dmda, objs['X'], insert_values, objs['xloc']
        ])

        global_to_local_end = petsc_call('DMGlobalToLocalEnd', [
            dmda, objs['X'], insert_values, objs['xloc']
        ])

        dm_get_local_yvec = petsc_call(
            'DMGetLocalVector', [dmda, Byref(objs['floc'])]
        )

        vec_get_array_f = petsc_call(
            'VecGetArray', [objs['floc'], Byref(fbundle.vector._C_symbol)]
        )

        vec_get_array_x = petsc_call(
            'VecGetArray', [objs['xloc'], Byref(xbundle.vector._C_symbol)]
        )

        dm_get_local_info = petsc_call(
            'DMDAGetLocalInfo', [dmda, Byref(linsolve_expr.localinfo)]
        )

        vec_restore_array_f = petsc_call(
            'VecRestoreArray', [objs['floc'], Byref(fbundle.vector._C_symbol)]
        )

        vec_restore_array_x = petsc_call(
            'VecRestoreArray', [objs['xloc'], Byref(xbundle.vector._C_symbol)]
        )

        dm_local_to_global_begin = petsc_call('DMLocalToGlobalBegin', [
            dmda, objs['floc'], add_values, objs['F']
        ])

        dm_local_to_global_end = petsc_call('DMLocalToGlobalEnd', [
            dmda, objs['floc'], add_values, objs['F']
        ])

        dm_restore_local_xvec = petsc_call(
            'DMRestoreLocalVector', [dmda, Byref(objs['xloc'])]
        )

        dm_restore_local_yvec = petsc_call(
            'DMRestoreLocalVector', [dmda, Byref(objs['floc'])]
        )

        body = body._rebuild(
            body=body.body +
            (vec_restore_array_f,
             vec_restore_array_x,
             dm_local_to_global_begin,
             dm_local_to_global_end,
             dm_restore_local_xvec,
             dm_restore_local_yvec)
        )

        stacks = (
            zero_f_memory,
            dm_get_local_xvec,
            global_to_local_begin,
            global_to_local_end,
            dm_get_local_yvec,
            vec_get_array_f,
            vec_get_array_x,
            dm_get_local_info
        )

        # Dereference function data in struct
        derefs = dereference_funcs(ctx, fields)

        # Force the struct definition to appear at the very start, since
        # stacks, allocs etc may rely on its information
        struct_definition = [Definition(ctx), dm_cast, dm_get_app_context]

        f_soa = PointerCast(fbundle)
        x_soa = PointerCast(xbundle)

        formfunc_body = self._make_callable_body(
            body,
            standalones=struct_definition,
            stacks=stacks+derefs,
            casts=(f_soa, x_soa),
        )
        # Replace non-function data with pointer to data in struct
        subs = {i._C_symbol: FieldFromPointer(i._C_symbol, ctx) for i in fields}

        return Uxreplace(subs).visit(formfunc_body)

    def _create_destroy_submatrix(self):
        """
        Each submatrix has a PetscMalloc'd context attached via MatShellSetContext
        that PETSc's default MatDestroy won't free, so we register a custom destroy.
        """
        objs = self.objs

        get_ctx = petsc_call(
            'MatShellGetContext', [objs['J'], Byref(objs['subctx'])]
        )

        free_ctx = petsc_call(
            'PetscFree', [objs['subctx']]
        )

        body = self._make_callable_body((get_ctx, free_ctx))

        cb = self._make_petsc_callable(
            'DestroySubMatrixCtx', body, parameters=(objs['J']))

        self._destroy_submat_callback = cb
        self._efuncs[cb.name] = cb

    def _create_submatrices(self):
        body = self._submat_callback_body()
        objs = self.objs
        params = (
            objs['J'],
            objs['nfields'],
            objs['irow'],
            objs['icol'],
            objs['matreuse'],
            objs['Submats'],
        )
        cb = self._make_petsc_callable(
            'MatCreateSubMatrices', body, parameters=params)

        self._submatrices_callback = cb
        self._efuncs[cb.name] = cb

    def _submat_callback_body(self):
        objs = self.objs
        sobjs = self.solver_objs

        n_submats = DummyExpr(
            objs['nsubmats'], Mul(objs['nfields'], objs['nfields'])
        )

        malloc_submats = petsc_call(
            'PetscCalloc1', [objs['nsubmats'], objs['Submats']._C_symbol]
        )

        mat_get_dm = petsc_call('MatGetDM', [objs['J'], Byref(sobjs['callbackdm'])])

        dm_get_app = petsc_call(
            'DMGetApplicationContext', [sobjs['callbackdm'], Byref(objs['dummyctx'])]
        )

        get_ctx = petsc_call('MatShellGetContext', [objs['J'], Byref(objs['ljacctx'])])

        dm_get_info = petsc_call(
            'DMDAGetInfo', [
                sobjs['callbackdm'], Null, Null, Null,
                Null, Null, Null, Null, Byref(objs['dof']), Null, Null, Null, Null, Null
            ]
        )

        ptr = DummyExpr(
            objs['submat_arr']._C_symbol, Deref(objs['Submats']._C_symbol), init=True
        )

        i = Dimension(name='i')
        tvec = sobjs['tmpvec']

        row_idx = DummyExpr(objs['rowidx'], IntDiv(i, objs['dof']))
        col_idx = DummyExpr(objs['colidx'], Mod(i, objs['dof']))

        # Query global and local sizes from each sub-DM via a temporary Vec.
        get_row_vec = petsc_call(
            'DMGetGlobalVector', [objs['Subdms'].indexed[objs['rowidx']], Byref(tvec)]
        )
        get_row_size = petsc_call(
            'VecGetSize', [tvec, Byref(objs['subblockrows'])]
        )
        get_row_local_size = petsc_call(
            'VecGetLocalSize', [tvec, Byref(objs['sublocalrows'])]
        )
        restore_row_vec = petsc_call(
            'DMRestoreGlobalVector', [objs['Subdms'].indexed[objs['rowidx']], Byref(tvec)]
        )
        get_col_vec = petsc_call(
            'DMGetGlobalVector', [objs['Subdms'].indexed[objs['colidx']], Byref(tvec)]
        )
        get_col_size = petsc_call(
            'VecGetSize', [tvec, Byref(objs['subblockcols'])]
        )
        get_col_local_size = petsc_call(
            'VecGetLocalSize', [tvec, Byref(objs['sublocalcols'])]
        )
        restore_col_vec = petsc_call(
            'DMRestoreGlobalVector', [objs['Subdms'].indexed[objs['colidx']], Byref(tvec)]
        )

        petsc_obj_comm = Call('PetscObjectComm', arguments=[PetscObjectCast(objs['J'])])
        mat_create = petsc_call('MatCreate', [petsc_obj_comm, Byref(objs['block'])])

        mat_set_sizes = petsc_call(
            'MatSetSizes', [
                objs['block'], objs['sublocalrows'], objs['sublocalcols'],
                objs['subblockrows'], objs['subblockcols']
            ]
        )

        mat_set_type = petsc_call('MatSetType', [objs['block'], 'MATSHELL'])

        malloc = petsc_call('PetscMalloc1', [1, Byref(objs['subctx'])])

        deref_subdm = Dereference(objs['Subdms'], objs['ljacctx'])

        set_rows = DummyExpr(
            FieldFromPointer(objs['rows'].base, objs['subctx']),
            Byref(objs['irow'].indexed[objs['rowidx']])
        )
        set_cols = DummyExpr(
            FieldFromPointer(objs['cols'].base, objs['subctx']),
            Byref(objs['icol'].indexed[objs['colidx']])
        )
        dm_set_ctx = petsc_call(
            'DMSetApplicationContext', [
                objs['Subdms'].indexed[objs['rowidx']], objs['dummyctx']
            ]
        )
        matset_dm = petsc_call('MatSetDM', [
            objs['block'], objs['Subdms'].indexed[objs['rowidx']]
        ])

        set_ctx = petsc_call('MatShellSetContext', [objs['block'], objs['subctx']])

        destroy_cb = self._destroy_submat_callback.name

        set_destroy_mat_op = petsc_call(
            'MatShellSetOperation',
            [
                objs['block'],
                'MATOP_DESTROY',
                MatShellSetOp(destroy_cb, void, void),
            ],
        )

        mat_setup = petsc_call('MatSetUp', [objs['block']])

        assign_block = DummyExpr(objs['submat_arr'].indexed[i], objs['block'])

        iter_body = (
            row_idx,
            col_idx,
            get_row_vec,
            get_row_size,
            get_row_local_size,
            restore_row_vec,
            get_col_vec,
            get_col_size,
            get_col_local_size,
            restore_col_vec,
            mat_create,
            mat_set_sizes,
            mat_set_type,
            malloc,
            set_rows,
            set_cols,
            dm_set_ctx,
            matset_dm,
            set_ctx,
            set_destroy_mat_op,
            mat_setup,
            assign_block
        )

        upper_bound = objs['nsubmats'] - 1
        iteration = Iteration(List(body=iter_body), i, upper_bound)

        nonzero_submats = self.jacobian.nonzero_submatrices
        matvec_lookup = {mv.name.split('_')[0]: mv for mv in self.J_efuncs}

        matmult_op = [
            petsc_call(
                'MatShellSetOperation',
                [
                    objs['submat_arr'].indexed[sb.linear_idx],
                    'MATOP_MULT',
                    MatShellSetOp(matvec_lookup[sb.name].name, void, void),
                ],
            )
            for sb in nonzero_submats if sb.name in matvec_lookup
        ]

        body = [
            n_submats,
            malloc_submats,
            mat_get_dm,
            dm_get_app,
            dm_get_info,
            ptr,
            BlankLine,
            iteration,
        ] + matmult_op
        return self._make_callable_body(tuple(body), stacks=(get_ctx, deref_subdm))

    def residual_bundle(self, body, bundles):
        """
        Replaces PetscArrays in `body` with PetscBundle struct field accesses
        (e.g., f_v[ix][iy] -> f_bundle[ix][iy].v).
        Example:
            f_v[ix][iy] = x_v[ix][iy];
            f_u[ix][iy] = x_u[ix][iy];
        becomes:
            f_bundle[ix][iy].v = x_bundle[ix][iy].v;
            f_bundle[ix][iy].u = x_bundle[ix][iy].u;
        NOTE: This is used because the data is interleaved for
        multi-component DMDAs in PETSc.
        """
        mapper = bundles['bundle_mapper']
        indexeds = FindSymbols('indexeds').visit(body)
        subs = {}

        for i in indexeds:
            if i.base in mapper:
                bundle = mapper[i.base]
                index = bundles['target_indices'][i.function.target]
                index = (index,) + i.indices
                subs[i] = bundle.__getitem__(index)

        body = Uxreplace(subs).visit(body)
        return body


class MultigridCallbackMixin:

    @property
    def multigrid_metadata(self):
        return self.solve_expr.multigrid_metadata

    def _make_core(self):
        super()._make_core()
        self._make_shell_ctx()
        self._make_create_matrix()
        self._make_create_global_vector()
        self._make_create_local_vector()
        self._make_refine()
        self._make_coarsen()
        # TODO: move this stuff to a different location
        self.solver_objs['sctxc'] = ShellStruct(
            name='sctxc', pname='ShellCtx', fields=[], modifier=' *', liveness='lazy'
        )
        self.solver_objs['sctxf'] = ShellStruct(
            name='sctxf', pname='ShellCtx', fields=[], modifier=' *', liveness='lazy'
        )
        userctx = self.solver_objs['userctx']
        uctx_c = self.solver_objs['uctx_c'] = UserCtxArray(
            name='uctx_c', pname=userctx.pname, fields=[], modifier='*'
        )
        uctx_f = self.solver_objs['uctx_f'] = UserCtxArray(
            name='uctx_f', pname=userctx.pname, fields=[], modifier='*'
        )
        dmc = self.solver_objs['dmc']
        dmf = self.solver_objs['dmf']
        pctx_fields = [dmc, dmf, uctx_c, uctx_f]
        if self.multigrid_metadata.full_weighting:
            pctx_fields.append(self.solver_objs['row_sum'])
        self.solver_objs['pctx'] = ProlongCtx(
            name='pctx', fields=pctx_fields, destroy=False
        )

        self._make_interpolation_matmult()
        self._make_interpolation_destroy()
        self._make_interpolation()
        self._make_restriction_matmult()
        self._make_restriction()
        self._make_dm_shell()

    def _uxreplace_efuncs(self):
        efuncs = super()._uxreplace_efuncs()
        sctx = self.solver_objs['sctx']
        callback_sctx = CallbackShellStruct(
            name=sctx.name,
            pname=sctx.pname,
            fields=[],
            liveness='lazy',
            modifier=' *',
            parent=sctx
        )
        visitor = Uxreplace({
            self.objs['dummysctx']: callback_sctx,
            self.objs['dummyall_ctx']: self.solver_objs['all_ctx']._C_symbol,
        })
        return {k: visitor.visit(v) for k, v in efuncs.items()}

    def _make_user_struct_efunc(self):
        super()._make_user_struct_efunc()
        userctx = self.solver_objs['userctx']
        self.solver_objs['all_ctx'] = UserCtxArray(
            name=self.sregistry.make_name(prefix='all_ctx'),
            pname=userctx.pname,
            fields=[],
            modifier='*'
        )

    def _make_shell_ctx(self):
        """
        Assigns all fields of a ShellCtx struct. Called once per level during
        Kernel setup when pre-building all DMDAs and shells upfront.
        """
        all_ctx = self.solver_objs['all_ctx']
        da = self.objs['da']
        level = self.solver_objs['grid_level']
        n_levels = self.multigrid_metadata.hierarchy.nlevels

        all_da = self.solver_objs['all_da'] = PointerDM(
            name=self.sregistry.make_name(prefix='all_da'),
            nindices=n_levels
        )
        all_shells = self.solver_objs['all_shells'] = PointerDM(
            name=self.sregistry.make_name(prefix='all_shells'),
            nindices=n_levels
        )

        sctx = self.solver_objs['sctx'] = ShellStruct(
            name=self.sregistry.make_name(prefix='sctx'),
            pname='ShellCtx',
            fields=[da, level, all_ctx, all_da, all_shells],
            modifier=' *',
            liveness='lazy'
        )
        self.solver_objs['sctxnew'] = ShellStruct(
            name=self.sregistry.make_name(prefix='sctxnew'),
            pname=sctx.pname,
            fields=[],
            modifier=' *',
            liveness='lazy'
        )
        body = [
            DummyExpr(FieldFromPointer(da, sctx), da),
            DummyExpr(FieldFromPointer(level, sctx), level),
            DummyExpr(FieldFromPointer(all_ctx._C_symbol, sctx), all_ctx._C_symbol),
            DummyExpr(FieldFromPointer(all_da._C_symbol, sctx), all_da._C_symbol),
            DummyExpr(FieldFromPointer(all_shells._C_symbol, sctx), all_shells._C_symbol),
        ]
        callable_body = self._make_callable_body(body)
        cb = self._make_petsc_callable(
            'MakeShellCtx', callable_body,
            parameters=(da, level, all_ctx, all_da, all_shells, sctx)
        )
        self._make_shell_ctx_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def make_shell_ctx_efunc(self):
        return self._make_shell_ctx_efunc

    def _make_dm_shell(self):
        """
        """
        sobjs = self.solver_objs

        dm_shell_out = sobjs['shell_out']
        shell_context = sobjs['sctx']
        petsc_obj_comm = Call('PetscObjectComm', arguments=[PetscObjectCast(
            FieldFromPointer(self.objs['da'], shell_context)
        )])
        body = [
            petsc_call('DMShellCreate', [petsc_obj_comm, dm_shell_out]),
            petsc_call('DMShellSetContext', [Deref(dm_shell_out), shell_context]),
            petsc_call(
                'DMShellSetCreateMatrix',
                [Deref(dm_shell_out), PetscCallback(self.make_create_matrix_efunc.name)]
            ),
            petsc_call(
                'DMShellSetCreateGlobalVector',
                [Deref(dm_shell_out),
                 PetscCallback(self.make_create_global_vector_efunc.name)]
            ),
            petsc_call(
                'DMShellSetCreateLocalVector',
                [Deref(dm_shell_out),
                 PetscCallback(self.make_create_local_vector_efunc.name)]
            ),
            petsc_call(
                'DMShellSetRefine',
                [Deref(dm_shell_out), PetscCallback(self.make_refine_efunc.name)]
            ),
            petsc_call(
                'DMShellSetCoarsen',
                [Deref(dm_shell_out), PetscCallback(self.make_coarsen_efunc.name)]
            ),
            petsc_call(
                'DMShellSetCreateInterpolation',
                [Deref(dm_shell_out), PetscCallback(self.make_interpolation_efunc.name)]
            ),
            petsc_call(
                'DMShellSetCreateRestriction',
                [Deref(dm_shell_out), PetscCallback(self.make_restriction_efunc.name)]
            ),
        ]
        callable_body = self._make_callable_body(body)
        cb = PETScCallable(
            self._dm_shell_create_name,
            callable_body,
            retval=self.objs['err'],
            parameters=(shell_context, dm_shell_out)
        )
        self._make_dm_shell_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def make_dm_shell_efunc(self):
        return self._make_dm_shell_efunc

    def _make_create_matrix(self):
        """
        """
        sobjs = self.solver_objs

        dm_shell = sobjs['callback_shell']
        dummysctx = self.objs['dummysctx']
        mat = sobjs['mat_ptr']

        matvec = self.main_matvec_efunc

        body = [
            petsc_call('DMShellGetContext', [dm_shell, Byref(dummysctx)]),
            petsc_call('DMSetMatType', [self._operational_dm, 'MATSHELL']),
            petsc_call('DMCreateMatrix', [self._operational_dm, mat]),
            petsc_call('MatSetDM', [Deref(mat), dm_shell]),
            petsc_call(
                'MatShellSetOperation',
                [Deref(mat), 'MATOP_MULT', MatShellSetOp(matvec.name, void, void)]
            ),
            petsc_call(
                'MatShellSetOperation',
                [Deref(mat), 'MATOP_GET_DIAGONAL',
                 MatShellSetOp(self.get_diagonal_efunc.name, void, void)]
            ),
        ]
        callable_body = self._make_callable_body(body)
        cb = self._make_petsc_callable(
            'CreateMatrix', callable_body,
            parameters=(dm_shell, mat)
        )
        self._make_create_matrix_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def make_create_matrix_efunc(self):
        return self._make_create_matrix_efunc

    def _make_create_global_vector(self):
        """
        """
        dm_shell = self.solver_objs['callback_shell']
        dummysctx = self.objs['dummysctx']
        vec = self.solver_objs['vec']
        body = [
            petsc_call('DMShellGetContext', [dm_shell, Byref(dummysctx)]),
            petsc_call('DMCreateGlobalVector', [self._operational_dm, vec]),
            petsc_call('VecSetDM', [Deref(vec), dm_shell])
        ]
        callable_body = self._make_callable_body(body)
        cb = self._make_petsc_callable(
            'CreateGlobalVector', callable_body,
            parameters=(dm_shell, vec)
        )
        self._make_create_global_vector_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def make_create_global_vector_efunc(self):
        return self._make_create_global_vector_efunc

    def _make_create_local_vector(self):
        """
        """
        dm_shell = self.solver_objs['callback_shell']
        dummysctx = self.objs['dummysctx']
        vec = self.solver_objs['vec']
        body = [
            petsc_call('DMShellGetContext', [dm_shell, Byref(dummysctx)]),
            petsc_call('DMCreateLocalVector', [self._operational_dm, vec]),
            petsc_call('VecSetDM', [Deref(vec), dm_shell])
        ]
        callable_body = self._make_callable_body(body)
        cb = self._make_petsc_callable(
            'CreateLocalVector', callable_body,
            parameters=(dm_shell, vec)
        )
        self._make_create_local_vector_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def make_create_local_vector_efunc(self):
        return self._make_create_local_vector_efunc

    def _make_refine(self):
        """
        Trivial: return the pre-built finer shell from sctx->all_shells[level-1].
        """
        shellc = self.solver_objs['shellc']
        shellf = self.solver_objs['shellf_ptr']
        dummysctx = self.objs['dummysctx']
        all_shells = self.solver_objs['all_shells']
        level = self.solver_objs['grid_level']

        # Pre-reserve the name so _make_dm_shell can use it for UserDMShellCreate.
        self._dm_shell_create_name = self.sregistry.make_name(prefix='UserDMShellCreate')

        body = [
            petsc_call('DMShellGetContext', [shellc, Byref(dummysctx)]),
            DummyExpr(
                Deref(shellf),
                IndexedPointer(
                    FieldFromPointer(all_shells._C_symbol, dummysctx),
                    FieldFromPointer(level, dummysctx) - 1
                )
            ),
            petsc_call('PetscObjectReference', [PetscObjectCast(Deref(shellf))]),
        ]
        callable_body = self._make_callable_body(body)
        cb = self._make_petsc_callable(
            'Refine', callable_body,
            parameters=(shellc, self.solver_objs['mpi_comm'], shellf)
        )
        self._make_refine_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def make_refine_efunc(self):
        return self._make_refine_efunc

    def _make_coarsen(self):
        """
        Trivial: return the pre-built coarser shell from sctx->all_shells[level+1].
        """
        shellc = self.solver_objs['shellc_ptr']
        shellf = self.solver_objs['shellf']
        dummysctx = self.objs['dummysctx']
        all_shells = self.solver_objs['all_shells']
        level = self.solver_objs['grid_level']

        body = [
            petsc_call('DMShellGetContext', [shellf, Byref(dummysctx)]),
            DummyExpr(
                Deref(shellc),
                IndexedPointer(
                    FieldFromPointer(all_shells._C_symbol, dummysctx),
                    FieldFromPointer(level, dummysctx) + 1
                )
            ),
            petsc_call('PetscObjectReference', [PetscObjectCast(Deref(shellc))]),
        ]
        callable_body = self._make_callable_body(body)
        cb = self._make_petsc_callable(
            'Coarsen', callable_body,
            parameters=(shellf, self.solver_objs['mpi_comm'], shellc)
        )
        self._make_coarsen_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def make_coarsen_efunc(self):
        return self._make_coarsen_efunc

    def _zero_essential_bc_eqs(self, array):
        """
        Equations that zero `array` on the points of the `EssentialBC`s.

        On these points the multigrid correction is zero, so each transfer
        zeroes them in its output, as Firedrake does: the interpolation in
        the fine output, and the restriction in the coarse output. This keeps
        the coarse grid correction consistent with the coarse operators, whose
        interior rows already exclude the boundary columns (`ZeroColumn`).

        TOOD: FX ME - should work for Border
        Constrained `EssentialBC`s are not in the global vectors, so they need
        nothing. `SubDomainSet`s (e.g. a `Border`) are not yet carried to the
        coarse levels, so they are skipped.
        """
        constrain_bc = self.field_data.constrain_bc or {}
        constrained = {
            e.subdomain for cbc in constrain_bc.values()
            for e in cbc.point_bc_exprs
        }
        subdomains = filter_ordered(
            m.subdomain for m in self.field_data.jacobian.matvecs
            if isinstance(m, ZeroRow)
        )
        return [
            Eq(array, 0., subdomain=s) for s in subdomains
            if s not in constrained and not isinstance(s, SubDomainSet)
        ]

    def _make_interpolation_matmult(self, prefix='InterpolationMult'):
        # grab interpolation equations, then zero the fine output on the
        # EssentialBC points
        interpolation = self.multigrid_metadata.interpolation
        eqns = list(interpolation.interp_eqs) \
            + self._zero_essential_bc_eqs(interpolation.yf)
        irs, _ = self.rcompile(
            eqns, options={'mpi': False}, sregistry=self.sregistry,
            concretize_mapper=self.concretize_mapper
        )
        body = self._create_interpolation_matvec_body(
            List(body=irs.uiet.body),
        )
        sobjs = self.solver_objs
        cb = self._make_petsc_callable(
            prefix, body, parameters=(sobjs['mat'], sobjs['xcoarse'], sobjs['yfine'])
        )
        self._interpolation_matmult_efunc = cb
        self._efuncs[cb.name] = cb

    # TODO: there is a lot of overlap here with _make_matvec_body()
    # TODO: do I need to use dummmy structs in case new symbols are generated?
    # TODO: really simplify the structs in all the petsc lowering....
    def _create_interpolation_matvec_body(self, body):
        sobjs = self.solver_objs
        objs = self.objs
        pctx = sobjs['pctx']
        dmc = FieldFromPointer(sobjs['dmc'], pctx)
        dmf = FieldFromPointer(sobjs['dmf'], pctx)

        # Interpolation loops over the fine points, so its loop bounds and
        # SubDomain thicknesses come from the fine level's context
        return self._create_grid_transfer_body(
            body,
            read_dm=dmc, read_glob=sobjs['xcoarse'], read_local=objs['xloc'],
            write_dm=dmf, write_glob=sobjs['yfine'], write_local=objs['yloc'],
            zero_read_local=True, ctx=sobjs['uctx_f'],
        )

    def _create_restriction_matvec_body(self, body):
        sobjs = self.solver_objs
        objs = self.objs
        pctx = sobjs['pctx']
        dmc = FieldFromPointer(sobjs['dmc'], pctx)
        dmf = FieldFromPointer(sobjs['dmf'], pctx)
        extra_get_restore = ()
        if self.multigrid_metadata.full_weighting:
            row_sum_vec = FieldFromPointer(sobjs['row_sum'], pctx)
            row_sum_array = self.multigrid_metadata.interpolation.row_sum
            extra_get_restore = ((row_sum_vec, row_sum_array._C_symbol),)
        return self._create_grid_transfer_body(
            body,
            read_dm=dmf, read_glob=sobjs['yfine'], read_local=objs['yloc'],
            write_dm=dmc, write_glob=sobjs['xcoarse'], write_local=objs['xloc'],
            zero_read_local=True,
            extra_get_restore=extra_get_restore,
        )

    # TODO: clean up args......
    def _create_grid_transfer_body(self, body, read_dm, read_glob,
                                   read_local, write_dm, write_glob,
                                   write_local, zero_read_local=False,
                                   scatter_mode=None, extra_get_restore=(),
                                   ctx=None):
        """
        Shared body builder for InterpolationMult and RestrictionMult.

        Each transfer loops over the points of its output level, and `ctx` is
        the user context of that level (default: the coarse level, as for the
        restriction). All struct fields except the global starts are read
        from it.
        """
        if scatter_mode is None:
            scatter_mode = insert_values

        multigrid_metadata = self.multigrid_metadata.interpolation
        objs = self.objs
        sobjs = self.solver_objs

        xlocal = objs['xloc']
        ylocal = objs['yloc']
        pctx = sobjs['pctx']
        uctx_c = sobjs['uctx_c']
        x_matvec = multigrid_metadata.xc
        y_matvec = multigrid_metadata.yf

        body = self.time_dependence.uxreplace_time(body)
        fields = get_user_struct_fields(body)

        # Always need both coarse and fine DMs for DMDAGetLocalInfo
        dmc = FieldFromPointer(sobjs['dmc'], pctx)
        dmf = FieldFromPointer(sobjs['dmf'], pctx)

        shell_get_context = petsc_call('MatShellGetContext', [sobjs['mat'], Byref(pctx)])

        dm_get_local_readvec = petsc_call(
            'DMGetLocalVector', [read_dm, Byref(read_local)]
        )
        zero_read = zero_vector(read_local)
        global_to_local_begin = petsc_call(
            'DMGlobalToLocalBegin', [read_dm, read_glob, insert_values, read_local]
        )
        global_to_local_end = petsc_call(
            'DMGlobalToLocalEnd', [read_dm, read_glob, insert_values, read_local]
        )

        dm_get_local_writevec = petsc_call(
            'DMGetLocalVector', [write_dm, Byref(write_local)]
        )
        zero_write = zero_vector(write_local)

        vec_get_array_y = petsc_call('VecGetArray', [ylocal, Byref(y_matvec._C_symbol)])
        vec_get_array_x = petsc_call('VecGetArray', [xlocal, Byref(x_matvec._C_symbol)])

        extra_gets = tuple(
            petsc_call('VecGetArray', [vec, Byref(arr)]) for vec, arr in extra_get_restore
        )
        extra_restores = tuple(
            petsc_call('VecRestoreArray', [vec, Byref(arr)])
            for vec, arr in extra_get_restore
        )

        dm_get_coarse_local_info = petsc_call(
            'DMDAGetLocalInfo', [dmc, Byref(multigrid_metadata.coarse_localinfo)]
        )
        dm_get_fine_local_info = petsc_call(
            'DMDAGetLocalInfo', [dmf, Byref(multigrid_metadata.fine_localinfo)]
        )

        vec_restore_array_y = petsc_call(
            'VecRestoreArray', [ylocal, Byref(y_matvec._C_symbol)]
        )
        vec_restore_array_x = petsc_call(
            'VecRestoreArray', [xlocal, Byref(x_matvec._C_symbol)]
        )

        dm_local_to_global_begin = petsc_call(
            'DMLocalToGlobalBegin', [write_dm, write_local, scatter_mode, write_glob]
        )
        dm_local_to_global_end = petsc_call(
            'DMLocalToGlobalEnd', [write_dm, write_local, scatter_mode, write_glob]
        )

        dm_restore_local_readvec = petsc_call(
            'DMRestoreLocalVector', [read_dm, Byref(read_local)]
        )
        dm_restore_local_writevec = petsc_call(
            'DMRestoreLocalVector', [write_dm, Byref(write_local)]
        )

        # TODO: Some of the calls are placed in the `stacks` argument of the
        # `CallableBody` to ensure that they precede the `cast` statements. The
        # 'casts' depend on the calls, so this order is necessary. By doing this,
        # you avoid having to manually construct the `casts` and can allow
        # Devito to handle their construction. This is a temporary solution and
        # should be revisited
        body = body._rebuild(
            body=body.body + (
                vec_restore_array_y,
                vec_restore_array_x,
            ) + extra_restores + (
                dm_local_to_global_begin,
                dm_local_to_global_end,
                dm_restore_local_readvec,
                dm_restore_local_writevec,
            )
        )

        read_stacks = (zero_read, global_to_local_begin, global_to_local_end) \
            if zero_read_local else (global_to_local_begin, global_to_local_end)

        stacks = (
            (dm_get_local_readvec,)
            + read_stacks
            + (
                dm_get_local_writevec,
                zero_write,
                vec_get_array_y,
                vec_get_array_x,
            ) + extra_gets + (
                dm_get_coarse_local_info,
                dm_get_fine_local_info,
            )
        )
        # Force the struct definition to appear at the very start, since
        # stacks, allocs etc may rely on its information
        struct_definition = [Definition(pctx), shell_get_context]

        derefs = dereference_funcs(pctx, fields)
        body = self._make_callable_body(
            body, standalones=struct_definition, stacks=stacks + derefs
        )

        uctx_f = sobjs['uctx_f']
        glb_start_syms_f = self.multigrid_metadata.interpolation.glb_start_syms_f
        subs = {}
        for i in fields:
            if isinstance(i, GlobalStartScalar):
                ptr = uctx_f if i in glb_start_syms_f else uctx_c
                subs[i._C_symbol] = FieldFromPointer(
                    i.root, FieldFromPointer(ptr._C_symbol, pctx)
                )
                if i in glb_start_syms_f:
                    self._struct_params.append(
                        GlobalStartScalar(i.root.name, dim=i._dim,
                                          distributor=i._distributor, root=i.root)
                    )
            else:
                subs[i._C_symbol] = FieldFromPointer(
                    i._C_symbol, FieldFromPointer((ctx or uctx_c)._C_symbol, pctx)
                )
                self._struct_params.append(i)
        body = Uxreplace(subs).visit(body)
        return body

    @property
    def interpolation_matmult_efunc(self):
        return self._interpolation_matmult_efunc

    def _make_interpolation_destroy(self):
        """
        """
        pctx = ProlongCtx(name='pctx', fields=[], destroy=True)
        mat = self.solver_objs['mat']
        body = [
            petsc_call('MatShellGetContext', [mat, Byref(pctx)]),
        ]
        callable_body = self._make_callable_body(body)
        cb = self._make_petsc_callable(
            'InterpolationDestroy', callable_body,
            parameters=(mat)
        )
        self._interpolation_destroy_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def interpolation_destroy_efunc(self):
        return self._interpolation_destroy_efunc

    def _make_interpolation(self):
        """
        """
        shellc = self.solver_objs['shellc']
        shellf = self.solver_objs['shellf']
        dmc = self.solver_objs['dmc']
        dmf = self.solver_objs['dmf']
        da = self.objs['da']
        all_ctx = self.solver_objs['all_ctx']
        sctxc = self.solver_objs['sctxc']
        sctxf = self.solver_objs['sctxf']
        uctx_c = self.solver_objs['uctx_c']
        uctx_f = self.solver_objs['uctx_f']
        pctx = self.solver_objs['pctx']
        mat = self.solver_objs['mat_ptr']
        vec = self.solver_objs['vec']
        level = self.solver_objs['grid_level']
        fsize = self.solver_objs['finesize']
        csize = self.solver_objs['coarsesize']
        tmpvec = self.solver_objs['tmpvec']
        petsc_obj_comm = Call('PetscObjectComm', arguments=[PetscObjectCast(shellc)])
        matmult_name = self._interpolation_matmult_efunc.name
        destroy_name = self._interpolation_destroy_efunc.name

        body = [
            petsc_call('DMShellGetContext', [shellc, Byref(sctxc)]),
            petsc_call('DMShellGetContext', [shellf, Byref(sctxf)]),
            petsc_call('PetscMalloc1', [1, Byref(pctx)]),
            DummyExpr(FieldFromPointer(dmc, pctx), FieldFromPointer(da, sctxc)),
            DummyExpr(FieldFromPointer(dmf, pctx), FieldFromPointer(da, sctxf)),
            DummyExpr(
                FieldFromPointer(uctx_c._C_symbol, pctx),
                FieldFromPointer(all_ctx.indexed[FieldFromPointer(level, sctxc)],
                                 Byref(sctxc))
            ),
            DummyExpr(
                FieldFromPointer(uctx_f._C_symbol, pctx),
                FieldFromPointer(all_ctx.indexed[FieldFromPointer(level, sctxf)],
                                 Byref(sctxf))
            ),
            *query_local_size(FieldFromPointer(dmf, pctx), fsize, tmpvec),
            *query_local_size(FieldFromPointer(dmc, pctx), csize, tmpvec),
            petsc_call(
                'MatCreateShell',
                [petsc_obj_comm, fsize, csize, 'PETSC_DECIDE', 'PETSC_DECIDE', pctx, mat]
            ),
            petsc_call(
                'MatShellSetOperation',
                [Deref(mat), 'MATOP_MULT', MatShellSetOp(matmult_name, void, void)]
            ),
            petsc_call(
                'MatShellSetOperation',
                [Deref(mat), 'MATOP_DESTROY', MatShellSetOp(destroy_name, void, void)]
            ),
            # No scaling vector
            Conditional(vec, DummyExpr(Deref(vec), Null)),
        ]

        callable_body = self._make_callable_body(
            body, standalones=(Definition(sctxc), Definition(sctxf))
        )
        cb = self._make_petsc_callable(
            'CreateInterpolation', callable_body,
            parameters=(shellc, shellf, mat, vec)
        )
        self._make_interpolation_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def make_interpolation_efunc(self):
        return self._make_interpolation_efunc

    def _make_restriction_matmult(self, prefix='RestrictionMult'):
        # the restriction, then zero the coarse output on the EssentialBC points
        interpolation = self.multigrid_metadata.interpolation
        eqns = [interpolation.restrict_eq] \
            + self._zero_essential_bc_eqs(interpolation.xc)
        irs, _ = self.rcompile(
            eqns, options={'mpi': False}, sregistry=self.sregistry,
            concretize_mapper=self.concretize_mapper
        )
        body = self._create_restriction_matvec_body(List(body=irs.uiet.body))
        sobjs = self.solver_objs
        cb = self._make_petsc_callable(
            prefix, body, parameters=(sobjs['mat'], sobjs['yfine'], sobjs['xcoarse'])
        )
        self._restriction_matmult_efunc = cb
        self._efuncs[cb.name] = cb

    @property
    def restriction_matmult_efunc(self):
        return self._restriction_matmult_efunc

    def _make_restriction(self):
        shellc = self.solver_objs['shellc']
        shellf = self.solver_objs['shellf']
        dmc = self.solver_objs['dmc']
        dmf = self.solver_objs['dmf']
        da = self.objs['da']
        all_ctx = self.solver_objs['all_ctx']
        sctxc = self.solver_objs['sctxc']
        sctxf = self.solver_objs['sctxf']
        uctx_c = self.solver_objs['uctx_c']
        uctx_f = self.solver_objs['uctx_f']
        pctx = self.solver_objs['pctx']
        mat = self.solver_objs['mat_ptr']
        level = self.solver_objs['grid_level']
        finesize = self.solver_objs['finesize']
        coarsesize = self.solver_objs['coarsesize']
        tmpvec = self.solver_objs['tmpvec']
        petsc_obj_comm = Call('PetscObjectComm', arguments=[PetscObjectCast(shellc)])

        body = [
            petsc_call('DMShellGetContext', [shellc, Byref(sctxc)]),
            petsc_call('DMShellGetContext', [shellf, Byref(sctxf)]),
            petsc_call('PetscMalloc1', [1, Byref(pctx)]),
            DummyExpr(FieldFromPointer(dmc, pctx), FieldFromPointer(da, sctxc)),
            DummyExpr(FieldFromPointer(dmf, pctx), FieldFromPointer(da, sctxf)),
            DummyExpr(
                FieldFromPointer(uctx_c._C_symbol, pctx),
                FieldFromPointer(
                    all_ctx.indexed[FieldFromPointer(level, sctxc)], Byref(sctxc)
                )
            ),
            DummyExpr(
                FieldFromPointer(uctx_f._C_symbol, pctx),
                FieldFromPointer(
                    all_ctx.indexed[FieldFromPointer(level, sctxf)], Byref(sctxf)
                )
            ),
            *query_local_size(FieldFromPointer(dmc, pctx), coarsesize, tmpvec),
            *query_local_size(FieldFromPointer(dmf, pctx), finesize, tmpvec),
            # Restriction mat: rows=coarse local, cols=fine local
            # (transpose of interpolation)
            petsc_call('MatCreateShell', [
                petsc_obj_comm,
                coarsesize, finesize,
                'PETSC_DECIDE', 'PETSC_DECIDE', pctx, mat
            ]),
            petsc_call('MatShellSetOperation', [
                Deref(mat), 'MATOP_MULT',
                MatShellSetOp(self._restriction_matmult_efunc.name, void, void)
            ]),
            petsc_call('MatShellSetOperation', [
                Deref(mat), 'MATOP_DESTROY',
                MatShellSetOp(self._interpolation_destroy_efunc.name, void, void)
            ]),
        ]

        if self.multigrid_metadata.full_weighting:
            body += self._make_row_sum(
                dmc=FieldFromPointer(dmc, pctx), dmf=FieldFromPointer(dmf, pctx),
                pctx=pctx, mat=mat
            )

        callable_body = self._make_callable_body(
            body, standalones=(Definition(sctxc), Definition(sctxf))
        )
        cb = self._make_petsc_callable(
            'CreateRestriction', callable_body,
            parameters=(shellc, shellf, mat)
        )
        self._make_restriction_efunc = cb
        self._efuncs[cb.name] = cb

    def _make_row_sum(self, dmc, dmf, pctx, mat):
        """
        """
        row_sum = FieldFromPointer(self.solver_objs['row_sum'], pctx)
        ones_global = self.solver_objs['ones_global']
        row_sum_global = self.solver_objs['row_sum_global']
        return [
            petsc_call('DMCreateLocalVector', [dmc, Byref(row_sum)]),
            petsc_call('VecSet', [row_sum, 1.0]),
            petsc_call('DMGetGlobalVector', [dmf, Byref(ones_global)]),
            petsc_call('VecSet', [ones_global, 1.0]),
            petsc_call('DMGetGlobalVector', [dmc, Byref(row_sum_global)]),
            petsc_call('MatMult', [Deref(mat), ones_global, row_sum_global]),
            zero_vector(row_sum),
            petsc_call(
                'DMGlobalToLocalBegin', [dmc, row_sum_global, insert_values, row_sum]
            ),
            petsc_call(
                'DMGlobalToLocalEnd', [dmc, row_sum_global, insert_values, row_sum]
            ),
            petsc_call('DMRestoreGlobalVector', [dmf, Byref(ones_global)]),
            petsc_call('DMRestoreGlobalVector', [dmc, Byref(row_sum_global)]),
        ]

    @property
    def make_restriction_efunc(self):
        return self._make_restriction_efunc

    @property
    def _operational_dm(self):
        dummysctx = self.objs['dummysctx']
        return FieldFromPointer(self.objs['da'], dummysctx)

    def _ctx_preamble(self, callbackdm, ctx):
        dummysctx = self.objs['dummysctx']
        dummyall_ctx = self.objs['dummyall_ctx']
        level = self.solver_objs['grid_level']
        get_shell_ctx = petsc_call('DMShellGetContext', [callbackdm, Byref(dummysctx)])

        deref_level = FieldFromPointer(level, dummysctx)
        deref_context = FieldFromPointer(dummyall_ctx, dummysctx)

        ctx_assign = DummyExpr(
            ctx._C_symbol,
            Byref(IndexedPointer(deref_context, deref_level))
        )
        return [Definition(dummysctx)], [get_shell_ctx, ctx_assign]

    def _formfunc_dm_init(self, callbackdm, objs):
        return [Definition(callbackdm),
                petsc_call('SNESGetDM', [objs['snes'], Byref(callbackdm)])]


def make_callback_builder_cls(is_coupled, is_multigrid, is_initial_guess,
                              is_constrained_bc, is_diagonal):
    """
    Build a CallbackBuilder class by composing the appropriate mixins.
    """
    # TODO: Implement this in this PR
    if is_multigrid and is_coupled:
        raise NotImplementedError(
            "Multigrid not yet supported for multi-field (coupled) solvers."
        )
    mixins = []
    if is_multigrid:
        mixins.append(MultigridCallbackMixin)
    if is_constrained_bc:
        mixins.append(ConstrainedBCCallbackMixin)
    if is_initial_guess:
        mixins.append(InitialGuessCallbackMixin)
    if is_diagonal:
        mixins.append(GetDiagonalCallbackMixin)
    mixins.append(CoupledCallbackBuilder if is_coupled else BaseCallbackBuilder)

    if len(mixins) == 1:
        return mixins[0]

    return type('CallbackBuilder', tuple(mixins), {})


def populate_matrix_context(efuncs):
    if objs['dummyefunc'] not in efuncs.values():
        return

    subdms_expr = DummyExpr(
        FieldFromPointer(objs['Subdms']._C_symbol, objs['ljacctx']),
        objs['Subdms']._C_symbol
    )
    fields_expr = DummyExpr(
        FieldFromPointer(objs['Fields']._C_symbol, objs['ljacctx']),
        objs['Fields']._C_symbol
    )
    body = CallableBody(
        List(body=[subdms_expr, fields_expr]),
        init=(petsc_func_begin_user,),
        retstmt=tuple([Call('PetscFunctionReturn', arguments=[0])])
    )
    name = 'PopulateMatContext'
    efuncs[name] = Callable(
        name, body, objs['err'],
        parameters=[objs['ljacctx'], objs['Subdms'], objs['Fields']]
    )


def query_local_size(dm, size, tmpvec):
    """
    """
    return (
        petsc_call('DMGetGlobalVector', [dm, Byref(tmpvec)]),
        petsc_call('VecGetLocalSize', [tmpvec, Byref(size)]),
        petsc_call('DMRestoreGlobalVector', [dm, Byref(tmpvec)]),
    )


def dereference_funcs(struct, fields):
    """
    Dereference AbstractFunctions from a struct.
    """
    return tuple(
        [Dereference(i, struct) for i in
         fields if isinstance(i.function, AbstractFunction)]
    )


def zero_vector(vec):
    """
    Set all entries of a PETSc vector to zero.
    """
    return petsc_call('VecSet', [vec, 0.0])


def get_user_struct_fields(iet):
    fields = [f.function for f in FindSymbols('basics').visit(iet)]
    from devito.types.basic import LocalType
    avoid = (Temp, TempArray, LocalType, PostIncrementIndex, Stride)
    fields = [f for f in fields if not isinstance(f.function, avoid)]
    fields = [
        f for f in fields if not (f.is_Dimension and not (f.is_Time or f.is_Modulo))
    ]
    return fields


insert_values = InsertMode.insert_values
add_values = InsertMode.add_values
void = VOID._dtype
