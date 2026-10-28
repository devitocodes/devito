from functools import cached_property

from devito.ir.iet import BlankLine, FindNodes, filter_iterations, retrieve_iteration_tree
from devito.petsc.iet.nodes import PetscMetaData, petsc_call
from devito.petsc.types.modes import InsertMode, ScatterMode
from devito.symbolics import Byref, Null
from devito.tools import flatten


class Solve:
    def __init__(self, **kwargs):
        self.inject_solve = kwargs.get('inject_solve')
        self.objs = kwargs.get('objs')
        self.solver_objs = kwargs.get('solver_objs')
        self.iters = kwargs.get('iters')
        self.callback_builder = kwargs.get('callback_builder')
        self.time_dependence = kwargs.get('time_dependence')
        self.calls = self._execute_solve()

    def _callback_dm(self):
        """DM passed to FormRHS and FormInitialGuess callbacks."""
        return self.solver_objs['dmda']

    def _struct_assignment(self):
        """
        """
        userctx = self.solver_objs['userctx']
        return self.time_dependence.assign_time_iters(userctx, userctx.fields)

    def _execute_solve(self):
        """
        Assigns the required time iterators to the struct and executes
        the necessary calls to execute the SNES solver.
        """
        sobjs = self.solver_objs
        target = self.inject_solve.expr.rhs.field_data.target

        struct_assignment = self._struct_assignment()

        b_efunc = self.callback_builder._b_efunc

        dmda = sobjs['dmda']
        callback_dm = self._callback_dm()

        if b_efunc:
            rhs_call = petsc_call(b_efunc.name, [callback_dm, sobjs['bglobal']])
            bglobal = sobjs['bglobal']
        else:
            rhs_call = None
            bglobal = Null

        vec_place_array = self.time_dependence.place_array(target)

        if self.callback_builder._initial_guess_efuncs:
            initguess = self.callback_builder._initial_guess_efuncs[0]
            initguess_call = petsc_call(initguess.name, [callback_dm, sobjs['xlocal']])
        else:
            initguess_call = None

        dm_local_to_global_x = petsc_call(
            'DMLocalToGlobal', [dmda, sobjs['xlocal'], insert_values,
                                sobjs['xglobal']]
        )

        snes_solve = petsc_call('SNESSolve', [
            sobjs['snes'], bglobal, sobjs['xglobal']]
        )

        dm_global_to_local_x = petsc_call('DMGlobalToLocal', [
            dmda, sobjs['xglobal'], insert_values, sobjs['xlocal']]
        )

        vec_reset_array = self.time_dependence.reset_array(target)

        run_solver_calls = (struct_assignment,) + (
            rhs_call,
        ) + vec_place_array + (
            initguess_call,
            dm_local_to_global_x,
            snes_solve,
            dm_global_to_local_x,
            vec_reset_array,
            BlankLine,
        )
        return run_solver_calls

    @cached_property
    def spatial_body(self):
        spatial_body = []
        # TODO: remove the iters[0]
        for tree in retrieve_iteration_tree(self.iters[0]):
            root = filter_iterations(tree, key=lambda i: i.dim.is_Space)
            if root:
                root = root[0]
                if self.inject_solve in FindNodes(PetscMetaData).visit(root):
                    spatial_body.append(root)
        spatial_body, = spatial_body
        return spatial_body


class CoupledSolve(Solve):
    def _execute_solve(self):
        """
        Assigns the required time iterators to the struct and executes
        the necessary calls to execute the SNES solver.
        """
        sobjs = self.solver_objs
        xglob = sobjs['xglobal']

        struct_assignment = self.time_dependence.assign_time_iters(
            sobjs['userctx'], sobjs['userctx'].fields
        )
        targets = self.inject_solve.expr.rhs.field_data.targets

        # TODO: optimise the ccode generated here
        pre_solve = ()
        post_solve = ()

        for i, t in enumerate(targets):
            name = t.name
            dm = sobjs[f'da{name}']
            target_xloc = sobjs[f'xlocal{name}']
            target_xglob = sobjs[f'xglobal{name}']
            field = sobjs['fields'].indexed[i]
            s = sobjs[f'scatter{name}']

            pre_solve += (
                # TODO: Need to call reset array
                self.time_dependence.place_array(t),
                petsc_call(
                    'DMLocalToGlobal',
                    [dm, target_xloc, insert_values, target_xglob]
                ),
                petsc_call(
                    'VecScatterCreate',
                    [xglob, field, target_xglob, Null, Byref(s)]
                ),
                petsc_call(
                    'VecScatterBegin',
                    [s, target_xglob, xglob, insert_values, scatter_reverse]
                ),
                petsc_call(
                    'VecScatterEnd',
                    [s, target_xglob, xglob, insert_values, scatter_reverse]
                ),
                BlankLine,
            )

            post_solve += (
                petsc_call(
                    'VecScatterBegin',
                    [s, xglob, target_xglob, insert_values, scatter_forward]
                ),
                petsc_call(
                    'VecScatterEnd',
                    [s, xglob, target_xglob, insert_values, scatter_forward]
                ),
                petsc_call(
                    'DMGlobalToLocal',
                    [dm, target_xglob, insert_values, target_xloc]
                )
            )

        snes_solve = (petsc_call('SNESSolve', [sobjs['snes'], Null, xglob]),)

        return (struct_assignment,) + pre_solve + snes_solve + post_solve + (BlankLine,)


class MultigridSolve(Solve):
    def _callback_dm(self):
        return self.solver_objs['shell']

    def _struct_assignment(self):
        """
        """
        sobjs = self.solver_objs
        all_ctx = sobjs['all_ctx']
        fields = sobjs['userctx'].fields
        n_levels = self.inject_solve.expr.rhs.multigrid_metadata.hierarchy.nlevels
        return flatten(
            self.time_dependence.assign_time_iters(all_ctx.indexed[i], fields)
            for i in range(n_levels)
        )


def make_solver_cls(is_coupled, is_multigrid):
    if is_coupled:
        return CoupledSolve
    if is_multigrid:
        return MultigridSolve
    return Solve


insert_values = InsertMode.insert_values
add_values = InsertMode.add_values
scatter_reverse = ScatterMode.scatter_reverse
scatter_forward = ScatterMode.scatter_forward
