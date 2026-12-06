import numpy as np

from devito import Max, Min
from devito.petsc.types.array import PETScArray
from devito.petsc.types.dimension import SpaceDimMax, SpaceDimMin, SubDimMax, SubDimMin
from devito.petsc.types.equation import CallbackEq, ConstrainBC, InsertBC, ZeroColumn
from devito.petsc.types.multigrid import (
    CoarseningFactorScalar, FineGlobalStartScalar, GlobalStartScalar
)
from devito.symbolics import retrieve_dimensions, retrieve_indexed, uxreplace
from devito.types.basic import Scalar
from devito.types.dimension import CustomDimension, SpaceDimension


def lower_exprs_petsc(expressions, **kwargs):

    # Process `ConstrainBC` equations
    expressions = constrain_essential_bcs(expressions, **kwargs)

    # Remap fine-grid, non-target reads inside multilevel callbacks
    expressions = lower_multilevel_fine_grid_accesses(expressions, **kwargs)

    return expressions


def lower_multilevel_fine_grid_accesses(expressions, **kwargs):
    """
    TODO: improve, quite hacky and ugly code
    """
    ml_exprs = [e for e in expressions
                if isinstance(e, CallbackEq) and e.is_multilevel]
    if not ml_exprs:
        return expressions

    new_exprs = []
    for e in expressions:
        if not (isinstance(e, CallbackEq) and e.is_multilevel):
            new_exprs.append(e)
            continue

        target = e.lhs.function.target
        fine_grid = target.grid
        distributor = fine_grid.distributor

        factor = CoarseningFactorScalar('factor', depth=0)

        syms = {}

        mapper = {}
        for i in retrieve_indexed(e):
            if i.function.grid is not fine_grid or isinstance(i.function, PETScArray):
                continue
            dim_map = {}
            for a in i.indices:
                for s in a.free_symbols:
                    root = getattr(s, 'root', s)
                    if root in fine_grid.dimensions:
                        if root not in syms:
                            root_scalar = Scalar(name=f'{root.name}_m_glb',
                                                 dtype=np.int32, is_const=True)
                            gsc = GlobalStartScalar(f'{root.name}_m_glb', dim=root,
                                                    distributor=distributor,
                                                    root=root_scalar)
                            gsf = FineGlobalStartScalar(f'{root.name}_m_glb_d0',
                                                        dim=root,
                                                        distributor=distributor,
                                                        root=root_scalar)
                            syms[root] = (gsc, gsf)
                        gsc, gsf = syms[root]
                        dim_map[s] = factor * (s + gsc) - gsf
            if dim_map:
                mapper[i] = uxreplace(i, dim_map)

        new_exprs.append(uxreplace(e, mapper) if mapper else e)

    return new_exprs


def constrain_essential_bcs(expressions, **kwargs):
    """
    Expand loop bounds for `ConstrainBC`, `ZeroColumn` and `InsertBC` expressions
    so that each MPI rank iterates over all locally visible boundary points,
    including those in the halo. PETSc requires each rank to report all
    constrained nodes in its local data region, and the ghost copies of the
    boundary points in a callback's input must be set as well as the owned ones.
    """
    # Also extend `ZeroColumn` and `InsertBC` into the halo, so ghost copies of
    # BC points owned by neighbouring ranks are set too (input copy only, never
    # an output)
    halo_types = (ConstrainBC, ZeroColumn, InsertBC)
    constrain_expressions = [e for e in expressions if isinstance(e, halo_types)]
    if not constrain_expressions:
        return expressions

    sregistry = kwargs.get('sregistry')
    new_exprs = []

    # TODO: rethink
    halo_size = {e.target.function._size_halo for e in constrain_expressions}
    assert len(halo_size) == 1
    halo_size = halo_size.pop()

    all_dims = {d for e in constrain_expressions for d in extract_dims(e)}
    subdims = [d for d in all_dims if d.is_Sub and not d.local]
    space_dims = [d for d in all_dims if isinstance(d, SpaceDimension)]

    mapper = {}

    for d in subdims:
        halo = halo_size[d]

        subdim_max = SubDimMax(
            sregistry.make_name(prefix=f"{d.name}_max"), subdim=d
        )
        subdim_min = SubDimMin(
            sregistry.make_name(prefix=f"{d.name}_min"), subdim=d
        )

        mapper[d] = CustomDimension(
            name=d.name,
            symbolic_min=Max(subdim_min, d.parent.symbolic_min - halo.left),
            symbolic_max=Min(subdim_max, d.parent.symbolic_max + halo.right),
        )

    for d in space_dims:
        halo = halo_size[d]
        space_dim_max = SpaceDimMax(
            sregistry.make_name(prefix=f"{d.name}_max"), space_dim=d
        )
        space_dim_min = SpaceDimMin(
            sregistry.make_name(prefix=f"{d.name}_min"), space_dim=d
        )

        mapper[d] = CustomDimension(
            name=sregistry.make_name(prefix=f"{d.name}_expanded"),
            symbolic_min=Max(space_dim_min, d.symbolic_min - halo.left),
            symbolic_max=Min(space_dim_max, d.symbolic_max + halo.right),
        )

    # The Dimensions of a `SubDomainSet` (e.g. a `Border`) take their bounds from a
    # Function of rank-local thicknesses, which cover owned points only. Under MPI,
    # they are rebuilt from a copy that also covers the halo
    functions = {}
    for e in constrain_expressions:
        sd = e.subdomain
        if sd is None or not sd.is_MultiSubDomain or not sd.grid.distributor.is_parallel:
            continue

        for d in extract_dims(e):
            if not d.is_MultiSub or d in mapper:
                continue

            if d.functions not in functions:
                # The copy needs its own implicit Dimension, since the thicknesses
                # are only loaded where the loop over the subdomains changes
                idim = d.implicit_dimension._rebuild(name=sregistry.make_name(prefix='n'))
                f = d.functions._rebuild(
                    name=sregistry.make_name(prefix=f"{d.functions.name}_halo"),
                    dimensions=(idim,) + d.functions.dimensions[1:],
                    function=None, halo=None, padding=None
                )
                f.data[:] = halo_bounds(sd, halo_size)
                functions[d.functions] = f
            f = functions[d.functions]

            mapper[d] = d._rebuild(
                name=sregistry.make_name(prefix=d.name),
                thickness=tuple(tkn._rebuild(name=sregistry.make_name(prefix=tkn.name))
                                for tkn in d.thickness),
                functions=f,
                implicit_dimension=f.dimensions[0]
            )

    # Apply mapper to expressions
    for e in expressions:
        if not isinstance(e, halo_types):
            new_exprs.append(e)
            continue

        dims = extract_dims(e)
        if not dims:
            new_exprs.append(e)
            continue

        new_e = uxreplace(e, mapper)

        if e.implicit_dims:
            new_e = new_e._rebuild(
                implicit_dims=tuple(mapper.get(d, d) for d in e.implicit_dims)
            )
        new_exprs.append(new_e)
    return new_exprs


def halo_bounds(subdomain, halo_size):
    """
    The thicknesses of each subdomain of a `SubDomainSet` on this rank, extended into
    the halo but never past the subdomain.
    """
    grid = subdomain.grid
    bounds = []
    for i, (d, dec) in enumerate(zip(grid.dimensions, grid.distributor.decomposition,
                                     strict=True)):
        start = np.maximum(dec.glb_min + subdomain._global_bounds[2*i],
                           dec.loc_abs_min - halo_size[d].left)
        end = np.minimum(dec.glb_max - subdomain._global_bounds[2*i+1],
                         dec.loc_abs_max + halo_size[d].right)
        # No iterations where they don't meet, as in `MultiSubDomain._bounds_glb_to_loc`
        bounds.append(np.where(start > end, dec.loc_abs_max, start - dec.loc_abs_min))
        bounds.append(np.where(start > end, 1, dec.loc_abs_max - end))
    return np.stack([np.broadcast_to(b, subdomain.n_domains) for b in bounds], axis=1)


def extract_dims(expr):
    indexeds = retrieve_indexed(expr)
    dims = retrieve_dimensions(
        [i for j in indexeds for i in j.indices],
        mode="unique",
    )
    dims.update(expr.implicit_dims)
    return dims
