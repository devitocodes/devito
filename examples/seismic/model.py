from collections import namedtuple
from contextlib import suppress

import numpy as np
from sympy import finite_diff_weights as fd_w

with suppress(ImportError):
    import pytest

from devito import (
    Abs, Constant, CurvilinearGrid, Eq, Function, Grid, Inc, MeshMap, Operator,
    SubDimension, SubDomain, TerrainFollowing, div, sin, warning
)
from devito.builtins import gaussian_smooth, initialize_function, mmax, mmin
from devito.mpi import MPI
from devito.tools import as_tuple

__all__ = [
    'Model',
    'ModelElastic',
    'ModelViscoacoustic',
    'ModelViscoelastic',
    'SeismicModel',
]


def initialize_damp(damp, padsizes, spacing, abc_type="damp", fs=False):
    """
    Initialize damping field with an absorbing boundary layer.

    Parameters
    ----------
    damp : Function
        The damping field for absorbing boundary condition.
    nbl : int
        Number of points in the damping layer.
    spacing :
        Grid spacing coefficient.
    mask : bool, optional
        whether the dampening is a mask or layer.
        mask => 1 inside the domain and decreases in the layer
        not mask => 0 inside the domain and increase in the layer
    """

    eqs = [Eq(damp, 1.0 if abc_type == "mask" else 0.0)]
    for (nbl, nbr), d in zip(padsizes, damp.dimensions, strict=True):
        if not fs or d is not damp.dimensions[-1]:
            dampcoeff = 1.5 * np.log(1.0 / 0.001) / (nbl)
            # left
            dim_l = SubDimension.left(name=f'abc_{d.name}_l', parent=d,
                                      thickness=nbl)
            pos = Abs((nbl - (dim_l - d.symbolic_min) + 1) / float(nbl))
            val = dampcoeff * (pos - sin(2*np.pi*pos)/(2*np.pi))
            val = -val if abc_type == "mask" else val
            eqs += [Inc(damp.subs({d: dim_l}), val/d.spacing)]
        # right
        dampcoeff = 1.5 * np.log(1.0 / 0.001) / (nbr)
        dim_r = SubDimension.right(name=f'abc_{d.name}_r', parent=d,
                                   thickness=nbr)
        pos = Abs((nbr - (d.symbolic_max - dim_r) + 1) / float(nbr))
        val = dampcoeff * (pos - sin(2*np.pi*pos)/(2*np.pi))
        val = -val if abc_type == "mask" else val
        eqs += [Inc(damp.subs({d: dim_r}), val/d.spacing)]

    Operator(eqs, name='initdamp')()


def _values(parameter):
    """
    The values of a physical parameter: with its halo on this rank, or a number
    if it is a Constant.
    """
    if isinstance(parameter, Constant):
        return np.float64(parameter.data)
    return np.asarray(parameter.data_ro_with_halo, dtype=np.float64)


class RowsDomain(SubDomain):

    """
    A SubDomain of consecutive rows along the last Dimension of a grid.

    Parameters
    ----------
    name : str
        The name of the SubDomain.
    start : int
        The first row.
    thickness : int
        The number of rows.
    grid : Grid
        The grid.
    """

    def __init__(self, name, start, thickness, grid):
        # Set these before `SubDomain.__init__`, because it calls `define`
        self.name = name
        self._start = start
        self._thickness = thickness
        self._rows = grid.shape[-1]
        super().__init__(grid=grid)

    @property
    def start(self):
        """The first row."""
        return self._start

    @property
    def thickness(self):
        """The number of rows."""
        return self._thickness

    def define(self, dimensions):
        vertical = dimensions[-1]
        rows = ('middle', self.start, self._rows - self.start - self.thickness)
        return {d: (d if d != vertical else rows) for d in dimensions}


# The thickness of the layer over which the rows of a model over a surface flatten,
# in reliefs of the surface, as the curvilinear grid of SW4 (Petersson et al.)
_LAYER_RELIEFS = 3

# The SubDomains of a free surface: the rows above it, the surface row, and the
# rows that the mirror reads, for a field on the nodes and for a staggered one
FreeSurfaceRows = namedtuple('FreeSurfaceRows',
                             ('above', 'surface', 'mirrored', 'mirrored_staggered'))


class GenericModel:

    """
    General model class with common properties.

    With a free surface, `fs=True`, the grid has `space_order` rows above the
    surface and no absorbing layer at the top. The free surface mirrors the
    fields into these rows (see `examples.seismic.free_surface`). A grid given
    with `fs=True` must have this layout.

    With `surface_on_half=True`, the surface is half a cell below the last of these
    rows, on the half points of the vertical, instead of on the next row.
    """

    def __init__(self, origin, spacing, shape, space_order, nbl=20,
                 dtype=np.float32, subdomains=(), bcs="damp", grid=None,
                 fs=False, topology=None, surface=None, depth=None,
                 mapping=None, surface_on_half=False):
        self.shape = shape
        self.space_order = space_order
        self.nbl = int(nbl)
        self.origin = tuple([dtype(o) for o in origin])
        self.fs = fs
        self._mirror_rows = space_order if fs else 0
        if surface_on_half and not fs:
            raise ValueError("surface_on_half requires a free surface, fs=True")
        if surface_on_half and depth is not None:
            raise ValueError("The node depths put the free surface on their first "
                             "row, not on a half point: give its surface instead")
        self._surface_on_half = bool(surface_on_half)

        given = [name for name, value in (('grid', grid), ('surface', surface),
                                          ('depth', depth), ('mapping', mapping))
                 if value is not None]
        if len(given) > 1:
            raise ValueError(f"Give only one of grid, surface, depth and mapping, not "
                             f"{' and '.join(given)}")

        if grid is None:
            grid = self._build_grid(origin, spacing, shape, dtype, subdomains, topology,
                                    surface, depth, mapping)
        elif fs:
            self._check_layout(grid, origin, spacing, shape)
        self.grid = grid

        # The SubDomains of the updates and of the free surface
        if fs:
            rows = self._mirror_rows
            # The rows the mirror reads must be in the domain or the halo of the
            # first rank along the vertical
            first = len(grid.distributor.decomposition[-1][0])
            if first < 2*rows + 1:
                raise ValueError(f"The first rank along the vertical has {first} rows, "
                                 f"fewer than the {2*rows + 1} the free surface reads: "
                                 "use fewer ranks along the vertical")
            self._updated_rows = RowsDomain('updated_rows', rows, grid.shape[-1] - rows,
                                            grid)
            self._free_surface_rows = FreeSurfaceRows(
                above=RowsDomain('above_surface', 0, rows, grid),
                surface=RowsDomain('surface', rows, 1, grid),
                mirrored=RowsDomain('mirrored', rows + 1, rows, grid),
                mirrored_staggered=RowsDomain('mirrored_staggered', rows, rows, grid))
        else:
            self._updated_rows = None
            self._free_surface_rows = None

        self._physical_parameters = set()
        self.damp = None
        self._initialize_bcs(bcs=bcs)

    def _build_grid(self, origin, spacing, shape, dtype, subdomains, topology,
                    surface, depth, mapping):
        """
        Build the grid of the model.

        The grid is the physical domain padded by the absorbing layers, except
        at the top of a free surface, where the mirror rows are. It is a
        CurvilinearGrid if a surface, node depths or a map is given.
        """
        origin_pml = [dtype(o - s*self.nbl) for o, s in zip(origin, spacing, strict=True)]
        shape_pml = np.array(shape) + 2*self.nbl
        if self.fs:
            origin_pml[-1] = dtype(origin[-1] - self._rows_above*spacing[-1])
            shape_pml[-1] += self._mirror_rows - self.nbl

        # Physical extent is calculated per cell, so shape - 1
        extent = tuple(np.array(spacing)*(shape_pml - 1))
        kwargs = {'extent': extent, 'shape': shape_pml, 'origin': origin_pml,
                  'dtype': dtype, 'topology': topology}
        # Only the caller's SubDomains, a deprecated argument of a Grid
        if subdomains:
            kwargs['subdomains'] = subdomains
        if surface is None and depth is None and mapping is None:
            return Grid(**kwargs)

        if not self.fs:
            raise ValueError("surface, depth and mapping require fs=True")
        mapping = self._curvilinear_map(surface, depth, mapping, origin, spacing, shape)
        return CurvilinearGrid(mapping=mapping, halo=self._metric_halo, **kwargs)

    def _check_layout(self, grid, origin, spacing, shape):
        """
        Check that a grid given with a free surface has the vertical layout the
        model builds: `space_order` rows above the surface at the top, no
        absorbing layer there, and one at the bottom.
        """
        rows = self._mirror_rows
        top = float(origin[-1]) - self._rows_above*float(spacing[-1])
        size = shape[-1] + rows + self.nbl
        if not np.isclose(float(grid.origin[-1]), top) or grid.shape[-1] != size:
            raise ValueError(f"With a free surface and space order {self.space_order}, "
                             f"the grid needs {size} rows from depth {top}, "
                             f"including {rows} rows above the surface. It has "
                             f"{grid.shape[-1]} rows from depth {grid.origin[-1]}")

    def _curvilinear_map(self, surface, depth, mapping, origin, spacing, shape):
        """
        Return the map of the whole grid, including the absorbing layers and the
        mirror rows.

        It is `mapping` if given. Otherwise it is a MeshMap of the node `depth`,
        or a TerrainFollowing map of `surface`: a callable is evaluated over the
        whole grid, and an array, one value per lateral node of the model, is
        extended flat across the absorbing layers. The rows of a TerrainFollowing
        map flatten over a layer `_LAYER_RELIEFS` times the relief of the surface,
        but at least `space_order` cells, or down to the bottom of the grid if it is
        thicker.
        """
        if mapping is not None:
            return mapping

        if depth is not None:
            if np.shape(depth) != tuple(shape):
                raise ValueError(f"The node depths have shape {np.shape(depth)}, "
                                 f"expected the shape of the model {tuple(shape)}")
            padding = (self.nbl,)*(len(shape) - 1) + (self._mirror_rows,)
            return MeshMap(depth, padding=padding, order=self.space_order)

        # A TerrainFollowing map puts the surface at computational depth 0
        if origin[-1] != 0:
            raise ValueError("A model over a surface has its surface at depth 0, "
                             f"not at the vertical origin {origin[-1]}")
        if callable(surface):
            lateral = np.meshgrid(*[float(o) + float(h)*np.arange(-self.nbl, n + self.nbl)
                                    for o, h, n in zip(origin[:-1], spacing[:-1],
                                                       shape[:-1], strict=True)],
                                  indexing='ij', sparse=True)
            values = np.asarray(surface(*lateral), dtype=np.float64)
        else:
            values = np.asarray(surface, dtype=np.float64)
            if values.shape != tuple(shape[:-1]):
                raise ValueError(f"The surface has shape {values.shape}, expected one "
                                 f"value per lateral node {tuple(shape[:-1])}")
            surface = np.pad(values, self.nbl, mode='edge')

        # The layer, at least `space_order` cells for the stencils to resolve the
        # bend, unless the surface is flat or the layer reaches the bottom
        relief = float(np.ptp(values))
        layer = max(_LAYER_RELIEFS*relief, self.space_order*float(spacing[-1]))
        bottom = float(spacing[-1])*(shape[-1] - 1 + self.nbl)
        layer = layer if relief > 0 and layer < bottom else None
        return TerrainFollowing(surface=surface, depth=layer, order=self.space_order)

    def _initialize_bcs(self, bcs="damp"):
        # Create dampening field as symbol `damp`
        if self.nbl == 0:
            self.damp = 1 if bcs == "mask" else 0
            return

        # First initialization
        init = self.damp is None
        # Get current Function if already initialized
        self.damp = self.damp or Function(name="damp", grid=self.grid,
                                          space_order=self.space_order)
        if callable(bcs):
            bcs(self.damp, self.nbl)
        else:
            re_init = ((bcs == "mask" and mmin(self.damp) == 0) or
                       (bcs == "damp" and mmax(self.damp) == 1))
            if init or re_init:
                if re_init and not init:
                    bcs_o = "damp" if bcs == "mask" else "mask"
                    warning(f"Re-initializing damp profile from {bcs_o} to {bcs}")
                    warning(f"Model has to be created with `bcs=\"{bcs}\"`"
                            "for this WaveSolver")
                initialize_damp(self.damp, self.padsizes, self.spacing,
                                abc_type=bcs, fs=self.fs)
        self._physical_parameters.update(['damp'])

    @property
    def padsizes(self):
        """
        The sizes of the absorbing layers along each Dimension, with none at the
        top of a free surface.
        """
        padsizes = [(self.nbl, self.nbl) for _ in range(self.dim-1)]
        padsizes.append((0 if self.fs else self.nbl, self.nbl))
        return padsizes

    @property
    def surface_on_half(self):
        """
        True if the free surface is on the half points of the vertical, half a cell
        below row `mirror_rows - 1`, else on row `mirror_rows`.
        """
        return self._surface_on_half

    @property
    def _rows_above(self):
        # The cells from the top of the grid to the free surface
        return self._mirror_rows - self._surface_on_half/2

    @property
    def mirror_rows(self):
        """
        The number of rows above the free surface, into which it mirrors the
        fields.

        It is `space_order` with a free surface, else 0.
        """
        return self._mirror_rows

    @property
    def _metric_halo(self):
        """
        The halo of the geometric Functions of a CurvilinearGrid the model builds,
        None for the order of its map.
        """
        return None

    @property
    def updated_rows(self):
        """The SubDomain of the rows below the mirror rows, or None."""
        return self._updated_rows

    @property
    def free_surface_rows(self):
        """The SubDomains of the free surface (see `FreeSurfaceRows`), or None."""
        return self._free_surface_rows

    @property
    def parameter_padsizes(self):
        """
        The padding of the physical parameters along each Dimension: the
        absorbing layers, plus the mirror rows above a free surface.
        """
        padsizes = self.padsizes
        (top, bottom) = padsizes[-1]
        return padsizes[:-1] + [(top + self._mirror_rows, bottom)]

    def physical_params(self, **kwargs):
        """
        Return all set physical parameters and update to input values if provided
        """
        known = [getattr(self, i) for i in self.physical_parameters]
        return {i.name: kwargs.get(i.name, i) or i for i in known}

    def _gen_phys_param(self, field, name, space_order, default_value=0,
                        avg_mode='arithmetic', **kwargs):
        if field is None:
            return default_value
        if isinstance(field, np.ndarray):
            function = Function(name=name, grid=self.grid, space_order=space_order,
                                avg_mode=avg_mode)
            initialize_function(function, field, self.parameter_padsizes)
        else:
            function = Constant(name=name, value=field, dtype=self.grid.dtype)
        self._physical_parameters.update([name])
        return function

    @property
    def physical_parameters(self):
        return as_tuple(self._physical_parameters)

    @property
    def dim(self):
        """
        Spatial dimension of the problem and model domain.
        """
        return self.grid.dim

    @property
    def spacing(self):
        """
        Grid spacing for all fields in the physical model.
        """
        return self.grid.spacing

    @property
    def space_dimensions(self):
        """
        Spatial dimensions of the grid
        """
        return self.grid.dimensions

    @property
    def spacing_map(self):
        """
        Map between spacing symbols and their values for each `SpaceDimension`.
        """
        return self.grid.spacing_map

    @property
    def dtype(self):
        """
        Data type for all associated data objects.
        """
        return self.grid.dtype

    @property
    def domain_size(self):
        """
        Physical size of the domain as determined by shape and spacing
        """
        return tuple((d-1) * s for d, s in zip(self.shape, self.spacing, strict=True))


class SeismicModel(GenericModel):
    """
    The physical model used in seismic inversion processes.

    Parameters
    ----------
    origin : tuple of floats
        Origin of the model in m as a tuple in (x,y,z) order.
    spacing : tuple of floats
        Grid size in m as a Tuple in (x,y,z) order.
    shape : tuple of int
        Number of grid points size in (x,y,z) order.
    space_order : int
        Order of the spatial stencil discretisation.
    vp : array_like or float
        Velocity in km/s.
    nbl : int, optional
        The number of absorbin layers for boundary damping.
    fs : bool, optional
        Enable a free surface at the top of the model (the lower boundary
        of the last spatial dimension), omitting the absorbing layer there.
        Defaults to False.
    bcs: str or callable
        Absorbing boundary type ("damp" or "mask") or initializer.
    dtype : np.float32 or np.float64
        Defaults to np.float32.
    epsilon : array_like or float, optional
        Thomsen epsilon parameter (0<epsilon<1).
    delta : array_like or float
        Thomsen delta parameter (0<delta<1), delta<epsilon.
    theta : array_like or float
        Tilt angle in radian.
    phi : array_like or float
        Asymuth angle in radian.
    b : array_like or float
        Buoyancy.
    vs : array_like or float
        S-wave velocity.
    qp : array_like or float
        P-wave attenuation.
    qs : array_like or float
        S-wave attenuation.
    surface : array_like or callable, optional
        Depth of a free surface, positive down, e.g. topography, with
        `fs=True`: one value per lateral node of the physical domain, continued
        flat across the absorbing layers, or a callable of the lateral
        coordinates. The model is built on a CurvilinearGrid with a
        TerrainFollowing map.
    depth : array_like, optional
        The depth of the nodes of the physical domain, positive down, of shape
        `shape`, with `fs=True`. The model is built on a CurvilinearGrid with a
        MeshMap of these depths, its first row the free surface.
    mapping : CurvilinearMap, optional
        The map of the whole grid, absorbing layers and mirror rows included,
        with `fs=True`.
    surface_on_half : bool, optional
        Put the free surface on the half points of the vertical, half a cell above
        row `mirror_rows`, instead of on that row. Defaults to False.
    """
    _known_parameters = ['vp', 'damp', 'vs', 'b', 'epsilon', 'delta',
                         'theta', 'phi', 'qp', 'qs', 'lam', 'mu']

    def __init__(self, origin, spacing, shape, space_order, vp, nbl=20, fs=False,
                 dtype=np.float32, subdomains=(), bcs="mask", grid=None,
                 topology=None, surface=None, depth=None, mapping=None,
                 surface_on_half=False, **kwargs):
        super().__init__(origin, spacing, shape, space_order, nbl, dtype, subdomains,
                         topology=topology, grid=grid, bcs=bcs, fs=fs, surface=surface,
                         depth=depth, mapping=mapping, surface_on_half=surface_on_half)

        # Initialize physics
        self._initialize_physics(vp, space_order, **kwargs)

        # User provided dt
        self._dt = kwargs.get('dt')
        # Some wave equation need a rescaled dt that can't be inferred from the model
        # parameters, such as isoacoustic OT4 that can use a dt sqrt(3) larger than
        # isoacoustic OT2. This property should be set from a wavesolver or after model
        # instantiation only via model.dt_scale = value.
        self._dt_scale = 1

    def _initialize_physics(self, vp, space_order, **kwargs):
        """
        Initialize physical parameters and type of physics from inputs.
        The types of physics supported are:
        - acoustic: [vp, b]
        - elastic: [vp, vs, b] represented through Lame parameters [lam, mu, b]
        - visco-acoustic: [vp, b, qp]
        - visco-elastic: [vp, vs, b, qs]
        - vti: [vp, epsilon, delta]
        - tti: [epsilon, delta, theta, phi]
        """
        params = []
        # Buoyancy
        b = kwargs.get('b', 1)

        # Initialize elastic with Lame parametrization
        if 'vs' in kwargs:
            vs = kwargs.pop('vs')
            self.lam = self._gen_phys_param((vp**2 - 2. * vs**2)/b, 'lam', space_order)
            self.mu = self._gen_phys_param(vs**2 / b, 'mu', space_order,
                                           avg_mode='safe_harmonic')
        else:
            # All other seismic models have at least a velocity
            self.vp = self._gen_phys_param(vp, 'vp', space_order)
        # Initialize rest of the input physical parameters
        for name in self._known_parameters:
            if kwargs.get(name) is not None:
                field = self._gen_phys_param(kwargs.get(name), name, space_order)
                setattr(self, name, field)
                params.append(name)

    @property
    def _max_vp(self):
        if 'vp' in self._physical_parameters:
            return mmax(self.vp)
        else:
            return np.sqrt(mmin(self.b) * (mmax(self.lam) + 2 * mmax(self.mu)))

    @property
    def dt_scale(self):
        return self._dt_scale

    @dt_scale.setter
    def dt_scale(self, val):
        self._dt_scale = val

    @property
    def _cfl_coeff(self):
        """
        Courant number from the physics and spatial discretization order.
        The CFL coefficients are described in:
        - https://doi.org/10.1137/0916052 for the elastic case
        - https://library.seg.org/doi/pdf/10.1190/1.1444605 for the acoustic case
        """
        # Elasic coefficient (see e.g )
        if 'lam' in self._physical_parameters or 'vs' in self._physical_parameters:
            coeffs = fd_w(1, range(-self.space_order//2+1, self.space_order//2+1), .5)
            c_fd = sum(np.abs(coeffs[-1][-1])) / 2
            return .95 * np.sqrt(self.dim) / self.dim / c_fd
        a1 = 4  # 2nd order in time
        coeffs = fd_w(2, range(-self.space_order, self.space_order+1), 0)[-1][-1]
        return np.sqrt(a1/float(self.grid.dim * sum(np.abs(coeffs))))

    @property
    def _local_speed(self):
        """
        The largest wave speed over the stencil footprint of each node of this rank,
        `space_order` points away, or a number if the model is uniform.
        """
        if 'vp' in self._physical_parameters:
            parameters = [self.vp]
            speed = _values(self.vp)
            # Thomsen's epsilon speeds up the horizontal waves
            if 'epsilon' in self._physical_parameters:
                parameters.append(self.epsilon)
                speed = speed*np.sqrt(1 + 2*_values(self.epsilon))
        else:
            parameters = [self.b, self.lam, self.mu]
            b, lam, mu = (_values(p) for p in parameters)
            speed = np.sqrt(b*(lam + 2*mu))
        functions = [p for p in parameters if not isinstance(p, Constant)]
        if not functions:
            return float(speed)

        # The largest speed within `space_order` points, read in the halo
        for axis, (left, right) in enumerate(functions[0]._size_outhalo):
            reach = min(self.space_order, left, right)
            windows = np.lib.stride_tricks.sliding_window_view(speed, 2*reach + 1, axis)
            speed = windows.max(axis=-1)
            crop = [slice(None)]*speed.ndim
            crop[axis] = slice(left - reach, speed.shape[axis] - (right - reach))
            speed = speed[tuple(crop)]
        return speed

    @property
    def critical_dt(self):
        """
        Critical computational time step value from the CFL condition.
        """
        # For a fixed time order this number decreases as the space order increases.
        #
        # The CFL condition is then given by dt <= coeff * h / velocity at each node,
        # with the cell size and the fastest speed around it
        ratio = self.grid.cell_spacing/self._local_speed
        ratio = np.min(ratio) if np.size(ratio) else np.inf
        if self.grid.distributor.is_parallel:
            ratio = self.grid.comm.allreduce(ratio, op=MPI.MIN)
        dt = self._cfl_coeff * ratio
        dt = self.dtype("%.3e" % (self.dt_scale * dt))
        if self._dt:
            return self._dt
        return dt

    def update(self, name, value):
        """
        Update the physical parameter param.
        """
        try:
            param = getattr(self, name)
        except AttributeError:
            # No physical parameter with that name, create it
            setattr(self, name, self._gen_phys_param(value, name, self.space_order))
            return
        # Update the physical parameter according to new value
        if isinstance(value, np.ndarray):
            if value.shape == param.shape:
                param.data[:] = value[:]
            elif value.shape == self.shape:
                initialize_function(param, value, self.parameter_padsizes)
            else:
                raise ValueError(f"Incorrect input size {value.shape} for model" +
                                 f" {self.shape} without or {param.shape} with padding")
        else:
            param.data = value

    @property
    def m(self):
        """
        Squared slowness.
        """
        return 1 / (self.vp * self.vp)

    @property
    def dm(self):
        """
        Create a simple model perturbation from the velocity as `dm = div(vp)`.
        """
        dm = Function(name="dm", grid=self.grid, space_order=self.space_order)
        Operator(Eq(dm, div(self.vp)), subs=self.spacing_map)()
        return dm

    def smooth(self, physical_parameters, sigma=5.0):
        """
        Apply devito.gaussian_smooth to model physical parameters.

        Parameters
        ----------
        physical_parameters : string or tuple of string
            Names of the fields to be smoothed.
        sigma : float
            Standard deviation of the smoothing operator.
        """
        model_parameters = self.physical_params()
        for i in physical_parameters:
            gaussian_smooth(model_parameters[i], sigma=sigma)
        return


@pytest.mark.parametrize('shape', [(51, 51), (16, 16, 16)])
def test_model_update(shape):

    # Set physical properties as numpy arrays
    vp = np.full(shape, 2.5, dtype=np.float32)  # vp constant of 2.5 km/s
    qp = 3.516*((vp[:]*1000.)**2.2)*10**(-6)  # Li's empirical formula
    b = 1 / (0.31*(vp[:]*1000.)**0.25)  # Gardner's relation

    # Define a simple visco-acoustic model from the physical parameters above
    va_model = SeismicModel(space_order=4, vp=vp, qp=qp, b=b, nbl=10,
                            origin=tuple([0. for _ in shape]), shape=shape,
                            spacing=[20. for _ in shape],)

    # Define a simple acoustic model with vp=1.5 km/s
    model = SeismicModel(space_order=4, vp=np.full_like(vp, 1.5), nbl=10,
                         origin=tuple([0. for _ in shape]), shape=shape,
                         spacing=[20. for _ in shape],)

    # Define a velocity Function
    vp_fcn = Function(name='vp0', grid=model.grid, space_order=4)
    vp_fcn.data[:] = 2.5

    # Test 1. Update vp of acoustic model from array
    model.update('vp', vp)
    assert np.array_equal(va_model.vp.data, model.vp.data)

    # Test 2. Update vp of acoustic model from Function
    model.update('vp', vp_fcn.data)
    assert np.array_equal(va_model.vp.data, model.vp.data)

    # Test 3. Create a new physical parameter in the acoustic model from array
    model.update('qp', qp)
    assert np.array_equal(va_model.qp.data, model.qp.data)

    # Make a set of physical parameters from each model
    tpl1_set = set(va_model.physical_parameters)
    tpl2_set = set(model.physical_parameters)

    # Physical parameters in either set but not in the intersection.
    diff_phys_par = tuple(tpl1_set ^ tpl2_set)

    # Turn acoustic model (it is just lacking 'b') into a visco-acoustic model
    slices = tuple(slice(model.nbl, -model.nbl) for _ in range(model.dim))
    for i in diff_phys_par:
        # Test 4. Create a new physical parameter in the acoustic model from function
        model.update(i, getattr(va_model, i).data[slices])
        assert np.array_equal(getattr(model, i).data, getattr(va_model, i).data)


# For backward compatibility
Model = SeismicModel
ModelElastic = SeismicModel
ModelViscoelastic = SeismicModel
ModelViscoacoustic = SeismicModel
