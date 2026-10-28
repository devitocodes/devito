import ctypes
import os
from pathlib import Path

try:
    from petsctools import MissingPetscException, get_petscvariables
    petsc_variables = get_petscvariables()
except ImportError:
    petsc_variables = {}
except MissingPetscException:
    petsc_variables = {}

from devito.parameters import configuration
from devito.tools import memoized_func

# Whether a single field solve evaluates the constant part of its equations
# separately, in a `FormRHS` callback, and passes it to `SNESSolve` as `b`.
# By default every term stays in the residual, so that `SNESSolve` solves
# F(x) = 0. Read when `petscsolve` is called, so it must be set before then.
configuration.add('petsc-separate-rhs', 0, [0, 1], preprocessor=bool)


class PetscOSError(OSError):
    pass


@memoized_func
def get_petsc_dir():
    petsc_dir = os.environ.get('PETSC_DIR')
    if petsc_dir is None:
        raise PetscOSError("PETSC_DIR environment variable not set")
    else:
        petsc_dir = (Path(petsc_dir),)

    petsc_arch = os.environ.get('PETSC_ARCH')
    if petsc_arch is not None:
        petsc_dir += (petsc_dir[0] / petsc_arch,)

    petsc_installed = petsc_dir[-1] / 'include' / 'petscconf.h'
    if not petsc_installed.is_file():
        raise PetscOSError("PETSc is not installed")

    return petsc_dir


@memoized_func
def core_metadata(extra_includes=()):
    """
    Build PETSc compiler metadata. `extra_includes` is a tuple of
    solver specific PETSc headers - e.g. the header 'petscdmshell.h' is
    required for geometric multigrid solvers.
    """
    petsc_dir = get_petsc_dir()

    petsc_include = tuple([arch / 'include' for arch in petsc_dir])
    petsc_lib = tuple([arch / 'lib' for arch in petsc_dir])

    return {
        'includes': ('petscsnes.h', 'petscdmda.h') + extra_includes,
        'include_dirs': petsc_include,
        'libs': ('petsc'),
        'lib_dirs': petsc_lib,
        'ldflags': tuple([f"-Wl,-rpath,{lib}" for lib in petsc_lib])
    }


# Maximum number of bytes for a KSPType string in the profiler struct.
KSPTYPE_MAX_LEN = 64


def get_petsc_type_mappings():
    try:
        petsc_precision = petsc_variables['PETSC_PRECISION']
    except KeyError:
        printer_mapper = {}
        petsc_type_to_ctype = {}
    else:
        petsc_scalar = 'PetscScalar'
        # TODO: Check to see whether Petsc is compiled with
        # 32-bit or 64-bit integers
        printer_mapper = {ctypes.c_int: 'PetscInt'}

        if petsc_precision == 'single':
            printer_mapper[ctypes.c_float] = petsc_scalar
        elif petsc_precision == 'double':
            printer_mapper[ctypes.c_double] = petsc_scalar

        # Used to construct ctypes.Structures that wrap PETSc objects
        petsc_type_to_ctype = {v: k for k, v in printer_mapper.items()}
        # Add other PETSc types
        petsc_type_to_ctype.update({
            # Store a copy so it doesn't segfault after SNESDestroy
            'KSPType': ctypes.c_char * KSPTYPE_MAX_LEN,
            'KSPConvergedReason': petsc_type_to_ctype['PetscInt'],
            'KSPNormType': petsc_type_to_ctype['PetscInt'],
        })
    return printer_mapper, petsc_type_to_ctype


petsc_type_mappings, petsc_type_to_ctype = get_petsc_type_mappings()


petsc_languages = ['petsc']
