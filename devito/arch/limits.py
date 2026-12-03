"""Operating-system and scheduler limits for host resources."""

import os
import re
from contextlib import suppress
from functools import lru_cache
from mmap import PAGESIZE
from pathlib import Path

from devito.logger import is_log_enabled_for, perf
from devito.tools import humanbytes

__all__ = ['host_memory_available']

_PROC_SELF = Path('/proc/self')
# The 64-bit v1 controller uses page-aligned LONG_MAX for an unlimited cap.
_CGROUP_V1_UNLIMITED = (2**63 - 1) // PAGESIZE * PAGESIZE


def _mount_path(value):
    # mountinfo escapes whitespace and backslashes as octal sequences.
    return Path(re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), value))


@lru_cache(maxsize=1)
def _cgroup_memory_mounts(mountinfo, fs):
    """Resolve the memory controller mounts described by mountinfo."""
    mounts = []
    for line in mountinfo.split('\n'):
        mount, _, superblock = line.partition(' - ')
        fields = mount.split(' ')
        details = superblock.split()
        if len(fields) < 5 or len(details) < 3 or details[0] != fs:
            continue
        if fs == 'cgroup' and 'memory' not in details[2].split(','):
            continue
        mounts.append(tuple(map(_mount_path, fields[3:5])))

    return tuple(mounts)


def _cgroup_memory_headroom():
    """Return the tightest visible cgroup memory headroom in bytes.

    Read the current limit and usage of the group and each visible ancestor.
    Return None when no memory limit and usage can be read together.
    """
    try:
        groups = (_PROC_SELF / 'cgroup').read_text(errors='surrogateescape')
        mountinfo = (_PROC_SELF / 'mountinfo').read_text(errors='surrogateescape')
    except OSError:
        return None

    memberships = {}
    for line in groups.split('\n'):
        fields = line.split(':', 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, group = fields
        if 'memory' in controllers.split(','):
            memberships['cgroup'] = Path(group)
        elif hierarchy == '0' and not controllers:
            memberships['cgroup2'] = Path(group)

    # On a hybrid system, the memory controller belongs to a single
    # hierarchy. A v1 memory membership takes precedence.
    v1 = 'cgroup' in memberships
    fs = 'cgroup' if v1 else 'cgroup2'
    group = memberships.get(fs)
    if group is None or not group.is_absolute() or '..' in group.parts:
        return None
    limit_name, usage_name = (('memory.limit_in_bytes', 'memory.usage_in_bytes')
                              if v1 else ('memory.max', 'memory.current'))

    headrooms = []
    for root, mountpoint in _cgroup_memory_mounts(mountinfo, fs):
        try:
            directory = mountpoint / group.relative_to(root)
        except ValueError:
            # A container can see a bind mount of its cgroup subtree while
            # reporting its membership relative to a private cgroup root.
            directory = mountpoint / group.relative_to('/')
            try:
                processes = (directory / 'cgroup.procs').read_text().split()
            except OSError:
                continue
            if str(os.getpid()) not in processes:
                continue

        # A parent can have less headroom than the process's own group,
        # since its usage also includes sibling processes and cgroups.
        for path in (directory, *directory.parents):
            with suppress(OSError, ValueError):
                limit = int((path / limit_name).read_text())
                if limit >= 0 and (not v1 or limit < _CGROUP_V1_UNLIMITED):
                    usage = int((path / usage_name).read_text())
                    if usage >= 0:
                        headrooms.append(max(0, limit - usage))
            if path == mountpoint:
                break

    return min(headrooms, default=None)


def _slurm_integer(value):
    """Read a nonnegative Slurm memory size or resource count.

    Zero represents an unset, invalid, or negative field. Callers treat zero
    as an unspecified budget or count.
    """
    try:
        return max(0, int(value or '0'))
    except ValueError:
        return 0


@lru_cache(maxsize=1)
def _slurm_memory_bytes(memory, count='1', fallback_count=None):
    """Convert the selected Slurm memory request and local count to bytes."""
    units = _slurm_integer(count) or _slurm_integer(fallback_count)
    budget = _slurm_integer(memory) * units
    return budget * 2**20 if budget else None


def _slurm_memory_limit(env):
    if not (env.get('SLURM_JOB_ID') or env.get('SLURM_JOBID')):
        return None

    if 'SLURM_MEM_PER_NODE' in env:
        return _slurm_memory_bytes(env['SLURM_MEM_PER_NODE'])
    if 'SLURM_MEM_PER_CPU' in env:
        return _slurm_memory_bytes(
            env['SLURM_MEM_PER_CPU'], env.get('SLURM_CPUS_ON_NODE')
        )

    return _slurm_memory_bytes(
        env.get('SLURM_MEM_PER_GPU'), env.get('SLURM_GPUS_ON_NODE'),
        env.get('SLURM_GPUS_PER_NODE')
    )


def host_memory_available(node_available):
    """
    Return available host memory in bytes.

    Cgroup headroom accounts for usage in the process's group and its
    visible ancestors. Slurm's `task/cgroup` plugin applies the job's RAM
    limit through cgroups when `ConstrainRAMSpace` is enabled.

    Slurm can also enforce an allocation through job accounting
    (`OverMemoryKill`). A visible cgroup cap can come from a container or
    systemd scope, so also apply any local allocation reported in the
    Slurm environment.
    """
    limits = {
        source: limit for source, limit in (
            ('cgroup headroom', _cgroup_memory_headroom()),
            ('Slurm allocation', _slurm_memory_limit(os.environ)),
        )
        if limit is not None
    }
    available = min((node_available, *limits.values()))
    if limits and is_log_enabled_for('PERF'):
        details = ', '.join(f'{source} {humanbytes(limit)}'
                            for source, limit in limits.items())
        perf(f'Host memory budget {humanbytes(available)} '
             f'(node available {humanbytes(node_available)}, {details})')

    return available
