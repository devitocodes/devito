"""Operating-system and scheduler limits for host resources."""

import os
import re
from contextlib import suppress
from mmap import PAGESIZE
from pathlib import Path

from devito.logger import is_log_enabled_for, perf
from devito.tools import humanbytes, memoized_func

__all__ = ['cgroup_memory_limit', 'host_memory_available']

_PROC_SELF = Path('/proc/self')
# On 64-bit Linux, cgroup v1 uses the number of whole pages that fit
# in LONG_MAX (2**63 - 1) bytes to represent an unlimited cap.
# The memory.limit_in_bytes file reports the size of those pages in bytes.
_CGROUP_V1_UNLIMITED_PAGES = (2**63 - 1) // PAGESIZE
_CGROUP_V1_UNLIMITED_BYTES = _CGROUP_V1_UNLIMITED_PAGES * PAGESIZE


@memoized_func
def _cgroup_memory_mounts(mountinfo, fs):
    """
    Return the root and mount point of each visible memory controller mount.

    In `/proc/self/mountinfo`, the root is the part of the cgroup hierarchy
    exposed at the mount point. A mount may expose only a subtree. In v1,
    the `memory` superblock option identifies the memory controller.
    """
    mounts = []
    for line in mountinfo.splitlines():
        location, _, filesystem = line.partition(' - ')
        location, filesystem = location.split(), filesystem.split()
        if len(location) < 5 or len(filesystem) < 3:
            continue
        kind, _, options = filesystem[:3]
        if kind != fs or (kind == 'cgroup' and 'memory' not in options.split(',')):
            continue

        # Mountinfo escapes whitespace and backslashes as octal sequences.
        mounts.append(tuple(
            Path(re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), path))
            for path in location[3:5]
        ))

    return tuple(mounts)


def _cgroup_memory_limits(proc_self):
    """Yield each finite memory ceiling and its usage file up to the mount root."""
    try:
        groups = (proc_self / 'cgroup').read_text(errors='surrogateescape')
        mountinfo = (proc_self / 'mountinfo').read_text(errors='surrogateescape')
    except OSError:
        return

    # Each /proc/self/cgroup entry gives a hierarchy ID, a list of controllers,
    # and the process's group path. An empty list on hierarchy 0 denotes v2.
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
        return
    limit_name, usage_name = (('memory.limit_in_bytes', 'memory.usage_in_bytes')
                              if v1 else ('memory.max', 'memory.current'))

    for root, mountpoint in _cgroup_memory_mounts(mountinfo, fs):
        if group == Path('/'):
            # A private cgroup namespace reports its root as '/' even when
            # mountinfo identifies the mount root by its host path.
            relative = Path('.')
        elif group.is_relative_to(root):
            relative = group.relative_to(root)
        else:
            # A container can see a bind mount of its cgroup subtree while
            # reporting its membership relative to a private cgroup root.
            relative = group.relative_to('/')
            try:
                processes = (mountpoint / relative / 'cgroup.procs').read_text().split()
            except OSError:
                continue
            if str(os.getpid()) not in processes:
                continue

        for parent in (relative, *relative.parents):
            path = mountpoint / parent
            with suppress(OSError, ValueError):
                limit = int((path / limit_name).read_text())
                if limit >= 0 and (not v1 or limit < _CGROUP_V1_UNLIMITED_BYTES):
                    yield limit, path / usage_name


def _cgroup_memory_headroom(proc_self):
    """Return the tightest visible cgroup memory headroom in bytes.

    Read the current limit and usage of the group and each visible ancestor.
    A parent's usage also includes sibling processes and cgroups.
    Use the ceiling as an upper bound when usage is unavailable.
    Return None when no finite ceiling is visible.
    """
    headrooms = []
    for limit, usage_file in _cgroup_memory_limits(proc_self):
        headroom = limit
        with suppress(OSError, ValueError):
            headroom -= max(0, int(usage_file.read_text()))
        headrooms.append(max(0, headroom))

    return min(headrooms, default=None)


def cgroup_memory_limit():
    """Return the tightest visible cgroup memory ceiling in bytes, or None."""
    return min((limit for limit, _ in _cgroup_memory_limits(_PROC_SELF)), default=None)


def _slurm_integer(value):
    """Read a nonnegative Slurm memory size or resource count.

    Zero represents an unset, invalid, or negative field. Callers treat zero
    as an unspecified budget or count.
    """
    try:
        return max(0, int(value or '0'))
    except ValueError:
        return 0


@memoized_func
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


def _host_memory_budget(node_available, cgroup, slurm):
    limits = ((cgroup, 'cgroup'), (slurm, 'slurm'))
    limits = tuple((limit, reason) for limit, reason in limits if limit is not None)
    available, reason = min(
        (*limits, (node_available, 'node')), key=lambda entry: entry[0]
    )
    if limits and is_log_enabled_for('PERF'):
        perf(f'Host memory budget {humanbytes(available)} [{reason}]')

    return available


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
    return _host_memory_budget(
        node_available, _cgroup_memory_headroom(_PROC_SELF),
        _slurm_memory_limit(os.environ)
    )
