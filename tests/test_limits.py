import os
import sys
from mmap import PAGESIZE
from pathlib import Path
from subprocess import run
from textwrap import dedent

import pytest

from devito.arch import limits
from devito.logger import PERF

MIB = 2**20


@pytest.fixture
def proc_self(tmp_path):
    proc = tmp_path / 'proc' / 'self'
    proc.mkdir(parents=True)
    return proc


def write_memory(group, limit, usage, *, v1=False):
    group.mkdir(parents=True, exist_ok=True)
    if v1:
        (group / 'memory.limit_in_bytes').write_text(str(limit))
        (group / 'memory.usage_in_bytes').write_text(str(usage))
    else:
        (group / 'memory.max').write_text(str(limit))
        (group / 'memory.current').write_text(str(usage))


@pytest.mark.parametrize('root', ['/', '/slurm'])
@pytest.mark.parametrize('v1', [False, True])
def test_cgroup_parent_headroom(proc_self, tmp_path, root, v1):
    mount = tmp_path / 'memory with spaces'
    escaped_mount = str(mount).replace(' ', r'\040')
    membership = '7:memory:' if v1 else '0::'
    filesystem = 'cgroup cgroup rw,memory' if v1 else 'cgroup2 cgroup rw'
    (proc_self / 'mountinfo').write_text(
        f'1 2 0:44 {root} {escaped_mount} rw - {filesystem}\n'
    )
    (proc_self / 'cgroup').write_text(f'{membership}/slurm/job_42/step\n')
    job = mount / Path('/slurm/job_42').relative_to(root)
    write_memory(job / 'step', 800, 500, v1=v1)
    write_memory(job, 1000, 900, v1=v1)

    assert [cap for cap, _ in limits._cgroup_memory_limits(proc_self)] == [800, 1000]
    assert limits._cgroup_memory_headroom(proc_self) == 100

    write_memory(job, 1000, 1100, v1=v1)
    assert limits._cgroup_memory_headroom(proc_self) == 0


def test_cgroup1_memory_in_hybrid_hierarchy(proc_self, tmp_path):
    v1, v2 = tmp_path / 'memory', tmp_path / 'unified'
    (proc_self / 'mountinfo').write_text(
        f'1 2 0:44 / {v2} rw - cgroup2 cgroup rw\n'
        f'3 2 0:45 /slurm {v1} rw - cgroup cgroup rw,memory\n'
    )
    (proc_self / 'cgroup').write_text('7:memory:/slurm/job_42/task\n0::/job_42\n')
    write_memory(v2 / 'job_42', 60, 10)
    write_memory(v1 / 'job_42' / 'task', 2**63 - PAGESIZE, 300, v1=True)
    assert not list(limits._cgroup_memory_limits(proc_self))
    assert limits._cgroup_memory_headroom(proc_self) is None

    write_memory(v1 / 'job_42', 500, 375, v1=True)
    assert limits._cgroup_memory_headroom(proc_self) == 125


@pytest.mark.parametrize('v1', [False, True])
def test_cgroup_namespace_root(proc_self, tmp_path, v1):
    mount = tmp_path / 'memory'
    filesystem = 'cgroup cgroup rw,memory' if v1 else 'cgroup2 cgroup rw'
    (proc_self / 'mountinfo').write_text(
        f'1 2 0:44 /containers/123 {mount} rw - {filesystem}\n'
    )
    (proc_self / 'cgroup').write_text('7:memory:/\n' if v1 else '0::/\n')
    write_memory(mount, 400, 168, v1=v1)

    # The bind mount exposes the namespace root even without cgroup.procs.
    assert [cap for cap, _ in limits._cgroup_memory_limits(proc_self)] == [400]
    assert limits._cgroup_memory_headroom(proc_self) == 232


@pytest.mark.parametrize('v1', [False, True])
def test_cgroup_nested_namespace(proc_self, tmp_path, v1):
    mount = tmp_path / 'memory'
    filesystem = 'cgroup cgroup rw,memory' if v1 else 'cgroup2 cgroup rw'
    (proc_self / 'mountinfo').write_text(
        f'1 2 0:44 /containers/123 {mount} rw - {filesystem}\n'
    )
    (proc_self / 'cgroup').write_text('7:memory:/step\n' if v1 else '0::/step\n')
    write_memory(mount, 400, 168, v1=v1)
    step = mount / 'step'
    step.mkdir()
    (step / 'cgroup.procs').write_text(f'{os.getpid()}\n')
    assert limits._cgroup_memory_headroom(proc_self) == 232

    (step / 'cgroup.procs').write_text('')
    assert limits._cgroup_memory_headroom(proc_self) is None


@pytest.mark.parametrize('value, usage, caps', [
    (None, None, []),
    ('max', None, []),
    ('-1', None, []),
    ('malformed', None, []),
    ('0', None, [0]),
    ('2048', None, [2048]),
    ('2048', 'malformed', [2048]),
    ('2048', '-1', [2048]),
])
def test_cgroup_ceiling_without_usage(proc_self, tmp_path, value, usage, caps):
    mount = tmp_path / 'memory'
    mount.mkdir()
    (proc_self / 'mountinfo').write_text(f'1 2 0:44 / {mount} rw - cgroup2 cgroup rw\n')
    (proc_self / 'cgroup').write_text('0::/\n')
    if value is not None:
        (mount / 'memory.max').write_text(value)
    if usage is not None:
        (mount / 'memory.current').write_text(usage)

    assert [cap for cap, _ in limits._cgroup_memory_limits(proc_self)] == caps
    assert limits._cgroup_memory_headroom(proc_self) == min(caps, default=None)


@pytest.mark.parametrize('membership, root, filesystem', [
    ('malformed', '/', 'cgroup2 cgroup rw'),
    ('0::/job', '/', ''),
    ('0::/job', '/elsewhere', 'cgroup2 cgroup rw'),
    ('5:cpu:/job', '/', 'cgroup cgroup rw,cpu'),
    ('0::/../job', '/', 'cgroup2 cgroup rw'),
])
def test_invalid_cgroup_metadata(proc_self, tmp_path, membership, root, filesystem):
    mount = tmp_path / 'memory'
    write_memory(mount, 0, 0)
    (proc_self / 'cgroup').write_text(membership)
    (proc_self / 'mountinfo').write_text(f'1 2 0:44 {root} {mount} rw - {filesystem}')
    assert not list(limits._cgroup_memory_limits(proc_self))


@pytest.mark.parametrize('env, mib', [
    ({}, None),
    ({'SLURM_MEM_PER_NODE': '0'}, None),
    ({'SLURM_MEM_PER_NODE': '-1'}, None),
    ({'SLURM_MEM_PER_NODE': 'unavailable'}, None),
    ({'SLURM_MEM_PER_NODE': '640'}, 640),
    ({'SLURM_MEM_PER_CPU': '100', 'SLURM_CPUS_ON_NODE': '4',
      'SLURM_JOB_CPUS_PER_NODE': '72(x2),36', 'SLURM_NODEID': '0'}, 400),
    ({'SLURM_MEM_PER_GPU': '200', 'SLURM_GPUS_ON_NODE': '2', 'SLURM_GPUS': '8'}, 400),
    ({'SLURM_MEM_PER_GPU': '200', 'SLURM_GPUS_PER_NODE': '3'}, 600),
    ({'SLURM_MEM_PER_GPU': '200', 'SLURM_GPUS': '8'}, None),
])
def test_slurm_allocation_budget(env, mib):
    # A launcher may leave scheduler variables behind outside a job.
    assert limits._slurm_memory_limit(env) is None
    expected = mib * MIB if mib is not None else None
    assert limits._slurm_memory_limit(dict(env, SLURM_JOB_ID='42')) == expected


@pytest.mark.parametrize('node, cgroup, slurm, budget, reason', [
    (100, None, None, 100, None),
    (100, None, 16, 16, 'slurm'),
    (100, 24, 16, 16, 'slurm'),
    (100, 8, 16, 8, 'cgroup'),
    (2, 8, 4, 2, 'node'),
])
def test_host_memory_budget(caplog, node, cgroup, slurm, budget, reason):
    with caplog.at_level(PERF, logger='Devito'):
        assert limits._host_memory_budget(node, cgroup, slurm) == budget
    if reason is None:
        assert not caplog.messages
    else:
        assert caplog.messages == [f'Host memory budget {budget} B [{reason}]']


def test_operator_host_budget():
    script = dedent('''
        from types import SimpleNamespace

        from devito import Eq, Function, Grid, Operator
        from devito.operator.operator import ArgumentsMap
        from devito.types import host_layer

        field = Function(name='field', grid=Grid(shape=(8, 8)))
        op = Operator(Eq(field, 1))
        args = op.arguments()
        grid = SimpleNamespace(comm=args.comm,
                               distributor=SimpleNamespace(nprocs_local=4))
        local = ArgumentsMap(args, grid, op)
        consumed = local.nbytes_consumed_operator[host_layer]
        assert local.nbytes_avail_mapper[host_layer] == 2**20 - consumed
    ''')
    env = dict(os.environ, SLURM_JOB_ID='42', SLURM_MEM_PER_NODE='4', DEVITO_MPI='0')
    run(
        [sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
        env=env, check=True, timeout=60
    )
