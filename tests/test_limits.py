import os
from mmap import PAGESIZE

import pytest

from devito import Eq, Function, Grid, Operator
from devito.arch import ANYCPU, host_memory_available, limits
from devito.logger import PERF
from devito.types import host_layer

MIB = 2**20


@pytest.fixture
def proc_self(tmp_path, monkeypatch):
    proc = tmp_path / 'proc' / 'self'
    proc.mkdir(parents=True)
    monkeypatch.setattr(limits, '_PROC_SELF', proc)
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    monkeypatch.delenv('SLURM_JOBID', raising=False)
    return proc


def write_memory(group, limit, usage, *, v1=False):
    group.mkdir(parents=True, exist_ok=True)
    if v1:
        (group / 'memory.limit_in_bytes').write_text(str(limit))
        (group / 'memory.usage_in_bytes').write_text(str(usage))
    else:
        (group / 'memory.max').write_text(str(limit))
        (group / 'memory.current').write_text(str(usage))


def test_cgroup2_parent_headroom(proc_self, tmp_path):
    mount = tmp_path / 'memory with spaces'
    escaped_mount = str(mount).replace(' ', r'\040')
    (proc_self / 'mountinfo').write_text(
        f'1 2 0:44 / {escaped_mount} rw - cgroup2 cgroup rw\n'
    )
    (proc_self / 'cgroup').write_text('0::/slurm/job_42/step\n')
    job = mount / 'slurm' / 'job_42'
    write_memory(job / 'step', 800, 500)
    write_memory(job, 1000, 900)
    assert host_memory_available(2000) == 100
    assert host_memory_available(50) == 50

    write_memory(job, 1000, 1100)
    assert host_memory_available(2000) == 0


def test_cgroup1_memory_in_hybrid_hierarchy(proc_self, tmp_path, caplog):
    v1, v2 = tmp_path / 'memory', tmp_path / 'unified'
    (proc_self / 'mountinfo').write_text(
        f'1 2 0:44 / {v2} rw - cgroup2 cgroup rw\n'
        f'3 2 0:45 /slurm {v1} rw - cgroup cgroup rw,memory\n'
    )
    (proc_self / 'cgroup').write_text('7:memory:/slurm/job_42/task\n0::/job_42\n')
    write_memory(v2 / 'job_42', 60, 10)
    write_memory(v1 / 'job_42' / 'task', 2**63 - PAGESIZE, 300, v1=True)
    with caplog.at_level(PERF, logger='Devito'):
        assert host_memory_available(2000) == 2000
        assert 'Host memory budget' not in caplog.text

        write_memory(v1 / 'job_42', 500, 375, v1=True)
        assert host_memory_available(2000) == 125
        assert caplog.messages[-1] == 'Host memory budget 125 B [cgroup]'


def test_cgroup2_private_namespace(proc_self, tmp_path):
    mount = tmp_path / 'memory'
    (proc_self / 'mountinfo').write_text(
        f'1 2 0:44 /containers/123 {mount} rw - cgroup2 cgroup rw\n'
    )
    (proc_self / 'cgroup').write_text('0::/\n')
    write_memory(mount, 400, 168)
    (mount / 'cgroup.procs').write_text(f'{os.getpid()}\n')
    assert host_memory_available(500) == 232

    (mount / 'cgroup.procs').write_text('')
    assert host_memory_available(500) == 500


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
def test_slurm_allocation_budget(proc_self, monkeypatch, env, mib):
    for key in ('SLURM_MEM_PER_NODE', 'SLURM_MEM_PER_CPU', 'SLURM_MEM_PER_GPU',
                'SLURM_CPUS_ON_NODE', 'SLURM_GPUS_ON_NODE', 'SLURM_GPUS_PER_NODE'):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    # A launcher may leave scheduler variables behind outside a job.
    assert host_memory_available(1024 * MIB) == 1024 * MIB
    monkeypatch.setenv('SLURM_JOB_ID', '42')
    assert host_memory_available(1024 * MIB) == (mib or 1024) * MIB


def test_cgroup_and_slurm(proc_self, tmp_path, monkeypatch, caplog):
    mount = tmp_path / 'memory'
    (proc_self / 'mountinfo').write_text(f'1 2 0:44 / {mount} rw - cgroup2 cgroup rw\n')
    (proc_self / 'cgroup').write_text('0::/job_42\n')
    monkeypatch.setenv('SLURM_JOB_ID', '42')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '16')

    write_memory(mount / 'job_42', 'max', 24 * MIB)
    assert host_memory_available(1024 * MIB) == 16 * MIB
    write_memory(mount / 'job_42', 48 * MIB, 24 * MIB)
    assert host_memory_available(1024 * MIB) == 16 * MIB
    write_memory(mount / 'job_42', 32 * MIB, 24 * MIB)
    with caplog.at_level(PERF, logger='Devito'):
        assert host_memory_available(1024 * MIB) == 8 * MIB
        assert caplog.messages[-1] == 'Host memory budget 8 MB [cgroup]'

        monkeypatch.setenv('SLURM_MEM_PER_NODE', '4')
        assert host_memory_available(1024 * MIB) == 4 * MIB
        assert caplog.messages[-1] == 'Host memory budget 4 MB [slurm]'

        assert host_memory_available(2 * MIB) == 2 * MIB
        assert caplog.messages[-1] == 'Host memory budget 2 MB [node]'


def test_operator_uses_local_host_budget(proc_self, monkeypatch):
    grid = Grid(shape=(8, 8))
    field = Function(name='field', grid=grid)
    args = Operator(Eq(field, 1)).arguments()
    monkeypatch.setattr(ANYCPU, 'memavail', lambda: 1024 * MIB)
    monkeypatch.setattr(type(args.grid.distributor), 'nprocs_local', 4)
    monkeypatch.setenv('SLURM_JOB_ID', '42')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '64')

    consumed = args.nbytes_consumed_operator[host_layer]
    assert args.nbytes_avail_mapper[host_layer] == 16 * MIB - consumed
