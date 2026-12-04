import os
import sys
from dataclasses import dataclass, field, replace
from mmap import PAGESIZE
from pathlib import Path
from subprocess import run
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from devito.arch import limits
from devito.logger import PERF


@dataclass
class CgroupMount:
    memory: dict = field(default_factory=dict)
    version: int = 2
    root: str = '/'
    group: str = '/'
    membership: str | None = None
    filesystem: str | None = None
    procs_at: str | None = None


@pytest.fixture
def cgroup_fs():
    files = {}
    host = SimpleNamespace(total=2**30, used=2**28)
    templates = {
        1: ('7:memory:', 'cgroup cgroup rw,memory',
            'memory.limit_in_bytes', 'memory.usage_in_bytes'),
        2: ('0::', 'cgroup2 cgroup rw', 'memory.max', 'memory.current'),
    }

    def read_text(path):
        try:
            return files[path]
        except KeyError:
            raise FileNotFoundError(path) from None

    def configure(*mounts):
        files.clear()
        memberships = []
        mountinfo = []

        for index, mount in enumerate(mounts, start=1):
            controller, filesystem, limit_file, usage_file = templates[mount.version]
            path = Path(f'/sys/fs/cgroup/memory {index}')
            escaped_path = str(path).replace(' ', r'\040')
            membership = mount.membership
            if membership is None:
                membership = f'{controller}{mount.group}'
            if mount.filesystem is not None:
                filesystem = mount.filesystem
            memberships.append(membership)
            mountinfo.append(f'{index} 0 0:{index} {mount.root} {escaped_path} rw - '
                             f'{filesystem}')

            if mount.procs_at is not None:
                files[path / mount.procs_at / 'cgroup.procs'] = f'{os.getpid()}\n'

            for group, (ceiling, usage) in mount.memory.items():
                if ceiling is not None:
                    files[path / group / limit_file] = str(ceiling)
                if usage is not None:
                    files[path / group / usage_file] = str(usage)

        files[Path('/proc/self/cgroup')] = '\n'.join(memberships)
        files[Path('/proc/self/mountinfo')] = '\n'.join(mountinfo)

    with (
        patch.object(Path, 'read_text', autospec=True, side_effect=read_text),
        patch.object(limits, 'virtual_memory', return_value=host),
    ):
        yield configure


def assert_cgroup_memory(*groups, ceiling, headroom):
    assert limits.cgroup_memory_query() == [(2**30, 2**28), *groups]
    assert limits.cgroup_memory_limit() == ceiling
    assert limits.cgroup_memory_headroom() == headroom


@pytest.fixture(params=[1, 2], ids=['v1', 'v2'])
def cgroup_version(request):
    return request.param


@pytest.mark.parametrize('root, job', [
    pytest.param('/', 'slurm/job_42', id='root-mount'),
    pytest.param('/slurm', 'job_42', id='subtree-mount'),
])
def test_cgroup_parent_headroom(cgroup_fs, cgroup_version, root, job):
    mount = CgroupMount(
        version=cgroup_version, root=root, group='/slurm/job_42/step',
        memory={f'{job}/step': (800, 500), job: (1000, 900)},
    )
    cgroup_fs(mount)
    assert_cgroup_memory((800, 500), (1000, 900), ceiling=800, headroom=100)

    mount.memory[job] = (1000, 1100)
    cgroup_fs(mount)
    assert_cgroup_memory((800, 500), (1000, 1100), ceiling=800, headroom=-100)


def test_cgroup_memory_in_hybrid_hierarchy(cgroup_fs):
    sentinel = 2**63 - PAGESIZE
    unified = CgroupMount(group='/job_42', memory={'job_42': (60, 10)})
    legacy = CgroupMount(
        version=1, root='/slurm', group='/slurm/job_42/task',
        memory={'job_42/task': (sentinel, 300)},
    )
    cgroup_fs(unified, legacy)
    assert_cgroup_memory((60, 10), (sentinel, 300), ceiling=60, headroom=50)

    unified.memory['job_42'] = ('max', 10)
    legacy.memory['job_42'] = (500, 375)
    cgroup_fs(unified, legacy)
    assert_cgroup_memory((sentinel, 300), (500, 375), ceiling=500, headroom=125)


def test_cgroup_namespace_root(cgroup_fs, cgroup_version):
    cgroup_fs(CgroupMount(
        version=cgroup_version, root='/containers/123', memory={'.': (400, 168)},
    ))
    assert_cgroup_memory((400, 168), ceiling=400, headroom=232)


def test_cgroup_nested_namespace(cgroup_fs, cgroup_version):
    cgroup_fs(CgroupMount(
        version=cgroup_version, root='/containers/123', group='/step',
        memory={'.': (400, 168)}, procs_at='step',
    ))
    assert_cgroup_memory(ceiling=2**30, headroom=3 * 2**28)


@pytest.mark.parametrize('value', [
    pytest.param(None, id='missing'),
    pytest.param('max', id='unlimited'),
    pytest.param('-1', id='negative'),
    pytest.param('malformed', id='malformed'),
])
def test_cgroup_host_fallback_without_ceiling(cgroup_fs, value):
    cgroup_fs(CgroupMount(memory={'.': (value, None)}))
    assert_cgroup_memory(ceiling=2**30, headroom=3 * 2**28)


@pytest.mark.parametrize('limit', [0, 2048])
def test_cgroup_ceiling_without_usage(cgroup_fs, limit):
    cgroup_fs(CgroupMount(memory={'.': (limit, None)}))
    assert_cgroup_memory((limit, 0), ceiling=limit, headroom=limit)


def test_cgroup_negative_usage(cgroup_fs):
    cgroup_fs(CgroupMount(memory={'.': (2048, -1)}))
    assert_cgroup_memory((2048, -1), ceiling=2048, headroom=2049)


def test_cgroup_malformed_usage(cgroup_fs):
    cgroup_fs(CgroupMount(memory={'.': (2048, 'malformed')}))
    with pytest.raises(ValueError, match='malformed'):
        limits.cgroup_memory_query()


@pytest.mark.parametrize('mount', [
    pytest.param(CgroupMount(membership='malformed'), id='bad-membership'),
    pytest.param(CgroupMount(group='/job', filesystem=''), id='missing-filesystem'),
    pytest.param(CgroupMount(group='/job', root='/elsewhere'), id='different-root'),
    pytest.param(CgroupMount(version=1, membership='5:cpu:/job',
                             filesystem='cgroup cgroup rw,cpu'), id='cpu-controller'),
    pytest.param(CgroupMount(group='/../job'), id='parent-traversal'),
])
def test_invalid_cgroup_metadata(cgroup_fs, mount):
    cgroup_fs(replace(mount, memory={'.': (0, 0), 'job': (0, 0)}))
    assert_cgroup_memory(ceiling=2**30, headroom=3 * 2**28)


@pytest.fixture(params=[
    pytest.param(({}, None), id='no-allocation'),
    pytest.param(({'SLURM_MEM_PER_NODE': '0'}, None), id='zero-per-node'),
    pytest.param(({'SLURM_MEM_PER_NODE': '-1'}, None), id='negative-per-node'),
    pytest.param(({'SLURM_MEM_PER_NODE': 'unavailable'}, None), id='invalid-per-node'),
    pytest.param(({'SLURM_MEM_PER_NODE': '640'}, 640), id='per-node'),
    pytest.param(({
        'SLURM_MEM_PER_CPU': '100', 'SLURM_CPUS_ON_NODE': '4',
        'SLURM_JOB_CPUS_PER_NODE': '72(x2),36', 'SLURM_NODEID': '0',
    }, 400), id='per-cpu'),
    pytest.param(({
        'SLURM_MEM_PER_GPU': '200', 'SLURM_GPUS_ON_NODE': '2', 'SLURM_GPUS': '8',
    }, 400), id='per-gpu-local-count'),
    pytest.param(({'SLURM_MEM_PER_GPU': '200', 'SLURM_GPUS_PER_NODE': '3'}, 600),
                 id='per-gpu-fallback-count'),
    pytest.param(({'SLURM_MEM_PER_GPU': '200', 'SLURM_GPUS': '8'}, None),
                 id='per-gpu-job-count-only'),
])
def slurm_env(request):
    env, mib = request.param
    with patch.dict(os.environ, env, clear=True):
        yield mib * 2**20 if mib is not None else None


def test_slurm_allocation_budget(slurm_env):
    # A launcher may leave scheduler variables behind outside a job.
    assert limits.slurm_memory_limit() is None
    with patch.dict(os.environ, SLURM_JOB_ID='42'):
        assert limits.slurm_memory_limit() == slurm_env


@pytest.mark.parametrize('node, cgroup, slurm, budget, reason', [
    (100, None, None, 100, None),
    (100, None, 16, 16, 'slurm'),
    (100, 24, 16, 16, 'slurm'),
    (100, 8, 16, 8, 'cgroup'),
    (2, 8, 4, 2, 'node'),
])
def test_host_memory_available(caplog, node, cgroup, slurm, budget, reason):
    host = SimpleNamespace(available=node)
    with (
        patch.object(limits, 'virtual_memory', return_value=host),
        patch.object(limits, 'cgroup_memory_headroom', return_value=cgroup),
        patch.object(limits, 'slurm_memory_limit', return_value=slurm),
        caplog.at_level(PERF, logger='Devito'),
    ):
        assert limits.host_memory_available() == budget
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
