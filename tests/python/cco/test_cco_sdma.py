# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""``mori.ops.cco_sdma``: CPU contract tests against a mocked communicator and
HIP module, plus 2/4/8-GPU integration tests through ``cco_sdma_worker.py``."""

import contextlib
import ctypes
import importlib
import json
import os
import re
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from . import kfd_settle

ROOT = Path(__file__).resolve().parents[3]
WORKER = Path(__file__).with_name("cco_sdma_worker.py")
CAPACITY = 1 << 20
WIN, DEV = 0x1000, 0x2000

KERNELS = {
    "cco_sdma_init_kernel",
    "cco_sdma_rs_post_and_wait_kernel",
    "cco_sdma_rs_reduce_and_release_bf16",
    "cco_sdma_rs_reduce_and_release_fp16",
    "cco_sdma_rs_reduce_and_release_fp32",
}


class _Device:
    type = "cuda"

    def __init__(self, index=0, matches="cpu"):
        self.index = index
        self._matches = torch.device(matches) if matches else None

    def __eq__(self, other):
        if isinstance(other, _Device):
            return self.index == other.index
        return self._matches is not None and other == self._matches

    def __ne__(self, other):
        return not self == other

    __hash__ = object.__hash__


class _Requirements:
    __slots__ = (
        "gda_connection_type",
        "gda_context_count",
        "gda_signal_count",
        "gda_counter_count",
        "sdma_queue_count",
    )


class _Module:
    def __init__(self):
        self.launches = []
        self.ok = 1
        self.fail = None

    def get_function(self, name):
        if name not in KERNELS:
            raise RuntimeError(f"hipModuleGetFunction({name})")
        return SimpleNamespace(launch=lambda *args: self._launch(name, *args))

    def _launch(self, name, grid, block, shared, stream, *args):
        assert shared == 0
        self.launches.append(
            (name.removeprefix("cco_sdma_"), stream, grid, block, args)
        )
        if name == self.fail:
            raise RuntimeError(f"hipModuleLaunchKernel({name})")
        if name == "cco_sdma_init_kernel":
            ctypes.c_int32.from_address(args[2]).value = self.ok


def _resource(log, name, fail_close=False, **attrs):
    def close():
        log.append(f"close {name}")
        if fail_close:
            raise RuntimeError(f"close {name} failed")

    return SimpleNamespace(close=close, **attrs)


def _comm(world=8, rank=0, queues=2, fail_dev_close=False, dev_ptr=DEV):
    log = []
    comm = Mock(name="comm", rank=rank, nranks=world, is_valid=True)
    comm.log = log
    comm.alloc_mem.side_effect = lambda size, *, cached=None: (
        log.append(("alloc", size, cached))
        or _resource(log, "mem", ptr=0x500, uncached=not cached)
    )
    comm.register_window.side_effect = lambda ptr, size: (
        log.append(("window", ptr, size)) or _resource(log, "win", handle=WIN)
    )

    def create_dev(reqs):
        assert reqs.gda_connection_type == 0
        assert (
            reqs.gda_context_count
            == reqs.gda_signal_count
            == reqs.gda_counter_count
            == 0
        )
        log.append(("dev", reqs.sdma_queue_count))
        return _resource(
            log,
            "dev",
            fail_close=fail_dev_close,
            ptr=dev_ptr,
            lsa_size=world,
            lsa_rank=rank,
            sdma_num_queue=queues,
        )

    comm.create_dev_comm.side_effect = create_dev
    return comm


@pytest.fixture
def env(monkeypatch):
    for name in [m for m in sys.modules if m == "mori" or m.startswith("mori.")]:
        monkeypatch.delitem(sys.modules, name)
    mori, ops, cco = ModuleType("mori"), ModuleType("mori.ops"), ModuleType("mori.cco")
    mori.__path__, ops.__path__ = [], [str(ROOT / "python/mori/ops")]
    cco.CCODevCommRequirements, cco.GDA_CONNECTION_NONE = _Requirements, 0
    for module in (mori, ops, cco):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    pkg = importlib.import_module("mori.ops.cco_sdma")
    collectives = sys.modules["mori.ops.cco_sdma.collectives"]

    module = _Module()
    real_load_module = collectives._load_module
    load_module = Mock(return_value=module)
    monkeypatch.setattr(collectives, "_load_module", load_module)
    stream = SimpleNamespace(
        device=_Device(), cuda_stream=0xABC, synchronize=Mock(), wait_stream=Mock()
    )
    state = SimpleNamespace(capturing=set(), active_stream=None, current=0)

    @contextlib.contextmanager
    def _stream_ctx(s):
        prev = state.active_stream
        state.active_stream = s
        try:
            yield
        finally:
            state.active_stream = prev

    @contextlib.contextmanager
    def _device_ctx(device):
        prev = state.current
        state.current = device.index
        try:
            yield
        finally:
            state.current = prev

    monkeypatch.setattr(torch.cuda, "device", _device_ctx)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: id(state.active_stream) in state.capturing,
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state.current)
    real_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *a, device=None, **k: real_empty(*a, **k)
    )
    record = Mock()
    monkeypatch.setattr(torch.Tensor, "record_stream", record, raising=False)
    yield SimpleNamespace(
        pkg=pkg,
        module=module,
        state=state,
        stream=stream,
        record=record,
        load_module=load_module,
        real_load_module=real_load_module,
    )
    for name in [m for m in sys.modules if m.startswith("mori.ops.")]:
        del sys.modules[name]


def _inbox(env, comm=None, **kwargs):
    comm = _comm() if comm is None else comm
    kwargs.setdefault("stream", env.stream)
    return env.pkg.CcoSdmaInbox(comm, CAPACITY, **kwargs)


def _tensors(world, dtype=torch.float32, cols=4, rows=2):
    return (
        torch.zeros(rows, cols, dtype=dtype),
        torch.zeros(world * rows, cols, dtype=dtype),
    )


def test_exports_layout_and_hip_symbols(env):
    pkg = env.pkg
    assert pkg.API_VERSION == 1 and pkg.MAX_WORLD == 8
    assert {
        "CcoSdmaInbox",
        "CcoSdmaReduceScatter",
    } <= set(pkg.__all__)
    assert pkg.CcoSdmaInbox.per_rank_vmm(16, 2) == 4 << 30
    assert pkg.CcoSdmaInbox.per_rank_vmm(512 << 20, 8) == 12 << 30
    source = (ROOT / "src/ops/kernels/cco_sdma_collectives.hip").read_text()
    assert set(re.findall(r"\bcco_sdma_\w+", source)) == KERNELS


def test_inbox_caches_modules_per_device(env, monkeypatch):
    collectives = sys.modules["mori.ops.cco_sdma.collectives"]
    monkeypatch.setattr(collectives, "_load_module", env.real_load_module)
    hsaco = "/tmp/cco_sdma_collectives.hsaco"
    jit, core, driver = (
        ModuleType(f"mori.jit{suffix}") for suffix in ("", ".core", ".hip_driver")
    )
    jit.__path__ = []
    core.compile_genco = Mock(return_value=hsaco)
    loaded_devices = []

    def load(path):
        loaded_devices.append(torch.cuda.current_device())
        return _Module()

    driver.HipModule = Mock(side_effect=load)
    for module in (jit, core, driver):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    other_stream = SimpleNamespace(**vars(env.stream))
    other_stream.device = _Device(index=1)
    with _inbox(env) as first, _inbox(env, stream=other_stream) as other:
        assert first._module is not other._module
        with _inbox(env) as again:
            assert first._module is again._module
    core.compile_genco.assert_called_once_with("cco_sdma_collectives")
    assert [call.args for call in driver.HipModule.call_args_list] == [
        (hsaco,),
        (hsaco,),
    ]
    assert loaded_devices == [0, 1]


@pytest.mark.parametrize("cached", [False, True])
def test_inbox_setup_agree_rollback_and_close(env, cached):
    comm = _comm(world=4, queues=2)
    votes = []
    inbox = _inbox(
        env,
        comm,
        sdma_queue_count=2,
        cached=cached,
        agree=lambda ok: votes.append(ok) or ok,
    )
    assert votes == [True] * 5
    assert inbox.uncached is (not cached)
    assert inbox.sdma_queue_count == 2
    assert comm.log == [
        ("alloc", 256 + 2 * 4 * CAPACITY, cached),
        ("window", 0x500, 256 + 2 * 4 * CAPACITY),
        ("dev", 2),
    ]
    inbox.close()
    inbox.close()  # idempotent
    assert comm.log[-3:] == ["close dev", "close win", "close mem"]
    comm.destroy.assert_not_called()

    # Local fault reports agree(False); _init failure rolls back dev, win, mem.
    local_votes = []
    comm_local = _comm(world=4, queues=2)
    comm_local.alloc_mem.side_effect = RuntimeError("oom")
    with pytest.raises(RuntimeError, match="oom"):
        _inbox(env, comm_local, agree=lambda ok: local_votes.append(ok) or ok)
    assert local_votes == [True, False]

    env.module.ok = 0
    comm_init = _comm(world=4, queues=2)
    with pytest.raises(RuntimeError, match="disconnected"):
        _inbox(env, comm_init)
    assert comm_init.log[-3:] == ["close dev", "close win", "close mem"]
    env.module.ok = 1

    # Peer fault after create_dev rolls back dev, win, mem; close() still frees win + mem if dev.close fails.
    comm2 = _comm(world=4, queues=2)
    step = iter([True, True, True, False])
    with pytest.raises(RuntimeError, match="another rank"):
        _inbox(env, comm2, agree=lambda ok: next(step) if ok else False)
    assert comm2.log[-3:] == ["close dev", "close win", "close mem"]

    comm_err = _comm(world=4, queues=2, fail_dev_close=True)
    inbox_err = _inbox(env, comm_err)
    with pytest.raises(RuntimeError, match="close dev failed"):
        inbox_err.close()
    assert comm_err.log[-3:] == ["close dev", "close win", "close mem"]


def test_inbox_rejects_bad_setup_and_capture(env):
    for world, cap, kw in [
        (1, CAPACITY, {}),
        (9, CAPACITY, {}),
        (8, 24, {}),
        (8, CAPACITY, {"sdma_queue_count": 3}),
        (8, CAPACITY, {"sdma_queue_count": True}),
        (8, CAPACITY, {"cached": 1}),
    ]:
        comm = _comm(world=world)
        with pytest.raises(ValueError):
            env.pkg.CcoSdmaInbox(comm, cap, stream=env.stream, **kw)
        assert comm.log == []

    # Stream-specific capture check: env.stream capturing rejects even when not ambient current.
    env.state.capturing.add(id(env.stream))
    comm = _comm()
    with pytest.raises(RuntimeError, match="capture"):
        _inbox(env, comm)
    assert comm.log == []


def test_inbox_rejects_cached_fallback(env):
    comm = _comm()
    comm.alloc_mem.side_effect = None
    comm.alloc_mem.return_value = _resource(comm.log, "mem", uncached=False)
    agree = Mock(side_effect=lambda ok: ok)
    with pytest.raises(RuntimeError, match="requires uncached VMM"):
        _inbox(env, comm, agree=agree)
    assert [call.args for call in agree.call_args_list] == [(True,), (False,)]
    assert comm.log == ["close mem"]
    comm.register_window.assert_not_called()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"dev_ptr": 0}, "null pointer"),
        ({"queues": 0}, "BUILD_CCO_SDMA and MORI_ENABLE_SDMA=1"),
        ({"queues": 4}, "existing DevComm has a fixed queue count of 4"),
    ],
)
def test_inbox_rejects_invalid_dev_comm(env, kwargs, message):
    comm = _comm(**kwargs)
    with pytest.raises(RuntimeError, match=message):
        _inbox(env, comm)
    assert comm.log[-3:] == ["close dev", "close win", "close mem"]
    assert env.module.launches == []


def test_inbox_rejects_invalid_agree_and_destroyed_comm_before_jit(env):
    with pytest.raises(TypeError, match="agree"):
        _inbox(env, agree=False)
    comm = _comm()
    comm.is_valid = False
    agree = Mock(return_value=False)
    with pytest.raises(RuntimeError, match="communicator is not valid"):
        _inbox(env, comm, agree=agree)
    agree.assert_called_once_with(False)
    env.load_module.assert_not_called()
    assert comm.log == []


@pytest.mark.parametrize(
    "kwargs", [{"sdma_queue_count": 2}, {"cached": False}, {"agree": lambda ok: ok}]
)
def test_rs_rejects_shared_inbox_setup_options(env, kwargs):
    with _inbox(env) as inbox:
        with pytest.raises(ValueError, match="apply only without an inbox"):
            env.pkg.CcoSdmaReduceScatter(inbox.comm, inbox=inbox, **kwargs)


def test_rs_invalid_record_streams_votes_before_owned_inbox_setup(env):
    comm = _comm()
    agree = Mock(return_value=False)
    kwargs = {"stream": env.stream, "record_streams": 1}
    with pytest.raises(TypeError, match="agree"):
        env.pkg.CcoSdmaReduceScatter(comm, CAPACITY, agree=False, **kwargs)
    with pytest.raises(TypeError, match="record_streams"):
        env.pkg.CcoSdmaReduceScatter(comm, CAPACITY, agree=agree, **kwargs)
    agree.assert_called_once_with(False)
    env.load_module.assert_not_called()
    assert comm.log == []


def test_rs_record_streams_and_context_validation(env):
    with _inbox(env) as inbox:
        with pytest.raises(TypeError, match="record_streams"):
            env.pkg.CcoSdmaReduceScatter(inbox.comm, inbox=inbox, record_streams=1)
        op = env.pkg.CcoSdmaReduceScatter(inbox.comm, inbox=inbox, record_streams=False)
        shard, full = _tensors(inbox.world_size)
        with op:
            op.reduce_scatter(shard, full)
        env.record.assert_not_called()
        with pytest.raises(RuntimeError, match="closed"):
            with op:
                pytest.fail("closed op cannot be entered")


@pytest.mark.parametrize(
    "dtype,suffix",
    [(torch.bfloat16, "bf16"), (torch.float16, "fp16"), (torch.float32, "fp32")],
)
def test_rs_launches_owned_and_shared_inbox(env, dtype, suffix):
    comm = _comm(world=4)
    with _inbox(env, comm) as inbox:
        rs = env.pkg.CcoSdmaReduceScatter(comm, inbox=inbox, record_streams=True)
        env.module.launches.clear()
        env.record.reset_mock()

        shard, full = _tensors(4, dtype=dtype, cols=16, rows=2)
        rs.reduce_scatter(shard, full)
        assert env.record.call_count == 2

        assert [n for n, *_ in env.module.launches] == [
            "rs_post_and_wait_kernel",
            f"rs_reduce_and_release_{suffix}",
        ]
        _, s0, g0, b0, a0 = env.module.launches[0]
        _, s1, _, _, a1 = env.module.launches[1]
        assert s0 == s1 == 0xABC
        assert (g0, b0) == ((1,), (64,))
        assert a0 == (WIN, DEV, full.data_ptr(), CAPACITY, shard.nbytes)
        assert a1 == (
            WIN,
            DEV,
            full.data_ptr(),
            shard.data_ptr(),
            CAPACITY,
            shard.nbytes // 16,
        )
        rs.close()
        assert "close dev" not in comm.log
    assert comm.log[-3:] == ["close dev", "close win", "close mem"]

    # Standalone owned-inbox lifecycle (inbox=None) + inbox mismatch guard.
    comm_own = _comm(world=4)
    with env.pkg.CcoSdmaReduceScatter(comm_own, CAPACITY, stream=env.stream) as rs_own:
        with pytest.raises(ValueError, match="inbox"):
            env.pkg.CcoSdmaReduceScatter(_comm(world=4), inbox=rs_own.inbox)
    assert comm_own.log[-3:] == ["close dev", "close win", "close mem"]


def test_validation_and_taint(env):
    comm = _comm(world=4)
    inbox = _inbox(env, comm)
    rs = env.pkg.CcoSdmaReduceScatter(comm, inbox=inbox)
    other_rs = env.pkg.CcoSdmaReduceScatter(comm, inbox=inbox)
    env.module.launches.clear()

    shard, full = _tensors(4, dtype=torch.bfloat16, cols=16, rows=2)
    with pytest.raises(ValueError, match="contiguous"):
        rs.reduce_scatter(shard, full.t().contiguous().t())
    with pytest.raises(ValueError, match="BF16/FP16/FP32"):
        rs.reduce_scatter(shard.int(), full.int())
    with pytest.raises(ValueError):
        rs.reduce_scatter(full[1:3], full)  # partial local-shard overlap on rank 0
    env.state.current = 1
    with pytest.raises(ValueError, match="device"):
        rs.reduce_scatter(shard, full)
    env.state.current = 0
    assert env.module.launches == []

    # Destroyed comm is rejected while inbox is still open.
    comm.is_valid = False
    with pytest.raises(RuntimeError, match="closed"):
        rs.reduce_scatter(shard, full)
    comm.is_valid = True

    # Launch failure taints the shared inbox for every op sharing it.
    env.module.fail = "cco_sdma_rs_post_and_wait_kernel"
    with pytest.raises(RuntimeError):
        rs.reduce_scatter(shard, full)
    with pytest.raises(RuntimeError, match="tainted"):
        other_rs.reduce_scatter(shard, full)
    inbox.close()


# ── multi-GPU ────────────────────────────────────────────────────────────────

_QUEUE_EXHAUSTED = "anvil.cpp"


def _spawn(world, last=False):
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    result = kfd_settle.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
            str(WORKER),
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = result.stdout + result.stderr
    if result.returncode != 0 and _QUEUE_EXHAUSTED in out and not last:
        time.sleep(45)
        return _spawn(world, last=True)
    assert result.returncode == 0, out[-8000:]
    return {
        r["case"]: r["ranks"]
        for r in (
            json.loads(ln.removeprefix("RESULT_JSON "))
            for ln in out.splitlines()
            if ln.startswith("RESULT_JSON ")
        )
    }


@pytest.fixture(scope="module", params=[2, 4, 8])
def cases(request):
    world = request.param
    if torch.version.hip is None or torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} ROCm GPUs")
    return _spawn(world)


@pytest.mark.parametrize("case", ["setup_fault", "validation", "eager", "graph"])
def test_worker_case_passes_on_every_rank(cases, case):
    assert all(r["ok"] for r in cases[case]), cases[case]
