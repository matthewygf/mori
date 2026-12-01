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
"""``mori.ops.cco_sdma``: CPU tests of the host side against a mocked communicator
and HIP module, then 2, 4 and 8 ranks through ``cco_sdma_worker.py`` where the GPUs
exist."""

import contextlib
import ctypes
import importlib
import json
import os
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
    "cco_sdma_rs_post_kernel",
    "cco_sdma_rs_post_and_wait_kernel",
    "cco_sdma_ag_post_kernel",
    "cco_sdma_ag_post_and_wait_kernel",
    "cco_sdma_wait_kernel",
    "cco_sdma_release_kernel",
    "cco_sdma_rs_reduce_and_release_bf16",
    "cco_sdma_rs_reduce_and_release_fp16",
    "cco_sdma_rs_reduce_and_release_fp32",
    "cco_sdma_rs_reduce_bf16",
    "cco_sdma_rs_reduce_fp16",
    "cco_sdma_rs_reduce_fp32",
    "cco_sdma_ag_copy_and_release_kernel",
    "cco_sdma_ag_copy_kernel",
}


class _Device:
    """Stands in for the stream's HIP device; the test tensors live on the CPU."""

    type = "cuda"

    def __init__(self, index=0, matches="cpu"):
        self.index = index
        self._matches = torch.device(matches) if matches else None

    def __eq__(self, other):
        return other is self or (self._matches is not None and other == self._matches)

    def __ne__(self, other):
        return not self == other

    __hash__ = object.__hash__


class _Requirements:
    pass


class _Module:
    """A HIP module that records each launch; ``init_kernel`` writes ``ok``."""

    def __init__(self):
        self.launches = []
        self.ok = 1
        self.fail = None

    def get_function(self, name):
        if name not in KERNELS:
            raise RuntimeError(f"hipModuleGetFunction({name})")
        return SimpleNamespace(launch=lambda *args: self._launch(name, *args))

    def _launch(self, name, grid, block, shared, stream, *args):
        self.launches.append((name.removeprefix("cco_sdma_"), grid, block, args))
        assert shared == 0 and stream == 0xABC
        if name == self.fail:
            raise RuntimeError(f"hipModuleLaunchKernel({name})")
        if name == "cco_sdma_init_kernel":
            ctypes.c_int32.from_address(args[2]).value = self.ok


def _resource(log, name, **attrs):
    return SimpleNamespace(close=lambda: log.append(f"close {name}"), **attrs)


def _comm(world=8, rank=0, queues=2, log=None):
    log = [] if log is None else log
    comm = Mock(name="comm", rank=rank, nranks=world, is_valid=True)
    comm.log = log
    comm.alloc_mem.side_effect = lambda size, cached: (
        log.append(("alloc", size, cached)) or _resource(log, "mem", ptr=0x500)
    )
    comm.register_window.side_effect = lambda ptr, size: (
        log.append(("window", ptr, size)) or _resource(log, "win", handle=WIN)
    )
    comm.create_dev_comm.side_effect = lambda reqs: (
        log.append(("dev", reqs.sdma_queue_count))
        or _resource(
            log, "dev", ptr=DEV, lsa_size=world, lsa_rank=rank, sdma_num_queue=queues
        )
    )
    return comm


@pytest.fixture
def env(monkeypatch):
    """The real package files, without the native ``mori`` build or a GPU."""
    for name in [m for m in sys.modules if m == "mori" or m.startswith("mori.")]:
        monkeypatch.delitem(sys.modules, name)
    mori = ModuleType("mori")
    mori.__path__ = []
    ops = ModuleType("mori.ops")
    ops.__path__ = [str(ROOT / "python/mori/ops")]
    cco = ModuleType("mori.cco")
    cco.CCODevCommRequirements = _Requirements
    cco.GDA_CONNECTION_NONE = "none"
    for module in (mori, ops, cco):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    pkg = importlib.import_module("mori.ops.cco_sdma")
    collectives = sys.modules["mori.ops.cco_sdma.collectives"]

    module = _Module()
    monkeypatch.setattr(collectives, "_load_module", lambda: module)
    state = SimpleNamespace(capturing=False, current=0)
    cuda = torch.cuda
    monkeypatch.setattr(cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(cuda, "is_current_stream_capturing", lambda: state.capturing)
    monkeypatch.setattr(cuda, "current_device", lambda: state.current)
    real_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *a, device=None, **k: real_empty(*a, **k)
    )
    record = Mock()
    monkeypatch.setattr(torch.Tensor, "record_stream", record, raising=False)
    stream = SimpleNamespace(device=_Device(), cuda_stream=0xABC, synchronize=Mock())
    yield SimpleNamespace(
        pkg=pkg, module=module, state=state, stream=stream, record=record
    )
    # monkeypatch restores what it replaced; drop what the import added.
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


def test_exports_and_layout(env):
    pkg = env.pkg
    layout = sys.modules["mori.ops.cco_sdma.layout"]
    assert pkg.API_VERSION == 1 and pkg.MAX_WORLD == 8
    assert pkg.MAX_SHARD_BYTES == 0x3FFFFFE0
    assert pkg.RS_DTYPES == (torch.bfloat16, torch.float16, torch.float32)
    assert set(pkg.__all__) == {
        "API_VERSION",
        "MAX_WORLD",
        "MAX_SHARD_BYTES",
        "RS_DTYPES",
        "CcoSdmaInbox",
        "CcoSdmaReduceScatter",
        "CcoSdmaAllGather",
    }
    # inbox.hpp: State is 256 bytes, then two slots of one shard per rank.
    assert layout.STATE_BYTES == 256
    for world in (2, 4, 8):
        assert layout.window_bytes(world, 4096) == 256 + 2 * world * 4096
        vmm = layout.per_rank_vmm(pkg.MAX_SHARD_BYTES, world)
        assert vmm % (4 << 30) == 0
        assert vmm >= layout.window_bytes(world, pkg.MAX_SHARD_BYTES)
    assert pkg.CcoSdmaInbox.per_rank_vmm(4096, 8) == 4 << 30
    for world, capacity in [(1, 16), (9, 16), (8, 0), (8, 24), (8, 0x3FFFFFF0)]:
        with pytest.raises(ValueError):
            layout.window_bytes(world, capacity)
    assert "cco_sdma" in (ROOT / "python/mori/ops/__init__.py").read_text()


def test_every_launched_symbol_is_defined_by_the_hip_source(env):
    source = (ROOT / "src/ops/kernels/cco_sdma_collectives.hip").read_text()
    for name in KERNELS:
        assert name in source, name


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("queues", [1, 2, 4])
@pytest.mark.parametrize("cached", [False, True])
def test_inbox_setup_and_close(env, world, queues, cached):
    comm = _comm(world, rank=world - 1, queues=queues)
    inbox = _inbox(env, comm, sdma_queue_count=queues, cached=cached)
    size = 256 + 2 * world * CAPACITY
    assert comm.log == [
        ("alloc", size, cached),
        ("window", 0x500, size),
        ("dev", queues),
    ]
    assert (inbox.rank, inbox.world_size, inbox.capacity) == (
        world - 1,
        world,
        CAPACITY,
    )
    (init,) = env.module.launches
    assert init[:3] == ("init_kernel", (1,), (1,)) and init[3][:2] == (WIN, DEV)

    del comm.log[:]
    inbox.close()
    inbox.close()
    assert comm.log == ["close dev", "close win", "close mem"]
    comm.destroy.assert_not_called()
    comm.close_all_resources.assert_not_called()
    with pytest.raises(RuntimeError, match="closed"):
        inbox._check_open()


@pytest.mark.parametrize(
    "world, kwargs",
    [
        (1, {}),
        (9, {}),
        (8, {"sdma_queue_count": 3}),
        (8, {"sdma_queue_count": True}),
        (8, {"cached": None}),
        (8, {"stream": None}),
        (8, {"stream": SimpleNamespace(device=torch.device("cpu"), cuda_stream=1)}),
    ],
)
def test_inbox_rejects_bad_arguments_before_any_collective(env, world, kwargs):
    comm = _comm(world)
    with pytest.raises(ValueError):
        _inbox(env, comm, **kwargs)
    assert comm.log == [] and env.module.launches == []


@pytest.mark.parametrize("capacity", [0, 24, 0x3FFFFFF0, 16.0, None])
def test_inbox_rejects_bad_capacity(env, capacity):
    comm = _comm()
    with pytest.raises(ValueError):
        env.pkg.CcoSdmaInbox(comm, capacity, stream=env.stream)
    assert comm.log == []


def test_inbox_refuses_graph_capture(env):
    env.state.capturing = True
    comm = _comm()
    with pytest.raises(RuntimeError, match="outside graph capture"):
        _inbox(env, comm)
    assert comm.log == []


@pytest.mark.parametrize(
    "fault, match",
    [
        ({"queues": 1}, "queues per peer"),
        ({"ok": 0}, "disconnected"),
        ({"lsa": 4}, "one LSA team"),
    ],
)
def test_inbox_setup_failure_frees_only_its_own_resources(env, fault, match):
    comm = _comm(queues=fault.get("queues", 2))
    env.module.ok = fault.get("ok", 1)
    if "lsa" in fault:
        make = comm.create_dev_comm.side_effect
        comm.create_dev_comm.side_effect = lambda reqs: SimpleNamespace(
            **{**vars(make(reqs)), "lsa_size": fault["lsa"]}
        )
    with pytest.raises(RuntimeError, match=match):
        _inbox(env, comm)
    assert comm.log[-3:] == ["close dev", "close win", "close mem"]
    comm.destroy.assert_not_called()


def test_agree_votes_after_each_step(env):
    votes = []
    _inbox(env, agree=lambda ok: votes.append(ok) or True)
    # preflight, load + alloc, register, dev comm, init kernel
    assert votes == [True] * 5


@pytest.mark.parametrize("step", range(5))
def test_agree_propagates_a_peer_fault(env, step):
    votes = []

    def agree(ok):
        votes.append(ok)
        return len(votes) <= step

    comm = _comm()
    with pytest.raises(RuntimeError, match="another rank"):
        _inbox(env, comm, agree=agree)
    assert votes == [True] * (step + 1)
    # Nothing past the voted step ran, and what did run was released.
    assert len([e for e in comm.log if isinstance(e, tuple)]) == min(step, 3)
    assert step == 0 or comm.log[-1] == "close mem"
    comm.destroy.assert_not_called()


@pytest.mark.parametrize("step", ["alloc_mem", "register_window", "create_dev_comm"])
def test_agree_reports_a_local_fault(env, step):
    votes = []
    comm = _comm()
    getattr(comm, step).side_effect = RuntimeError("injected")
    with pytest.raises(RuntimeError, match="injected"):
        _inbox(env, comm, agree=lambda ok: votes.append(ok) or ok)
    assert votes[-1] is False and all(votes[:-1])
    comm.destroy.assert_not_called()


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize(
    "dtype, suffix",
    [(torch.bfloat16, "bf16"), (torch.float16, "fp16"), (torch.float32, "fp32")],
)
def test_reduce_scatter_launches(env, world, dtype, suffix):
    rank = world - 1
    comm = _comm(world, rank=rank)
    op = env.pkg.CcoSdmaReduceScatter(comm, CAPACITY, stream=env.stream)
    output, input = _tensors(world, dtype, cols=64 * 1024 // dtype.itemsize, rows=2)
    del env.module.launches[:]
    op.reduce_scatter(output, input, env.stream)
    shard = input.nbytes // world
    packs = shard // 16
    blocks = min(-(-packs // 256), 2048)
    src, dst = input.data_ptr(), output.data_ptr()
    assert env.module.launches == [
        ("rs_post_and_wait_kernel", (1,), (64,), (WIN, DEV, src, CAPACITY, shard)),
        (
            f"rs_reduce_and_release_{suffix}",
            (blocks,),
            (256,),
            (WIN, DEV, src, dst, CAPACITY, packs),
        ),
    ]
    assert env.record.call_count == 2
    op.close()
    assert comm.log[-3:] == ["close dev", "close win", "close mem"]
    comm.destroy.assert_not_called()


@pytest.mark.parametrize("world", [2, 4, 8])
def test_all_gather_launches(env, world):
    comm = _comm(world, rank=1)
    op = env.pkg.CcoSdmaAllGather(comm, CAPACITY, stream=env.stream)
    input, output = _tensors(world, torch.int32, cols=1024, rows=3)
    del env.module.launches[:]
    op.all_gather(output, input)
    shard = input.nbytes
    blocks = min(-(-world * (shard // 16) // 256), 2048)
    src, dst = input.data_ptr(), output.data_ptr()
    assert env.module.launches == [
        ("ag_post_and_wait_kernel", (1,), (64,), (WIN, DEV, src, CAPACITY, shard)),
        (
            "ag_copy_and_release_kernel",
            (blocks,),
            (256,),
            (WIN, DEV, src, dst, CAPACITY, shard),
        ),
    ]


def test_grid_is_capped(env):
    op = env.pkg.CcoSdmaAllGather(_comm(8), 2 * CAPACITY, stream=env.stream)
    input, output = _tensors(8, torch.uint8, cols=2 * CAPACITY, rows=1)
    op.all_gather(output, input)
    assert env.module.launches[-1][1] == (2048,)


def test_shared_inbox_lifecycle(env):
    comm = _comm(4, rank=2)
    inbox = _inbox(env, comm)
    rs = env.pkg.CcoSdmaReduceScatter(comm, inbox=inbox)
    ag = env.pkg.CcoSdmaAllGather(comm, CAPACITY, inbox=inbox, stream=env.stream)
    assert rs.inbox is inbox and ag.inbox is inbox
    assert len(comm.log) == 3  # one window and one dev comm for both ops

    rs_out, rs_in = _tensors(4)
    ag_in, ag_out = _tensors(4)
    del env.module.launches[:]
    for _ in range(3):
        rs.reduce_scatter(rs_out, rs_in)
        ag.all_gather(ag_out, ag_in)
    names = [launch[0] for launch in env.module.launches]
    assert (
        names
        == [
            "rs_post_and_wait_kernel",
            "rs_reduce_and_release_fp32",
            "ag_post_and_wait_kernel",
            "ag_copy_and_release_kernel",
        ]
        * 3
    )

    del comm.log[:]
    rs.close()
    rs.close()
    assert comm.log == []
    with pytest.raises(RuntimeError, match="closed"):
        rs.reduce_scatter(rs_out, rs_in)
    ag.all_gather(ag_out, ag_in)  # the other op and the inbox are still usable
    ag.close()
    assert comm.log == []
    inbox.close()
    assert comm.log == ["close dev", "close win", "close mem"]
    comm.destroy.assert_not_called()
    comm.close_all_resources.assert_not_called()


def test_shared_inbox_must_match(env):
    comm = _comm()
    inbox = _inbox(env, comm)
    other = SimpleNamespace(device=_Device(), cuda_stream=0xABC)
    for args, kwargs in [
        ((_comm(),), {}),
        ((comm, CAPACITY // 2), {}),
        ((comm,), {"stream": other}),
        ((comm,), {"inbox": object()}),
    ]:
        kwargs.setdefault("inbox", inbox)
        with pytest.raises(ValueError, match="inbox must match"):
            env.pkg.CcoSdmaAllGather(*args, **kwargs)
    inbox.close()
    with pytest.raises(RuntimeError, match="closed"):
        env.pkg.CcoSdmaReduceScatter(comm, inbox=inbox)


def test_ops_reject_bad_setup_arguments(env):
    for cls in (env.pkg.CcoSdmaReduceScatter, env.pkg.CcoSdmaAllGather):
        comm = _comm()
        with pytest.raises(ValueError):
            cls(comm, stream=env.stream)
        with pytest.raises(ValueError):
            cls(comm, CAPACITY)
        with pytest.raises(ValueError):
            cls(comm, CAPACITY, stream=env.stream, sdma_queue_count=8)
        assert comm.log == []


def _rs_cases(world, rank):
    out, inp = _tensors(world)
    shard = inp.nbytes // world
    local = inp.view(world, -1, 4)[rank]
    return {
        "output dtype": (out.half(), inp),
        "output shape": (out[:1], inp),
        "output is the whole input": (inp, inp),
        "int input": (out.int(), inp.int()),
        "double input": (out.double(), inp.double()),
        "unequal shards": (out, torch.zeros(world * 2 + 1, 4)),
        "empty": (torch.zeros(0, 4), torch.zeros(0, 4)),
        "scalar": (torch.zeros(()), torch.zeros(())),
        "shard not 16-byte": (torch.zeros(1, 2), torch.zeros(world, 2)),
        "over capacity": (
            torch.zeros(1, CAPACITY // 4 + 4),
            torch.zeros(world, CAPACITY // 4 + 4),
        ),
        "non-contiguous output": (torch.zeros(4, 2).t(), inp),
        "non-contiguous input": (out, torch.zeros(4, world * 2).t()),
        "misaligned output": (torch.zeros(9)[1:].view(2, 4), inp),
        "partial overlap": (
            inp.view(-1)[rank * shard // 4 - 4 :][: shard // 4].view(2, 4),
            inp,
        ),
        "not a tensor": (out.numpy(), inp),
        "local shard in place": (local, inp, True),
    }


def _ag_cases(world, rank):
    inp, out = _tensors(world)
    shard = inp.nbytes
    return {
        "output dtype": (out.half(), inp),
        "output shape": (out[:2], inp),
        "output is one shard": (inp.clone(), inp),
        "empty": (torch.zeros(0, 4), torch.zeros(0, 4)),
        "scalar": (torch.zeros(()), torch.zeros(())),
        "shard not 16-byte": (torch.zeros(world, 2), torch.zeros(1, 2)),
        "over capacity": (
            torch.zeros(world, CAPACITY // 4 + 4),
            torch.zeros(1, CAPACITY // 4 + 4),
        ),
        "non-contiguous input": (out, torch.zeros(4, 2).t()),
        "misaligned input": (out, torch.zeros(9)[1:].view(2, 4)),
        "input is another rank's slice": (
            out,
            out.view(world, 2, 4)[(rank + 1) % world],
        ),
        "input straddles two slices": (
            out,
            out.view(-1)[rank * shard // 4 - 4 :][: shard // 4].view(2, 4),
        ),
        "not a tensor": (out, inp.numpy()),
        "input is the local slice": (out, out.view(world, 2, 4)[rank], True),
    }


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("record_streams", [True, False])
def test_buffers_are_validated_before_any_launch(env, world, record_streams):
    rank = world - 1
    comm = _comm(world, rank=rank)
    inbox = _inbox(env, comm)
    rs = env.pkg.CcoSdmaReduceScatter(comm, inbox=inbox, record_streams=record_streams)
    ag = env.pkg.CcoSdmaAllGather(comm, inbox=inbox, record_streams=record_streams)
    for call, cases in [
        (rs.reduce_scatter, _rs_cases(world, rank)),
        (ag.all_gather, _ag_cases(world, rank)),
    ]:
        for name, (output, input, *valid) in cases.items():
            del env.module.launches[:]
            env.record.reset_mock()
            if valid:
                call(output, input)
                assert len(env.module.launches) == 2, name
                assert env.record.call_count == (2 if record_streams else 0), name
                continue
            with pytest.raises(ValueError):
                call(output, input)
                pytest.fail(f"accepted: {name}")
            # Not launched, not recorded, and the epoch timeline is untouched.
            assert env.module.launches == [] and not env.record.called, name
            assert not inbox._tainted, name


def test_wrong_device_or_stream_is_rejected(env):
    comm = _comm(2)
    inbox = _inbox(env, comm)
    rs = env.pkg.CcoSdmaReduceScatter(comm, inbox=inbox)
    ag = env.pkg.CcoSdmaAllGather(comm, inbox=inbox)
    rs_out, rs_in = _tensors(2)
    ag_in, ag_out = _tensors(2)
    del env.module.launches[:]
    other = SimpleNamespace(device=_Device(), cuda_stream=0xABC)
    with pytest.raises(ValueError, match="inbox stream"):
        rs.reduce_scatter(rs_out, rs_in, other)
    with pytest.raises(ValueError, match="inbox stream"):
        ag.all_gather(ag_out, ag_in, other)
    env.state.current = 1
    with pytest.raises(ValueError, match="current HIP device"):
        rs.reduce_scatter(rs_out, rs_in)
    env.state.current = 0
    env.stream.device = _Device(matches=None)  # the tensors are now on another device
    with pytest.raises(ValueError, match="HIP tensor"):
        ag.all_gather(ag_out, ag_in)
    assert env.module.launches == []


@pytest.mark.parametrize(
    "fail",
    [
        "cco_sdma_rs_post_and_wait_kernel",
        "cco_sdma_rs_reduce_and_release_fp32",
        "cco_sdma_ag_post_and_wait_kernel",
        "cco_sdma_ag_copy_and_release_kernel",
    ],
)
def test_launch_failure_taints_every_op_on_the_inbox(env, fail):
    comm = _comm(4)
    inbox = _inbox(env, comm)
    rs = env.pkg.CcoSdmaReduceScatter(comm, inbox=inbox)
    ag = env.pkg.CcoSdmaAllGather(comm, inbox=inbox)
    rs_out, rs_in = _tensors(4)
    ag_in, ag_out = _tensors(4)
    env.module.fail = fail
    with pytest.raises(RuntimeError, match="hipModuleLaunchKernel"):
        rs.reduce_scatter(rs_out, rs_in)
        ag.all_gather(ag_out, ag_in)
    env.module.fail = None
    del env.module.launches[:]
    for call in (
        lambda: rs.reduce_scatter(rs_out, rs_in),
        lambda: ag.all_gather(ag_out, ag_in),
        lambda: env.pkg.CcoSdmaAllGather(comm, inbox=inbox),
    ):
        with pytest.raises(RuntimeError, match="tainted"):
            call()
    assert env.module.launches == []
    # A tainted inbox still releases what it owns, and only that.
    rs.close()
    ag.close()
    inbox.close()
    assert comm.log[-3:] == ["close dev", "close win", "close mem"]
    comm.destroy.assert_not_called()


def test_destroyed_comm_is_rejected(env):
    comm = _comm(2)
    op = env.pkg.CcoSdmaAllGather(comm, CAPACITY, stream=env.stream)
    comm.is_valid = False
    input, output = _tensors(2)
    del env.module.launches[:]
    with pytest.raises(RuntimeError, match="closed"):
        op.all_gather(output, input)
    assert env.module.launches == []


def test_context_managers_close(env):
    comm = _comm(2)
    with env.pkg.CcoSdmaReduceScatter(comm, CAPACITY, stream=env.stream) as op:
        assert op.inbox.comm is comm
    assert comm.log[-3:] == ["close dev", "close win", "close mem"]
    with _inbox(env, comm) as inbox:
        with env.pkg.CcoSdmaAllGather(comm, inbox=inbox):
            del comm.log[:]
        assert comm.log == []
    assert comm.log == ["close dev", "close win", "close mem"]
    comm.destroy.assert_not_called()


# ── multi-GPU ────────────────────────────────────────────────────────────────

#: Marker of anvil's SDMA queue-creation failure while those queues come back.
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


@pytest.mark.parametrize(
    "case", ["setup_fault", "validation", "eager", "graph", "interleaved"]
)
def test_worker_case_passes_on_every_rank(cases, case):
    assert all(r["ok"] for r in cases[case]), cases[case]
