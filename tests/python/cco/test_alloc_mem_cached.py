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
"""CPU-only tests for the communicator's allocation dispatch and ownership."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.fixture
def communicator_and_backend(monkeypatch):
    # Load the actual Python wrapper without running the native package's ROCm bootstrap.
    mori = ModuleType("mori")
    package = mori.cco = ModuleType("mori.cco")
    backend = package.cco = ModuleType("mori.cco.cco")
    backend.DevCommRequirements = object
    for module in (mori, package, backend):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    path = Path(__file__).resolve().parents[3] / "python/mori/cco/communicator.py"
    spec = importlib.util.spec_from_file_location("mori.cco.communicator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Communicator, backend


@pytest.mark.parametrize(
    "kwargs", [{}, {"cached": None}, {"cached": True}, {"cached": False}]
)
@pytest.mark.parametrize("explicit_close", [True, False])
def test_alloc_mem_dispatch_and_cleanup(
    communicator_and_backend, kwargs, explicit_close
):
    communicator, backend = communicator_and_backend
    backend.mem_alloc = Mock(return_value=0x1000)
    backend.mem_alloc_cached = Mock(return_value=0x2000)
    backend.mem_free = Mock()
    backend.comm_destroy = Mock()
    comm = communicator()
    raw = comm._raw = object()
    size = 4096

    mem = comm.alloc_mem(size, **kwargs)

    cached = kwargs.get("cached")
    if cached is None:
        backend.mem_alloc.assert_called_once_with(raw, size)
        backend.mem_alloc_cached.assert_not_called()
        assert mem.ptr == 0x1000
    else:
        backend.mem_alloc.assert_not_called()
        backend.mem_alloc_cached.assert_called_once_with(raw, size, cached)
        assert mem.ptr == 0x2000
    assert mem.size == size
    ptr = mem.ptr

    if explicit_close:
        mem.close()
        backend.mem_free.assert_called_once_with(raw, ptr)
    comm.destroy()

    assert not mem.is_valid
    assert not comm.is_valid
    backend.mem_free.assert_called_once_with(raw, ptr)
    backend.comm_destroy.assert_called_once_with(raw)
