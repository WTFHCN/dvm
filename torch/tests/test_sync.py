# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Synchronization must submit deferred work before another stream or host observes it."""

import functools
import inspect
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import torch_dvm
from conftest import CUDA, assert_same, fused
from tests.mark_utils import arg_mark


def _classes(api):
    if api == "cuda":
        return torch.cuda.Stream, torch.cuda.Event
    return torch.Stream, torch.Event


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='twocard', essential_mark='essential')
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_graph_uses_producing_device_across_default_streams():
    with torch.cuda.device(0):
        local = torch.ones(32, device="cuda")
        remote = torch.ones(2, 8, 512, 512, device="cuda:1")
        rhs = torch.ones(1, 512, 512, 8, device="cuda:1").movedim(-1, 1)
        with fused():
            remote.add_(rhs)
            torch_dvm.flush()
            assert not torch_dvm.stats()["graph_sizes"]
            with torch.cuda.device(1):
                remote.add_(rhs)
            out = local * 2
            assert torch.cuda.current_device() == 0
            assert torch_dvm.stats()["flushes"] == 1
            with torch.cuda.device(1):
                torch_dvm.flush()
                assert torch.cuda.current_device() == 1
        assert_same(remote, torch.full_like(remote, 3))
        assert_same(out, torch.full_like(out, 2))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
def test_pending_cast_stays_visible_until_copy_is_submitted():
    started, finished = Event(), Event()

    def read():
        started.set()
        result = wide.clone()
        finished.set()
        return result

    class ObserveCopy(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.copy_.default:
                self.reader = pool.submit(read)
                assert started.wait(5)
                # The reader must wait for submission, even though the cast has left the queue.
                assert not finished.wait(0.1)
            return func(*args, **(kwargs or {}))

    source = torch.ones(2048, 1024, device="cuda", dtype=torch.float16)
    with ThreadPoolExecutor(1) as pool, fused():
        wide = source.float()
        with ObserveCopy() as mode:
            torch_dvm.flush()
        assert_same(mode.reader.result(timeout=5), wide)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
@pytest.mark.parametrize("api,boundary", [
    ("cuda", "record"), ("generic", "wait"), ("cuda", "event_query"), ("generic", "event_sync"),
    ("cuda", "wait_event"), ("generic", "wait_stream"), ("generic", "stream_query"), ("cuda", "stream_sync"),
    ("cuda", "record_event"), ("generic", "record_event"), ("cuda", "device_sync"), ("generic", "accelerator_sync"),
])
def test_boundary_submits_without_another_operator(api, boundary):
    a = torch.ones(4096, device="cuda")
    torch.cuda.synchronize()
    # CUDA objects created before enable must pick up the installed methods.
    old_stream = torch.cuda.Stream()
    old_event = torch.cuda.Event()
    with fused():
        Stream, Event = _classes(api)
        stream = old_stream if api == "cuda" else Stream(device="cuda")
        event = old_event if api == "cuda" else Event(device="cuda")
        other = Stream(device="cuda")
        event.record(other)
        with stream:
            torch_dvm.reset_stats()
            out = a * 2 + 1
            assert torch_dvm.stats()["flushes"] == 0
            calls = {
                "record": lambda: event.record(stream),
                "wait": lambda: event.wait(stream),
                "event_query": event.query,
                "event_sync": event.synchronize,
                "wait_event": lambda: stream.wait_event(event),
                "wait_stream": lambda: stream.wait_stream(other),
                "stream_query": stream.query,
                "stream_sync": stream.synchronize,
                "record_event": stream.record_event,
                "device_sync": torch.cuda.synchronize,
                "accelerator_sync": torch.accelerator.synchronize,
            }
            result = calls[boundary]()
            # Check before context exit or any tensor read can flush the graph.
            assert torch_dvm.stats()["flushes"] == 1
            if boundary.endswith("query"):
                assert isinstance(result, bool)
            if boundary == "record_event":
                assert isinstance(result, Event)
            stream.synchronize()
    assert_same(out, torch.full_like(a, 3))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
@pytest.mark.parametrize("api", ["cuda", "generic"])
def test_event_orders_two_nondefault_streams(api):
    x = torch.arange(4096, device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    with fused():
        Stream, _ = _classes(api)
        producer, consumer = Stream(device="cuda"), Stream(device="cuda")
        with producer:
            pending = x * 2 + 1
            event = producer.record_event()
            assert torch_dvm.stats()["flushes"] == 1
        with consumer:
            consumer.wait_event(event)
            result = pending * 3
        consumer.synchronize()
    assert_same(result, (x * 2 + 1) * 3)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
def test_accelerator_current_stream_and_recorded_event_are_wrapped():
    a = torch.ones(1024, device="cuda")
    with fused():
        stream = torch.accelerator.current_stream()
        assert type(stream) is torch.Stream
        event = stream.record_event()
        assert type(event) is torch.Event
        for boundary in (stream.query, event.query):
            torch_dvm.reset_stats()
            out = a * 2 + 1
            boundary()
            assert torch_dvm.stats()["flushes"] == 1
    assert_same(out, torch.full_like(a, 3))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
def test_capture_begin_excludes_previous_pending_work():
    a = torch.ones(32, device="cuda")
    torch.cuda.synchronize()
    with fused():
        graph = torch.cuda.CUDAGraph()
        with torch.Stream(device="cuda"):
            pending = a * 2 + 1
            assert torch_dvm.stats()["flushes"] == 0
            graph.capture_begin()
            try:
                assert torch_dvm.stats()["flushes"] == 1
                out = pending * 4
            finally:
                graph.capture_end()
            a.fill_(8)
            graph.replay()
            torch.cuda.current_stream().synchronize()
            assert torch_dvm.stats()["emitted"] == 2
    assert_same(out, torch.full_like(a, 12))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
def test_cuda_graph_context_and_replay_flush_pending_input_updates():
    a = torch.ones(4096, device="cuda")
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with fused():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = a * 4
        a.add_(2)
        graph.replay()
        torch.cuda.synchronize()
    assert_same(out, torch.full_like(a, 12))


def test_hooks_are_idempotent_and_restore_original_objects():
    owners = [
        (torch.cuda.Stream, "query"), (torch.cuda.Event, "record"),
        (torch.cuda, "synchronize"), (torch.cuda, "set_stream"),
        (torch.cuda.CUDAGraph, "capture_begin"),
        (torch.accelerator, "synchronize"), (torch.accelerator, "current_stream"),
        (torch, "Stream"), (torch, "Event"),
    ]
    originals = [getattr(owner, name) for owner, name in owners]
    stream_attributes = set(vars(torch.cuda.Stream))
    try:
        torch_dvm.enable()
        replacements = [getattr(owner, name) for owner, name in owners]
        assert all(a is not b for a, b in zip(originals, replacements))
        assert inspect.signature(torch.cuda.Event.record) == inspect.signature(originals[1])
        assert torch.cuda.Event.record.__doc__ == originals[1].__doc__
        torch_dvm.enable()
        assert all(getattr(owner, name) is replacement
                   for (owner, name), replacement in zip(owners, replacements))
    finally:
        torch_dvm.disable()
    assert all(getattr(owner, name) is original
               for (owner, name), original in zip(owners, originals))
    assert set(vars(torch.cuda.Stream)) == stream_attributes


def test_failed_enable_restores_hooks():
    original = torch.cuda.Event.record
    with pytest.raises(RuntimeError, match="unknown mode"):
        torch_dvm.enable(mode="invalid")
    assert not torch_dvm.is_enabled()
    assert torch.cuda.Event.record is original


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
def test_generic_objects_survive_disable_and_reenable():
    Stream, Event = torch.Stream, torch.Event
    old_stream, old_event = Stream(device="cuda"), Event(device="cuda")
    with fused():
        assert isinstance(old_stream, torch.Stream)
        assert isinstance(old_event, torch.Event)
        assert issubclass(Stream, torch.Stream) and issubclass(Event, torch.Event)
        stream = torch.Stream(device="cuda")
        assert stream.record_event(old_event) is old_event
    assert isinstance(stream.record_event(), Event)
    a = torch.ones(1024, device="cuda")
    torch.cuda.synchronize()
    with fused():
        with stream:
            torch_dvm.reset_stats()
            out = a * 2 + 1
            stream.synchronize()
            assert torch_dvm.stats()["flushes"] == 1
    assert_same(out, torch.full_like(a, 3))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
def test_disable_preserves_a_later_wrapper(monkeypatch):
    original = torch.cuda.synchronize
    torch_dvm.enable()
    installed = torch.cuda.synchronize

    @functools.wraps(installed)
    def later(*args, **kwargs):
        return installed(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "synchronize", later)
    try:
        torch_dvm.disable()
        assert torch.cuda.synchronize is later
        torch.cuda.synchronize()
    finally:
        # Restore the original, including the fixture's saved value.
        monkeypatch.undo()
        torch.cuda.synchronize = original
