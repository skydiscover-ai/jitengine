"""A layer whose distinct experts exceed the pool is served in waves, fetched one at a time."""

import errno

import numpy as np
import pytest

pytest.importorskip("mlx.core")

NAMES = [
    f"{p}.{t}"
    for p in ("gate_proj", "up_proj", "down_proj")
    for t in ("weight", "scales", "biases")
]


class _Store:
    """Fills every byte of a record with a marker naming its id."""

    def read_many(self, jobs):
        for gid, bufs in jobs:
            for b in bufs:
                b.view(np.uint8).fill(gid % 251 + 1)
        return 0.0

    def stats(self):
        return {}


def _pool(slots, experts):
    from jitengine_qwen3_6_35b_a3b_m5.moe.offload_cache import OffloadMoeCache

    fields = [
        {
            "name": n,
            "dtype": "U32",
            "shape": [2, 8] if n.endswith("weight") else [2, 1],
            "bytes": 64 if n.endswith("weight") else 8,
            "offset": 0,
        }
        for n in NAMES
    ]
    off = 0
    for f in fields:
        f["offset"], off = off, off + f["bytes"]
    return OffloadMoeCache(
        _Store(),
        num_layers=1,
        num_experts=experts,
        slots=slots,
        fields=fields,
        group_size=64,
    )


def _holds(pool, slot):
    return int(np.array(pool.gate_proj.weight[int(slot)]).view(np.uint8).reshape(-1)[0]) - 1


def test_each_wave_still_holds_its_experts_when_reached():
    pool = _pool(slots=2, experts=6)
    ids = np.array([0, 1, 2, 3, 4, 5, 0, 3])
    segs = pool.segments(0, ids)
    assert len(segs) == 3
    seen = []
    for pos, slots in segs:
        assert [_holds(pool, s) for s in slots] == ids[pos].tolist()
        seen += pos.tolist()
    assert sorted(seen) == list(range(ids.size))
    assert pool.wave_calls == 1


def test_a_layer_that_fits_is_one_wave():
    pool = _pool(slots=8, experts=6)
    ids = np.array([5, 1, 5, 2])
    ((pos, slots),) = pool.segments(0, ids)
    assert pos.tolist() == [0, 1, 2, 3]
    assert [_holds(pool, s) for s in slots] == ids.tolist()
    assert pool.wave_calls == 0


def test_a_failed_trace_write_inside_a_step_changes_no_lookup_and_no_counter(tmp_path, monkeypatch):
    """In-step path: the trace hands its buffer over inside `ensure`."""
    from jitengine_qwen3_6_35b_a3b_m5.moe import residency, trace

    class _FullDisk:  # every write fails, as on a full volume
        def __init__(self, f):
            self._f, self.writes = f, 0

        def write(self, b):
            self.writes += 1
            raise OSError(errno.ENOSPC, "No space left on device")

        def fileno(self):
            return self._f.fileno()

        def close(self):
            self._f.close()

    errors = []
    monkeypatch.setattr(trace.logger, "error", errors.append)
    pool = _pool(slots=4, experts=16)
    path = tmp_path / "t.trace"
    w = residency.TraceWriter(str(path), flush_bytes=64)  # a handover every few lookups
    pool.attach_trace(w)
    w.flush()
    assert w.sync(5)
    w._f = disk = _FullDisk(w._f)
    rng = np.random.default_rng(0)
    peak = 0
    for _ in range(200):
        ids = rng.integers(0, 16, size=6)
        for pos, slots in pool.segments(0, ids):  # may be waves: each checked before the next
            assert [_holds(pool, s) for s in slots] == ids[pos].tolist()
        peak = max(peak, len(w._buf))
        assert w.sync(5)
    assert disk.writes == 1 and pool.misses > 0
    assert pool.miss_bytes == pool.misses * pool.record_bytes
    st = w.stats()
    assert st["active"] is False and "No space left" in st["error"]
    assert peak < 64 + 64 and len(w._buf) == 0 and len(errors) == 1
    w.close()
    assert path.stat().st_size == st["written_bytes"]


def test_lookups_in_a_prefill_step_weigh_as_prefill_and_the_header_names_the_rule(tmp_path):
    from jitengine_qwen3_6_35b_a3b_m5.moe.residency import (
        TraceWriter,
        policy_of_header,
        read_trace,
        rule_for,
        rule_of_header,
    )
    from jitengine_qwen3_6_35b_a3b_m5.server.step_clock import StepClock

    pool = _pool(slots=4, experts=6)
    rule = rule_for(4, 6)
    assert pool.index.rule == rule and rule.prefill_weight == 0.1
    pw = np.float32(rule.prefill_weight)
    path = tmp_path / "p.trace"
    w = TraceWriter(str(path))
    pool.attach_trace(w)
    pool.ensure(np.array([0], dtype=np.int64))  # no step clock yet (the seed): weighs 1
    clock = StepClock()
    pool.timing = clock
    s0 = int(pool.slot_for_id[0])
    assert pool.use[s0] == 1.0
    clock.begin()
    clock.mark("prefill", 1, 4)
    pool.ensure(np.array([0, 1], dtype=np.int64))
    clock.end()
    s1 = int(pool.slot_for_id[1])
    assert pool.use[s0] == np.float32(1.0) + pw and pool.use[s1] == pw  # a hit adds it too
    assert pool.last[s0] == pool.last[s1] == pool.clock
    clock.begin()
    clock.mark("decode_batched", 2, 2)
    clock.mark("prefill", step=False)  # time only: the step is still decode
    pool.ensure(np.array([1], dtype=np.int64))
    clock.end()
    assert pool.use[s1] == pw + np.float32(1.0)
    w.close()
    header, _ = read_trace(str(path))
    assert rule_of_header(header) == rule == pool.index.rule
    assert header["rule_policy"] == "sized-v2" and policy_of_header(header) is rule_for
    assert header["decay_den"] == rule.decay_den == 3  # 4 / (0.08 * 6) = 25/3 steps
