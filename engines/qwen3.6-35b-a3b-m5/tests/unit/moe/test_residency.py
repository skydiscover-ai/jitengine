"""The residency index, the routing trace and its replay (MLX-free)."""

import errno
import json
import os
import struct
import subprocess
import sys
import threading
from dataclasses import asdict

import numpy as np
import pytest

from jitengine_qwen3_6_35b_a3b_m5.moe import residency, trace
from jitengine_qwen3_6_35b_a3b_m5.moe.residency import (
    LEGACY_RULE,
    RULE,
    EvictionRule,
    ResidencyIndex,
    TraceWriter,
    read_trace,
    replay,
    rule_for,
    rule_for_v1,
    select_victims,
)

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "src")

L, E = 4, 16


def _noop(missing, slots):
    return None


def _drive(index, rng, calls, fail_at=(), prefill=False):
    """Random per-layer calls through `index`; returns the slots each call got."""
    got = []
    for c in range(calls):
        layer = c % L
        pairs = rng.integers(0, E, size=int(rng.integers(1, 12)))
        uniq, counts = np.unique(pairs + layer * E, return_counts=True)

        def fill(missing, slots, c=c):
            if c in fail_at:
                raise OSError("injected")

        try:
            out, *_ = index.ensure(uniq, fill, counts, prefill)
            got.append(out)
        except OSError:
            got.append(None)
    return got


def _recorded(
    tmp_path, slots, calls, seed_per_layer=2, fail_at=(), flush_bytes=None, name="t", rule=RULE
):
    """A trace recorded as the engine records it: prefill steps' calls weigh as prefill."""
    path = tmp_path / f"{name}.trace"
    w = TraceWriter(str(path), flush_bytes=flush_bytes)
    w.open_pool(slots, L, E, 1000, rule)
    idx = ResidencyIndex(L, E, slots, rule=rule)
    idx.trace = w
    w.step("seed", 0, seed_per_layer * L)
    for layer in range(L):
        idx.ensure(np.arange(seed_per_layer, dtype=np.int64) + layer * E, _noop)
    idx.end_seed()
    rng = np.random.default_rng(0)
    for s in range(calls // L):
        kind = "decode_batched" if s % 3 else "prefill"
        w.step(kind, 4, 4)
        _drive(idx, rng, L, fail_at={x - s * L for x in fail_at}, prefill=kind == "prefill")
    w.close()
    return path, idx


def test_replay_at_the_recorded_size_reproduces_counts_and_slots(tmp_path):
    path, idx = _recorded(tmp_path, slots=24, calls=4 * LEGACY_RULE.decay_steps * L + 40)
    r = replay(str(path))
    assert (r["hits"], r["misses"], r["evictions"]) == (idx.hits, idx.misses, idx.evictions)
    assert r["evictions"] > 0 and r["slot_mismatches"] == 0
    assert set(r["by_kind"]) == {"seed", "decode_batched", "prefill"}
    after_seed = {k: v for k, v in r["by_kind"].items() if k != "seed"}
    assert sum(v["hits"] for v in after_seed.values()) == idx.hits
    assert sum(v["misses"] for v in after_seed.values()) == idx.misses


def test_a_failed_fill_replays_as_a_failure(tmp_path):
    path, idx = _recorded(tmp_path, slots=20, calls=200, fail_at={50, 51, 120})
    r = replay(str(path))
    assert r["failed_calls"] == 3 and r["slot_mismatches"] == 0
    assert (r["hits"], r["misses"], r["evictions"]) == (idx.hits, idx.misses, idx.evictions)


def test_a_larger_pool_misses_no_more_and_a_tiny_one_splits_into_waves(tmp_path):
    path, _ = _recorded(tmp_path, slots=24, calls=400)
    base = replay(str(path))
    big = replay(str(path), slots=64)  # every id fits: only cold misses
    tiny = replay(str(path), slots=4)  # smaller than some calls
    assert big["misses"] <= base["misses"] <= tiny["misses"]
    assert big["misses"] <= L * E and big["evictions"] == 0
    assert big["slot_mismatches"] is None and tiny["calls"] == base["calls"]


def test_the_trace_round_trips_pairs_and_wide_counts(tmp_path):
    path = tmp_path / "w.trace"
    w = TraceWriter(str(path))
    w.open_pool(8, L, E, 1)
    w.step("prefill", 1, 100000)
    w.call(1, np.array([3, 5]), np.array([70000, 1]), True, 7)
    w.call(2, np.array([4]), None, False, 0)
    w.close()
    header, events = read_trace(str(path))
    ev = list(events)
    assert header["slots"] == 8 and header["layers"] == L and header["gid_dtype"] == "<u2"
    assert ev[0] == ("P", 8) and ev[1] == ("S", "prefill", 1, 100000)
    assert ev[2][4].tolist() == [3, 5] and ev[2][5].tolist() == [70000, 1] and ev[2][2]
    assert ev[3][2] is False and ev[3][5].tolist() == [0]


def test_the_module_is_mlx_free_and_has_a_command_line(tmp_path):
    path, idx = _recorded(tmp_path, slots=24, calls=80)
    code = (
        "import sys, json; from jitengine_qwen3_6_35b_a3b_m5.moe import residency as r;"
        f"r.main([{str(path)!r}, '--slots', '24']); print('MLX' if 'mlx.core' in sys.modules else 'CLEAN')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": SRC},
    )
    assert out.stdout.strip().endswith("CLEAN")
    assert f'"misses": {idx.misses}' in out.stdout


def test_an_unknown_file_is_refused(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"not a trace")
    with pytest.raises(ValueError):
        read_trace(str(p))


# ------------------------------------------------- a trace write that fails
class _FullDisk:
    """The trace file on a full volume: every write fails, as with ENOSPC or EFBIG."""

    def __init__(self, f, gate=None):
        self._f, self.gate, self.writes = f, gate, 0

    def write(self, b):
        self.writes += 1
        if self.gate is not None:
            self.gate.wait(10)
        raise OSError(errno.ENOSPC, "No space left on device")

    def fileno(self):
        return self._f.fileno()

    def close(self):
        self._f.close()


class _Log:
    def __init__(self):
        self.errors = []

    def error(self, msg):
        self.errors.append(msg)

    warning = error


def test_small_handovers_write_the_same_trace(tmp_path):
    whole, _ = _recorded(tmp_path, slots=24, calls=200, name="whole")
    small, _ = _recorded(tmp_path, slots=24, calls=200, flush_bytes=37, name="small")
    assert small.read_bytes() == whole.read_bytes()


def test_a_failed_idle_flush_turns_the_trace_off_and_never_raises(tmp_path, monkeypatch):
    log = _Log()
    monkeypatch.setattr(trace, "logger", log)
    path = tmp_path / "t.trace"
    w = TraceWriter(str(path))
    w.open_pool(8, L, E, 1000)
    w.flush()
    assert w.sync(5)
    on_disk = path.stat().st_size
    assert on_disk == w.written > 0
    w._f = disk = _FullDisk(w._f)
    for _ in range(4):  # the scheduler's idle flush, before every blocking wait for work
        w.step("decode_batched", 1, 1)
        w.flush()
        assert w.sync(5)
    st = w.stats()
    assert st["active"] is False and "No space left" in st["error"] and disk.writes == 1
    assert len(w._buf) == 0 and not w._chunks and st["written_bytes"] == on_disk
    assert len(log.errors) == 1 and "turned off" in log.errors[0]
    w.close()
    w.close()
    assert path.stat().st_size == on_disk
    header, events = read_trace(str(path))
    assert header["slots"] == 8 and list(events) == [("P", 8)]


def test_a_writer_that_falls_behind_turns_the_trace_off_with_bounded_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "logger", _Log())
    monkeypatch.setattr(trace, "BACKLOG_BYTES", 256)
    path = tmp_path / "t.trace"
    w = TraceWriter(str(path), flush_bytes=64)
    w.open_pool(8, L, E, 1000)
    gate = threading.Event()
    w._f = _FullDisk(w._f, gate)  # a write that stalls, then fails
    peak = 0
    for i in range(500):
        w.call(i, np.arange(8), None, True, 0)
        peak = max(peak, len(w._buf) + sum(len(c) for c in w._chunks))
    assert w.stats()["active"] is False and "behind" in w.stats()["error"]
    assert peak <= 256 + 64 + 64
    assert len(w._buf) == 0 and not w._chunks
    gate.set()
    w.close()
    assert path.stat().st_size == w.written == 0


# ------------------------------------------------------------------------- the eviction rule
def test_the_rule_is_frozen_data():
    assert RULE == EvictionRule(4, 0.5, 0.0) and LEGACY_RULE == EvictionRule(64, 0.5, 1.0)
    assert ResidencyIndex(L, E, 8).rule == RULE
    with pytest.raises(AttributeError):
        RULE.decay_steps = 8


def test_a_prefill_call_adds_its_weight_and_still_moves_last_use():
    idx = ResidencyIndex(L, E, 8)
    ids = np.array([1, 2], dtype=np.int64)
    s, *_ = idx.ensure(ids, _noop)  # decode-kind: +1
    assert idx.use[s].tolist() == [1.0, 1.0] and idx.last[s].tolist() == [1, 1]
    s2, *_ = idx.ensure(ids, _noop, prefill=True)  # hits: use unchanged, last moves
    assert s2.tolist() == s.tolist()
    assert idx.use[s].tolist() == [1.0, 1.0] and idx.last[s].tolist() == [2, 2]
    s3, *_ = idx.ensure(np.array([3], dtype=np.int64), _noop, prefill=True)  # a miss starts cold
    assert idx.use[s3].tolist() == [0.0] and idx.last[s3].tolist() == [3]
    legacy = ResidencyIndex(L, E, 8, rule=LEGACY_RULE)
    s4, *_ = legacy.ensure(ids, _noop, prefill=True)
    assert legacy.use[s4].tolist() == [1.0, 1.0]


def test_a_prefill_fetched_expert_is_the_victim_before_a_decode_one():
    idx = ResidencyIndex(L, E, 2)
    a, *_ = idx.ensure(np.array([0], dtype=np.int64), _noop)  # decode, use 1
    b, *_ = idx.ensure(np.array([1], dtype=np.int64), _noop, prefill=True)  # newer, use 0
    c, *_ = idx.ensure(np.array([2], dtype=np.int64), _noop)
    assert c.tolist() == b.tolist() and idx.slot_for_id[0] == a[0] and idx.slot_for_id[1] == -1


@pytest.mark.parametrize("rule", [RULE, LEGACY_RULE])
def test_decay_fires_every_decay_steps_times_layers_calls(rule):
    idx = ResidencyIndex(L, E, 8, rule=rule)
    ids = np.array([5], dtype=np.int64)
    period = rule.decay_steps * L
    for _ in range(period - 1):
        idx.ensure(ids, _noop)
    s = int(idx.slot_for_id[5])
    assert idx.use[s] == period - 1
    idx.ensure(ids, _noop)  # clock == period: decay first, then this call's use
    assert idx.clock == period and idx.use[s] == (period - 1) * rule.decay_factor + 1


def test_the_header_carries_the_rule_and_replay_defaults_to_it(tmp_path):
    for rule, name in ((RULE, "new"), (LEGACY_RULE, "old")):
        path, idx = _recorded(tmp_path, slots=24, calls=600, name=name, rule=rule)
        header, _ = read_trace(str(path))
        assert residency.rule_of_header(header) == rule
        assert (header["decay_tokens"], header["prefill_weight"]) == (
            rule.decay_steps,
            rule.prefill_weight,
        )
        r = replay(str(path))
        assert r["rule"] == r["recorded_rule"] and r["slot_mismatches"] == 0
        assert (r["hits"], r["misses"], r["evictions"]) == (idx.hits, idx.misses, idx.evictions)
        other = LEGACY_RULE if rule == RULE else RULE
        o = replay(str(path), rule=other)
        assert o["slot_mismatches"] is None and o["misses"] != r["misses"]


def _strip_prefill_weight(path, out):
    """A copy of `path` with the header of an older trace (no prefill_weight)."""
    data = path.read_bytes()
    (hlen,) = struct.unpack_from("<I", data, 8)
    head = json.loads(data[12 : 12 + hlen])
    del head["prefill_weight"]
    new = json.dumps(head, sort_keys=True).encode()
    out.write_bytes(data[:8] + struct.pack("<I", len(new)) + new + data[12 + hlen :])
    return out


def test_an_old_header_replays_under_the_legacy_rule(tmp_path):
    path, idx = _recorded(tmp_path, slots=24, calls=600, name="legacy", rule=LEGACY_RULE)
    old = _strip_prefill_weight(path, tmp_path / "old.trace")
    header, _ = read_trace(str(old))
    assert "prefill_weight" not in header and residency.rule_of_header(header) == LEGACY_RULE
    r = replay(str(old))
    legacy = {"decay_steps": 64, "decay_factor": 0.5, "prefill_weight": 1.0, "decay_den": 1}
    assert r["recorded_rule"] == r["rule"] == legacy
    assert r["slot_mismatches"] == 0
    assert (r["hits"], r["misses"], r["evictions"]) == (idx.hits, idx.misses, idx.evictions)


def test_the_command_line_takes_a_rule(tmp_path, capsys):
    path, idx = _recorded(tmp_path, slots=24, calls=600, name="cli", rule=LEGACY_RULE)
    got = {}
    for name in ("recorded", "current", "legacy"):
        assert residency.main([str(path), "--rule", name]) == 0
        got[name] = json.loads(capsys.readouterr().out)
    assert got["recorded"]["misses"] == got["legacy"]["misses"] == idx.misses
    assert got["legacy"]["slot_mismatches"] == 0
    assert got["current"]["rule"] == asdict(rule_for(24, L * E))
    assert got["current"]["slot_mismatches"] is None
    assert residency.main([str(path), "--rule", "c3"]) == 0
    c3 = json.loads(capsys.readouterr().out)
    assert c3["rule"] == asdict(RULE) and c3["slot_mismatches"] is None


# ------------------------------------------------------- the pool-sized rule
QWEN_IDS = 40 * 256  # this model's (layer, expert) ids


@pytest.mark.parametrize(
    "slots, steps",
    [
        (2201, None),  # 2,201,000 < 2,201,600: LEGACY_RULE
        (2202, 4),  # 2202 / 819.2 = 2.69 -> 3, floored at 4
        (3285, 4),
        (3686, 4),  # 4.4995 -> 4
        (3687, 5),  # 4.5007 -> 5
        (4000, 5),
        (4505, 5),  # 5.4993 -> 5
        (4506, 6),  # 5.5005 -> 6
        (5000, 6),
        (10240, 13),  # exactly 12.5: rounds half up
        (640, None),
        (1640, None),
        (2200, None),
    ],
)
def test_the_v1_rule_is_a_function_of_the_pool_in_whole_steps(slots, steps):
    want = LEGACY_RULE if steps is None else EvictionRule(steps, 0.5, 0.1)
    assert rule_for_v1(slots, QWEN_IDS) == want


@pytest.mark.parametrize(
    "slots, calls",
    [
        (2201, 64 * 40),  # LEGACY_RULE
        (2202, 160),  # 2.69 steps, floored at 4
        (3285, 160),  # 160.4 calls: exactly sized-v1's 4 steps, so the scored pool is unchanged
        (3686, 180),  # 179.98 (sized-v1: 160)
        (3687, 180),  # 180.03 (sized-v1: 200)
        (4505, 220),  # 219.97 (sized-v1: 200)
        (4506, 220),  # 220.02 (sized-v1: 240)
        (5000, 244),  # 244.14
        (5324, 260),  # 259.96 (sized-v1: 240)
        (6143, 300),  # 299.95 (sized-v1: 280)
        (10240, 500),  # exactly 12.5 steps (sized-v1: 13)
        (640, 64 * 40),
    ],
)
def test_the_v2_period_grows_with_the_pool_in_calls(slots, calls):
    rule = rule_for(slots, QWEN_IDS)
    assert rule.decay_calls(40) == calls
    assert rule == LEGACY_RULE or (rule.decay_factor, rule.prefill_weight) == (0.5, 0.1)
    assert ResidencyIndex(40, 256, slots, rule=rule)._decay_every == calls


def test_v2_runs_as_v1_where_their_periods_agree():
    assert rule_for(3285, QWEN_IDS) != rule_for_v1(3285, QWEN_IDS)  # 16425/4096 against 4 steps
    assert rule_for(3285, QWEN_IDS).runs_as(rule_for_v1(3285, QWEN_IDS), 40)
    assert not rule_for(3686, QWEN_IDS).runs_as(rule_for_v1(3686, QWEN_IDS), 40)
    assert rule_for(2202, QWEN_IDS) == rule_for_v1(2202, QWEN_IDS)  # both at the floor


def test_the_legacy_boundary_is_exactly_21_5_percent_of_the_ids():
    for policy in (rule_for, rule_for_v1):
        assert policy(214, 1000) == LEGACY_RULE and policy(215, 1000) != LEGACY_RULE
        assert policy(215, 1000).prefill_weight == 0.1
        assert policy(0, 1000) == LEGACY_RULE
    assert rule_for_v1(1000, 1000).decay_steps == 13  # 12.5 rounds half up
    assert rule_for(1000, 1000) == EvictionRule(25, 0.5, 0.1, 2)  # 12.5 exactly
    assert rule_for(1000, 1000).decay_calls(1) == 13  # rounds half up in calls


def test_a_prefill_use_weighs_one_tenth_under_the_sized_rule():
    rule = rule_for(16, L * E)  # 25% of the ids
    assert rule.prefill_weight == 0.1
    idx = ResidencyIndex(L, E, 16, rule=rule)
    ids = np.array([1, 2], dtype=np.int64)
    s, *_ = idx.ensure(ids, _noop, prefill=True)  # misses start cold, then the call adds 0.1
    assert idx.use[s].tolist() == [np.float32(0.1)] * 2
    idx.ensure(ids, _noop, prefill=True)
    assert idx.use[s].tolist() == [np.float32(0.1) + np.float32(0.1)] * 2
    idx.ensure(ids[:1], _noop)  # a decode call adds 1
    assert idx.use[s[0]] == np.float32(0.2) + np.float32(1.0)
    # a slot that only prefill touched (0.1) is a victim before an idle-since-decode one (1.0)
    idx2 = ResidencyIndex(L, E, 2, rule=rule)
    a, *_ = idx2.ensure(np.array([0], dtype=np.int64), _noop)  # decode, use 1
    b, *_ = idx2.ensure(np.array([1], dtype=np.int64), _noop, prefill=True)  # newer, use 0.1
    c, *_ = idx2.ensure(np.array([2], dtype=np.int64), _noop)
    assert c.tolist() == b.tolist() and idx2.slot_for_id[0] == a[0]


def _lexsort_victims(use, last, cand, k):
    """The full-sort selection: the reference `select_victims` must equal, order included."""
    return cand[np.lexsort((last[cand], use[cand]))[:k]]


def test_victim_selection_equals_lexsort_on_heavy_ties():
    rng = np.random.default_rng(6)
    checked = 0
    for trial in range(400):
        slots = int(rng.integers(1, 300))
        # few distinct values: many slots at use 0 with the same last use, as after end_seed
        use = rng.choice(np.array([0, 0, 0, 0, 0.1, 0.5, 1, 1.5], dtype=np.float32), slots)
        last = rng.choice(np.array([0, 0, 0, 3, 7], dtype=np.int64), slots)
        if trial % 4 == 0:
            use[:] = 0.0
            last[:] = 5
        cand = np.flatnonzero(rng.random(slots) < rng.uniform(0.3, 1.0)).astype(np.int64)
        if cand.size == 0:
            continue
        for k in range(1, cand.size + 1):  # every k, 1 to all candidates
            got = select_victims(use, last, cand, k)
            assert got.dtype == cand.dtype
            assert np.array_equal(got, _lexsort_victims(use, last, cand, k)), (trial, k)
            checked += 1
    assert checked > 10000


def test_victim_selection_equals_lexsort_after_decays():
    """Decayed float32 counts (0.5^n sums), the values `_reserve` really sees."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        slots = int(rng.integers(50, 400))
        use = (rng.integers(0, 6, slots) * np.float32(0.1)).astype(np.float32)
        use = (use * np.float32(0.5) ** rng.integers(0, 4, slots)).astype(np.float32)
        last = rng.integers(0, 20, slots).astype(np.int64)
        cand = np.sort(rng.choice(slots, int(rng.integers(1, slots + 1)), replace=False))
        for k in {1, 2, int(rng.integers(1, cand.size + 1)), cand.size}:
            assert np.array_equal(
                select_victims(use, last, cand.astype(np.int64), k),
                _lexsort_victims(use, last, cand.astype(np.int64), k),
            )


def _policy_trace(tmp_path, pools, calls_per_pool=300, name="policy"):
    """A trace recorded as the engine's pool records it: each pool runs rule_for at its size."""
    path = tmp_path / f"{name}.trace"
    w = TraceWriter(str(path))
    rng = np.random.default_rng(1)
    totals = {"hits": 0, "misses": 0, "evictions": 0}
    for slots in pools:
        rule = rule_for(slots, L * E)
        w.open_pool(slots, L, E, 1000, rule, policy=True)
        idx = ResidencyIndex(L, E, slots, rule=rule)
        idx.trace = w
        idx.end_seed()
        for s in range(calls_per_pool // L):
            kind = "decode_batched" if s % 3 else "prefill"
            w.step(kind, 4, 4)
            _drive(idx, rng, L, prefill=kind == "prefill")
        for k in totals:
            totals[k] += getattr(idx, k)
    w.close()
    return path, totals


def test_a_policy_trace_replays_exactly_across_a_resize_over_the_boundary(tmp_path):
    # 64 ids: 13 slots and fewer run LEGACY_RULE, 14 and more the sized rule
    small, big = 12, 40
    assert rule_for(small, L * E) == LEGACY_RULE and rule_for(big, L * E).prefill_weight == 0.1
    path, totals = _policy_trace(tmp_path, [big, small, big])
    header, _ = read_trace(str(path))
    assert header["rule_policy"] == "sized-v2"
    assert header["rule_policy_legacy_below"] == 0.215
    assert header["rule_policy_decay_fraction"] == 0.08
    assert header["rule_policy_prefill_weight"] == 0.1
    assert residency.rule_of_header(header) == rule_for(big, L * E)  # the first pool's rule
    r = replay(str(path))
    assert r["pools"] == 3 and r["slot_mismatches"] == 0 and r["recorded_policy"] == "sized-v2"
    assert (r["hits"], r["misses"], r["evictions"]) == tuple(totals.values())
    assert r["evictions"] > 0
    # `current` is the same policy: as exact as `recorded`
    cur = replay(str(path), rule=rule_for)
    assert cur["slot_mismatches"] == 0 and cur["misses"] == r["misses"]
    # a fixed rule matches only some pools: not checkable
    assert replay(str(path), rule=LEGACY_RULE)["slot_mismatches"] is None
    # `recorded` at another size applies the policy at that size
    at = replay(str(path), slots=small)
    assert at["rule"] == asdict(LEGACY_RULE) and at["slot_mismatches"] is None
    assert at["misses"] == replay(str(path), slots=small, rule=LEGACY_RULE)["misses"]


def test_a_pool_whose_rule_is_not_the_policys_is_refused(tmp_path):
    w = TraceWriter(str(tmp_path / "x.trace"))
    with pytest.raises(ValueError):
        w.open_pool(40, L, E, 1000, RULE, policy=True)
    w.close()


def test_an_unknown_policy_is_refused(tmp_path):
    path, _ = _policy_trace(tmp_path, [40], calls_per_pool=40)
    data = path.read_bytes()
    (hlen,) = struct.unpack_from("<I", data, 8)
    head = json.loads(data[12 : 12 + hlen])
    head["rule_policy_decay_fraction"] = 0.1
    new = json.dumps(head, sort_keys=True).encode()
    bad = tmp_path / "bad.trace"
    bad.write_bytes(data[:8] + struct.pack("<I", len(new)) + new + data[12 + hlen :])
    with pytest.raises(ValueError, match="unknown rule policy"):
        replay(str(bad))


def test_a_sized_v1_trace_replays_under_the_v1_rule(tmp_path):
    """A trace recorded under `rule_policy: "sized-v1"`: replay re-derives rule_for_v1."""
    slots = 52  # 52 / (0.08 * 64) = 10.16 steps: v1 decays every 40 calls, v2 every 41
    rule = rule_for_v1(slots, L * E)
    assert not rule_for(slots, L * E).runs_as(rule, L)
    path, idx = _recorded(tmp_path, slots=slots, calls=600, name="v1", rule=rule)
    data = path.read_bytes()
    (hlen,) = struct.unpack_from("<I", data, 8)
    head = json.loads(data[12 : 12 + hlen])
    head.update(residency.policy_header("sized-v1"))  # as a sized-v1 engine wrote it
    new = json.dumps(head, sort_keys=True).encode()
    v1 = tmp_path / "v1-policy.trace"
    v1.write_bytes(data[:8] + struct.pack("<I", len(new)) + new + data[12 + hlen :])
    r = replay(str(v1))
    assert r["recorded_policy"] == "sized-v1" and r["slot_mismatches"] == 0
    assert (r["hits"], r["misses"], r["evictions"]) == (idx.hits, idx.misses, idx.evictions)
    assert replay(str(v1), rule=rule_for)["slot_mismatches"] is None  # v2 decides differently
    head["rule_policy"] = "sized-v3"
    with pytest.raises(ValueError, match="unknown rule policy"):
        residency.policy_of_header(head)


def test_a_fixed_rule_trace_still_replays_under_its_header_rule(tmp_path):
    """Older traces name no policy: `recorded` keeps their fixed rule at every size."""
    path, idx = _recorded(tmp_path, slots=40, calls=600, name="c3", rule=RULE)
    header, _ = read_trace(str(path))
    assert "rule_policy" not in header and residency.policy_of_header(header) is None
    r = replay(str(path))
    assert r["rule"] == asdict(RULE) and r["slot_mismatches"] == 0
    assert (r["hits"], r["misses"], r["evictions"]) == (idx.hits, idx.misses, idx.evictions)
    assert replay(str(path), slots=12)["rule"] == asdict(RULE)
    assert replay(str(path), rule=rule_for)["slot_mismatches"] is None
