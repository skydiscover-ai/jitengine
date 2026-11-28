"""The per-step timing buckets /stats reports as `step_timing`."""

import time

from jitengine_qwen3_6_35b_a3b_m5.server.step_clock import StepClock

PARTS = ("fetch_wait_s", "router_sync_s", "token_sync_s", "other_s")


def test_parts_are_non_negative_and_sum_to_wall():
    c = StepClock()
    for kind, rows in (("decode_batched", 8), ("decode_solo", 1), ("decode_batched", 6)):
        c.begin()
        c.mark(kind, rows, rows)
        t0 = time.perf_counter()
        time.sleep(0.002)
        c.fetch_wait_s += time.perf_counter() - t0
        c.router_sync_s += 0.0005
        c.note_lookups(3, 2, 1)
        time.sleep(0.001)
        c.end()
    snap = c.snapshot()
    b = snap["decode_batched"]
    assert (b["steps"], b["rows"], b["hits"], b["misses"], b["evictions"]) == (2, 14, 6, 4, 2)
    for v in snap.values():
        assert all(v[p] >= 0 for p in PARTS)
        assert abs(sum(v[p] for p in PARTS) - v["wall_s"]) < 1e-9
        assert v["fetch_wait_s"] >= 0.002 * v["steps"] and v["other_s"] > 0


def test_a_bracket_without_work_is_dropped_and_time_only_marks_count_no_step():
    c = StepClock()
    c.begin()
    c.end()
    assert c.snapshot() == {}
    c.begin()
    c.mark("decode_solo", step=False)
    c.token_sync_s += 0.0
    c.end()
    s = c.snapshot()["decode_solo"]
    assert s["steps"] == 0 and s["wall_s"] > 0


def test_markers_go_to_the_trace():
    seen = []

    class T:
        def step(self, kind, rows, tokens):
            seen.append((kind, rows, tokens))

    c = StepClock()
    c.trace = T()
    c.begin()
    c.mark("prefill", 2, 300)
    c.mark("decode_solo", step=False)
    c.end()
    assert seen == [("prefill", 2, 300)]
    assert set(c.snapshot()) == {"prefill"}


def test_the_step_kind_is_the_last_step_marked_and_survives_brackets():
    c = StepClock()
    assert c.step_kind is None
    c.begin()
    c.mark("prefill", 1, 10)
    assert c.step_kind == "prefill"
    c.mark("decode_solo", step=False)  # time only: not a step
    assert c.step_kind == "prefill"
    c.end()
    c.begin()  # a new bracket does not reset it, like the trace's current kind
    assert c.step_kind == "prefill"
    c.mark("decode_batched", 8, 8)
    assert c.step_kind == "decode_batched"
    c.end()
