"""The routing trace replays the engine's pool exactly, and recording it changes no token.

512-wide 3-bit tiny model in offload mode with a quarter pool (misses, evictions), eight concurrent
greedy requests. A replay of the recorded trace at the engine's slot count must give the hits,
misses and evictions `/stats` reports and the slot the engine used for every call; the step-timing
buckets must account for every lookup after the seed and split each bucket's wall time exactly.
"""

import pytest

GEOMETRY = dict(bits=3, experts=16, hidden=512)
N = 24
PARTS = ("fetch_wait_s", "router_sync_s", "token_sync_s", "other_s")


def _prompts():
    return [
        [5, 6, 7],
        list(range(100, 137)),
        list(range(2000, 2090)),
        list(range(600, 900)),
        list(range(40, 52)),
        list(range(3000, 3150)),
        [9, 9, 9, 9, 1, 2],
        list(range(7000, 7064)),
    ]


def _run(engine):
    from jitengine_qwen3_6_35b_a3b.engine.io_struct import GenRequest

    reqs = [GenRequest(prompt_ids=p, max_tokens=N, stop_at_eos=False) for p in _prompts()]
    toks = [r.token_ids for r in engine.generate_batch(reqs)]
    return toks, engine.stats()


def _check_timing(st):
    timing = st["step_timing"]
    assert {"decode_batched", "prefill"} <= set(timing), timing
    for kind, b in timing.items():
        assert all(b[p] >= 0 for p in PARTS), (kind, b)
        assert abs(sum(b[p] for p in PARTS) - b["wall_s"]) <= 1e-6 * max(1.0, b["wall_s"]), b
    # every lookup after the seed happens inside a timed bracket
    assert sum(b["hits"] for b in timing.values()) == st["expert_cache_hits"]
    assert sum(b["misses"] for b in timing.values()) == st["expert_cache_misses"]
    assert timing["decode_batched"]["fetch_wait_s"] > 0
    assert timing["decode_batched"]["router_sync_s"] > 0


def test_replay_matches_stats_and_the_trace_changes_no_token(tiny_engine, requires_mlx, tmp_path):
    from jitengine_qwen3_6_35b_a3b_m5.moe.residency import replay

    common = dict(GEOMETRY, prefix_cache_bytes=0)
    full = tiny_engine(**common, mode="offload")
    cap = full.capacity
    full.close()
    quarter = (
        cap.fixed_mlx_bytes + cap.host_side_bytes + (cap.total_slots // 4) * cap.expert_slot_bytes
    )

    off = tiny_engine(**common, mode="offload", process_budget_bytes=int(quarter))
    want, st_off = _run(off)
    off.close()
    assert st_off["routing_trace"] is None
    _check_timing(st_off)

    path = tmp_path / "routing.trace"
    on = tiny_engine(
        **common, mode="offload", process_budget_bytes=int(quarter), routing_trace=str(path)
    )
    slots = on.plan.pool_slots
    got, st = _run(on)
    on.close()
    assert got == want, "recording the routing trace changed the tokens"
    assert st["batcher"]["peak_rows"] > 1
    assert st["expert_cache_misses"] > 0 and st["expert_pool_evictions"] > 0
    _check_timing(st)

    r = replay(str(path))
    assert r["slots"] == slots == st["expert_pool_slots"]
    assert (r["hits"], r["misses"], r["evictions"]) == (
        st["expert_cache_hits"],
        st["expert_cache_misses"],
        st["expert_pool_evictions"],
    )
    assert r["miss_bytes"] == st["expert_miss_bytes"]
    assert r["slot_mismatches"] == 0 and r["failed_calls"] == 0
    for kind, b in st["step_timing"].items():
        k = r["by_kind"][kind]
        assert (k["hits"], k["misses"], k["evictions"]) == (b["hits"], b["misses"], b["evictions"])
    # a bigger pool never misses more on the same routing
    assert replay(str(path), slots=2 * slots)["misses"] <= r["misses"]


@pytest.mark.parametrize("flag", [False, True])
def test_the_flag_is_not_a_configuration_key(flag, tmp_path, capsys):
    import json

    from jitengine_qwen3_6_35b_a3b_m5.cli import main

    argv = ["serve", "--print-config"] + (["--routing-trace", str(tmp_path / "t")] if flag else [])
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "routing" not in out
    assert json.loads(out)["resolved"]


def test_a_prefetching_pool_replays_exactly_and_changes_no_token(
    tiny_engine, requires_mlx, tmp_path
):
    """Cross-layer prefetch on (cap 3, half pool): the same tokens as the same pool without it,
    reads issued and used, nothing in flight at a step marker, and a replay of its trace that
    reproduces every slot (reserve slots of every issue included) and every /stats counter."""
    from jitengine_qwen3_6_35b_a3b_m5.moe.residency import replay

    common = dict(GEOMETRY, prefix_cache_bytes=0)
    full = tiny_engine(**common, mode="offload")
    cap = full.capacity
    full.close()
    half = (
        cap.fixed_mlx_bytes + cap.host_side_bytes + (cap.total_slots // 2) * cap.expert_slot_bytes
    )

    off = tiny_engine(**common, mode="offload", process_budget_bytes=int(half))
    want, st_off = _run(off)
    off.close()
    assert st_off["expert_prefetch_issued"] == 0 and st_off["expert_pool_reserve_slots"] == 0

    path = tmp_path / "prefetch.trace"
    on = tiny_engine(
        **common, mode="offload", process_budget_bytes=int(half), routing_trace=str(path),
        prefetch_cap=3,
    )  # fmt: skip
    got, st = _run(on)
    on.close()
    assert got == want, "prefetch changed the tokens"
    assert st["expert_prefetch"]["cap"] == 3 and st["expert_pool_reserve_slots"] == 6
    assert st["expert_prefetch_issued"] > 0 and st["expert_prefetch_used"] > 0
    assert st["expert_prefetch_marker_joins"] == 0 and st["expert_prefetch_failed"] == 0
    assert st["expert_prefetch_issued"] == (
        st["expert_prefetch_used"] + st["expert_prefetch_wasted"]
    )
    _check_timing(st)
    rb = st["expert_miss_bytes"] // max(1, st["expert_cache_misses"] - st["expert_prefetch_used"]
                                         + st["expert_prefetch_issued"])  # fmt: skip
    assert st["expert_miss_bytes"] == rb * (
        st["expert_cache_misses"] - st["expert_prefetch_used"] + st["expert_prefetch_issued"]
    )
    assert st["expert_io"]["bytes_requested"] == st["expert_miss_bytes"] + st["expert_seed_bytes"]

    r = replay(str(path))
    assert r["slot_mismatches"] == 0 and r["failed_calls"] == 0
    assert (r["hits"], r["misses"], r["evictions"], r["miss_bytes"]) == (
        st["expert_cache_hits"],
        st["expert_cache_misses"],
        st["expert_pool_evictions"],
        st["expert_miss_bytes"],
    )
    from jitengine_qwen3_6_35b_a3b_m5.moe.trace import read_trace

    header, events = read_trace(str(path))
    E, NL = int(header["experts"]), int(header["layers"])
    harvested = [g // E for ev in events if ev[0] == "H" for g in ev[2]]
    assert NL - 1 in harvested, "the last layer must harvest what the layer before it prefetched"
    p = r["prefetch"]
    assert (p["issued"], p["used"], p["wasted"]) == (
        st["expert_prefetch_issued"],
        st["expert_prefetch_used"],
        st["expert_prefetch_wasted"],
    )
