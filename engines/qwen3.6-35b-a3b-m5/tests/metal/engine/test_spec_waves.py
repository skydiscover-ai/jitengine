"""The speculative single-row gather never raises.

A single-row call takes the speculative path for fewer than 64 (token, expert) pairs: up to
K * (63 // K) distinct experts of one layer (62 at K = 2). A pool whose mapped region is smaller,
the minimum L x K pool of a few-layer model or one a prefetch reserve shrank, serves that call wave
by wave, with the tokens of the synchronous pooled path. A prefetch reserve never leaves fewer than
L x K mapped slots.
"""

import pytest

GEOMETRY = dict(bits=3, experts=64, hidden=512)
# single-chunk prompts of 20-31 tokens: 40-62 pairs at K = 2, on the speculative path
PROMPTS = [list(range(100 + 37 * i, 100 + 37 * i + n)) for i, n in enumerate((31, 28, 25, 20))]
N = 12


def _budget(engine, slots: int) -> int:
    cap = engine.capacity
    return int(cap.fixed_mlx_bytes + cap.host_side_bytes + slots * cap.expert_slot_bytes)


def _run(e):
    from jitengine_qwen3_6_35b_a3b.engine.io_struct import GenRequest

    return [
        e.generate(GenRequest(prompt_ids=p, max_tokens=N, stop_at_eos=False)).token_ids
        for p in PROMPTS
    ]


def test_a_single_row_call_larger_than_the_minimum_pool_runs_in_waves(tiny_engine, requires_mlx):
    full = tiny_engine(**GEOMETRY, mode="offload", prefix_cache_bytes=0)
    minimum = full.capacity.minimum_slots
    budget = _budget(full, minimum)
    full.close()
    assert minimum < 62, "the fixture's minimum pool must be under one speculative call"
    common = dict(GEOMETRY, mode="offload", prefix_cache_bytes=0, process_budget_bytes=budget)
    ref = tiny_engine(**common, speculative_gather=False)
    assert ref.plan.pool_slots == minimum
    want = _run(ref)
    ref.close()
    spec = tiny_engine(**common, speculative_gather=True)
    got = _run(spec)
    st = spec.stats()
    spec.close()
    assert got == want
    assert st["expert_spec_misses"] > 0 and st["expert_wave_calls"] > 0


@pytest.mark.parametrize("cap", [13, 40, 60])
def test_a_prefetch_reserve_never_maps_fewer_than_the_minimum_pool(cap, tiny_engine, requires_mlx):
    full = tiny_engine(**GEOMETRY, mode="offload", prefix_cache_bytes=0)
    minimum = full.capacity.minimum_slots
    budget = _budget(full, 64)
    full.close()
    e = tiny_engine(
        **GEOMETRY, mode="offload", prefix_cache_bytes=0, process_budget_bytes=budget,
        prefetch_cap=cap,
    )  # fmt: skip
    slots = e.plan.pool_slots
    pool = e.expert_pool
    e.close()
    assert slots == 64
    if slots - (cap + 3) >= minimum:
        assert pool.prefetch.cap == cap and pool.wave_capacity == slots - (cap + 3)
    else:
        assert pool.prefetch.cap == 0 and pool.wave_capacity == slots
    assert pool.wave_capacity >= minimum
