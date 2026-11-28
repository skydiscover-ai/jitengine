"""Hits-first dispatch (batched decode): the pairs whose experts are already resident run as a first
wave while the fill reads, the rest after it, and the output is the single-wave output bit for bit.

1. The MoE block at the scored shape (8 rows, top-8) and the real expert shapes (hidden 2048,
   intermediate 512, 3-bit group-64), against a pool fed from an in-memory pack: at random
   ready/miss partitions, the split call (`_experts_pooled_split`) equals the base single-wave
   call (`_experts_pooled`, unchanged) and the split method with the split off, bitwise, on both
   gather paths (stock's per-pair gather and the sorted gather); the segment-GEMM choice is the
   full call's, and a call that takes it (not split-invariant where stock's sorted gather is NAX)
   is never split.
2. The tiny engine with prefetch on: the split runs (expert_split_calls > 0), the tokens and every
   index and prefetch counter equal the same engine's with the split off, and the routing trace
   replays with no slot mismatch and /stats' counters.
"""

import numpy as np
import pytest

D, INTER, BITS, GS = 2048, 512, 3, 64
B, K = 8, 8
NAMES = [f"{p}.{t}" for p in ("gate_proj", "up_proj", "down_proj") for t in ("weight", "scales", "biases")]  # fmt: skip


class _Pack:
    """An expert store over in-memory records: each job's nine buffers get the record's fields."""

    def __init__(self, records):
        self.records = records  # gid -> [9 numpy arrays], NAMES order

    def read_many(self, jobs):
        for gid, bufs in jobs:
            for buf, src in zip(bufs, self.records[gid]):
                buf.view(np.uint8).reshape(-1)[:] = src.view(np.uint8).reshape(-1)
        return 0.0

    def stats(self):
        return {}


class _Clock:
    step_kind = "decode_batched"
    router_sync_s = fetch_wait_s = 0.0

    def note_lookups(self, *a):
        pass


def _records(experts, seed):
    import mlx.core as mx

    mx.random.seed(seed)
    recs, fields = [], None
    for _ in range(experts):
        rec, spec = [], []
        for name, shape in (("gate_proj", (INTER, D)), ("up_proj", (INTER, D)), ("down_proj", (D, INTER))):  # fmt: skip
            w = (mx.random.normal(shape) * 0.05).astype(mx.bfloat16)
            wq, s, b = mx.quantize(w, group_size=GS, bits=BITS)
            for t, a in (("weight", wq), ("scales", s), ("biases", b)):
                dt = "U32" if t == "weight" else "BF16"
                arr = np.array(a.view(mx.uint16) if dt == "BF16" else a)
                rec.append(arr)
                spec.append(
                    {
                        "name": f"{name}.{t}",
                        "dtype": dt,
                        "shape": list(arr.shape),
                        "bytes": arr.nbytes,
                    }
                )
        recs.append(rec)
        fields = spec
    off = 0
    for f in fields:
        f["offset"], off = off, off + f["bytes"]
    return recs, fields


def _block(pool, pair_gathers):
    from jitengine_qwen3_6_35b_a3b_m5.model.kernel_choice import KernelChoice
    from jitengine_qwen3_6_35b_a3b_m5.model.moe import Qwen3_5MoeSparseMoeBlock

    blk = object.__new__(Qwen3_5MoeSparseMoeBlock)
    blk.pool, blk.layer_idx = pool, 0
    blk.paths = KernelChoice(seg_prefill=True, pair_gathers=pair_gathers)
    blk.up_proj, blk.gate_proj, blk.down_proj = pool.up_proj, pool.gate_proj, pool.down_proj
    seen = []
    real = blk._pooled_wave

    def spy(xe, k, pos, slots, seg, srt_ok):
        seen.append((int(pos.size), seg, srt_ok))
        return real(xe, k, pos, slots, seg, srt_ok)

    blk._pooled_wave = spy
    return blk, seen


def _call(recs, fields, experts, slots, preload, x, inds, pair_gathers, split):
    """One fresh pool: load `preload`, then the batched-decode call: `split` None is the base
    `_experts_pooled`, else `_experts_pooled_split` with the split on or off. Returns (output bits,
    pool, waves seen, the full call's segment-GEMM choice)."""
    import mlx.core as mx

    from jitengine_qwen3_6_35b_a3b_m5.moe.offload_cache import OffloadMoeCache

    pool = OffloadMoeCache(
        _Pack(recs), num_layers=1, num_experts=experts, slots=slots, fields=fields, group_size=GS
    )
    if pool.landing != "direct":
        pytest.skip("hits-first needs direct landing")
    if preload.size:
        pool.ensure(np.unique(preload))
    pool.timing = _Clock()
    if not split:
        pool.split_wants = lambda x: False
    blk, seen = _block(pool, pair_gathers)
    y = blk._experts_pooled(x, inds) if split is None else blk._experts_pooled_split(x, inds)
    mx.eval(y)
    bits = np.array(y.view(mx.uint16))
    full_seg = blk._use_seg_pooled(np.array(inds).reshape(-1).astype(np.int64), True)
    pool.release()
    return bits, pool, seen, full_seg


@pytest.mark.parametrize(
    "experts,slots,pair_gathers",
    [(64, 64, True), (64, 64, False), (64, 48, True), (64, 48, False), (16, 16, True), (16, 16, False)],
)  # fmt: skip
def test_split_equals_single_wave_bitwise(requires_mlx, experts, slots, pair_gathers):
    import mlx.core as mx

    recs, fields = _records(experts, seed=experts + slots)
    rng = np.random.default_rng(experts * 7 + slots + pair_gathers)
    splits = 0
    for trial in range(10):
        # each row's top-8 distinct experts; a tight pool draws from fewer so one wave holds them
        pool_of = rng.permutation(experts)[: (experts if slots >= experts else slots - 8)]
        inds_np = np.stack([rng.choice(pool_of, K, replace=False) for _ in range(B)])
        uniq = np.unique(inds_np)
        frac = [0.0, 1.0, 0.5, rng.random()][trial % 4] if trial < 8 else rng.random()
        ready = uniq[rng.random(uniq.size) < frac]
        others = np.setdiff1d(np.arange(experts), uniq)
        fill_up = (
            rng.permutation(others)[: max(0, slots - ready.size)] if slots < experts else others[:0]
        )
        preload = np.concatenate([ready, fill_up]).astype(np.int64)
        x = (mx.random.normal((B, 1, D), key=mx.random.key(trial)) * 0.5).astype(mx.bfloat16)
        inds = mx.array(inds_np.reshape(B, 1, K).astype(np.uint32))
        want, _, base_seen, _ = _call(
            recs, fields, experts, slots, preload, x, inds, pair_gathers, None
        )
        off, _, seen0, _ = _call(
            recs, fields, experts, slots, preload, x, inds, pair_gathers, False
        )
        got, pool, seen, full_seg = _call(
            recs, fields, experts, slots, preload, x, inds, pair_gathers, True
        )
        assert np.array_equal(got, want), f"trial {trial}: split output differs from single wave"
        assert np.array_equal(off, want), f"trial {trial}: split method (off) differs from base"
        assert base_seen == [], "the base _experts_pooled runs no split-method code"
        assert len(seen0) == 1 and seen0[0][0] == B * K
        assert sum(n for n, _, _ in seen) == B * K
        # the segment GEMM and the sorted gather are the full call's choice, in every wave
        assert all(s == full_seg and srt == (not pair_gathers) for _, s, srt in seen)
        n_ready = int(np.isin(inds_np, ready).sum())
        if full_seg:
            assert len(seen) == 1 and pool.split_calls == 0
        elif 0 < ready.size < uniq.size:
            assert len(seen) == 2 and seen[0][0] == n_ready
            assert pool.split_calls == 1 and pool.wave1_pairs == n_ready
            splits += 1
        else:
            assert len(seen) == 1 and pool.split_calls == 0
    if experts == 16:
        assert full_seg, "64 pairs over 16 experts take the segment GEMM on the full call"
    else:
        assert splits >= 4


GEOMETRY = dict(bits=3, experts=16, hidden=512)
N = 24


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
    return [r.token_ids for r in engine.generate_batch(reqs)], engine.stats()


COUNTERS = (
    "expert_cache_hits", "expert_cache_misses", "expert_pool_evictions", "expert_miss_bytes",
    "expert_prefetch_issued", "expert_prefetch_used", "expert_prefetch_wasted",
)  # fmt: skip


def test_engine_split_runs_and_changes_no_token_no_counter_and_replays(
    tiny_engine, requires_mlx, tmp_path, monkeypatch
):
    from jitengine_qwen3_6_35b_a3b_m5.moe.offload_cache import OffloadMoeCache
    from jitengine_qwen3_6_35b_a3b_m5.moe.residency import replay

    common = dict(GEOMETRY, prefix_cache_bytes=0)
    full = tiny_engine(**common, mode="offload")
    cap = full.capacity
    full.close()
    half = (
        cap.fixed_mlx_bytes + cap.host_side_bytes + (cap.total_slots // 2) * cap.expert_slot_bytes
    )
    opts = dict(common, mode="offload", process_budget_bytes=int(half), prefetch_cap=3)

    path = tmp_path / "split.trace"
    on = tiny_engine(**opts, routing_trace=str(path))
    got, st = _run(on)
    on.close()
    assert st["expert_pool_landing"] == "direct"
    assert st["expert_split_calls"] > 0 and st["expert_wave1_pairs"] > 0
    assert st["expert_prefetch_used"] > 0 and st["expert_prefetch_marker_joins"] == 0

    with monkeypatch.context() as m:
        m.setattr(OffloadMoeCache, "split_wants", lambda self, x: False)
        off = tiny_engine(**opts)
        want, st_off = _run(off)
        off.close()
    assert st_off["expert_split_calls"] == 0
    assert got == want, "hits-first dispatch changed the tokens"
    assert {c: st[c] for c in COUNTERS} == {c: st_off[c] for c in COUNTERS}

    r = replay(str(path))
    assert r["slot_mismatches"] == 0 and r["failed_calls"] == 0
    assert (r["hits"], r["misses"], r["evictions"], r["miss_bytes"]) == (
        st["expert_cache_hits"],
        st["expert_cache_misses"],
        st["expert_pool_evictions"],
        st["expert_miss_bytes"],
    )
    p = r["prefetch"]
    assert (p["issued"], p["used"], p["wasted"]) == (
        st["expert_prefetch_issued"],
        st["expert_prefetch_used"],
        st["expert_prefetch_wasted"],
    )
