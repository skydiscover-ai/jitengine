"""Cross-layer prefetch: the reserve region of the residency index (MLX-free), its trace and replay,
and the pool's harvest, give-back, failed-read and release paths (tiny MLX arrays)."""

import json
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from jitengine_qwen3_6_35b_a3b_m5.moe import prefetch as pf
from jitengine_qwen3_6_35b_a3b_m5.moe.replay import replay
from jitengine_qwen3_6_35b_a3b_m5.moe.residency import ResidencyIndex, rule_for, select_victims
from jitengine_qwen3_6_35b_a3b_m5.moe.trace import TraceWriter, read_trace

L, E = 4, 16


def _noop(missing, slots):
    return None


def _disjoint(idx, held):
    """Reserve and mapped slots never overlap; free + held reserve slots are exactly the region."""
    idx.check_reserve()
    res = set(np.flatnonzero(idx.is_reserve).tolist())
    free = list(idx._reserve_free)
    assert len(free) == len(set(free)) and set(free) <= res
    assert set(held) <= res and not set(held) & set(free)
    assert len(free) + len(held) == idx.reserve
    mapped = idx.slot_for_id[idx.slot_for_id >= 0]
    assert not set(mapped.tolist()) & res
    assert len(set(idx._free)) == len(idx._free) and not set(idx._free) & res


def _random_run(idx, rng, steps, fail_p=0.1):
    """Batched-decode-like steps over every layer: harvest, demand, give back, issue (the pool's
    order), with random predictions and random failed reads. Returns the in-flight book."""
    q = pf.InFlight()
    for _ in range(steps):
        for layer in range(L):
            gids = np.unique(rng.integers(0, E, size=int(rng.integers(1, 8))) + layer * E)
            items = q.pop_target(layer)
            want = set(gids.tolist())
            harvest, back = {}, []
            for g, rs, _ in items:
                failed = rng.random() < fail_p
                if failed or g not in want:
                    back.append(rs)
                else:
                    harvest[g] = rs
            out, *_ = idx.ensure(gids, _noop, harvest=harvest or None)
            assert not idx.is_reserve[out].any()  # a call is never served from a reserve slot
            idx.discard(back)
            _disjoint(idx, [rs for rs, _t, _h in q.items.values()])
            if layer < L - 1:
                ranked = rng.permutation(E)[: int(rng.integers(0, 10))]
                cap = 3
                chosen = q.choose(idx, layer + 1, ranked, cap - q.per_target.get(layer + 1, 0))
                for g, rs in zip(chosen, idx.issue(layer + 1, chosen).tolist()):
                    q.add(g, rs, layer + 1)
                _disjoint(idx, [rs for rs, _t, _h in q.items.values()])
        idx.discard([rs for _g, rs, _h in q.pop_all()])  # the step end
    return q


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_take_harvest_discard_keep_reserve_and_mapped_disjoint(seed):
    idx = ResidencyIndex(L, E, 24, rule=rule_for(24, L * E), reserve=6)
    _random_run(idx, np.random.default_rng(seed), steps=60)
    _disjoint(idx, [])
    assert idx.pf_issued == idx.pf_used + idx.pf_discarded
    assert idx.pf_used > 0 and idx.pf_discarded > 0


def test_select_victims_never_returns_a_reserve_slot():
    rng = np.random.default_rng(3)
    idx = ResidencyIndex(L, E, 20, reserve=5)
    for c in range(400):
        gids = np.unique(rng.integers(0, E, size=6) + (c % L) * E)
        out, *_ = idx.ensure(gids, _noop)
        assert not idx.is_reserve[out].any()
    # the reserve slots carry the lowest use and oldest last use: still never candidates
    res = np.flatnonzero(idx.is_reserve)
    assert idx.use[res].max() == 0
    cand = np.flatnonzero(~idx.is_reserve)
    v = select_victims(idx.use, idx.last, cand, 4)
    assert not idx.is_reserve[v].any()


def test_cap_0_is_the_plain_index():
    a, b = ResidencyIndex(L, E, 20), ResidencyIndex(L, E, 20, reserve=0)
    rng = np.random.default_rng(4)
    for c in range(300):
        gids = np.unique(rng.integers(0, E, size=5) + (c % L) * E)
        assert np.array_equal(a.ensure(gids, _noop)[0], b.ensure(gids, _noop)[0])
    assert (a.hits, a.misses, a.evictions) == (b.hits, b.misses, b.evictions)
    assert pf.OFF.reserve == 0 and pf.OFF.horizons == 0
    assert pf.PrefetchConfig(cap=13).reserve == 16 and pf.PrefetchConfig(cap=13).horizons == 1


def test_a_harvest_swaps_the_reserve_slot_in_and_the_victim_out():
    idx = ResidencyIndex(1, 8, 5, reserve=2)  # mapped slots 0-2, reserve 3-4
    idx.ensure(np.array([0, 1, 2]), _noop)
    (rs,) = idx.issue(0, [5]).tolist()
    assert rs == 3 and idx.free_reserve() == 1
    out, hits, misses, ev = idx.ensure(np.array([0, 5]), _noop, harvest={5: rs})
    assert (hits, misses) == (1, 1) and out[1] == rs and idx.pf_used == 1
    assert not idx.is_reserve[rs] and idx.slot_for_id[5] == rs
    # the rule's victim (1 or 2, never the hit 0) is reserve now, unmapped
    victim = [s for s in (1, 2) if idx.is_reserve[s]]
    assert len(victim) == 1 and idx.id_of_slot[victim[0]] == -1 and ev == 1
    idx.check_reserve()
    with pytest.raises(RuntimeError):
        idx.discard([victim[0]])  # already free: a second give-back is a defect
    with pytest.raises(RuntimeError):
        idx.ensure(np.array([6]), _noop, harvest={7: 4})  # harvest of an id the call does not miss


def test_a_failed_fill_after_a_harvest_counts_the_harvest_as_wasted():
    """The demand fill fails after the call harvested a landed record;
    the record goes back with the rolled-back slots, so the book still closes."""
    idx = ResidencyIndex(2, 8, 12, reserve=4)
    idx.ensure(np.arange(4), _noop)
    (rs,) = idx.issue(1, [8]).tolist()

    def fail(missing, slots):
        raise OSError("injected demand fault")

    with pytest.raises(OSError):
        idx.ensure(np.array([8, 9]), fail, harvest={8: rs})
    assert (idx.pf_issued, idx.pf_used, idx.pf_discarded) == (1, 0, 1)
    assert idx.pf_issued == idx.pf_used + idx.pf_discarded + (idx.reserve - idx.free_reserve())
    idx.check_reserve()


def test_a_prefetching_trace_replays_with_no_mismatch_and_its_counters(tmp_path):
    path = tmp_path / "pf.trace"
    w = TraceWriter(str(path))
    slots, cfg = 24, pf.PrefetchConfig(cap=3)
    idx = ResidencyIndex(L, E, slots, rule=rule_for(slots, L * E), reserve=6)
    w.open_pool(slots, L, E, 1000, idx.rule, policy=True, reserve=6, prefetch=cfg.describe())
    idx.trace = w
    rng = np.random.default_rng(5)
    for _ in range(30):
        w.step("decode_batched", 8, 8)
        _random_run(idx, rng, steps=1)
    w.close()
    header, events = read_trace(str(path))
    assert header["version"] == 2 and header["prefetch"]["reserve"] == 6
    tags = {e[0] for e in events}
    assert {"Q", "I", "H", "D", "C"} <= tags
    r = replay(str(path))
    assert r["slot_mismatches"] == 0
    assert (r["hits"], r["misses"], r["evictions"]) == (idx.hits, idx.misses, idx.evictions)
    p = r["prefetch"]
    assert (p["issued"], p["used"], p["wasted"]) == (idx.pf_issued, idx.pf_used, idx.pf_discarded)
    assert r["miss_bytes"] == (idx.misses - idx.pf_used + idx.pf_issued) * 1000
    # at another size the prefetch events are ignored: a plain replay
    assert replay(str(path), slots=30)["prefetch"]["issued"] == 0


def _with_prefetch_header(path, out, **fields):
    data = path.read_bytes()
    (hlen,) = struct.unpack_from("<I", data, 8)
    head = json.loads(data[12 : 12 + hlen])
    head["prefetch"].update(fields)
    new = json.dumps(head, sort_keys=True).encode()
    out.write_bytes(data[:8] + struct.pack("<I", len(new)) + new + data[12 + hlen :])
    return out


def test_an_older_trace_replays_with_cap2_0_and_is_refused_with_cap2_above_0(tmp_path):
    path = tmp_path / "pf.trace"
    w = TraceWriter(str(path))
    slots, cfg = 24, pf.PrefetchConfig(cap=3)
    idx = ResidencyIndex(L, E, slots, rule=rule_for(slots, L * E), reserve=6)
    w.open_pool(slots, L, E, 1000, idx.rule, policy=True, reserve=6, prefetch=cfg.describe())
    idx.trace = w
    rng = np.random.default_rng(6)
    for _ in range(10):
        w.step("decode_batched", 8, 8)
        _random_run(idx, rng, steps=1)
    w.close()
    assert "cap2" not in read_trace(str(path))[0]["prefetch"]
    old = _with_prefetch_header(path, tmp_path / "v2-cap2-0.trace", cap2=0)
    r = replay(str(old))
    assert r["slot_mismatches"] == 0 and r["misses"] == idx.misses
    bad = _with_prefetch_header(path, tmp_path / "v2-cap2-6.trace", cap2=6)
    with pytest.raises(ValueError, match="cap2"):
        replay(str(bad))


def test_a_trace_recorded_under_puball_is_refused(tmp_path):
    path = tmp_path / "pf.trace"
    w = TraceWriter(str(path))
    slots, cfg = 24, pf.PrefetchConfig(cap=3)
    idx = ResidencyIndex(L, E, slots, rule=rule_for(slots, L * E), reserve=6)
    w.open_pool(slots, L, E, 1000, idx.rule, policy=True, reserve=6, prefetch=cfg.describe())
    idx.trace = w
    rng = np.random.default_rng(7)
    for _ in range(10):
        w.step("decode_batched", 8, 8)
        _random_run(idx, rng, steps=1)
    w.close()
    assert read_trace(str(path))[0]["prefetch"]["policy"] == "pubreq"
    assert all(not ev[3] for ev in read_trace(str(path))[1] if ev[0] == "H")  # np is always 0
    old = _with_prefetch_header(path, tmp_path / "puball.trace", policy="puball")
    with pytest.raises(ValueError, match="puball"):
        replay(str(old))
    for slots in (None, 30):  # at its recorded size or any other
        with pytest.raises(ValueError, match="puball"):
            replay(str(old), slots=slots)


def test_puball_is_not_a_policy():
    assert pf.POLICIES == ("pubreq",)
    with pytest.raises(ValueError, match="policy"):
        pf.PrefetchConfig(cap=3, policy="puball")


def test_rank_is_the_probes_ranking():
    ids = np.array([[3, 1], [1, 2]])
    probs = np.array([[0.5, 0.2], [0.4, 0.1]], dtype=np.float32)
    assert pf.rank(ids, probs, 8, 32).tolist() == [1, 3, 2]  # 1: 0.6, 3: 0.5, 2: 0.1
    assert pf.rank(ids, probs, 8, 2).tolist() == [1, 3]
    with pytest.raises(ValueError):
        pf.PrefetchConfig(cap=1, policy="all")


# ---------------------------------------------------------------- the pool (tiny MLX arrays)
NAMES = [
    f"{p}.{t}"
    for p in ("gate_proj", "up_proj", "down_proj")
    for t in ("weight", "scales", "biases")
]


class _Store:
    """Marks each record's bytes with its id; prefetch reads can be held or made to fail."""

    def __init__(self, fail=(), gate: threading.Event | None = None):
        self.fail, self.gate = set(fail), gate
        self.ex = ThreadPoolExecutor(max_workers=2)
        self.prefetched = []

    def read_into(self, gid, bufs):
        if self.gate is not None:
            self.gate.wait(5)
        if gid in self.fail:
            raise OSError("injected prefetch fault")
        for b in bufs:
            b.view(np.uint8).fill(gid % 251 + 1)
        return 0

    def read_many(self, jobs):
        for gid, bufs in jobs:
            for b in bufs:
                b.view(np.uint8).fill(gid % 251 + 1)
        return 0.0

    def submit_prefetch(self, gid, bufs, fn=None):
        self.prefetched.append(gid)
        return self.ex.submit(fn or self.read_into, gid, bufs)

    def stats(self):
        return {}


def _pool(store, slots=12, layers=2, experts=8, cap=2, policy="pubreq"):
    pytest.importorskip("mlx.core")
    from jitengine_qwen3_6_35b_a3b_m5.moe.offload_cache import OffloadMoeCache

    fields = [
        {"name": n, "dtype": "U32", "shape": [2, 8] if n.endswith("weight") else [2, 1],
         "bytes": 64 if n.endswith("weight") else 8, "offset": 0}
        for n in NAMES
    ]  # fmt: skip
    off = 0
    for f in fields:
        f["offset"], off = off, off + f["bytes"]
    pool = OffloadMoeCache(
        store, num_layers=layers, num_experts=experts, slots=slots, fields=fields, group_size=64,
        prefetch=pf.PrefetchConfig(cap=cap, policy=policy),
    )  # fmt: skip
    if pool.landing != "direct":
        pytest.skip("prefetch needs direct landing")
    return pool


def _holds(pool, slot):
    return int(np.array(pool.gate_proj.weight[int(slot)]).view(np.uint8).reshape(-1)[0]) - 1


def test_the_pool_harvests_requested_records_and_gives_the_rest_back():
    store = _Store()
    pool = _pool(store)
    assert pool.prefetch.cap == 2 and pool.index.reserve == 5 and pool.wave_capacity == 7
    pool.segments(0, np.array([0, 1]), prefetch=True)
    assert pool.prefetch_issue(0, [np.array([3, 5, 6])]) == 2  # cap 2: experts 3 and 5
    assert store.prefetched == [8 + 3, 8 + 5]
    ((_pos, slots),) = pool.segments(1, np.array([3, 4, 3]), prefetch=True)
    assert [_holds(pool, s) for s in slots] == [11, 12, 11]
    pool.prefetch_quiesce()  # the step end: the unrequested read is joined and given back
    st = pool.stats()
    assert st["expert_prefetch_issued"] == 2 and st["expert_prefetch_used"] == 1
    assert st["expert_prefetch_wasted"] == 1 and st["expert_cache_misses"] == 4
    rb = pool.record_bytes
    assert st["expert_miss_bytes"] == (4 - 1 + 2) * rb  # every record read, the wasted one too
    pool.index.check_reserve()
    assert pool.index.free_reserve() == pool.index.reserve


def test_a_failed_prefetch_read_is_discarded_not_published():
    store = _Store(fail={8 + 3})
    pool = _pool(store)
    pool.segments(0, np.array([0]), prefetch=True)
    pool.prefetch_issue(0, [np.array([3])])
    ((_pos, slots),) = pool.segments(1, np.array([3]), prefetch=True)
    assert _holds(pool, slots[0]) == 11  # served by a demand read, not the failed slot
    st = pool.stats()
    assert st["expert_prefetch_failed"] == 1 and st["expert_prefetch_used"] == 0
    assert st["expert_prefetch_wasted"] == 1
    pool.index.check_reserve()
    assert pool.index.free_reserve() == pool.index.reserve


def test_a_failed_prefetch_read_is_never_charged_to_miss_bytes():
    """A prefetch read is charged once it completes, harvested or not,
    and never if it fails, so `expert_miss_bytes` counts only records the store read."""
    store = _Store(fail={8 + 3, 8 + 6})
    pool = _pool(store, cap=3)
    pool.segments(0, np.array([0]), prefetch=True)
    assert pool.prefetch_issue(0, [np.array([3, 5, 6])]) == 3  # 3 and 6 fail, 5 lands
    pool.segments(1, np.array([3, 4]), prefetch=True)  # harvests failed 3; 5 and 6 go back
    pool.prefetch_quiesce()
    st = pool.stats()
    assert st["expert_prefetch_issued"] == 3 and st["expert_prefetch_used"] == 0
    assert st["expert_prefetch_wasted"] == 3 and st["expert_cache_misses"] == 3
    # read: demand 0, 3 and 4, and prefetch 5; not the failed prefetches of 3 and 6
    assert st["expert_miss_bytes"] == 4 * pool.record_bytes


def test_an_ineligible_call_gives_the_layers_records_back():
    pool = _pool(_Store())
    pool.segments(0, np.array([0]), prefetch=True)
    pool.prefetch_issue(0, [np.array([3])])
    pool.segments(1, np.array([3]), prefetch=False)  # e.g. not a batched-decode call
    pool.prefetch_quiesce()
    st = pool.stats()
    assert st["expert_prefetch_used"] == 0 and st["expert_prefetch_wasted"] == 1


def test_release_joins_in_flight_reads():
    gate = threading.Event()
    store = _Store(gate=gate)
    pool = _pool(store)
    pool.segments(0, np.array([0]), prefetch=True)
    pool.prefetch_issue(0, [np.array([3, 5])])
    (fut,) = [h for _rs, _t, h in list(pool._inflight.items.values())[:1]]
    assert not fut.done()
    threading.Timer(0.3, gate.set).start()
    t0 = time.monotonic()
    pool.release()
    assert fut.done() and time.monotonic() - t0 >= 0.25  # it waited for the read


def test_quiesce_at_a_marker_joins_and_counts_the_defect():
    gate = threading.Event()
    pool = _pool(_Store(gate=gate))
    pool.segments(0, np.array([0]), prefetch=True)
    pool.prefetch_issue(0, [np.array([3])])
    threading.Timer(0.1, gate.set).start()
    assert pool.prefetch_quiesce(at_marker=True) == 1
    assert pool.stats()["expert_prefetch_marker_joins"] == 1
    assert pool.index.free_reserve() == pool.index.reserve


def test_prefetch_stays_off_at_or_below_the_near_minimum_pool():
    # 2 layers x 8 experts = 16 ids: 21.5% is 3.44 slots
    pool = _pool(_Store(), slots=6, cap=1)
    assert pool.prefetch.cap == 1
    small = _pool(_Store(), slots=12, layers=8, experts=8, cap=2)  # 12 of 64 ids: 18.75%
    assert small.prefetch.cap == 0 and small.index.reserve == 0
