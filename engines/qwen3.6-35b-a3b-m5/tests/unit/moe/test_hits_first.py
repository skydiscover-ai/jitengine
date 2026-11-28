"""Hits-first dispatch, the index side: the pool's fill wrapper (`OffloadMoeCache._ready_fill`, the
fill `ResidencyIndex.ensure` is given by `segments_split`) hands the ids already servable to the
hook exactly once, right before a fill that reads something, and makes no index decision of its
own. `ResidencyIndex` itself is unchanged: the hook rides on the `fill` callable it already takes."""

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from jitengine_qwen3_6_35b_a3b_m5.moe import prefetch as pf
from jitengine_qwen3_6_35b_a3b_m5.moe.offload_cache import OffloadMoeCache
from jitengine_qwen3_6_35b_a3b_m5.moe.residency import ResidencyIndex

L, E = 4, 16


class _Pool:
    """What `_ready_fill` uses of the pool: the index, and the timed fill it wraps."""

    def __init__(self, idx, fill):
        self.index = idx
        self._fill_timed = fill


def _wrapped(idx, gids, harvest, on_ready, fill):
    return OffloadMoeCache._ready_fill(_Pool(idx, fill), gids, harvest or None, on_ready)


def _state(idx):
    return (
        idx.slot_for_id.tobytes(),
        idx.id_of_slot.tobytes(),
        idx.use.tobytes(),
        idx.last.tobytes(),
        idx.is_reserve.tobytes(),
        tuple(idx._free),
        tuple(idx._reserve_free),
        (idx.clock, idx.hits, idx.misses, idx.evictions, idx.pf_used, idx.pf_discarded),
    )


def _drive(idx, rng, steps, hook):
    """Batched-decode-like steps with harvests (the pool's order), every call through `hook`."""
    q = pf.InFlight()
    for _ in range(steps):
        for layer in range(L):
            gids = np.unique(rng.integers(0, E, size=int(rng.integers(1, 12))) + layer * E)
            want = set(gids.tolist())
            harvest, back = {}, []
            for g, rs, _ in q.pop_target(layer):
                (harvest.__setitem__(g, rs) if g in want else back.append(rs))
            hook.begin(idx, gids, harvest)
            idx.ensure(gids, hook.fill_for(idx, gids, harvest), harvest=harvest or None)
            hook.end(idx, gids)
            idx.discard(back)
            if layer < L - 1:
                ranked = rng.permutation(E)[: int(rng.integers(0, 8))]
                chosen = q.choose(idx, layer + 1, ranked, 3 - q.per_target.get(layer + 1, 0))
                for g, rs in zip(chosen, idx.issue(layer + 1, chosen).tolist()):
                    q.add(g, rs, layer + 1)
        idx.discard([rs for _g, rs, _h in q.pop_all()])


class _Off:
    """No hook: the plain fill, as `ensure` passes it."""

    def begin(self, idx, gids, harvest):
        pass

    def fill_for(self, idx, gids, harvest):
        return lambda missing, slots: None

    def end(self, idx, gids):
        pass


class _Check:
    """Records what the hook sees through the wrapper and checks it against the call."""

    def __init__(self):
        self.calls = self.split = 0

    def begin(self, idx, gids, harvest):
        cur = idx.slot_for_id[gids]
        self.hits = dict(zip(gids[cur >= 0].tolist(), cur[cur >= 0].tolist()))
        self.harvest = dict(harvest)
        self.demand = int((cur < 0).sum()) - len(harvest)
        self.seen = None
        self.filled = None

    def fill_for(self, idx, gids, harvest):
        return _wrapped(idx, gids, harvest, self.ready, self.fill)

    def ready(self, rg, rs):
        assert self.seen is None, "on_ready called twice"
        assert self.filled is None, "on_ready called after the fill"
        self.seen = dict(zip(rg.tolist(), rs.tolist()))
        self.calls += 1

    def fill(self, missing, slots):
        assert self.seen is not None, "the fill ran before on_ready"
        self.filled = (missing.copy(), slots.copy())
        assert not set(self.seen.values()) & set(slots.tolist()), "a ready slot is filled"

    def end(self, idx, gids):
        if self.demand > 0:
            assert self.seen is not None, "a call with demand reads must call on_ready"
            assert self.seen == {**self.hits, **self.harvest}  # hits, then harvested at their slots
            assert not idx.is_reserve[list(self.seen.values())].any()
            for g, s in self.seen.items():  # a ready id is served from the slot it was handed at
                assert idx.slot_for_id[g] == s
            self.split += bool(self.seen)
        else:
            assert self.seen is None, "no demand read, no hook"


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_hook_changes_no_index_decision_and_sees_exactly_the_ready_ids(seed):
    a = ResidencyIndex(L, E, 24, reserve=6)
    b = ResidencyIndex(L, E, 24, reserve=6)
    _drive(a, np.random.default_rng(seed), 40, _Off())
    chk = _Check()
    _drive(b, np.random.default_rng(seed), 40, chk)
    assert _state(a) == _state(b)
    assert chk.calls > 0 and chk.split > 0
    assert b.pf_used > 0  # harvested ids were among the ready ones


def test_no_misses_and_all_harvested_calls_never_call_the_hook():
    idx = ResidencyIndex(1, E, 12, reserve=2)
    seen = []
    nop = lambda m, s: None  # noqa: E731
    idx.ensure(np.arange(4), nop)
    g = np.arange(4)
    idx.ensure(g, _wrapped(idx, g, None, lambda a, b: seen.append(a), nop))
    assert seen == []  # all hits
    (rs,) = idx.issue(0, [5])
    g, h = np.array([0, 5]), {5: int(rs)}
    idx.ensure(g, _wrapped(idx, g, h, lambda a, b: seen.append(a), nop), harvest=h)
    assert seen == []  # its only miss is harvested: nothing is read


def test_a_failing_hook_rolls_the_call_back_like_a_failed_fill():
    idx = ResidencyIndex(1, E, 8)
    idx.ensure(np.arange(4), lambda m, s: None)

    def boom(g, s):
        raise ValueError("hook")

    g = np.arange(2, 7)
    with pytest.raises(ValueError):
        idx.ensure(g, _wrapped(idx, g, None, boom, lambda m, s: None))
    assert idx.slot_for_id[4:7].tolist() == [-1, -1, -1]  # nothing published
    assert idx.slot_for_id[:4].tolist() == [0, 1, 2, 3]
    idx.ensure(g, lambda m, s: None)  # and the pool still serves
    assert (idx.slot_for_id[2:7] >= 0).all()


def test_a_ready_slot_the_fill_would_write_is_refused():
    idx = ResidencyIndex(1, E, 4)
    idx.ensure(np.arange(4), lambda m, s: None)
    real, hit_slot = idx._reserve, int(idx.slot_for_id[0])

    def overlapping(missing, protected):  # a broken victim choice: evicts this call's hit
        slots, ev = real(missing, protected)
        return np.full_like(slots, hit_slot), ev

    idx._reserve = overlapping
    filled = []
    g = np.array([0, 9])
    with pytest.raises(RuntimeError, match="ready slot"):
        idx.ensure(g, _wrapped(idx, g, None, lambda a, b: None, lambda m, s: filled.append(m)))
    assert filled == []  # refused before any read
