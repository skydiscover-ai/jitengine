"""The expert pool's residency index and its eviction rules. MLX-free.

`ResidencyIndex` is every cache decision the pool makes: which (layer, expert) id holds which slot,
the decayed use counts and clock that pick a victim, the free list, and the hit/miss/eviction
counters. `OffloadMoeCache` owns the Metal arrays and the reads and delegates every decision here,
so `replay` (moe/replay.py) drives the same code with no-op fills and reproduces the engine's slots
exactly from a routing trace (moe/trace.py).

The eviction rule (`EvictionRule`): the victim is the slot with the lowest decayed use count,
then the oldest last use, then the lowest slot. Every call adds 1 to the use count of each id it
serves (a prefill call adds `prefill_weight`, but still moves its last use), and every
`decay_steps / decay_den` steps (that many times `layers` calls, rounded half up) all counts are
multiplied by `decay_factor`. The engine's pool takes its rule from `rule_for(slots, ids)`:
LEGACY_RULE below 21.5% of the ids, else a decay period that grows with the pool and prefill
weight 0.1.

The trace writer, `read_trace`, `replay` and the command line live in moe/trace.py and
moe/replay.py and are re-exported here, so `python -m jitengine_qwen3_6_35b_a3b_m5.moe.residency`
still replays a trace.
"""

from __future__ import annotations

import math
import threading
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from jitengine_qwen3_6_35b_a3b_m5.moe.trace import TraceWriter


@dataclass(frozen=True)
class EvictionRule:
    """The decayed-use rule's parameters (see the module docstring)."""

    decay_steps: int  # decay every decay_steps / decay_den steps: that many times num_layers
    decay_factor: float  # calls, rounded half up (exactly decay_steps * num_layers when den is 1)
    prefill_weight: float  # what a prefill call adds to a use count (every other call adds 1)
    decay_den: int = 1  # policy sized-v2 counts its period in calls, so it may be a fraction

    def decay_calls(self, num_layers: int) -> int:
        """The decay period in calls: round_half_up(num_layers * decay_steps / decay_den)."""
        num, den = int(self.decay_steps) * int(num_layers), int(self.decay_den)
        return max(1, (2 * num + den) // (2 * den))

    def runs_as(self, other: EvictionRule, num_layers: int) -> bool:
        """Whether the two rules make the same decisions in a pool of `num_layers` layers: the
        same period in calls, decay factor and prefill weight (sized-v1 and sized-v2 at 3,285 of
        Qwen3.6's 10,240 ids, for example)."""
        return (
            self.decay_calls(num_layers) == other.decay_calls(num_layers)
            and self.decay_factor == other.decay_factor
            and self.prefill_weight == other.prefill_weight
        )


RULE = EvictionRule(decay_steps=4, decay_factor=0.5, prefill_weight=0.0)  # fixed at every size
LEGACY_RULE = EvictionRule(
    decay_steps=64, decay_factor=0.5, prefill_weight=1.0
)  # the M2 build's rule

# The engine's rule is a function of the pool (`rule_for`), named in the trace header as POLICY.
POLICY = "sized-v2"
LEGACY_BELOW_PERMILLE = 215  # pools under 21.5% of the ids keep LEGACY_RULE
DECAY_FRACTION = 0.08  # otherwise decay every slots / (8% of the ids) steps, at least 4 ...
SIZED_PREFILL_WEIGHT = 0.1  # ... and a prefill use weighs 0.1
MIN_DECAY_STEPS = 4


def rule_for(slots: int, num_ids: int) -> EvictionRule:
    """The eviction rule for a pool of `slots` slots over `num_ids` (layer, expert) ids.

    A small pool cannot hold a decode working set, so recency-weighted counts (LEGACY_RULE) win
    there; a larger one decays faster, in proportion to the pool, and lets a prefill scan add a
    little use so its victims are not plain LRU. The period is the exact fraction
    slots / (0.08 * num_ids) steps, counted in calls (`EvictionRule.decay_calls`), so it grows
    smoothly with the pool rather than in whole steps (policy sized-v1, `rule_for_v1`).
    Integer arithmetic, so the boundaries are exact.
    """
    slots, num_ids = int(slots), int(num_ids)
    if slots * 1000 < num_ids * LEGACY_BELOW_PERMILLE:
        return LEGACY_RULE
    num, den = 25 * slots, 2 * num_ids  # slots / (0.08 * num_ids)
    if num <= MIN_DECAY_STEPS * den:
        return EvictionRule(MIN_DECAY_STEPS, 0.5, SIZED_PREFILL_WEIGHT)
    g = math.gcd(num, den)
    return EvictionRule(num // g, 0.5, SIZED_PREFILL_WEIGHT, den // g)


def rule_for_v1(slots: int, num_ids: int) -> EvictionRule:
    """Policy sized-v1: the period rounded to whole steps. Traces recorded
    under it replay under it."""
    slots, num_ids = int(slots), int(num_ids)
    if slots * 1000 < num_ids * LEGACY_BELOW_PERMILLE:
        return LEGACY_RULE
    # round_half_up(slots / (0.08 * num_ids)) = floor((25 * slots + num_ids) / (2 * num_ids))
    steps = (25 * slots + num_ids) // (2 * num_ids)
    return EvictionRule(max(MIN_DECAY_STEPS, steps), 0.5, SIZED_PREFILL_WEIGHT)


POLICIES = {"sized-v1": rule_for_v1, POLICY: rule_for}


def policy_header(name: str = POLICY) -> dict:
    """The header fields that name a policy (`rule_for` by default) and its constants."""
    return {
        "rule_policy": name,
        "rule_policy_legacy_below": LEGACY_BELOW_PERMILLE / 1000,
        "rule_policy_decay_fraction": DECAY_FRACTION,
        "rule_policy_prefill_weight": SIZED_PREFILL_WEIGHT,
    }


def rule_of_header(header: dict) -> EvictionRule:
    """The rule a trace's first pool was recorded under; a header without `prefill_weight`
    predates it (1.0), one without `decay_den` has a whole-step period."""
    return EvictionRule(
        int(header["decay_tokens"]),
        float(header["decay_factor"]),
        float(header.get("prefill_weight", 1.0)),
        int(header.get("decay_den", 1)),
    )


def policy_of_header(header: dict):
    """The recorded per-pool policy (`rule_for` or `rule_for_v1`), or None: every pool used the
    header's rule."""
    name = header.get("rule_policy")
    if name is None:
        return None
    if name not in POLICIES or {k: header.get(k) for k in policy_header()} != policy_header(name):
        raise ValueError(f"trace recorded under an unknown rule policy {name!r}; cannot replay it")
    return POLICIES[name]


class ResidencyIndex:
    """Which global expert id holds which of `slots` slots, and the rule that evicts one.

    `reserve` (R) of the slots form a reserve region that `slot_for_id` never maps, so no kernel
    can read one: the pool reads prefetched records into them (`issue`), a later call harvests a
    landed one (its slot joins the mapped pool and the slot the rule chose for that id becomes
    reserve instead), and an unused one goes back (`discard`). The region starts as the top R
    slots and is always exactly R slots. R = 0 is the plain pool, unchanged.
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        slots: int,
        lock=None,
        rule: EvictionRule = RULE,
        reserve: int = 0,
    ):
        self.rule = rule
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.num_ids = self.num_layers * self.num_experts
        self.slots = int(slots)
        self.reserve = int(reserve)
        if not 0 <= self.reserve < self.slots:
            raise ValueError(f"reserve of {self.reserve} slots does not fit a pool of {self.slots}")
        self.mapped = self.slots - self.reserve  # slots an id can hold
        self._lock = lock if lock is not None else threading.Lock()
        self.slot_for_id = np.full(self.num_ids, -1, dtype=np.int32)
        self.id_of_slot = np.full(self.slots, -1, dtype=np.int64)
        self.use = np.zeros(self.slots, dtype=np.float32)  # decayed use count
        self.last = np.zeros(self.slots, dtype=np.int64)  # clock of last use
        self._free = list(range(self.mapped - 1, -1, -1))
        self.is_reserve = np.zeros(self.slots, dtype=bool)
        self.is_reserve[self.mapped :] = True
        # reserve slots no read targets; pops the lowest first, as `_free` does
        self._reserve_free = list(range(self.slots - 1, self.mapped - 1, -1))
        self.clock = 0
        self._decay_every = rule.decay_calls(self.num_layers)
        self._table_writes = 0  # monotone version of slot_for_id (device table staleness)
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.calls = 0
        # prefetch: records read into reserve slots, those a call requested (each also a miss),
        # and those given back unused
        self.pf_issued = 0
        self.pf_used = 0
        self.pf_discarded = 0
        self.trace: TraceWriter | None = None

    def resident(self) -> int:
        return int((self.slot_for_id >= 0).sum())

    def all_resident(self, gids: np.ndarray) -> bool:
        return bool((self.slot_for_id[gids] >= 0).all())

    def _decay(self) -> None:
        self.use *= self.rule.decay_factor

    def _reserve(self, missing: np.ndarray, protected: np.ndarray) -> tuple[np.ndarray, int]:
        """Choose a slot for every id in `missing`: empty -> min decayed use -> oldest use.

        Reserves only: victims lose their index entry, but the incoming ids stay unpublished
        (`id_of_slot` = -1) until `_publish`, so a failed fetch leaves empty slots. Returns the
        slots and how many resident ids were evicted.
        """
        take: list[int] = []
        evicted = 0
        while self._free and len(take) < missing.size:
            take.append(self._free.pop())
        if take:
            protected[np.asarray(take, dtype=np.int64)] = True  # never also pick them as victims
        k = missing.size - len(take)
        if k > 0:
            cand = np.flatnonzero(~protected)
            if cand.size < k:
                self._free.extend(reversed(take))  # back on the free list, in pop order
                raise RuntimeError(
                    f"expert pool cannot hold this step: needs {missing.size} more of "
                    f"{self.slots} slots with {int(protected.sum())} in use"
                )
            victims = select_victims(self.use, self.last, cand, k)
            for v in victims:
                gid = self.id_of_slot[v]
                if gid >= 0:
                    self.slot_for_id[gid] = -1
                    evicted += 1
            self._table_writes += 1
            take.extend(int(v) for v in victims)
        slots = np.asarray(take, dtype=np.int64)
        self.id_of_slot[slots] = -1  # owned by the in-flight fetch, resident for nobody
        self.use[slots] = 0.0
        return slots, evicted

    def _publish(self, gids: np.ndarray, slots: np.ndarray) -> None:
        """Make `gids` resident in `slots`; call only after the fill has returned."""
        self.id_of_slot[slots] = gids
        self.slot_for_id[gids] = slots.astype(np.int32)
        self._table_writes += 1

    def _rollback(self, slots: np.ndarray) -> None:
        """After a failed fetch, return the never-published slots to the free list, empty."""
        self.id_of_slot[slots] = -1
        self.use[slots] = 0.0
        self._free.extend(int(s) for s in slots)

    def ensure(  # noqa: PLR0915
        self,
        gids: np.ndarray,
        fill,
        counts: np.ndarray | None = None,
        prefill: bool = False,
        harvest: dict | None = None,
    ):
        """Make every id in `gids` (unique, global ids) resident, reading misses with
        `fill(missing, slots)`. Returns (slots [int64], hits, misses, evictions) of this call.

        `counts` (the pairs each id serves) is recorded in the trace only. `prefill`: the call
        belongs to a prefill step, so its uses weigh `rule.prefill_weight`.

        `harvest` {gid: reserve slot}: requested, non-resident ids whose prefetched record has
        landed in that reserve slot. Each is still a miss (counted, use updated as one), but it is
        served from its reserve slot with no read, and the slot the rule chose for it becomes
        reserve.
        """
        self.calls += 1
        self.clock += 1
        if self.clock % self._decay_every == 0:
            self._decay()
        if self.trace is not None and harvest:
            self.trace.harvest(self.clock, harvest)
        cur = self.slot_for_id[gids]
        hit = cur >= 0
        n_hit = int(hit.sum())
        missing = gids[~hit]
        protected = self.is_reserve.copy()
        protected[cur[hit]] = True
        evicted = 0
        n_used = 0
        if missing.size:
            try:
                slots, evicted = self._reserve(missing, protected)
                with self._lock:
                    self.evictions += evicted
                protected[slots] = True
                demand = None
                if harvest:
                    demand = np.ones(missing.size, dtype=bool)
                    for i, g in enumerate(missing.tolist()):
                        rs = harvest.get(g)
                        if rs is not None:
                            slots[i] = self._swap_in(int(rs), int(slots[i]))
                            demand[i] = False
                    n_used = int(missing.size - demand.sum())
                    if n_used != len(harvest):
                        raise RuntimeError(
                            "prefetch harvest names ids this call does not miss: "
                            f"{sorted(set(harvest) - set(missing.tolist()))}"
                        )
                try:
                    if demand is None:
                        fill(missing, slots)
                    elif demand.any():
                        fill(missing[demand], slots[demand])
                except BaseException:
                    # Publish nothing: no id may be served from a slot whose fill did not complete.
                    # The harvested records go back with the slots: wasted, not used.
                    self._rollback(slots)
                    with self._lock:
                        self.pf_discarded += n_used
                    raise
            except BaseException:
                if self.trace is not None:
                    self.trace.call(self.clock, gids, counts, False, 0)
                raise
            self._publish(missing, slots)
        elif harvest:
            raise RuntimeError("prefetch harvest on a call with no misses")
        with self._lock:
            self.hits += n_hit
            self.misses += int(missing.size)
            self.pf_used += n_used
        out = self.slot_for_id[gids]
        self.use[out] += self.rule.prefill_weight if prefill else 1.0
        self.last[out] = self.clock
        out = out.astype(np.int64)
        if self.trace is not None:
            self.trace.call(self.clock, gids, counts, True, slots_crc(out))
        return out, n_hit, int(missing.size), evicted

    # ------------------------------------------------------------------ the reserve region
    def free_reserve(self) -> int:
        """Reserve slots no read targets, ready for `issue`."""
        return len(self._reserve_free)

    def issue(self, target: int, gids) -> np.ndarray:
        """Take a free reserve slot for each of `gids`, records of layer `target` about to be
        prefetched; returns the slots. Nothing is evicted and no id is mapped."""
        n = len(gids)
        if n > len(self._reserve_free):
            raise RuntimeError(f"prefetch of {n} records with {len(self._reserve_free)} free")
        rs = np.asarray([self._reserve_free.pop() for _ in range(n)], dtype=np.int64)
        with self._lock:
            self.pf_issued += n
        if self.trace is not None:
            self.trace.issue(self.clock, int(target), np.asarray(gids, dtype=np.int64), rs)
        return rs

    def discard(self, rslots) -> None:
        """Give reserve slots back after their reads ended unused (or failed). Call only once no
        read can still write them."""
        rs = [int(r) for r in rslots]
        if not rs:
            return
        held = set(self._reserve_free)
        for r in rs:
            if not self.is_reserve[r] or self.id_of_slot[r] >= 0 or r in held:
                raise RuntimeError(f"discard of slot {r}, which is not a held reserve slot")
            held.add(r)
        self._reserve_free.extend(rs)
        with self._lock:
            self.pf_discarded += len(rs)
        if self.trace is not None:
            self.trace.discard(rs)

    def _swap_in(self, rs: int, v: int) -> int:
        """Reserve slot `rs` (a landed record) joins the mapped pool; `v`, the unmapped slot the
        rule chose, becomes free reserve. Returns `rs`."""
        if not self.is_reserve[rs] or self.id_of_slot[rs] >= 0:
            raise RuntimeError(f"harvest from slot {rs}, which is not an unmapped reserve slot")
        if self.is_reserve[v] or self.id_of_slot[v] >= 0:
            raise RuntimeError(f"harvest victim {v} is reserve or still mapped")
        self.is_reserve[v] = True
        self._reserve_free.append(v)
        self.is_reserve[rs] = False
        self.use[rs] = 0.0
        return rs

    def check_reserve(self) -> None:
        """Raise unless the reserve region is exactly R slots, none of them mapped."""
        if int(self.is_reserve.sum()) != self.reserve:
            raise RuntimeError(
                f"reserve region has {int(self.is_reserve.sum())} of {self.reserve} slots"
            )
        if self.reserve and (self.id_of_slot[self.is_reserve] >= 0).any():
            raise RuntimeError("a reserve slot is mapped")
        mapped = self.slot_for_id[self.slot_for_id >= 0]
        if self.reserve and self.is_reserve[mapped].any():
            raise RuntimeError("an id maps to a reserve slot")

    def end_seed(self) -> None:
        """The warm-start seed is a load-time fill, not traffic: forget its uses, hits and misses."""
        with self._lock:
            self.hits = 0
            self.misses = 0
        self.use[:] = 0.0
        if self.trace is not None:
            self.trace.end_seed()


def select_victims(use: np.ndarray, last: np.ndarray, cand: np.ndarray, k: int) -> np.ndarray:
    """The `k` candidates (ascending slots) with the least (use, last, slot), in that order.

    Exactly `cand[np.lexsort((last[cand], use[cand]))[:k]]` (lexsort is stable and `cand`
    ascends, so slot breaks the last ties), without sorting every candidate: partition `use` at
    its k-th value t, keep all below t, then pick among the ties at t by `last` the same way.
    """
    n = cand.size
    if k >= n:
        chosen = cand
    else:
        u = use[cand]
        t = np.partition(u, k - 1)[k - 1]
        below = cand[u < t]
        tie = cand[u == t]  # ascending slots
        need = k - below.size
        if need < tie.size:
            lt = last[tie]
            s = np.partition(lt, need - 1)[need - 1]
            older = tie[lt < s]
            same = tie[lt == s]  # ascending slots: the stable order
            tie = np.concatenate((older, same[: need - older.size]))
        chosen = np.concatenate((below, tie))
    return chosen[np.lexsort((chosen, last[chosen], use[chosen]))]


def slots_crc(slots: np.ndarray) -> int:
    return zlib.crc32(np.ascontiguousarray(slots, dtype="<i4").tobytes())


# The trace writer and the replay moved to moe/trace.py and moe/replay.py; their old names here
# resolve lazily (both modules import this one, so an eager import would be circular).
_MOVED = {
    **dict.fromkeys(
        ("BACKLOG_BYTES", "FLUSH_BYTES", "KINDS", "MAGIC", "VERSION", "TraceWriter", "read_trace"),
        "trace",
    ),
    **dict.fromkeys(
        ("RULES", "_FailedFill", "_failing_fill", "_noop_fill", "main", "replay"), "replay"
    ),
}


def __getattr__(name: str):
    mod = _MOVED.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"jitengine_qwen3_6_35b_a3b_m5.moe.{mod}"), name)


if __name__ == "__main__":
    from jitengine_qwen3_6_35b_a3b_m5.moe.replay import main

    raise SystemExit(main())
