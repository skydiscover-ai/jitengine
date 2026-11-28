"""Cross-layer expert prefetch (C4): its configuration, the ranking of predicted experts, the
book of reads in flight, and the pool's prefetch steps (`PoolPrefetch`). MLX-free, so an offline
simulation drives the engine's own code.

At batched decode, layer L's MoE block also runs layer L+1's router on layer L's MoE input, in
the same evaluation as its own router: no extra host sync. Each row's top-k experts (that
router's own top-k) are summed by gate probability over the rows; the first `horizon` of that ranking
are the candidates. Right after layer L's demand fill, the pool reads up to `cap` of the
candidates that are neither resident nor in flight into reserve slots (moe/residency.py), on the
store's prefetch workers, while the GPU runs layer L. Layer L+1's call harvests the ones it
requests (each still a miss, served with no demand read) and gives the rest back (policy
`pubreq`, the only one). Off (cap 0) the engine computes no extra router and holds no reserve.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

logger = logging.getLogger(__name__)

POLICIES = ("pubreq",)
LEGACY_BELOW_PERMILLE = 215  # as moe/residency.py: pools under 21.5% of the ids never prefetch


@dataclass(frozen=True)
class PrefetchConfig:
    """What to prefetch; `cap` 0 is off."""

    cap: int = 0  # records of layer L+1 in flight per target layer
    policy: str = "pubreq"  # what a harvest does with landed records its call did not request
    horizon: int = 32  # candidates come from the first `horizon` ranked ids

    def __post_init__(self):
        for name in ("cap", "horizon"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"prefetch {name} must be a non-negative integer, got {v!r}")
        if self.horizon < 1:
            raise ValueError("prefetch horizon must be at least 1")
        if self.policy not in POLICIES:
            raise ValueError(f"prefetch policy must be one of {POLICIES}, got {self.policy!r}")

    @property
    def reserve(self) -> int:
        """Reserve slots: every item in flight plus 3 for reads still draining after a discard."""
        return self.cap + 3 if self.cap else 0

    @property
    def horizons(self) -> int:
        """How many layers ahead are predicted: 0 (off) or 1."""
        return 1 if self.cap else 0

    def describe(self) -> dict:
        return {**asdict(self), "reserve": self.reserve}


OFF = PrefetchConfig()


def allowed(slots: int, num_ids: int) -> bool:
    """Whether a pool of `slots` slots may prefetch: not at or near the minimum pool."""
    return int(slots) * 1000 >= int(num_ids) * LEGACY_BELOW_PERMILLE


def rank(ids: np.ndarray, probs: np.ndarray, num_experts: int, horizon: int) -> np.ndarray:
    """Local expert ids by gate probability summed over the rows that selected them, highest
    first (ties: lower id first), the first `horizon` of them. `ids`, `probs`: [rows, k]."""
    s = np.zeros(int(num_experts), dtype=np.float64)
    np.add.at(s, np.asarray(ids).reshape(-1).astype(np.int64), np.asarray(probs).reshape(-1))
    nz = np.flatnonzero(s)
    return nz[np.argsort(-s[nz], kind="stable")][: int(horizon)]


class InFlight:
    """Prefetched records not yet harvested or given back: gid -> (reserve slot, target, handle).

    Model thread only. `handle` is the read's future in the engine (None offline).
    """

    def __init__(self):
        self.items: dict[int, tuple[int, int, object]] = {}
        self.per_target: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.items)

    def choose(self, index, target: int, ranked: np.ndarray, n: int) -> list[int]:
        """Up to `n` global ids of layer `target`, in `ranked` order (local ids), that are neither
        resident nor in flight, and no more than the index's free reserve slots."""
        n = min(int(n), index.free_reserve())
        if n <= 0 or ranked.size == 0:
            return []
        gl = np.asarray(ranked, dtype=np.int64) + int(target) * index.num_experts
        gl = gl[index.slot_for_id[gl] < 0]
        got: list[int] = []
        for g in gl.tolist():
            if len(got) >= n:
                break
            if g not in self.items:
                got.append(g)
        return got

    def add(self, gid: int, rslot: int, target: int, handle=None) -> None:
        self.items[int(gid)] = (int(rslot), int(target), handle)
        self.per_target[int(target)] = self.per_target.get(int(target), 0) + 1

    def pop_target(self, target: int) -> list[tuple[int, int, object]]:
        """Remove and return layer `target`'s items as (gid, slot, handle), in issue order."""
        if not self.per_target.get(int(target)):
            return []
        out = [(g, rs, h) for g, (rs, t, h) in self.items.items() if t == int(target)]
        for g, _, _ in out:
            del self.items[g]
        self.per_target[int(target)] = 0
        return out

    def pop_all(self) -> list[tuple[int, int, object]]:
        out = [(g, rs, h) for g, (rs, _t, h) in self.items.items()]
        self.items.clear()
        self.per_target.clear()
        return out


def read_ok(fut) -> bool:
    """Whether an ended prefetch read completed without an exception."""
    return not fut.cancelled() and fut.exception() is None


class PoolPrefetch:
    """The expert pool's batched-decode prefetch steps (`OffloadMoeCache` inherits them): issue
    predicted reads into free reserve slots after a layer's demand fill, harvest the landed ones
    the next layer's call requests, and give the rest back once their reads end. Reached only
    when prefetch is on; the pool's attributes they use (`index`, `prefetch`, `store`, `fields`,
    `_inflight`, `_draining`, `_lock`, the counters) are set in `OffloadMoeCache.__init__`.

    A prefetch read is charged to `miss_bytes` once, when it is seen to have completed without an
    exception (harvested, given back or joined), as the store counts it; a failed read is not.
    """

    def _harvest(self, layer: int, gids: np.ndarray, eligible: bool):
        """Split `layer`'s in-flight records: ({gid: slot} to harvest, [(slot, future)] to give
        back after the call). Joins the reads it harvests."""
        items = self._inflight.pop_target(layer)
        if not eligible:
            return None, [(rs, fut) for _g, rs, fut in items]
        want = set(gids.tolist())
        harvest: dict = {}
        back: list = []
        t0 = perf_counter()
        for g, rs, fut in items:
            if g not in want:
                back.append((rs, fut))
            elif self._landed(fut, g):
                harvest[g] = rs
            else:
                back.append((rs, None))  # failed: given back, never published; a demand read
        self._charge_wait(perf_counter() - t0)
        return harvest, back

    def _landed(self, fut, gid: int) -> bool:
        """Wait for a prefetch read; False (logged) if it failed."""
        try:
            fut.result()
        except BaseException as exc:  # noqa: BLE001  a failed prefetch never fails a request
            with self._lock:
                self.prefetch_failed += 1
            logger.warning(f"[pool] prefetch of expert record {gid} failed, discarded: {exc!r}")
            return False
        self._charge_reads(1)
        return True

    def _charge_reads(self, n: int) -> None:
        if n:
            with self._lock:
                self.miss_bytes += n * self.record_bytes

    def _charge_wait(self, dt: float) -> None:
        if dt <= 0:
            return
        with self._lock:
            self.prefetch_wait_s += dt
        if self.timing is not None:
            self.timing.fetch_wait_s += dt

    def _give_back(self, rs: int, fut) -> None:
        """Return a reserve slot now if its read has ended, else once it does (`_reap`)."""
        if fut is None or fut.done():
            if fut is not None:
                self._charge_reads(read_ok(fut))
            self.index.discard([rs])
        else:
            self._draining.append((rs, fut))

    def _reap(self) -> None:
        if self._draining:
            keep = []
            for rs, fut in self._draining:
                if fut.done():
                    self._charge_reads(read_ok(fut))
                    self.index.discard([rs])
                else:
                    keep.append((rs, fut))
            self._draining = keep

    def prefetch_issue(self, layer: int, ranked: list) -> int:
        """After layer `layer`'s demand fill: read predicted records of layer + 1 (`ranked[0]`,
        local ids, best first) into free reserve slots, up to `cap` in flight for that layer.
        Evicts nothing. Returns reads issued."""
        self._reap()
        target = layer + 1
        if not ranked or target >= self.num_layers:
            return 0
        n = self.prefetch.cap - self._inflight.per_target.get(target, 0)
        gids = self._inflight.choose(self.index, target, ranked[0], n)
        if not gids:
            return 0
        issued = 0
        for g, rs in zip(gids, self.index.issue(target, gids).tolist()):
            bufs = [f.host[rs] for f in self.fields]
            try:
                fut = self.store.submit_prefetch(g, bufs, self.store.read_into)
            except BaseException as exc:  # noqa: BLE001  e.g. a store already closed
                logger.warning(f"[pool] prefetch of expert record {g} not queued: {exc!r}")
                with self._lock:
                    self.prefetch_failed += 1
                self.index.discard([rs])
                continue
            self._inflight.add(g, rs, target, fut)
            issued += 1
        return issued
