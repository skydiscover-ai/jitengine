"""Resident expert pool: `slots` expert records in unified memory, filled from the pack on demand.

Each expert tensor is a `[slots, ...]` array that `mx.gather_qmm` indexes by slot id. A slot is
written in exactly two ways, each safe for its own reason:
  - a demand fill, inside `ensure()` on the model thread after a host sync on the layer's router
    indices (one in-order GPU stream), so no queued kernel can still be reading it. The one
    exception is a hits-first call (`segments_split`, batched decode with direct landing only):
    its own first wave may run during the fill, and it reads only this call's hits (protected
    from the fill's victims) and its harvested records (landed, no longer reserve once swapped
    in), never a slot the fill writes, which the fill wrapper checks;
  - a prefetch (moe/prefetch.py), into a reserve slot, which no `slot_for_id` entry maps, so no
    kernel can read it at all while the read runs.
A slot changes between the two roles only inside `ensure()`, after that host sync: a harvested
reserve slot is published only once its read has landed, and the victim that becomes reserve in
its place can no longer be read by any queued kernel (a victim is never a hit of this call, so
never in its first wave). Every prefetch read ends (joined) before the
step's bracket closes, before `release()` drops the buffers, and before a step marker.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import wait as wait_futures
from time import perf_counter

import mlx.core as mx
import numpy as np

from jitengine_qwen3_6_35b_a3b_m5.linear import QLinear
from jitengine_qwen3_6_35b_a3b_m5.moe import prefetch as pf
from jitengine_qwen3_6_35b_a3b_m5.moe.residency import ResidencyIndex, rule_for

logger = logging.getLogger(__name__)

# Fallback only; the engine passes the device's own `max_buffer_length`.
MAX_BUFFER_BYTES = int(13.3 * 2**30)
FILL_ATTEMPTS = 2  # one bounded retry of a faulting record read

_MX_DTYPE = {"U32": mx.uint32, "BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}
_NP_STORAGE = {"U32": np.uint32, "BF16": np.uint16, "F16": np.uint16, "F32": np.float32}
_MX_STORAGE = {"U32": mx.uint32, "BF16": mx.uint16, "F16": mx.uint16, "F32": mx.float32}


def _writable_host_view(a: mx.array) -> np.ndarray | None:
    """A numpy array aliasing `a`'s unified-memory buffer, or None if that cannot be had."""
    mx.eval(a)
    v = None
    for get in (lambda: np.from_dlpack(a), lambda: np.array(a, copy=False)):
        try:
            v = get()
            break
        except Exception:  # noqa: BLE001  - dtype or protocol unsupported on this MLX
            continue
    if v is None:
        return None
    if v.flags.writeable:
        return v
    try:  # a read-only export still gives the buffer's address
        addr, _ro = v.__array_interface__["data"]
        ctype = np.ctypeslib.as_ctypes_type(v.dtype)
        buf = (ctype * v.size).from_address(addr)
        w = np.frombuffer(buf, dtype=v.dtype).reshape(v.shape)
        return w if w.flags.writeable else None
    except Exception:  # noqa: BLE001
        return None


class _Field:
    """One of the nine expert tensors, as a `[slots, ...]` pool array."""

    __slots__ = ("name", "dtype", "shape", "nbytes", "offset", "store", "tensor", "host")

    def __init__(self, spec: dict, slots: int):
        self.name = spec["name"]
        self.dtype = spec["dtype"]
        self.shape = tuple(int(d) for d in spec["shape"])
        self.nbytes = int(spec["bytes"])
        self.offset = int(spec["offset"])
        if self.dtype not in _MX_DTYPE:
            raise ValueError(f"unsupported expert dtype {self.dtype} for {self.name}")
        self.store = mx.zeros((slots, *self.shape), dtype=_MX_STORAGE[self.dtype])
        mx.eval(self.store)
        self.tensor = (
            self.store
            if _MX_STORAGE[self.dtype] is _MX_DTYPE[self.dtype]
            else self.store.view(_MX_DTYPE[self.dtype])
        )
        mx.eval(self.tensor)
        self.host: np.ndarray | None = None


class OffloadMoeCache(pf.PoolPrefetch):
    """`slots` expert records over one global (layer, expert) id space.

    Every residency decision (slot table, use counts, victim choice, hit/miss/eviction counts) is
    `self.index`'s (moe/residency.py, MLX-free, replayable offline); this class owns the Metal
    arrays and the reads. The batched-decode prefetch steps (issue, harvest, give back) are
    `pf.PoolPrefetch`'s (moe/prefetch.py). `timing` (a server.step_clock.StepClock, set by the engine) is charged the
    read time and the lookups of each call.
    """

    def __init__(
        self,
        store,
        num_layers: int,
        num_experts: int,
        slots: int,
        fields: list[dict],
        group_size: int,
        max_buffer_bytes: int | None = None,
        prefetch: pf.PrefetchConfig | None = None,
        min_mapped: int = 1,
    ):
        self.store = store
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.num_ids = self.num_layers * self.num_experts
        self.slots = int(slots)
        self.record_bytes = sum(int(f["bytes"]) for f in fields)
        self._lock = threading.Lock()

        if self.slots <= 0:
            raise ValueError("expert pool needs at least one slot")
        limit = int(max_buffer_bytes or MAX_BUFFER_BYTES)
        # checked before allocating: an oversized Metal buffer is a fault, not an error
        biggest = max(self.slots * int(f["bytes"]) for f in fields)
        if biggest > limit:
            raise ValueError(
                f"pool array of {biggest / 2**30:.1f} GiB exceeds MLX's "
                f"{limit / 2**30:.1f} GiB max_buffer_length; reduce slots"
            )
        self.fields = [_Field(f, self.slots) for f in fields]
        self.max_array_bytes = biggest
        self.landing = self._landing()

        # Prefetch only lands straight into slots (no staging), above the near-minimum pools, on
        # a store with prefetch workers, and only when the mapped region its reserve leaves still
        # holds `min_mapped` slots (the engine passes the plan's minimum pool, L x K: one decode
        # step's experts); otherwise it is off and the pool is the plain one.
        want = prefetch or pf.OFF
        self.prefetch_requested = want
        on = (
            want.cap > 0
            and self.landing == "direct"
            and pf.allowed(self.slots, self.num_ids)
            and self.slots - want.reserve >= max(1, int(min_mapped))
            and callable(getattr(store, "submit_prefetch", None))
        )
        self.prefetch = want if on else pf.OFF
        self.index = ResidencyIndex(
            self.num_layers,
            self.num_experts,
            self.slots,
            lock=self._lock,
            rule=rule_for(self.slots, self.num_ids),  # a resize builds a new pool: chosen again
            reserve=self.prefetch.reserve,
        )
        self.timing = None
        self._inflight = pf.InFlight()  # issued, not yet harvested or given back
        self._draining: list = []  # (reserve slot, future): given back once the read ends
        self.prefetch_failed = 0
        self.prefetch_wait_s = 0.0
        self.prefetch_marker_joins = 0

        # Every record read from the SSD, wasted prefetches included: (misses - prefetch used +
        # prefetch reads that completed) x record_bytes, so it equals the store's bytes_requested.
        # A retried read is not counted again (`retry_bytes`); with prefetch off it is misses x
        # record_bytes.
        self.miss_bytes = 0
        self.fetch_seconds = 0.0
        self.read_retries = 0
        self.retry_bytes = 0
        self.seed_records = 0
        self.seed_bytes = 0
        self.wave_calls = 0
        self.split_calls = 0  # hits-first calls: a first wave dispatched under the fill
        self.wave1_pairs = 0  # (token, expert) pairs those first waves computed

        gs = int(group_size)
        by = {f.name: f for f in self.fields}
        self.gate_proj = QLinear(
            by["gate_proj.weight"].tensor,
            by["gate_proj.scales"].tensor,
            by["gate_proj.biases"].tensor,
            gs,
        )
        self.up_proj = QLinear(
            by["up_proj.weight"].tensor,
            by["up_proj.scales"].tensor,
            by["up_proj.biases"].tensor,
            gs,
        )
        self.down_proj = QLinear(
            by["down_proj.weight"].tensor,
            by["down_proj.scales"].tensor,
            by["down_proj.biases"].tensor,
            gs,
        )
        logger.info(
            f"[pool] {self.slots} slots x {self.record_bytes} B = "
            f"{self.slots * self.record_bytes / 2**30:.2f} GiB in {len(self.fields)} arrays "
            f"(largest {biggest / 2**30:.2f} GiB), landing={self.landing}"
            + (
                f", prefetch {self.prefetch.describe()}"
                if self.prefetch.cap
                else (f", prefetch off ({want.describe()} not allowed here)" if want.cap else "")
            )
        )

    # ------------------------------------------------------------------ landing path
    def _landing(self) -> str:
        """Prefer zero-copy `preadv` into the pool arrays; prove it with a sentinel or fall back."""
        views = [_writable_host_view(f.store) for f in self.fields]
        if any(v is None for v in views):
            return "scatter"
        for f, v in zip(self.fields, views):
            f.host = v
        # A host write must show through to the tensor the GPU reads, including a bf16 `view()`.
        for f in self.fields:
            flat = f.host.reshape(f.host.shape[0], -1)
            old = int(flat[0, 0])
            flat[0, 0] = 7 if f.tensor is f.store else 0x4000  # bf16 2.0
            want = 7.0 if f.tensor is f.store else 2.0
            seen = float(mx.sum(f.tensor[0].reshape(-1)[:1]).item())
            flat[0, 0] = old
            if seen != want:
                for g in self.fields:
                    g.host = None
                return "scatter"
        return "direct"

    # ------------------------------------------------------------------ residency
    def resident(self) -> int:
        return self.index.resident()

    # the index's state, read through the pool as before the split
    slot_for_id = property(lambda self: self.index.slot_for_id)
    id_of_slot = property(lambda self: self.index.id_of_slot)
    use = property(lambda self: self.index.use)
    last = property(lambda self: self.index.last)
    clock = property(lambda self: self.index.clock)
    calls = property(lambda self: self.index.calls)
    hits = property(lambda self: self.index.hits)
    misses = property(lambda self: self.index.misses)
    evictions = property(lambda self: self.index.evictions)

    def attach_trace(self, writer) -> None:
        """Record every lookup of this pool, from its seed on, to a routing trace (or stop: None)."""
        if writer is not None:
            writer.open_pool(
                self.slots,
                self.num_layers,
                self.num_experts,
                self.record_bytes,
                self.index.rule,
                policy=True,
                reserve=self.index.reserve,
                prefetch=self.prefetch.describe() if self.prefetch.cap else None,
            )
        self.index.trace = writer

    def capacity_fraction(self) -> float:
        return self.slots / float(self.num_ids)

    @property
    def wave_capacity(self) -> int:
        """Distinct experts one gather may reference: the whole mapped pool (not the reserve)."""
        return self.index.mapped

    # ------------------------------------------------------------------ the fetch
    def _fill(self, gids: np.ndarray, slots: np.ndarray) -> None:
        """Read records `gids` into the reserved `slots`, retrying a failed read once.

        The slots stay unpublished until `ensure` publishes them after this returns, so a
        half-written slot is never served and a retry cannot disturb a reachable slot.
        """
        last: BaseException | None = None
        for attempt in range(FILL_ATTEMPTS):
            if attempt:
                with self._lock:
                    self.read_retries += 1
                    self.retry_bytes += len(gids) * self.record_bytes
                logger.warning(f"[pool] retrying {len(gids)} expert record(s) after {last!r}")
            try:
                self._fill_once(gids, slots)
                return
            except OSError as exc:  # transient device / short-read faults only
                last = exc
        raise last

    def _fill_once(self, gids: np.ndarray, slots: np.ndarray) -> None:
        """One attempt: nine destinations per record, one `preadv` each (or the scatter fallback)."""
        if self.landing == "direct":
            jobs = [(int(g), [f.host[int(s)] for f in self.fields]) for g, s in zip(gids, slots)]
            self.fetch_seconds += self.store.read_many(jobs)
            return
        n = len(gids)
        staging = np.empty((n, self.record_bytes), dtype=np.uint8)
        jobs = [(int(g), [staging[i]]) for i, g in enumerate(gids)]
        self.fetch_seconds += self.store.read_many(jobs)
        idx = mx.array(np.asarray(slots, dtype=np.int32))
        for f in self.fields:
            raw = np.ascontiguousarray(staging[:, f.offset : f.offset + f.nbytes])
            vals = mx.array(raw.view(_NP_STORAGE[f.dtype]).reshape(n, *f.shape))
            if f.tensor is not f.store:
                vals = vals.view(_MX_DTYPE[f.dtype])
            f.tensor[idx] = vals
            mx.eval(f.tensor)

    def _fill_timed(self, gids: np.ndarray, slots: np.ndarray) -> None:
        """`_fill`, charging its wall time to the open step's fetch wait."""
        timing = self.timing
        if timing is None:
            self._fill(gids, slots)
            return
        t0 = perf_counter()
        try:
            self._fill(gids, slots)
        finally:
            timing.fetch_wait_s += perf_counter() - t0

    def ensure(
        self,
        gids: np.ndarray,
        counts: np.ndarray | None = None,
        layer: int = -1,
        prefetch: bool = False,
    ) -> np.ndarray:
        """Make every id in `gids` (unique, global ids) resident; returns their slots.

        Model thread only; the lock just keeps `stats()` from reading half-updated counters.
        `counts` (pairs per id) goes to the routing trace only. A lookup inside a prefill step (the
        step clock's last step marker, the one the routing trace records) weighs as prefill; the
        seed runs before `timing` is set, so it never does. `layer`'s prefetched records are
        harvested when `prefetch` (the call is a single-wave batched-decode call), else given
        back.
        """
        timing = self.timing
        prefill = timing is not None and timing.step_kind == "prefill"
        harvest = None
        back: list = []
        if self._inflight.per_target.get(layer):
            harvest, back = self._harvest(layer, gids, prefetch)
        try:
            out, n_hit, n_miss, n_evict = self.index.ensure(
                gids, self._fill_timed, counts, prefill, harvest or None
            )
        except BaseException:
            # whatever never left the reserve goes back (a failed fill already freed the rest)
            back += [(rs, None) for rs in (harvest or {}).values() if self.index.is_reserve[rs]]
            raise
        finally:
            for rs, fut in back:
                self._give_back(rs, fut)
        n_used = len(harvest) if harvest else 0
        with self._lock:
            self.miss_bytes += (n_miss - n_used) * self.record_bytes
        if timing is not None:
            timing.note_lookups(n_hit, n_miss, n_evict)
        return out

    # ------------------------------------------------------------------ prefetch (moe/prefetch.py)
    def prefetch_wants(self, x) -> bool:
        """Whether this MoE call predicts and prefetches: on, batched decode, [B > 1, 1, D] rows."""
        if not self.prefetch.cap:
            return False
        t = self.timing
        return (
            t is not None
            and t.step_kind == "decode_batched"
            and x.ndim == 3
            and x.shape[0] > 1
            and x.shape[1] == 1
        )

    def split_wants(self, x) -> bool:
        """Whether this MoE call may dispatch its ready pairs before the fill (hits-first): batched
        decode, [B > 1, 1, D] rows, records landing straight into the slots."""
        t = self.timing
        return (
            self.landing == "direct"
            and t is not None
            and t.step_kind == "decode_batched"
            and x.ndim == 3
            and x.shape[0] > 1
            and x.shape[1] == 1
        )

    def note_split(self, pairs: int) -> None:
        with self._lock:
            self.split_calls += 1
            self.wave1_pairs += int(pairs)

    def prefetch_quiesce(self, at_marker: bool = False) -> int:
        """Join every prefetch read still running and give its slot back; returns how many.

        The step's bracket end calls it (the step-end join, charged to fetch_wait). At a step
        marker nothing may be in flight: anything found there is joined, counted in
        `expert_prefetch_marker_joins` and logged as the defect it is.
        """
        items = self._inflight.pop_all()
        drained, self._draining = self._draining, []
        n = len(items) + len(drained)
        if not n:
            return 0
        futs = [fut for _g, _rs, fut in items if fut is not None]
        futs += [fut for _rs, fut in drained]
        t0 = perf_counter()
        wait_futures(futs)
        self._charge_wait(perf_counter() - t0)
        self._charge_reads(sum(pf.read_ok(f) for f in futs))
        self.index.discard([rs for _g, rs, _f in items] + [rs for rs, _f in drained])
        if at_marker:
            with self._lock:
                self.prefetch_marker_joins += n
            logger.error(f"[pool] {n} prefetch read(s) still in flight at a step marker; joined")
        return n

    # ------------------------------------------------------------------ the MoE entry point
    def segments(self, layer: int, expert_ids: np.ndarray, prefetch: bool = False):
        """(positions, slots) per wave for one layer's (token, expert) pairs.

        More than one wave only when the pool cannot hold the layer's distinct experts; each pair
        is in exactly one wave. Those waves are fetched one at a time as the caller iterates, so it
        must finish a wave's gather before taking the next: a later fetch may evict its slots.
        `prefetch`: this is a batched-decode call that harvests the layer's prefetched records.
        """
        gids = expert_ids.astype(np.int64) + layer * self.num_experts
        counts = None
        if self.index.trace is None:
            uniq = np.unique(gids)
        else:
            uniq, counts = np.unique(gids, return_counts=True)
        cap = self.wave_capacity
        if uniq.size <= cap:
            return [
                (
                    np.arange(gids.size, dtype=np.int64),
                    self.ensure(uniq, counts, layer, prefetch)[np.searchsorted(uniq, gids)],
                )
            ]
        for _g, rs, fut in self._inflight.pop_target(layer):  # multi-wave: no prefetch
            self._give_back(rs, fut)
        return _Waves(self, gids, uniq, cap, counts)

    def segments_split(self, layer: int, expert_ids: np.ndarray, prefetch: bool, on_ready):
        """`segments` for a hits-first call (batched decode, `split_wants`): when the layer fits one
        wave, `on_ready(ready_gids, ready_slots)` runs once, right before a fill that reads at
        least one record (`_ensure_split`); a layer that needs more than one wave takes `segments`
        and never calls it. Kept apart from `segments` so that solo decode and prefill run no line
        of it."""
        gids = expert_ids.astype(np.int64) + layer * self.num_experts
        counts = None
        if self.index.trace is None:
            uniq = np.unique(gids)
        else:
            uniq, counts = np.unique(gids, return_counts=True)
        if uniq.size > self.wave_capacity:
            return self.segments(layer, expert_ids, prefetch)
        slots = self._ensure_split(uniq, counts, layer, prefetch, on_ready)
        return [(np.arange(gids.size, dtype=np.int64), slots[np.searchsorted(uniq, gids)])]

    def _ensure_split(
        self, gids: np.ndarray, counts: np.ndarray | None, layer: int, prefetch: bool, on_ready
    ) -> np.ndarray:
        """`ensure`, line for line, with the fill wrapped by `_ready_fill`. The wrapper makes no
        index decision: victims, clock, uses, harvest and the trace are `ensure`'s."""
        timing = self.timing
        prefill = timing is not None and timing.step_kind == "prefill"
        harvest = None
        back: list = []
        if self._inflight.per_target.get(layer):
            harvest, back = self._harvest(layer, gids, prefetch)
        fill = self._ready_fill(gids, harvest, on_ready)
        try:
            out, n_hit, n_miss, n_evict = self.index.ensure(
                gids, fill, counts, prefill, harvest or None
            )
        except BaseException:
            # whatever never left the reserve goes back (a failed fill already freed the rest)
            back += [(rs, None) for rs in (harvest or {}).values() if self.index.is_reserve[rs]]
            raise
        finally:
            for rs, fut in back:
                self._give_back(rs, fut)
        n_used = len(harvest) if harvest else 0
        with self._lock:
            self.miss_bytes += (n_miss - n_used) * self.record_bytes
        if timing is not None:
            timing.note_lookups(n_hit, n_miss, n_evict)
        return out

    def _ready_fill(self, gids: np.ndarray, harvest: dict | None, on_ready):
        """The fill `ResidencyIndex.ensure` calls (only when a record must be read, at most once):
        hand `on_ready` the ids already servable, then `_fill_timed`. Ready = this call's hits
        (`slot_for_id` set: victims are never hits, and misses publish only after the fill) and
        its harvested ids at their swapped-in reserve slots. The fill writes only the rule's
        victims, so a ready slot is never reserve and never a fill target; raise if it were (the
        index then rolls the call back like a failed fill)."""
        index = self.index

        def fill(missing: np.ndarray, slots: np.ndarray) -> None:
            cur = index.slot_for_id[gids]
            hit = cur >= 0
            rg, rs = gids[hit], cur[hit].astype(np.int64)
            if harvest:
                rg = np.concatenate((rg, np.fromiter(harvest.keys(), np.int64, len(harvest))))
                rs = np.concatenate((rs, np.fromiter(harvest.values(), np.int64, len(harvest))))
            if index.is_reserve[rs].any() or np.isin(rs, slots).any():
                raise RuntimeError("a ready slot is reserve or a target of this call's fill")
            on_ready(rg, rs)
            self._fill_timed(missing, slots)

        return fill

    def prefill_seed(self, per_layer: int) -> None:
        """Warm start: load the first `per_layer` experts of every layer as one sequential read."""
        per_layer = int(
            min(per_layer, self.num_experts, self.wave_capacity // max(1, self.num_layers))
        )
        if per_layer <= 0:
            return
        t0 = time.monotonic()
        if self.index.trace is not None:
            self.index.trace.step("seed", 0, per_layer * self.num_layers)
        for layer in range(self.num_layers):
            gids = np.arange(per_layer, dtype=np.int64) + layer * self.num_experts
            self.ensure(gids)
        # the seed is not serving traffic: it is a load-time fill, not a cache miss
        with self._lock:
            seeded = per_layer * self.num_layers
            self.seed_records = self.index.misses
            self.seed_bytes = self.miss_bytes
            self.miss_bytes = 0
        self.index.end_seed()  # zeroes hits, misses and use counts
        logger.info(
            f"[pool] seeded {seeded} experts ({per_layer}/layer, "
            f"{seeded * self.record_bytes / 2**30:.2f} GiB) in {time.monotonic() - t0:.0f}s"
        )

    # ------------------------------------------------------------------ device slot table
    def device_slot_table(self) -> mx.array:
        """`slot_for_id` on the GPU as int32 [num_ids], clamped to slot 0 where not resident.

        `gather_qmm` must never see an out-of-range index; callers discard the clamped rows
        (`Qwen3_5MoeSparseMoeBlock._experts_pooled_spec`). Refreshed lazily by scattering only
        changed entries.
        """
        index = self.index
        if index.reserve:
            index.check_reserve()  # a clamped or stale entry must never name a reserve slot
        mirror = getattr(self, "_dev_mirror", None)
        if mirror is None:
            self._dev_mirror = index.slot_for_id.copy()
            self._dev_table = mx.array(np.maximum(self._dev_mirror, 0).astype(np.int32))
            mx.eval(self._dev_table)
            self._dev_ver = index._table_writes
            return self._dev_table
        ver = index._table_writes  # bumped by every write to slot_for_id
        if ver == self._dev_ver:
            return self._dev_table
        self._dev_ver = ver
        changed = np.flatnonzero(index.slot_for_id != mirror)
        if changed.size:
            vals = index.slot_for_id[changed]
            tab = self._dev_table
            tab[mx.array(changed.astype(np.int32))] = mx.array(np.maximum(vals, 0).astype(np.int32))
            self._dev_table = tab
            mirror[changed] = vals
        return self._dev_table

    def all_resident(self, gids: np.ndarray) -> bool:
        return self.index.all_resident(gids)

    # ------------------------------------------------------------------ release (memory/control.py)
    def release(self) -> None:
        """Drop every reference this pool holds to its Metal buffers; the pool is unusable after.

        The caller must synchronize the GPU and drop the model's references first. Every prefetch
        read still running is joined first: it writes into these buffers.
        """
        futs = [fut for _g, _rs, fut in self._inflight.pop_all() if fut is not None]
        futs += [fut for _rs, fut in self._draining]
        self._draining = []
        if futs:
            wait_futures(futs)
        for f in self.fields:
            f.host = None
            f.tensor = None
            f.store = None
        self.gate_proj = self.up_proj = self.down_proj = None
        self.fields = []
        self.slots = 0
        self._dev_table = None
        self._dev_mirror = None

    def lifetime_counters(self) -> dict:
        """Counters that survive a rebuild (summed into the replacement pool's totals)."""
        with self._lock:
            return {
                "hits": self.index.hits,
                "misses": self.index.misses,
                "miss_bytes": self.miss_bytes,
                "evictions": self.index.evictions,
                "fetch_seconds": self.fetch_seconds,
                "read_retries": self.read_retries,
                "retry_bytes": self.retry_bytes,
                "seed_records": self.seed_records,
                "seed_bytes": self.seed_bytes,
                "wave_calls": self.wave_calls,
                "split_calls": self.split_calls,
                "wave1_pairs": self.wave1_pairs,
                "pf_issued": self.index.pf_issued,
                "pf_used": self.index.pf_used,
                "pf_discarded": self.index.pf_discarded,
                "prefetch_failed": self.prefetch_failed,
                "prefetch_wait_s": self.prefetch_wait_s,
                "prefetch_marker_joins": self.prefetch_marker_joins,
            }

    def carry_counters(self, prev: dict) -> None:
        """Add a previous pool's totals so `/stats` counters stay monotone across a resize."""
        with self._lock:
            self.index.hits += prev["hits"]
            self.index.misses += prev["misses"]
            self.miss_bytes += prev["miss_bytes"]
            self.index.evictions += prev["evictions"]
            self.fetch_seconds += prev["fetch_seconds"]
            self.read_retries += prev["read_retries"]
            self.retry_bytes += prev["retry_bytes"]
            self.seed_records += prev["seed_records"]
            self.seed_bytes += prev["seed_bytes"]
            self.wave_calls += prev["wave_calls"]
            self.split_calls += prev.get("split_calls", 0)
            self.wave1_pairs += prev.get("wave1_pairs", 0)
            for k in ("pf_issued", "pf_used", "pf_discarded"):
                setattr(self.index, k, getattr(self.index, k) + prev.get(k, 0))
            self.prefetch_failed += prev.get("prefetch_failed", 0)
            self.prefetch_wait_s += prev.get("prefetch_wait_s", 0.0)
            self.prefetch_marker_joins += prev.get("prefetch_marker_joins", 0)

    # ------------------------------------------------------------------ observability
    def counters(self) -> dict:
        with self._lock:
            return {
                "expert_cache_hits": self.index.hits,
                "expert_cache_misses": self.index.misses,
                "expert_miss_bytes": self.miss_bytes,
            }

    def stats(self) -> dict:
        c = self.counters()
        total = c["expert_cache_hits"] + c["expert_cache_misses"]
        return {
            **c,
            "expert_cache_hit_rate": (c["expert_cache_hits"] / total) if total else 0.0,
            "expert_pool_slots": self.slots,
            "expert_pool_resident": self.resident(),
            "expert_pool_capacity_fraction": self.capacity_fraction(),
            "expert_pool_bytes": self.slots * self.record_bytes,
            "expert_pool_largest_array_bytes": self.max_array_bytes,
            "expert_pool_evictions": self.index.evictions,
            "expert_seed_records": self.seed_records,
            "expert_seed_bytes": self.seed_bytes,
            "expert_pool_landing": self.landing,
            "expert_fetch_seconds": self.fetch_seconds,
            "expert_read_retries": self.read_retries,
            "expert_retry_bytes": self.retry_bytes,
            "expert_wave_calls": self.wave_calls,
            "expert_split_calls": self.split_calls,
            "expert_wave1_pairs": self.wave1_pairs,
            "expert_spec_calls": getattr(self, "spec_calls", 0),
            "expert_spec_misses": getattr(self, "spec_misses", 0),
            "expert_pool_reserve_slots": self.index.reserve,
            **self.prefetch_stats(),
            "expert_io": self.store.stats(),
        }

    def prefetch_stats(self) -> dict:
        """`/stats` prefetch counters. issued = used + wasted + in flight; every
        prefetch read that completed is in `expert_miss_bytes`; the harvest and step-end joins are
        in fetch_wait."""
        ix = self.index
        with self._lock:
            return {
                "expert_prefetch": self.prefetch.describe(),
                "expert_prefetch_issued": ix.pf_issued,
                "expert_prefetch_used": ix.pf_used,
                "expert_prefetch_wasted": ix.pf_discarded,
                "expert_prefetch_failed": self.prefetch_failed,
                "expert_prefetch_bytes": ix.pf_issued * self.record_bytes,
                "expert_prefetch_wait_s": self.prefetch_wait_s,
                "expert_prefetch_marker_joins": self.prefetch_marker_joins,
            }


class _Waves:
    """A layer's waves when its distinct experts exceed the pool, each fetched when reached."""

    def __init__(
        self,
        pool: OffloadMoeCache,
        gids: np.ndarray,
        uniq: np.ndarray,
        cap: int,
        counts: np.ndarray | None = None,
    ):
        self.pool, self.gids, self.uniq, self.cap = pool, gids, uniq, cap
        self.counts = counts

    def __len__(self) -> int:
        return -(-int(self.uniq.size) // self.cap)

    def __iter__(self):
        self.pool.wave_calls += 1
        for s in range(0, self.uniq.size, self.cap):
            wave = self.uniq[s : s + self.cap]
            cnt = None if self.counts is None else self.counts[s : s + self.cap]
            pos = np.flatnonzero(np.isin(self.gids, wave))
            yield pos, self.pool.ensure(wave, cnt)[np.searchsorted(wave, self.gids[pos])]
