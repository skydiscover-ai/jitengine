"""Per-step timing for `/stats` (`step_timing`)."""

from __future__ import annotations

import threading
import time

STEP_PARTS = ("fetch_wait_s", "router_sync_s", "token_sync_s")


class StepClock:
    """Where the model thread's time goes, per step kind (`/stats` `step_timing`).

    The scheduler brackets each unit of work with `begin()`/`end()` (a decode round, a prompt
    slice, the score queue) and `mark()`s its kind once it knows it; a bracket with no mark did no
    work and is dropped. Inside one, the pool charges its reads to `fetch_wait_s` and its lookups to
    `note_lookups`, the MoE blocks charge their router host syncs to `router_sync_s`, and the decode
    round its token read to `token_sync_s`; these never overlap, so `other_s` = wall - their sum
    (graph building, Python, and GPU work not waited on at those syncs). `perf_counter` only: no
    evaluation, no sync. The model thread writes; `snapshot()` reads under the lock.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.trace = None  # a moe.trace.TraceWriter that receives every step marker
        # the expert pool's prefetch join (OffloadMoeCache.prefetch_quiesce), or None: run at
        # every bracket end (the step-end join, charged to fetch_wait) and at every step marker
        # (where nothing may still be in flight)
        self.quiesce = None
        # the kind of the last step marked (never reset): the expert pool weighs its uses by it
        self.step_kind: str | None = None
        self._buckets: dict = {}
        self._open = False
        self._reset_scratch()

    def _reset_scratch(self) -> None:
        self._kind = None
        self._t0 = 0.0
        self._steps = 0
        self._rows = 0
        self._tokens = 0
        self.fetch_wait_s = 0.0
        self.router_sync_s = 0.0
        self.token_sync_s = 0.0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def begin(self) -> None:
        self._reset_scratch()
        self._open = True
        self._t0 = time.perf_counter()

    def mark(self, kind: str, rows: int = 0, tokens: int = 0, step: bool = True) -> None:
        """The bracket did `kind` work: one step of `rows` rows and `tokens` tokens (`step=False`:
        time only, such as reading the tokens of a step issued in an earlier round)."""
        if self._kind is None:
            self._kind = kind
        if step:
            if self.quiesce is not None:
                self.quiesce(True)
            self.step_kind = kind
            self._steps += 1
            self._rows += int(rows)
            self._tokens += int(tokens)
            if self.trace is not None:
                self.trace.step(kind, rows, tokens)

    def note_lookups(self, hits: int, misses: int, evictions: int) -> None:
        self._hits += hits
        self._misses += misses
        self._evictions += evictions

    def end(self) -> None:
        if self.quiesce is not None:
            self.quiesce(False)
        if not self._open:
            return
        self._open = False
        if self._kind is None:
            return
        wall = time.perf_counter() - self._t0
        parts = (self.fetch_wait_s, self.router_sync_s, self.token_sync_s)
        other = max(0.0, wall - sum(parts))
        with self._lock:
            b = self._buckets.get(self._kind)
            if b is None:
                b = self._buckets[self._kind] = {
                    "steps": 0,
                    "rows": 0,
                    "tokens": 0,
                    "wall_s": 0.0,
                    **{p: 0.0 for p in STEP_PARTS},
                    "other_s": 0.0,
                    "hits": 0,
                    "misses": 0,
                    "evictions": 0,
                }
            b["steps"] += self._steps
            b["rows"] += self._rows
            b["tokens"] += self._tokens
            b["wall_s"] += wall
            for p, v in zip(STEP_PARTS, parts):
                b[p] += v
            b["other_s"] += other
            b["hits"] += self._hits
            b["misses"] += self._misses
            b["evictions"] += self._evictions

    def snapshot(self) -> dict:
        """{kind: cumulative counters}, kinds decode_batched, decode_solo, prefill and score."""
        with self._lock:
            return {k: dict(v) for k, v in self._buckets.items()}
