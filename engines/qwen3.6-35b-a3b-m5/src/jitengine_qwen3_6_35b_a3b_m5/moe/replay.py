"""Offline replay of a routing trace (`moe/trace.py`) through the pool's own residency index, and
its command line. MLX-free.

    python -m jitengine_qwen3_6_35b_a3b_m5.moe.residency PATH [--slots N ...]
        [--rule recorded|current|sized-v1|legacy|c3]
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict

import numpy as np

from jitengine_qwen3_6_35b_a3b_m5.moe.residency import (
    LEGACY_RULE,
    RULE,
    EvictionRule,
    ResidencyIndex,
    policy_of_header,
    rule_for,
    rule_for_v1,
    rule_of_header,
    slots_crc,
)
from jitengine_qwen3_6_35b_a3b_m5.moe.trace import read_trace


class _FailedFill(Exception):
    """A recorded call whose fill failed: replay fails it the same way."""


def _noop_fill(missing, slots) -> None:
    return None


def _failing_fill(missing, slots) -> None:
    raise _FailedFill()


def replay(trace, slots: int | None = None, rule=None) -> dict:  # noqa: C901, PLR0915
    """Drive a fresh `ResidencyIndex` through a recorded trace with no-op fills.

    `trace` is a path or a `read_trace` result; `slots` defaults to the recorded pool size. `rule`
    is None (what was recorded: the header's policy applied at each replayed pool, or the header's
    fixed rule when it names no policy), an `EvictionRule` for every pool, or a policy
    `(slots, num_ids) -> EvictionRule` such as `rule_for`. The calls after a prefill step marker
    replay as prefill. Returns the totals as `/stats` reports them (hits and misses after the
    seed, evictions over the whole run, summed across pools) and per step kind. When every pool
    replays at its recorded size under its recorded rule (or one that `runs_as` it),
    `slot_mismatches` counts the calls whose slots differ from the engine's; it must be 0 (None
    otherwise). A call larger than a smaller replay pool is split into waves, as
    `OffloadMoeCache.segments` would split it.

    A prefetching pool's trace (moe/trace.py: "Q", "I", "H", "D") replays its reserve region and
    every issue, harvest and discard when the pool replays at its recorded size under its
    recorded rule; an issue whose reserve slots differ from the engine's counts as a slot
    mismatch, and `prefetch` holds the counters `/stats` reports. At any other size or rule the
    prefetch events are ignored (no reserve: what the pool would do without prefetching).
    """
    header, events = read_trace(trace) if isinstance(trace, (str, os.PathLike)) else trace
    if int((header.get("prefetch") or {}).get("cap2") or 0):
        raise ValueError(
            "trace recorded with layer L+2 prefetch (cap2 > 0), which this engine no longer has "
            "(since removed); cannot replay it"
        )
    if (header.get("prefetch") or {}).get("policy", "pubreq") != "pubreq":
        raise ValueError(
            f"trace recorded under prefetch policy {header['prefetch']['policy']!r}, which this "
            "engine no longer has (puball was removed); cannot replay it"
        )
    L, E = int(header["layers"]), int(header["experts"])
    recorded = rule_of_header(header)
    recorded_policy = policy_of_header(header)

    def recorded_at(n):
        return recorded_policy(n, L * E) if recorded_policy is not None else recorded

    if rule is None:
        rule_at = recorded_at
    elif isinstance(rule, EvictionRule):
        rule_at = lambda n: rule  # noqa: E731
    else:
        rule_at = lambda n: rule(n, L * E)  # noqa: E731
    kinds: dict = {}
    carried = {"hits": 0, "misses": 0, "evictions": 0}
    pf_keys = ("pf_issued", "pf_used", "pf_discarded")
    pf_carried = dict.fromkeys(pf_keys, 0)
    pf_live = False  # this pool replays its recorded prefetch events
    pending = None  # ("H", clock, harvest, publish) for the next call
    out = {"calls": 0, "failed_calls": 0, "pairs": 0, "pools": 0}
    mismatches = 0
    checkable = True
    pool_rule = rule_at(int(header["slots"]) if slots is None else int(slots))
    idx: ResidencyIndex | None = None
    kind = "seed"
    cur = None

    def bucket(k):
        return kinds.setdefault(
            k, {"steps": 0, "calls": 0, "hits": 0, "misses": 0, "evictions": 0, "pairs": 0}
        )

    for ev in events:
        tag = ev[0]
        if tag in ("P", "Q"):
            if idx is not None:
                for k in carried:
                    carried[k] += getattr(idx, k)
                for k in pf_keys:
                    pf_carried[k] += getattr(idx, k)
            n = int(ev[1]) if slots is None else int(slots)
            pool_rule = rule_at(n)
            same = n == int(ev[1]) and pool_rule.runs_as(recorded_at(n), L)
            checkable = checkable and same
            reserve = int(ev[2]) if tag == "Q" else 0
            pf_live = same and reserve > 0
            idx = ResidencyIndex(L, E, n, rule=pool_rule, reserve=reserve if pf_live else 0)
            pending = None
            out["pools"] += 1
            cur = bucket("seed")
            kind = "seed"
        elif tag == "S":
            kind = ev[1]
            cur = bucket(kind)
            cur["steps"] += 1
        elif tag == "Z":
            idx.end_seed()
        elif tag == "I":
            if pf_live:
                got = idx.issue(ev[2], ev[3])
                if not np.array_equal(got, ev[4]):
                    mismatches += 1
        elif tag == "H":
            if ev[3]:
                raise ValueError(f"harvest before call {ev[1]} publishes unrequested records "
                                 "(policy puball, since removed); cannot replay it")  # fmt: skip
            if pf_live:
                pending = ev
        elif tag == "D":
            if pf_live:
                idx.discard(ev[1])
        else:
            _, _clock, ok, crc, gids, counts = ev
            harvest = None
            if pending is not None:
                if pending[1] != _clock:
                    raise ValueError(f"harvest for call {pending[1]} precedes call {_clock}")
                harvest = pending[2] or None
                pending = None
            fill = _noop_fill if ok else _failing_fill
            cap = idx.mapped
            waves = (
                [gids]
                if gids.size <= cap
                else [gids[s : s + cap] for s in range(0, gids.size, cap)]
            )
            got = []
            for w in waves:
                try:
                    s, h, m, ev_ = idx.ensure(w, fill, prefill=kind == "prefill", harvest=harvest)
                except _FailedFill, RuntimeError:
                    if ok:
                        raise
                    out["failed_calls"] += 1
                    break
                cur["hits"] += h
                cur["misses"] += m
                cur["evictions"] += ev_
                got.append(s)
            cur["calls"] += 1
            cur["pairs"] += int(counts.sum())
            out["calls"] += 1
            out["pairs"] += int(counts.sum())
            if ok and checkable and len(waves) == 1 and got and slots_crc(got[0]) != crc:
                mismatches += 1
    if idx is not None:
        for k in carried:
            carried[k] += getattr(idx, k)
        for k in pf_keys:
            pf_carried[k] += getattr(idx, k)
    rb = int(header["record_bytes"])
    out.update(
        slots=int(header["slots"]) if slots is None else int(slots),
        recorded_slots=int(header["slots"]),
        rule=asdict(pool_rule),  # the last pool's
        recorded_rule=asdict(recorded),  # the first recorded pool's
        recorded_policy=header.get("rule_policy"),
        hits=carried["hits"],
        misses=carried["misses"],
        evictions=carried["evictions"],
        # every record read: misses served by a read, plus every prefetch read
        miss_bytes=(carried["misses"] - pf_carried["pf_used"] + pf_carried["pf_issued"]) * rb,
        prefetch={
            "config": header.get("prefetch"),
            "issued": pf_carried["pf_issued"],
            "used": pf_carried["pf_used"],
            "wasted": pf_carried["pf_discarded"],
        },
        slot_mismatches=mismatches if checkable else None,
        by_kind=kinds,
    )
    return out


RULES = {
    "recorded": None,
    "current": rule_for,
    "sized-v1": rule_for_v1,
    "legacy": LEGACY_RULE,
    "c3": RULE,
}


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m jitengine_qwen3_6_35b_a3b_m5.moe.residency",
        description="replay a routing trace (serve --routing-trace) at one or more pool sizes",
    )
    ap.add_argument("trace")
    ap.add_argument("--slots", type=int, action="append", help="pool size (repeatable)")
    ap.add_argument(
        "--rule",
        choices=sorted(RULES),
        default="recorded",
        help="eviction rule: as recorded (default), the engine's rule_for at the replay size "
        "(current), the whole-step rule_for_v1 (sized-v1), LEGACY_RULE (legacy), "
        "or the fixed RULE (c3)",
    )
    a = ap.parse_args(argv)
    rule = RULES[a.rule]
    results = [replay(a.trace, s, rule) for s in (a.slots or [None])]
    print(json.dumps(results if len(results) > 1 else results[0], indent=1))
    return 0
