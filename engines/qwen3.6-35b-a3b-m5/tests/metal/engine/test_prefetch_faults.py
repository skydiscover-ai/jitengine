"""Failed prefetch reads keep the expert counters exact.

The tiny engine with prefetch on, its expert store wrapped so a seeded fraction of prefetch reads
fail with EIO after tearing their buffer: `expert_miss_bytes` equals the bytes the store read
(after the seed), the prefetch book closes (issued = used + wasted, nothing in flight after the
batch), and the tokens are the fault-free run's.
"""

import random
import threading

import numpy as np
import pytest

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


class _FailingPrefetchStore:
    """The engine's store, except that `read_into` (which only prefetch reads reach: the store's
    own demand reads call its own method) fails with probability `p`, after tearing the first
    buffer and before reading anything."""

    def __init__(self, inner, p: float, seed: int):
        self._inner, self.p = inner, p
        self._rng, self._lock = random.Random(seed), threading.Lock()
        self.failed = self.reads = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def read_into(self, record, buffers):
        with self._lock:
            self.reads += 1
            fail = self._rng.random() < self.p
            self.failed += fail
        if fail:
            np.asarray(buffers[0]).view(np.uint8)[:] = 0xA5
            raise OSError(5, "injected prefetch EIO")
        return self._inner.read_into(record, buffers)


def _run(engine):
    from jitengine_qwen3_6_35b_a3b.engine.io_struct import GenRequest

    reqs = [GenRequest(prompt_ids=p, max_tokens=N, stop_at_eos=False) for p in _prompts()]
    out = engine.generate_batch(reqs)
    assert all(r.finish_reason != "error" for r in out)
    return [r.token_ids for r in out], engine.stats()


@pytest.mark.parametrize("speculative_gather", [False, True])
def test_failed_prefetch_reads_keep_miss_bytes_equal_to_the_bytes_read(
    tiny_engine, requires_mlx, speculative_gather
):
    common = dict(GEOMETRY, prefix_cache_bytes=0, speculative_gather=speculative_gather)
    full = tiny_engine(**common, mode="offload")
    cap = full.capacity
    full.close()
    half = (
        cap.fixed_mlx_bytes + cap.host_side_bytes + (cap.total_slots // 2) * cap.expert_slot_bytes
    )
    want = None
    for p, seed in ((0.0, 0), (0.3, 1), (0.6, 2)):
        stores = []

        def factory(store, p=p, seed=seed, stores=stores):
            stores.append(_FailingPrefetchStore(store, p, seed))
            return stores[-1]

        e = tiny_engine(
            **common,
            mode="offload",
            process_budget_bytes=int(half),
            prefetch_cap=3,
            expert_store_factory=factory,
        )
        got, st = _run(e)
        e.close()
        (store,) = stores
        assert st["expert_prefetch_issued"] > 0 and store.reads > 0
        if p:
            assert store.failed > 0, "no prefetch read failed: the test exercises nothing"
        else:
            assert store.failed == 0
            want = got
        assert got == want, f"p={p}: failed prefetch reads changed the tokens"
        read = st["expert_io"]["bytes_requested"] - st["expert_seed_bytes"]
        assert st["expert_miss_bytes"] == read, (p, st["expert_miss_bytes"] - read)
        assert st["expert_prefetch_issued"] == (
            st["expert_prefetch_used"] + st["expert_prefetch_wasted"]
        ), p
        assert st["expert_prefetch_marker_joins"] == 0
