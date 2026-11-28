"""The shared expert store plus speculative reads (moe/prefetch.py) on their own threads, same fd."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from jitengine_qwen3_6_35b_a3b.moe.expert_store import WORKERS
from jitengine_qwen3_6_35b_a3b.moe.expert_store import ExpertStore as SharedExpertStore

__all__ = ["PREFETCH_WORKERS", "WORKERS", "ExpertStore"]

PREFETCH_WORKERS = 2


class ExpertStore(SharedExpertStore):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pf_pool: ThreadPoolExecutor | None = None  # created at the first prefetch

    def submit_prefetch(self, record: int, buffers: list, fn=None):
        """Queue a speculative read of `record` into `buffers`; returns its Future.

        Its own executor, so a prefetch never delays a demand read's queue. `buffers` are reserve
        slots no kernel can read. Pass `fn` as the outer store's `read_into`: a wrapper around this
        store overrides it, and `self.read_into` would bypass the wrapper.
        """
        if self._pf_pool is None:
            self._pf_pool = ThreadPoolExecutor(
                max_workers=PREFETCH_WORKERS, thread_name_prefix="expert-pf"
            )
        return self._pf_pool.submit(fn or self.read_into, record, buffers)

    def close(self) -> None:
        if self._pf_pool is not None:
            self._pf_pool.shutdown(wait=True)
        super().close()
