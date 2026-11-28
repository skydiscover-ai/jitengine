"""A call the pool cannot hold leaves the index as it was. MLX-free."""

import numpy as np
import pytest

from jitengine_qwen3_6_35b_a3b_m5.moe.residency import ResidencyIndex


def _fill(missing, slots):
    pass


def test_a_call_the_pool_cannot_hold_returns_the_free_slots_it_took():
    ix = ResidencyIndex(1, 16, 4)
    ix.ensure(np.array([0, 1, 2]), _fill)
    free = list(ix._free)
    assert len(free) == 1
    with pytest.raises(RuntimeError, match="cannot hold"):
        ix.ensure(np.array([3, 4, 5, 6, 7]), _fill)  # 5 distinct ids, 4 slots
    assert ix._free == free
    assert ix.resident() == 3
    slots, hits, misses, evicted = ix.ensure(np.array([8]), _fill)
    assert (hits, misses, evicted) == (0, 1, 0), "the free slot serves the next miss, no eviction"
    assert int(slots[0]) == free[0]
