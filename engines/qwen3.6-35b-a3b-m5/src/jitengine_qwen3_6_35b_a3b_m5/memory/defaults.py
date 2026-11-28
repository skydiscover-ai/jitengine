"""This build's memory defaults: the scratch and prefix-cache allowances it was measured with.
The planner itself (memory/budget.py) is shared with the other Qwen3.6 build."""

from __future__ import annotations

import os

from jitengine_qwen3_6_35b_a3b.memory.budget import GIB, MIB

DEFAULT_SCRATCH_BYTES = 1 * GIB
DEFAULT_PREFIX_BYTES = 128 * MIB

# Hosts with at most this much unified memory (the 16 GB M5) get the 16gb-m5 defaults.
SMALL_HOST_BYTES = 16 * GIB


def host_memory_bytes() -> int:
    """This host's physical memory, or 0 when sysconf cannot tell. MLX-free (sysconf)."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except ValueError, OSError:
        return 0


def host_default_budget_bytes() -> int:
    """Default process budget for this host: 8 GiB where unified memory is <= 16 GiB (or unknown),
    the 16gb-m5 profile's; else 18 GiB, the M2 build's. MLX-free (sysconf)."""
    return 8 * GIB if host_memory_bytes() <= SMALL_HOST_BYTES else 18 * GIB
