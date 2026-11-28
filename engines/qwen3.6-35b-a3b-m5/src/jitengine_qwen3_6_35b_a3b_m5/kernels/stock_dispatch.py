"""Which kernel stock MLX dispatches on this device, read from MLX's own results.

mlx 0.32.2 sends a transposed quantized matmul of bf16/fp16 activations to its NAX kernels when
`metal::is_nax_available()` (M5-class GPUs): `qmm` and `gather_qmm` when K % 64 == 0
(`qmm_nax`, `gather_qmm_nax`), and the sorted expert GEMM `gather_qmm_rhs` at any K
(`gather_qmm_rhs_nax`). The one-row kernels (`qmv`, `gather_qmv`) have no NAX branch. Python does
not expose the flag, and the GPU architecture string is not the rule MLX applies, so `stock_uses_nax`
reads the dispatch from behavior: `qmm_prefill.qmm_t` (the non-NAX tiled `affine_qmm_t` arithmetic)
against stock at K % 64 == 32, where stock takes the tiled kernel on every device, and at
K % 64 == 0, where only a NAX device leaves it. The first comparison proves the tiled kernel is
right here, so a difference in the second is stock's dispatch, not a broken kernel.

The custom prefill kernels copy the non-NAX tiled paths, so they run only where stock takes those
paths (`qmm_prefill.eligible`, `gather_qmm_prefill.seg_gather_qmm`), and where stock's sorted
expert GEMM is NAX its bits depend on the expert stack's size (B / E >= 4 picks it), so the MoE
block computes every routed expert with the per-pair `gather_qmv` instead (`KernelChoice.pair_gathers`)
and the offload pool reproduces the resident layer.
"""

from __future__ import annotations

import functools

import mlx.core as mx

# (rows, out dims, in dims, group size): K % 64 == 32 (stock tiled everywhere), then K % 64 == 0;
# M * N above qmm_prefill.SPLITK_BOUND so stock does not split K
_CONTROL = (256, 2048, 544, 32)
_PROBE = (256, 2048, 2048, 64)


def _tiled_equals_stock(m: int, n: int, k: int, group_size: int) -> bool:
    from jitengine_qwen3_6_35b_a3b_m5.kernels import qmm_prefill as dp

    key = mx.random.key(m * 131 + n * 7 + k)
    w = (mx.random.normal((n, k), key=key) * (k**-0.5)).astype(mx.bfloat16)
    q, s, b = mx.quantize(w, group_size=group_size, bits=3)
    s, b = s.astype(mx.bfloat16), b.astype(mx.bfloat16)
    x = mx.random.normal((m, k), key=mx.random.key(k + 1)).astype(mx.bfloat16)
    want = mx.quantized_matmul(
        x, q, scales=s, biases=b, transpose=True, group_size=group_size, bits=3
    )
    return bool(mx.array_equal(dp.qmm_t(x, q, s, b, 3, group_size), want).item())


@functools.cache
def stock_uses_nax() -> bool:
    """Whether stock MLX takes its NAX kernels on this device (probed once per process).

    False when the tiled kernel already differs from stock at K % 64 == 32: the dispatch is then
    unknown, the build keeps its non-NAX rules, and the per-shape and load-time checks turn the
    kernels off and report them as before.
    """
    try:
        if not _tiled_equals_stock(*_CONTROL):
            return False
        return not _tiled_equals_stock(*_PROBE)
    except Exception:  # noqa: BLE001  no Metal or no kernel here: the non-NAX rules stand
        return False


def stock_qmm_tiled(k: int) -> bool:
    """Whether stock `mx.quantized_matmul(transpose=True)` of bf16 rows at in-dim `k` takes the
    tiled `affine_qmm_t` (the arithmetic `qmm_prefill.qmm_t` copies) rather than `qmm_nax`."""
    return k % 64 != 0 or not stock_uses_nax()


def stock_sorted_gather_tiled() -> bool:
    """Whether stock's sorted expert GEMM (`gather_qmm_rhs`, bf16) is the tiled kernel that
    `gather_qmm_prefill.seg_gather_qmm` copies rather than `gather_qmm_rhs_nax`."""
    return not stock_uses_nax()
