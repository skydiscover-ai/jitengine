"""The stock-dispatch probe, and the per-pair expert gather that resident and offload share where
stock's sorted gather is NAX."""


def _qz(mx, shape, bits, gs, seed):
    w = (mx.random.normal(shape, key=mx.random.key(seed)) * (shape[-1] ** -0.5)).astype(mx.bfloat16)
    q, s, b = mx.quantize(w, group_size=gs, bits=bits)
    return q, s.astype(mx.bfloat16), b.astype(mx.bfloat16)


def test_prefill_kernels_follow_stock_dispatch(requires_mlx):
    """`qmm_t` equals stock wherever `eligible` admits it, at K % 64 of 0 and 32 alike, and
    `seg_gather_qmm` equals stock's sorted gather on a device of either kind."""
    import mlx.core as mx

    from jitengine_qwen3_6_35b_a3b_m5.kernels import gather_qmm_prefill as ep
    from jitengine_qwen3_6_35b_a3b_m5.kernels import qmm_prefill as dp
    from jitengine_qwen3_6_35b_a3b_m5.kernels import stock_dispatch as sd
    from jitengine_qwen3_6_35b_a3b_m5.linear import QLinear

    for N, K, gs in ((2048, 544, 32), (2048, 2048, 64)):
        w, s, b = _qz(mx, (N, K), 3, gs, N + K)
        x = mx.random.normal((256, K), key=mx.random.key(K)).astype(mx.bfloat16)
        want = mx.quantized_matmul(x, w, scales=s, biases=b, transpose=True, group_size=gs, bits=3)
        same = mx.array_equal(dp.qmm_t(x, w, s, b, 3, gs), want).item()
        assert same or not dp.eligible(256, N, K, 3), (N, K)
        if K % 64:
            assert same and dp.eligible(256, N, K, 3)  # stock is tiled here on every device
    E, D, H, P = 8, 512, 256, 512
    stack = QLinear(*_qz(mx, (E, H, D), 3, 64, 3), 64)
    idx = mx.sort(mx.random.randint(0, E, (P,), key=mx.random.key(4))).astype(mx.uint32)
    xs = mx.random.normal((P, D), key=mx.random.key(5)).astype(mx.bfloat16)
    stock = mx.gather_qmm(
        xs[:, None],
        stack.weight,
        stack.scales,
        stack.biases,
        rhs_indices=idx,
        transpose=True,
        group_size=64,
        bits=3,
        sorted_indices=True,
    )[:, 0]
    assert mx.array_equal(ep.seg_gather_qmm(xs, stack, idx), stock).item()
    assert sd.stock_sorted_gather_tiled() == (not sd.stock_uses_nax())


def test_pair_gathers_do_not_depend_on_the_stack_size(requires_mlx):
    """The per-pair gather (`sorted_indices=False`) gives the same bits on a layer's own stack and
    on the same experts inside a pool-sized stack, at pair counts on both sides of stock's
    B / E >= 4 switch: what `KernelChoice.pair_gathers` relies on for offload == resident."""
    import mlx.core as mx

    E, POOL, N, K = 8, 600, 128, 512
    w, s, b = _qz(mx, (E, N, K), 3, 64, 9)
    base = 300  # the layer's experts sit at slots base..base+E-1 of the pool

    def pad(a):
        tail = a.shape[1:]
        lo, hi = mx.zeros((base, *tail), a.dtype), mx.zeros((POOL - base - E, *tail), a.dtype)
        return mx.concatenate([lo, a, hi])

    pw, ps, pb = pad(w), pad(s), pad(b)
    for P in (24, 4 * E, 1024):
        idx = mx.sort(mx.random.randint(0, E, (P,), key=mx.random.key(P))).astype(mx.uint32)
        x = mx.random.normal((P, 1, K), key=mx.random.key(P + 1)).astype(mx.bfloat16)
        own = mx.gather_qmm(x, w, s, b, rhs_indices=idx, transpose=True, group_size=64, bits=3)
        pool = mx.gather_qmm(
            x, pw, ps, pb, rhs_indices=idx + base, transpose=True, group_size=64, bits=3
        )
        assert mx.array_equal(own, pool).item(), P
