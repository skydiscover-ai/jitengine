"""The MoE block: the router, the routed experts (resident, or the offload pool's slots) and the
gated shared expert."""

from __future__ import annotations

from time import perf_counter

import mlx.core as mx
import numpy as np

from jitengine_qwen3_6_35b_a3b.kernels.elementwise import swiglu
from jitengine_qwen3_6_35b_a3b.model.config import Qwen3_5MoeConfig
from jitengine_qwen3_6_35b_a3b_m5.kernels import expert_solo as _ee
from jitengine_qwen3_6_35b_a3b_m5.kernels.router_topk import topk
from jitengine_qwen3_6_35b_a3b_m5.model.kernel_choice import KernelChoice, Strategies
from jitengine_qwen3_6_35b_a3b_m5.model.weight import FUSIONS, _fuse, _qlin


class Qwen3_5MoeSparseMoeBlock:
    """Router + 256 routed experts + the gated shared expert.

    With a `pool`, the expert weights are the pool's `[slots, ...]` arrays indexed by slot id;
    everything else is the resident code, unchanged.
    """

    def __init__(
        self,
        cfg: Qwen3_5MoeConfig,
        w: dict,
        p: str,
        pool=None,
        layer_idx: int = 0,
        fuse: frozenset = FUSIONS,
    ):
        gs = cfg.q_group_size
        self.paths = KernelChoice()
        self.strategies = Strategies()
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk = cfg.norm_topk_prob
        self.pool = pool
        self.layer_idx = int(layer_idx)
        # the MoE blocks of the next layers (set by the model), whose routers predict this
        # layer's input's experts there for the pool's cross-layer prefetch
        self.ahead: tuple = ()
        self.router = (
            _fuse(w, [p + "gate", p + "shared_expert_gate"], gs) if "router" in fuse else None
        )
        if self.router is None:
            self.gate = _qlin(w, p + "gate", gs)
            self.shared_gate = _qlin(w, p + "shared_expert_gate", gs)
        self.shared_gu = (
            _fuse(w, [p + "shared_expert.gate_proj", p + "shared_expert.up_proj"], gs)
            if "shared" in fuse
            else None
        )
        if self.shared_gu is None:
            self.shared_gate_proj = _qlin(w, p + "shared_expert.gate_proj", gs)
            self.shared_up_proj = _qlin(w, p + "shared_expert.up_proj", gs)
        self.shared_down_proj = _qlin(w, p + "shared_expert.down_proj", gs)
        self.gate_up = None
        self.shared_in_stack = False
        if pool is None:
            self.gate_up = (
                _fuse(w, [p + "switch_mlp.gate_proj", p + "switch_mlp.up_proj"], gs)
                if "experts" in fuse
                else None
            )
            if self.gate_up is None:
                self.gate_proj = _qlin(w, p + "switch_mlp.gate_proj", gs)
                self.up_proj = _qlin(w, p + "switch_mlp.up_proj", gs)
            self.down_proj = _qlin(w, p + "switch_mlp.down_proj", gs)
            self._append_shared_expert()
            if self.shared_in_stack:
                # the appended stacks are copies: free the originals now, not after the build
                for suffix in (".weight", ".scales", ".biases"):
                    w.pop(p + "switch_mlp.down_proj" + suffix, None)
        else:
            self.gate_proj = pool.gate_proj
            self.up_proj = pool.up_proj
            self.down_proj = pool.down_proj

    def _append_shared_expert(self) -> None:
        """Append the shared expert as expert index E when its shapes match the routed experts'.

        The single-token kernels then run it as a ninth expert; stock gathers index 0..E-1 only and
        keep using the separate shared QLinears.
        """
        self.shared_in_stack = False
        gu, sgu, d, sd = self.gate_up, self.shared_gu, self.down_proj, self.shared_down_proj
        if gu is None or sgu is None or self.router is None:
            return
        g, sg_ = gu.lin, sgu.lin
        if (
            g.weight.shape[1:] != sg_.weight.shape
            or d.weight.shape[1:] != sd.weight.shape
            or g.bits != sg_.bits
            or d.bits != sd.bits
            or (g.biases is None) != (sg_.biases is None)
        ):
            return
        cat = lambda a, b: mx.concatenate([a, b[None]], axis=0)  # noqa: E731
        g.weight, g.scales, g.biases = (
            cat(g.weight, sg_.weight),
            cat(g.scales, sg_.scales),
            cat(g.biases, sg_.biases),
        )
        gu.parts = []  # views of the pre-append buffer would pin a second copy; gathers use `lin`
        d.weight, d.scales, d.biases = (
            cat(d.weight, sd.weight),
            cat(d.scales, sd.scales),
            cat(d.biases, sd.biases),
        )
        mx.eval(g.weight, g.scales, g.biases, d.weight, d.scales, d.biases)
        self.shared_in_stack = True

    def with_residual(
        self, x: mx.array, resid: mx.array, telem=None, rows: bool = False, pre=None
    ) -> mx.array:
        """resid + moe(x)."""
        return resid + self(x, telem, rows, pre_in=pre)

    def with_residual_rows(self, x: mx.array, resid: mx.array, telem=None) -> mx.array:
        """`with_residual(x, resid, telem, rows=True)`, for batched decode (`DecoderLayer.step`).

        With a pool and B > 1 rows, `__call__` reaches only `experts` -> `_experts_pooled` (the
        speculative branch needs one row; the rows, prescaled and exact paths need no pool); this
        builds the same graph op for op, with the routed experts from `_experts_pooled_split`
        (hits first). Solo decode and prefill never come here, so their path stays the base code.
        """
        if self.pool is None or x.shape[0] == 1:
            return self.with_residual(x, resid, telem, rows=True)
        dense = self._dense_for(True)
        logits, sg_logit = self._route_logits(x, dense)
        inds, scores = self._route_top_k(logits)
        pred = self._predict_ahead(x, dense)
        _, shared = self._shared_expert(x, inds, True, dense, None)
        e = self._experts_pooled_split(x, inds, telem, pred)
        y = (e * scores[..., None]).sum(axis=-2)
        return resid + (y + mx.sigmoid(sg_logit) * shared)

    def experts(self, x: mx.array, inds: mx.array, telem=None, pred=None) -> mx.array:
        """x [B, S, D], inds [B, S, k] -> [B, S, k, D]; every selected expert is applied.

        Pairs are sorted by expert, as in mlx_lm's SwitchGLU, so each distinct expert's weights are
        read once per call; a single row with fewer than 64 pairs skips the sort, and so does every
        call under `paths.pair_gathers` (stock's per-pair kernel).
        """
        if self.pool is not None:
            return self._experts_pooled(x, inds, telem, pred)
        xe = mx.expand_dims(x, (-2, -3))  # [B, S, 1, 1, D]
        # per-pair gathers read pairs in any order, so they need no sort
        do_sort = (inds.shape[0] > 1 or inds.size >= 64) and not self.paths.pair_gathers
        if do_sort:
            xe, idx, inv_order = self._sort_pairs(xe, inds)
        else:
            idx = inds
        P = idx.size
        seg = self._use_seg_prefill(xe, do_sort, P)
        y = self._gather_experts(xe, idx, do_sort, P, seg)
        if do_sort:
            y = mx.unflatten(y[inv_order], 0, inds.shape)
        self._note_expert_use(telem, do_sort, idx, inds)
        return y.squeeze(-2)

    def _sort_pairs(self, xe: mx.array, inds: mx.array) -> tuple:
        """Order the (row, expert) pairs by expert; return the gathered inputs, the sorted indices and the inverse order."""
        k = inds.shape[-1]
        flat = inds.flatten()
        order = mx.argsort(flat)
        inv_order = mx.argsort(order)
        xe = xe.flatten(0, -3)[order // k]  # [N*k, 1, D]
        idx = flat[order]
        return xe, idx, inv_order

    def _use_seg_prefill(self, xe: mx.array, do_sort: bool, P: int) -> bool:
        """Whether the pairs take the tiled segment GEMM: 3-bit, group-64 stacks and enough pairs per expert."""
        seg = (
            self.paths.seg_prefill
            and do_sort
            and self.gate_up is not None
            and xe.shape[-2] == 1
            and P >= 16
            and P // self.gate_up.lin.weight.shape[0] >= 4  # stock's gather_qmm_rhs case
            and self.gate_up.lin.bits == 3
            and self.down_proj.bits == 3
            and self.gate_up.lin.group_size == 64
            and self.down_proj.group_size == 64
        )
        return seg

    def _gather_experts(
        self, xe: mx.array, idx: mx.array, do_sort: bool, P: int, seg: bool
    ) -> mx.array:
        """Gate, up and down projections of the (sorted) pairs, by the segment GEMM or the gather kernels."""
        if seg:
            # the same tile GEMM as stock's gather_qmm_rhs, one expert segment per threadgroup
            from jitengine_qwen3_6_35b_a3b_m5.kernels.gather_qmm_prefill import seg_gather_qmm

            lin, dn = self.gate_up.lin, self.down_proj
            D = xe.shape[-1]
            gu = seg_gather_qmm(xe.reshape(P, D), lin, idx).reshape(P, 1, -1)
            gate, up = mx.split(gu, self.gate_up.cuts, axis=-1)
            h = swiglu(gate, up)
            y = seg_gather_qmm(h.reshape(P, -1), dn, idx).reshape(P, 1, -1)
        elif self.gate_up is not None:
            gate, up = self.gate_up.gather(xe, idx, sorted_indices=do_sort)
            y = self.down_proj.gather(swiglu(gate, up), idx, sorted_indices=do_sort)
        else:
            up = self.up_proj.gather(xe, idx, sorted_indices=do_sort)
            gate = self.gate_proj.gather(xe, idx, sorted_indices=do_sort)
            y = self.down_proj.gather(swiglu(gate, up), idx, sorted_indices=do_sort)
        return y

    def _note_expert_use(self, telem, do_sort: bool, idx: mx.array, inds: mx.array) -> None:
        """Report the pair and distinct-expert counts of this call to the telemetry collector."""
        if telem is not None and telem.collect:
            f = idx.flatten() if do_sort else mx.sort(inds.flatten())
            telem.note(int(f.size), 1 + (f[1:] != f[:-1]).sum())

    def _experts_pooled(self, x: mx.array, inds: mx.array, telem=None, pred=None) -> mx.array:  # noqa: PLR0915
        """The same dispatch against the slot pool, with the resident engine's arithmetic.

        Adds one host sync per layer to learn which experts to fetch. Pairs are sorted by slot id,
        as `sorted_indices=True` needs ascending indices. Stock MLX picks its expert GEMM by pairs
        per matrix of the weight stack, and the pool's stack holds every layer's slots, so where
        the resident layer takes the tiled GEMM (at least 4 pairs per expert), the pool runs
        `seg_gather_qmm`, which is bit-identical to it. With 3-bit, group-64 experts, as the
        measured model's, solo decode and prefill are therefore bit-exact with the resident engine;
        with other quantizations a prefill chunk past that point can round differently. A batched
        step may differ at near-ties. Under `paths.pair_gathers` (stock's sorted gather is NAX
        here) every gather is stock's per-pair kernel, as in the resident layer, whatever the
        stack's size.

        `pred` (`_predict_ahead`): the next layers' predicted (ids, probabilities), evaluated with
        `inds` in the same host sync; after this layer's fill the pool prefetches from them.
        """
        t0 = perf_counter()
        if pred:
            mx.eval(inds, *(a for pair in pred for a in pair))  # still the one host sync
        inds_np = np.asarray(inds).astype(np.int64, copy=False)  # the per-layer host sync
        timing = self.pool.timing
        if timing is not None:
            timing.router_sync_s += perf_counter() - t0
        k = inds.shape[-1]
        flat = inds_np.reshape(-1)
        # `pred` is [] on the last layer: it harvests, but predicts nothing further
        segments = self.pool.segments(self.layer_idx, flat, prefetch=pred is not None)
        if pred and len(segments) == 1:
            from jitengine_qwen3_6_35b_a3b_m5.moe.prefetch import rank

            pool = self.pool
            hz = pool.prefetch.horizon
            pool.prefetch_issue(
                self.layer_idx,
                [rank(np.asarray(i), np.asarray(p), pool.num_experts, hz) for i, p in pred],
            )
        do_sort = inds.shape[0] > 1 or inds.size >= 64
        if len(segments) == 1 and not do_sort:
            idx = mx.array(segments[0][1].reshape(inds.shape).astype(np.uint32))
            xe = mx.expand_dims(x, (-2, -3))
            up = self.up_proj.gather(xe, idx, sorted_indices=False)
            gate = self.gate_proj.gather(xe, idx, sorted_indices=False)
            y = self.down_proj.gather(swiglu(gate, up), idx, sorted_indices=False)
            self._note_pooled_use(telem, flat)
            return y.squeeze(-2)

        xe = mx.expand_dims(x, (-2, -3)).flatten(0, -3)  # [N, 1, D]
        multi = len(segments) > 1
        seg = self._use_seg_pooled(flat, do_sort)
        outs, order = [], []
        for pos, slots in segments:
            srt = np.argsort(slots, kind="stable")
            pos, slots = pos[srt], slots[srt]
            xw = xe[mx.array(pos // k)]
            idx = mx.array(slots.astype(np.uint32))
            if seg:
                from jitengine_qwen3_6_35b_a3b_m5.kernels.gather_qmm_prefill import seg_gather_qmm

                n = xw.shape[0]
                xs = xw.reshape(n, -1)
                up, gate = (
                    seg_gather_qmm(xs, p, idx).reshape(n, 1, -1)
                    for p in (self.up_proj, self.gate_proj)
                )
                dn = self.down_proj
                h = swiglu(gate, up).reshape(n, -1)
                y = seg_gather_qmm(h, dn, idx).reshape(n, 1, -1)
            else:
                srt_ok = not self.paths.pair_gathers
                up = self.up_proj.gather(xw, idx, sorted_indices=srt_ok)
                gate = self.gate_proj.gather(xw, idx, sorted_indices=srt_ok)
                y = self.down_proj.gather(swiglu(gate, up), idx, sorted_indices=srt_ok)
            if multi:
                mx.eval(y)  # this wave must finish before the next fetch reuses its slots
            outs.append(y)
            order.append(pos)
        y = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
        order = np.concatenate(order) if len(order) > 1 else order[0]
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size, dtype=order.dtype)
        y = mx.unflatten(y[mx.array(inv)], 0, tuple(inds.shape))
        self._note_pooled_use(telem, flat)
        return y.squeeze(-2)

    def _experts_pooled_split(self, x: mx.array, inds: mx.array, telem=None, pred=None) -> mx.array:  # noqa: PLR0915
        """`_experts_pooled` for B > 1 decode rows (`with_residual_rows`), hits first.

        Batched decode, single wave, direct landing (`pool.split_wants`): right before the fill,
        the pool hands back the ids already servable, and their pairs are dispatched as a first
        wave that runs on the GPU while the fill reads; the rest follow as a second wave once it
        returns. Every pair is computed by the same kernels with the same flags (sort and sorted
        gather are decided on the full call; a call that takes the segment GEMM is not split), so
        the output is `_experts_pooled`'s bit for bit. Any other call runs `_experts_pooled`'s
        steps unchanged.
        """
        t0 = perf_counter()
        if pred:
            mx.eval(inds, *(a for pair in pred for a in pair))  # still the one host sync
        inds_np = np.asarray(inds).astype(np.int64, copy=False)  # the per-layer host sync
        timing = self.pool.timing
        if timing is not None:
            timing.router_sync_s += perf_counter() - t0
        k = inds.shape[-1]
        flat = inds_np.reshape(-1)
        do_sort = True  # B > 1 rows
        seg = self._use_seg_pooled(flat, do_sort)
        srt_ok = not self.paths.pair_gathers
        xe = mx.expand_dims(x, (-2, -3)).flatten(0, -3)  # [N, 1, D]
        wave1: list = []
        # `pred` is [] on the last layer: it harvests, but predicts nothing further
        prefetch = pred is not None
        # the segment GEMM is stock's sorted gather on a NAX device, whose bits depend on the rows
        # it is given: a call that takes it (never batched decode at 256 experts) stays one wave
        if not seg and self.pool.split_wants(x):
            pair_gids = flat + self.layer_idx * self.pool.num_experts

            def on_ready(ready_gids: np.ndarray, ready_slots: np.ndarray) -> None:
                pos = np.flatnonzero(np.isin(pair_gids, ready_gids))
                if pos.size:
                    o = np.argsort(ready_gids)
                    slots = ready_slots[o][np.searchsorted(ready_gids[o], pair_gids[pos])]
                    y1, pos1 = self._pooled_wave(xe, k, pos, slots, seg, srt_ok)
                    mx.async_eval(y1)  # runs while the fill reads
                    wave1.append((y1, pos1, pos, slots))

            segments = self.pool.segments_split(self.layer_idx, flat, prefetch, on_ready)
        else:
            segments = self.pool.segments(self.layer_idx, flat, prefetch=prefetch)
        if pred and len(segments) == 1:
            from jitengine_qwen3_6_35b_a3b_m5.moe.prefetch import rank

            pool = self.pool
            hz = pool.prefetch.horizon
            pool.prefetch_issue(
                self.layer_idx,
                [rank(np.asarray(i), np.asarray(p), pool.num_experts, hz) for i, p in pred],
            )
        outs, order = [], []
        if wave1:
            # hits first: wave 1 is in flight; wave 2 is every pair the fill made resident
            (y1, pos1, ready_pos, ready_slots), ((_, slots_all),) = wave1[0], segments
            if not np.array_equal(slots_all[ready_pos], ready_slots):
                raise RuntimeError("a first-wave pair's slot moved during the fill")
            rest = np.ones(flat.size, dtype=bool)
            rest[pos1] = False
            pos2 = np.flatnonzero(rest)
            y2, pos2 = self._pooled_wave(xe, k, pos2, slots_all[pos2], seg, srt_ok)
            outs, order = [y1, y2], [pos1, pos2]
            self.pool.note_split(pos1.size)
        else:
            multi = len(segments) > 1
            for pos, slots in segments:
                y, pos = self._pooled_wave(xe, k, pos, slots, seg, srt_ok)
                if multi:
                    mx.eval(y)  # this wave must finish before the next fetch reuses its slots
                outs.append(y)
                order.append(pos)
        y = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
        order = np.concatenate(order) if len(order) > 1 else order[0]
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size, dtype=order.dtype)
        y = mx.unflatten(y[mx.array(inv)], 0, tuple(inds.shape))
        self._note_pooled_use(telem, flat)
        return y.squeeze(-2)

    def _pooled_wave(
        self, xe: mx.array, k: int, pos: np.ndarray, slots: np.ndarray, seg: bool, srt_ok: bool
    ) -> tuple:
        """One wave's pairs (`pos` into the call's flat pairs, at `slots`), sorted by slot, as
        `_experts_pooled`'s loop body computes them: returns (outputs [n, 1, D], the sorted
        positions)."""
        srt = np.argsort(slots, kind="stable")
        pos, slots = pos[srt], slots[srt]
        xw = xe[mx.array(pos // k)]
        idx = mx.array(slots.astype(np.uint32))
        if seg:
            from jitengine_qwen3_6_35b_a3b_m5.kernels.gather_qmm_prefill import seg_gather_qmm

            n = xw.shape[0]
            xs = xw.reshape(n, -1)
            up, gate = (
                seg_gather_qmm(xs, p, idx).reshape(n, 1, -1) for p in (self.up_proj, self.gate_proj)
            )
            dn = self.down_proj
            h = swiglu(gate, up).reshape(n, -1)
            y = seg_gather_qmm(h, dn, idx).reshape(n, 1, -1)
        else:
            up = self.up_proj.gather(xw, idx, sorted_indices=srt_ok)
            gate = self.gate_proj.gather(xw, idx, sorted_indices=srt_ok)
            y = self.down_proj.gather(swiglu(gate, up), idx, sorted_indices=srt_ok)
        return y, pos

    def _use_seg_pooled(self, flat: np.ndarray, do_sort: bool) -> bool:
        """Whether the pooled pairs take the segment GEMM, as the resident layer takes the tiled GEMM."""
        seg = (
            self.paths.seg_prefill
            and do_sort
            and flat.size >= 16
            and flat.size // self.pool.num_experts >= 4  # the resident layer's gather_qmm_rhs case
            and all(
                p.bits == 3 and p.group_size == 64
                for p in (self.up_proj, self.gate_proj, self.down_proj)
            )
        )
        return seg

    def _note_pooled_use(self, telem, flat: np.ndarray) -> None:
        """Report the pair and distinct-expert counts of this call to the telemetry collector."""
        if telem is not None and telem.collect:
            telem.note(int(flat.size), int(np.unique(flat).size))

    def __call__(self, x: mx.array, telem=None, rows: bool = False, pre_in=None):
        """MoE block output; with `rows=True`, x [B, 1, D] rows each reproduce their solo result."""
        dense = self._dense_for(rows)
        logits, sg_logit = self._route_logits(x, dense)
        inds, scores = self._route_top_k(logits)
        pred = self._predict_ahead(x, dense)
        pre, shared = self._shared_expert(x, inds, rows, dense, pre_in)
        if (
            self.pool is not None
            and self.strategies.speculative
            and inds.shape[0] == 1
            and inds.size < 64
        ):
            sg = mx.sigmoid(sg_logit)
            e = self._experts_pooled_spec(x, inds, telem, extra=(scores, shared, sg))
            return (e * scores[..., None]).sum(axis=-2) + sg * shared
        if rows and self.paths.rows_exact and x.shape[0] > 1 and self._rows_ok():
            y = self._rows_experts(x, inds, scores)
        elif pre is not None:
            y = self._prescaled_experts(x, inds, scores, pre, telem)
        elif self._use_exact(x, inds):
            y = self._exact_experts(x, inds, scores, telem)
        else:
            e = self.experts(x, inds, telem, pred)
            y = (e * scores[..., None]).sum(axis=-2)
        return y + mx.sigmoid(sg_logit) * shared

    def _predict_ahead(self, x: mx.array, dense):
        """The next layers' routers on this layer's MoE input, lazily: per layer ahead, each row's
        top-k expert ids [B, 1, k] and their softmax probabilities (float32). None unless the pool
        prefetches this call (batched decode, prefetch on); [] on the last layer, which only
        harvests. The graph joins this layer's router evaluation, so it costs no extra host
        sync."""
        pool = self.pool
        if pool is None or not pool.prefetch_wants(x):
            return None
        cfg = pool.prefetch
        out = []
        for nb in self.ahead[: cfg.horizons]:
            logits, _ = nb._route_logits(x, dense)
            gates = mx.softmax(logits, axis=-1, precise=True)
            ids = topk(gates, nb.top_k, kernel=nb.paths.exact_topk)  # the router's own top-k
            out.append((ids, mx.take_along_axis(gates, ids, axis=-1).astype(mx.float32)))
        return out

    def _dense_for(self, rows: bool) -> object:
        """The projection selector: each projection's solo-row path when `rows`, else the projection itself."""
        dense = (lambda lin: lin.rows) if rows else (lambda lin: lin)
        return dense

    def _route_logits(self, x: mx.array, dense) -> tuple:
        """The router logits and the shared expert's gate logit, from the fused router or the two gates."""
        if self.router is not None:
            logits, sg_logit = dense(self.router)(x)
        else:
            logits, sg_logit = dense(self.gate)(x), dense(self.shared_gate)(x)
        return logits, sg_logit

    def _route_top_k(self, logits: mx.array) -> tuple:
        """The top-k expert indices and their scores (renormalized when `norm_topk`)."""
        gates = mx.softmax(logits, axis=-1, precise=True)
        k = self.top_k
        inds = topk(gates, k, kernel=self.paths.exact_topk)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return inds, scores

    def _shared_expert(self, x: mx.array, inds: mx.array, rows: bool, dense, pre_in) -> tuple:
        """The shared expert's output, and the activation pre-scale when it is shared with the routed gate/up."""
        # built before the experts so the speculative path can dispatch it with the gather
        pre = None
        if (
            self.paths.moe_prescaled
            and (not rows or x.shape[0] == 1)
            and self.shared_gu is not None
            and self._use_exact(x, inds)
            and self.gate_up.lin.bits == 3
            and self.shared_gu.lin.prescaled_ok_solo()
            and self._rows_ok()
        ):
            # one activation pre-scale shared by the shared expert's gate/up and the routed gate/up
            from jitengine_qwen3_6_35b_a3b_m5.kernels.qmv_prescaled import prescale

            x2 = x.reshape(1, -1)
            pre = pre_in if pre_in is not None else prescale(x2)
            sgp, sup = mx.split(
                self.shared_gu.lin._prescaled(x2, pre=pre).reshape(*x.shape[:-1], -1),
                self.shared_gu.cuts,
                axis=-1,
            )
            shared = dense(self.shared_down_proj)(swiglu(sgp, sup))
        elif self.shared_gu is not None:
            sgp, sup = dense(self.shared_gu)(x)
            shared = dense(self.shared_down_proj)(swiglu(sgp, sup))
        else:
            sgp, sup = dense(self.shared_gate_proj)(x), dense(self.shared_up_proj)(x)
            shared = dense(self.shared_down_proj)(swiglu(sgp, sup))
        return pre, shared

    def _rows_experts(self, x: mx.array, inds: mx.array, scores: mx.array) -> mx.array:
        """The weighted routed output for a batch of rows, each reproducing its solo result."""
        B = x.shape[0]
        if self.paths.rows_prescaled:
            # prescaled gate+up (fused SwiGLU), threadgroups per (row, expert) pair, then a
            # one-simdgroup-per-expert down; rps and dedup change only scheduling (the same
            # adds per lane). One threadgroup per pair rather than per distinct expert: the
            # expert most rows share (about 5 of 8 per layer, served) no longer runs its rows
            # back to back. Served 8-row step on the M2: 127.1 -> 123.65 ms, twice.
            from jitengine_qwen3_6_35b_a3b_m5.kernels.expert_qmv_prescaled import (
                expert_gate_up_prescaled_rows,
            )

            fi = inds.reshape(-1).astype(mx.uint32)
            h = expert_gate_up_prescaled_rows(
                x.reshape(B, -1),
                self.gate_up.lin,
                inds.reshape(B, -1),
                rps=16 if B >= 4 else 8,
                dedup=False,
            )
            y = _ee.expert_down_exact_par(
                h, self.down_proj, fi, scores.reshape(-1), rows=B, rps=8
            ).reshape(x.shape)
        else:
            from jitengine_qwen3_6_35b_a3b_m5.kernels import expert_rows as _er

            y = _er.experts_rows_exact(
                x.reshape(B, -1),
                self.gate_up.lin,
                self.down_proj,
                inds.reshape(B, -1),
                scores.reshape(B, -1),
            ).reshape(x.shape)
        return y

    def _prescaled_experts(
        self, x: mx.array, inds: mx.array, scores: mx.array, pre, telem
    ) -> mx.array:
        """The weighted routed output of one row with the shared activation pre-scale."""
        from jitengine_qwen3_6_35b_a3b_m5.kernels.expert_qmv_prescaled import (
            expert_gate_up_prescaled,
        )

        fi = inds.reshape(-1).astype(mx.uint32)
        h = expert_gate_up_prescaled(x.reshape(1, -1), self.gate_up.lin, fi, pre=pre)
        y = _ee.expert_down_exact_par(h, self.down_proj, fi, scores.reshape(-1), rps=8).reshape(
            x.shape
        )
        if telem is not None and telem.collect:
            telem.note(int(fi.size), int(fi.size))
        return y

    def _exact_experts(self, x: mx.array, inds: mx.array, scores: mx.array, telem) -> mx.array:
        """The weighted routed output of one resident decode row by the exact expert kernels."""
        fi = inds.reshape(-1)
        h = _ee.expert_gate_up_exact(x.reshape(-1), self.gate_up.lin, fi)
        y = _ee.expert_down_exact(h, self.down_proj, fi, scores.reshape(-1)).reshape(x.shape)
        if telem is not None and telem.collect:
            telem.note(int(fi.size), int(fi.size))
        return y

    _exact_ok = None

    def _use_exact(self, x: mx.array, inds: mx.array) -> bool:
        """One resident decode row whose stacks meet expert_solo.supported (checked once)."""
        if (
            not self.paths.exact_experts
            or self.pool is not None
            or self.gate_up is None
            or inds.shape[:-1] != (1, 1)
        ):
            return False
        if self._exact_ok is None:
            self._exact_ok = _ee.supported(self.gate_up.lin, self.down_proj, x.dtype)
        return self._exact_ok

    def prefill_parts(self, x: mx.array):
        """__call__'s router and shared expert for x [1, S, D]: (inds, scores, sg_logit, shared)."""
        logits, sg_logit = self.gate(x), self.shared_gate(x)
        gates = mx.softmax(logits, axis=-1, precise=True)
        k = self.top_k
        inds = topk(gates, k, kernel=self.paths.exact_topk)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        if self.shared_gu is not None:
            sgp, sup = self.shared_gu(x)
        else:
            sgp, sup = self.shared_gate_proj(x), self.shared_up_proj(x)
        shared = self.shared_down_proj(swiglu(sgp, sup))
        return inds, scores, sg_logit, shared

    @staticmethod
    def prefill_combine(e: mx.array, scores, sg_logit, shared):
        """__call__'s tail: e [1, S, k, D] routed outputs -> the block output."""
        y = (e * scores[..., None]).sum(axis=-2)
        return y + mx.sigmoid(sg_logit) * shared

    def prefill_experts_merged(self, xs: list, inds: list) -> list:
        """Routed experts for several chunks in one sorted segment gather (seg_gather_qmm).

        MMA rows are independent, so each chunk's output equals `experts()` on that chunk alone.
        """
        from jitengine_qwen3_6_35b_a3b_m5.kernels.gather_qmm_prefill import seg_gather_qmm

        k = self.top_k
        D = xs[0].shape[-1]
        sizes = [int(i.size) for i in inds]
        flat = mx.concatenate([i.reshape(-1) for i in inds])
        xe = mx.concatenate([x.reshape(-1, D) for x in xs], axis=0)  # [rows, D]
        order = mx.argsort(flat)
        inv = mx.argsort(order)
        idx = flat[order].astype(mx.uint32)
        xs_sorted = xe[order // k]
        lin, dn = self.gate_up.lin, self.down_proj
        P = int(idx.size)
        gu = seg_gather_qmm(xs_sorted, lin, idx).reshape(P, 1, -1)
        gate, up = mx.split(gu, self.gate_up.cuts, axis=-1)
        h = swiglu(gate, up)
        y = seg_gather_qmm(h.reshape(P, -1), dn, idx)[inv]  # [P, D]
        outs, o = [], 0
        for ii, n in zip(inds, sizes):
            outs.append(y[o : o + n].reshape(*ii.shape, -1))
            o += n
        return outs

    def merged_ok(self, total_pairs: int) -> bool:
        return (
            self.paths.seg_prefill
            and self.pool is None
            and self.gate_up is not None
            and self.router is None
            and total_pairs >= 16
            and total_pairs // self.gate_up.lin.weight.shape[0] >= 4
            and self.gate_up.lin.bits == 3
            and self.down_proj.bits == 3
        )

    _rows_ok_v = None

    def _rows_ok(self) -> bool:
        if self._rows_ok_v is None:
            from jitengine_qwen3_6_35b_a3b_m5.kernels import expert_rows as _er

            self._rows_ok_v = (
                self.pool is None
                and self.gate_up is not None
                and _er.supported(self.gate_up.lin, self.down_proj)
            )
        return self._rows_ok_v

    def _experts_pooled_spec(self, x: mx.array, inds: mx.array, telem=None, extra=()) -> mx.array:
        """The pooled single-row gather, dispatched before the router's host sync.

        On a full hit the result is bit-identical to the synchronous path; on a miss it is discarded
        and recomputed after the fetch (wave by wave when the row's distinct experts exceed the
        mapped pool, `_spec_waves`). Eviction-safe: `ensure` protects this call's hits, and rows
        that read clamped slot 0 are discarded.
        """
        pool = self.pool
        off = self.layer_idx * pool.num_experts
        mx.async_eval(inds)  # buffer 1: the router
        slots_dev = mx.take(pool.device_slot_table(), inds + off)
        xe = mx.expand_dims(x, (-2, -3))
        up = self.up_proj.gather(xe, slots_dev, sorted_indices=False)
        gate = self.gate_proj.gather(xe, slots_dev, sorted_indices=False)
        y_spec = self.down_proj.gather(swiglu(gate, up), slots_dev, sorted_indices=False).squeeze(
            -2
        )
        mx.async_eval(y_spec, *extra)  # buffer 2: gather + shared expert
        t0 = perf_counter()
        flat = np.asarray(inds).astype(np.int64, copy=False).reshape(-1)  # the host sync
        if pool.timing is not None:
            pool.timing.router_sync_s += perf_counter() - t0
        all_hit = pool.all_resident(flat + off)
        segments = pool.segments(self.layer_idx, flat)  # accounting (+ the fetch on a miss)
        if telem is not None and telem.collect:
            telem.note(int(flat.size), int(np.unique(flat).size))
        pool.spec_calls = getattr(pool, "spec_calls", 0) + 1
        if all_hit:
            return y_spec
        pool.spec_misses = getattr(pool, "spec_misses", 0) + 1
        if len(segments) != 1:
            return self._spec_waves(x, inds, segments)
        idx = mx.array(segments[0][1].reshape(inds.shape).astype(np.uint32))
        up = self.up_proj.gather(xe, idx, sorted_indices=False)
        gate = self.gate_proj.gather(xe, idx, sorted_indices=False)
        return self.down_proj.gather(swiglu(gate, up), idx, sorted_indices=False).squeeze(-2)

    def _spec_waves(self, x: mx.array, inds: mx.array, segments) -> mx.array:
        """`_experts_pooled_spec`'s miss when the row's distinct experts exceed the mapped pool (a
        pool under one call: a few-layer model's minimum pool, or one a prefetch reserve shrank):
        the same per-pair gathers, wave by wave, each evaluated before the next wave's fetch may
        evict its slots. Each pair's result is the one-wave path's (one GEMV per pair)."""
        k = inds.shape[-1]
        xe = mx.expand_dims(x, (-2, -3)).flatten(0, -3)  # [pairs / k, 1, D]
        outs, order = [], []
        for pos, slots in segments:
            idx = mx.array(slots.astype(np.uint32))
            xw = xe[mx.array(pos // k)]
            up = self.up_proj.gather(xw, idx, sorted_indices=False)
            gate = self.gate_proj.gather(xw, idx, sorted_indices=False)
            y = self.down_proj.gather(swiglu(gate, up), idx, sorted_indices=False)
            mx.eval(y)
            outs.append(y)
            order.append(pos)
        order = np.concatenate(order)
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size, dtype=order.dtype)
        y = mx.concatenate(outs, axis=0)[mx.array(inv)]
        return mx.unflatten(y, 0, tuple(inds.shape)).squeeze(-2)
