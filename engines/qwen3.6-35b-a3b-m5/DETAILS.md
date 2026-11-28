# Qwen3.6-35B-A3B on a 16 GB M5: details

The [README](README.md) has the quick start and the results. This page has the rest.

- [Install](#install)
- [Server](#server)
- [Options](#options)
- [Results](#results)
- [Why it's fast, in more detail](#why-its-fast-in-more-detail)
- [Measure it yourself](#measure-it-yourself)
- [Tested on](#tested-on)

## Install

From this directory, with Python 3.14 or newer:

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install ../../runtime ../qwen ../qwen3.6-35b-a3b '.[download]'          # mlx 0.32.2, numpy, transformers, jinja2 and the hf CLI
hf download andrevp/Qwen3.6-35B-A3B-3bit-MLX --revision 794408c4b69a90c9a7b96d3fce6949cccf08df85 \
    --local-dir ~/models/Qwen3.6-35B-A3B-3bit                                     # 15.2 GB
jitengine-qwen3.6-35b-a3b-m5 doctor                    # checks the Mac
```

Or convert it yourself with mlx-lm 0.31.3, which `pip install '.[benchmark]'` installs. The quantization is the
same, but the numbers here come from the download:
`mlx_lm.convert --hf-path Qwen/Qwen3.6-35B-A3B -q --q-bits 3 --q-group-size 64`.

The model needs more memory than this build's 8 GiB, so it reads experts from an expert pack: the 10,240 experts
rewritten into one 14.1 GB file, one record of 1,376,256 bytes each. `serve --build-expert-pack` writes it on the first
start, or `jitengine-qwen3.6-35b-a3b-m5 pack --model-path ~/models/Qwen3.6-35B-A3B-3bit` beforehand. Reads from the
pack, on demand and prefetch, have no deadline, so a read the SSD never finishes stalls the batch while `/health`
still reports `ok`.

## Server

```bash
jitengine-qwen3.6-35b-a3b-m5 serve --model-path ~/models/Qwen3.6-35B-A3B-3bit --build-expert-pack
```

The server listens on `127.0.0.1:8080` (`/v1/chat/completions`, `/v1/completions`, `/health`,
`/stats`). It prints its memory plan before reading any weight and refuses a plan that does not fit.
On the 16 GB M5 the plan gives 1.012 GiB to the dense weights, 4.211 GiB to 3,285 of the 10,240 experts (32.1%),
0.696 GiB to recurrent state, 0.625 GiB to the KV cache, 0.125 GiB each to the prefix store and the allocator cache,
and 0.375, 0.625 and 0.206 GiB to the scratch, host and safety allowances: 7.999 GiB of the 8.000 GiB cap.
`--log-level debug` prints more, and `warning` only what needs attention. `/stats` adds this build's
`step_timing` (where the model thread's time goes per step kind: waiting on expert reads, waiting on the GPU, the
rest) and `expert_prefetch_*` (the prefetch settings, and the records issued, used and wasted). A resize of the
expert pool neither charges nor counts the prefetch reads still in flight, but the engine never resizes with one in
flight: every step waits for its prefetches before it ends, and a resize runs only while the server is idle.

### Coding agents

A chat request's `tools` go to the checkpoint's template, and the calls in the
reply come back as OpenAI `tool_calls`. The same port serves the Anthropic Messages API
(`/v1/messages`, `/v1/messages/count_tokens`) and OpenAI's Responses API (`/v1/responses`) on the
same chat, so Claude Code, Codex, OpenCode and Pi run on it ([`launch/`](../../launch) has the setup, and `jit-launch`).
An agent needs more than the 8K default: `--max-context 32768` raises the most tokens (prompt plus output) a request
may hold to 32768. `/v1/models` reports what a request may hold as `max_model_len`, which the launcher sizes the
agent's context to.

Each turn of an agent re-sends the conversation so far. The prefix cache keeps each prompt's snapshot at its last
256-token boundary, and the next turn reads only what is new. A snapshot costs about 20 KB a token plus 61 MiB of
recurrent state. The default 128 MiB holds prompts of about 3K tokens, so for an agent's longer prompts, serve with
`--prefix-cache-mib 1024`. The larger cache and context come out of the same budget as the expert pool: at 8 GiB they
leave 774 expert slots, so prefetch is off, and at 10 GiB 2,334, with prefetch on. We did not benchmark agents on the
M5.

### Profiles

`16gb-m5` is this build's profile, measured on the 16 GB M5:

| Key | Value |
|:--|:--|
| memory budget | 8 GiB, with 6 GiB left to macOS |
| mode, memory policy | offload, static |
| requests, queue, context | 8 at once, 16 waiting, 8192 tokens |
| prefill chunk, prefix cache, allocator cache | 256 tokens, 128 MiB, 128 MiB |
| scratch, host, safety allowances | 384 MiB, 640 MiB, 211 MiB (the M2 build: 1 GiB, 768 MiB, 512 MiB) |
| expert prefetch (`tuning`) | cap 13, horizon 32, policy `pubreq`: 16 reserve slots |

With no `--profile`, the built-in defaults follow the host's RAM, read once with `sysconf` (`memory/budget.py`,
`engine/args.py` `host_defaults`): on a Mac with 16 GiB or less they are the `16gb-m5` values, prefetch included;
on a larger Mac they are the M2 build's (`24gb-static`'s values, prefetch off). Nothing detects the chip. A named
profile resolves the same on every Mac: `24gb-static` and `24gb-adaptive` keep the M2 build's allowances and leave
prefetch off.

The smaller allowances come from the footprint the server reached, not from estimates. Before they shrank, the
eight-request scored decode was the worst case the defaults admit (6.79 GB at its peak, against 5.89 GB for a cold
8K-token prompt), and the bytes they freed went to the expert pool: 3,285 slots instead of 2,471. Every scored run
of a kept build peaked at 7.92 GB or less, against the 8.59 GB that 8 GiB is.

### Less memory, or 4-bit weights

A lower `--memory-budget-gib` leaves fewer experts in memory and reads more from the SSD. The M2 build decodes one
user at 8.2 tok/s at 6 GiB on this Mac. Below 2,202 slots (21.5% of the experts), this build keeps the M2 build's
eviction rule and turns prefetch off. From the default 3,285 slots up, on prefill-heavy traffic, its own rule can
take more misses than the M2 build's: about 6.5% more at the default and up to about 15% more above it. A 4-bit
checkpoint (20.4 GB) runs the same way from its own pack; we did not run one on the M5:

```bash
hf download mlx-community/Qwen3.6-35B-A3B-4bit --revision 38740b847e4cb78f352aba30aa41c76e08e6eb46 \
    --local-dir ~/models/Qwen3.6-35B-A3B-4bit   # 20.4 GB
jitengine-qwen3.6-35b-a3b-m5 pack --model-path ~/models/Qwen3.6-35B-A3B-4bit --output ~/models/qwen36-4bit.experts
jitengine-qwen3.6-35b-a3b-m5 serve --model-path ~/models/Qwen3.6-35B-A3B-4bit --expert-pack-path ~/models/qwen36-4bit.experts
```

## Options

`jitengine-qwen3.6-35b-a3b-m5 serve --help` lists every option. The ones you would set:

| Option | Default | What it sets |
|:--|:--|:--|
| `--model-path` | `andrevp/Qwen3.6-35B-A3B-3bit-MLX` (`serve`; `inspect` and `pack` need one) | a checkpoint directory, or a Hugging Face model id fetched into the Hugging Face cache |
| `--profile` | none: the built-in defaults, which follow the Mac's RAM: `16gb-m5`'s values (prefetch included) at 16 GiB or less, else the M2 build's (`24gb-static`'s, prefetch off) | `16gb-m5` (8 GiB, expert offload, static memory policy, smaller allowances and expert prefetch, see [Profiles](#profiles)), `24gb-static` (18 GiB, static memory policy, and the plan picks resident or offload) or `24gb-adaptive` (expert offload with an adaptive memory policy) |
| `--config` | none | a JSON configuration file; precedence is defaults, then `--profile`, then `--config`, then flags |
| `--print-config` | off | print the resolved configuration and exit; the prefetch options appear under `tuning` |
| `--host`, `--port` | `127.0.0.1`, `8080` | where the server listens |
| `--allowed-host NAME` | none | a host name clients may use besides `localhost`, IP literals and `--host` (repeatable); a request naming any other host, or sent by a browser page of another origin, gets 403 |
| `--mode` | `offload` at 16 GiB of RAM or less, else `auto` | `resident`, `offload` or `auto` |
| `--memory-policy` | `static` | `static` or `adaptive` |
| `--memory-budget-gib` | 8 at 16 GiB of RAM or less, else 18 | the process footprint ceiling in GiB (`--memory-budget-gb` takes decimal GB) |
| `--reserve-system-gib` | 6 | memory left to macOS and other apps |
| `--max-slots` | 8 | concurrent generations |
| `--max-queued` | 16 | waiting requests before the server answers 429 |
| `--max-context` | 8192 | prompt plus output tokens |
| `--prefill-chunk` | 256 | prompt tokens processed per step |
| `--prefix-cache-mib` | 128 | memory for the prefix cache, in MiB |
| `--expert-pack-path` | `~/.cache/jitengine/<checkpoint>-<sha12>.v2.experts` | the expert pack file to read experts from; `<checkpoint>` is the checkpoint directory's name and `<sha12>` the first 12 hex digits of the SHA-256 of its `model.safetensors.index.json` |
| `--build-expert-pack` | off | build a missing or stale expert pack at startup instead of refusing |
| `--preflight-wait` | 60 | seconds to wait for free memory before `serve` refuses |
| `--log-level` | `info` | `debug`, `info` or `warning` |
| `--prefetch-cap N` | 13 at 16 GiB of RAM or less, else 0 (off); 0 under `--profile 24gb-static` or `24gb-adaptive` | experts of the next layer read ahead per layer during batched decode, into cap + 3 reserve slots of the pool; 0 turns it off. Prefetch also stays off on a pool under 21.5% of the experts or one that would leave fewer than 320 (layers x top-k) slots mapped |
| `--prefetch-horizon N` | 32 | the experts to read ahead come from the first N of the next layer's ranked experts |
| `--prefetch-policy` | `pubreq` | what happens to read-ahead experts the next layer did not ask for: `pubreq`, the only value, gives them back |
| `--routing-trace PATH` | off | record every expert-pool lookup to PATH, for `python -m jitengine_qwen3_6_35b_a3b_m5.moe.residency PATH --slots N`, which replays it at any pool size; PATH must not exist |
| `--routing-trace-max-mib N` | 1024 | the most the routing trace file may hold, in MiB; past it the server stops recording and keeps serving, and `/stats` `routing_trace.error` names the cap |

The prefetch options, `--routing-trace` and `--routing-trace-max-mib` are not configuration keys: the built-in
defaults or `--profile`'s `tuning` set the prefetch options, and the flags override them. A trace write that fails
after the cap is reached is neither logged nor shown in `/stats`; the file is still cut back to its last whole buffer.

Other subcommands: `doctor` (checks the Mac), `inspect --model-path M` (checkpoint inventory and
memory plan, without loading weights), `pack` (builds the expert pack) and `status` (health and
memory state of a running server).

Two environment variables say where expert packs live:

- `JITENGINE_QWEN3_6_35B_A3B_M5_PACK_DIR`: the directory for expert packs (default `~/.cache/jitengine`).
- `JITENGINE_QWEN3_6_35B_A3B_M5_EXPERT_PACK`: one expert pack file, in place of the one the directory would name.

## Results

How the [README](README.md#results)'s numbers were measured: decode in tok/s on a 16 GB M5 MacBook (Mac17,2,
`applegpu_g17g`, macOS 26.6.2), 3-bit, within 8 GiB, mlx 0.32.2, on AC power (1 user: greedy, 512 tokens; 8 agents:
total, on the benchmark's prompts and on held-out prompts).

- This engine ran `serve --mode offload --memory-budget-gib 8` (its defaults on this Mac anyway) with the expert pack
  on the internal SSD, on 2026-11-28. Each number is a median, every run valid: 8 agents over 6 runs (29.28 to 33.50),
  held out over 2 runs (28.13 and 29.37), one user over 15 repeats, every one with the greedy-512 hash
  `44e24c591fc59187`. Other sessions' medians were 31.8 to 32.4 on the scored prompts and 13.4 to 14.9 for one user.
- The M2 build's 8-agent numbers come from a separate session, one run each (three repeats scored, one held out): the
  M2 build with only its names changed, `serve --mode offload --memory-budget-gib 8`, default slots and context. Its
  one-user figure, 10.2, was measured on this Mac in a session of its own on 2026-11-24: the M2 build unmodified
  (`2c34508`), at its defaults, offload at 8 GiB; two other sessions measured 10.5 and 9.2. Sessions on this laptop
  differ: the M2 build's one-user figure moved by 14% (9.2 and 10.5) and its held-out total by 22% (15.4 and 18.8, one
  run each), and one build's 8-agent total by up to about 10% on the scored prompts and 13% held out where a session
  has one to three runs, so compare builds only within one session.
- llama.cpp `620d2225c` ran unsloth's `Qwen3.6-35B-A3B-UD-Q3_K_S.gguf` (15.36 GB) with `--fit-target 5000`. With 1
  slot it decoded at 5.5 tok/s. With 8 slots the client marked both runs invalid: they measured 2.39 and 2.15 tok/s,
  but the footprint reached 8.53 and 10.96 GB and swap grew by 4,566 and 2,430 MB. With `--spec-type draft-mtp` the
  server exits at load: the GGUF has no MTP layers.
- mlx-lm 0.31.3 loads the whole 15.2 GB model. It warned that the model needs 14,475 MB against a recommended
  maximum of 12,124 MB on this Mac, then ran out of GPU memory on its first prompt (Metal: `Insufficient Memory`), so
  it has no numbers, and `accuracy.py reference` could not build the same-output check's reference. vllm-mlx and
  vLLM-Metal also load the whole model, over the 8 GiB budget, so they have no row.
- In place of the same-output check, every kept build had to give the M2 build's greedy-512 hash, `44e24c591fc59187`,
  on every repeat. With a seed and a temperature above 0, a request can draw a different token alone
  than in a batch, as in the M2 build: in batched decode, layer 35's 8-bit shared-expert gate runs a two-row kernel
  that rounds a value 2e-7 from a bf16 tie to -2.375 where one row alone gives -2.359375, which in one seeded
  request we ran changes the draw at token 132 (running the gate one row at a time would cost an estimated 1 to 3% per
  step). Greedy output is the same either way. The M2 build passes the same-output check (42 of 42) on the M2.

## Why it's fast, in more detail

The [README](README.md#why-its-fast) has the short version.

- **Decode is bound by the SSD.** At 8 GiB the M2 build holds 2,471 of the 10,240 experts. In its eight-request step
  of 353.5 ms, 207.9 ms went to reading 971 missing experts (1.34 GB) with the GPU idle, and 145.6 ms to GPU work and
  host waits with the SSD idle. It read at 6.43 GB/s while reading, against 6.71 GB/s for this read pattern on this
  SSD (7.0 GB/s streaming), so more read parallelism had at most 4% to give. The levers were fewer misses and
  reading while the GPU works.
- **Residency: a bigger pool, an eviction rule sized to it, and a reserve.** The `16gb-m5` allowances raised the pool
  to 3,285 slots, and misses per eight-request step fell from 983 to 744. The M2 build's rule halves each expert's
  use count every 64 steps; at this pool the rule decays every 4 steps and weights prefill uses at 0.1, so it keeps
  what batched decode reuses, and misses fell to about 496. The rule was chosen by replaying recorded routing traces
  offline at any pool size and rule, which reproduce the server's hits, misses and evictions exactly. Picking the
  victims exactly but with a partition instead of a full sort took 6.65 ms off each eight-request step and 7.5 ms off
  each one-user step, with the same victims. Then the pool was split into mapped slots and a reserve of 16 slots that
  no kernel reads, so a read can land while the GPU works without touching an expert in use.
- **Cross-layer prefetch.** Layer L+1's router runs on layer L's input in the same host wait as layer L's router.
  After layer L's demand reads, up to 13 of the predicted layer L+1 experts that are not resident are read into the
  reserve on two background workers. When layer L+1 asks for one, it moves into the pool in place of the rule's
  victim; the bytes do not move, and one it does not ask for goes back to the reserve. So the index changes as it
  would without prefetch in a pool 16 slots smaller, and prefetch cannot inflate the hit rate. At the scored load,
  199 of 264 read-ahead experts per step were used, demand reads fell from 491 to 291 per step, and the step from
  240.1 to 182.7 ms. Prefetch runs only in batched decode, so it does not change one user's speed.
- **The split path.** In each layer of a batched step, the pairs of request and expert whose experts are resident
  (hits and landed prefetches) are sent to the GPU before the demand reads, and the rest after. Each expert goes
  whole to one of the two waves, and the kernel is chosen once for the whole call, so the output is bit-identical.
  The GPU's wait fell from 103.6 to 66.8 ms per step and the step from 191.1 to 161.4 ms. That wait is now at the
  71.4 ms that forty layer passes take at warm clocks, measured separately, so the GPU side has little left at this
  kernel set. One user's path is byte-identical to the build before.
- After these changes, an eight-request step of about 164 ms is 67.5 ms of GPU wait, 71.2 ms of demand reads, 13.4 ms
  of waiting for prefetches to land and 12.1 ms of the rest.

The run kept these changes, each with the M2 build's greedy-512 hash. Eight agents' total decode
after each change, on the scored prompts and on held-out prompts, each from the session that kept it (the start,
measured in the first change's session, is 17.76 tok/s scored and 15.41 held out; the held-out 25.83 comes from the
next change's session, which measured that build as its baseline):

| Change, in the order the run kept it | Scored | Held out |
|:--|--:|--:|
| Stock's per-pair expert multiply in prefill wherever stock MLX uses the M5's neural accelerators, so every test passes and the greedy hash stays `44e24c591fc59187` | 18.04 | 16.40 |
| Per-step timing in `/stats`, and the routing trace with exact offline replay (off by default) | 18.01 | not run |
| The `16gb-m5` profile: allowances sized from the measured footprint, 3,285 expert slots instead of 2,471 | 20.16 | 20.33 |
| A failed routing-trace write turns tracing off instead of stalling the server (off in the scored command, measured with the row above) | 20.16 | 20.33 |
| An eviction rule that decays every 4 steps instead of 64 and does not count prefill uses | 23.56 | 24.60 |
| The rule sized to the pool (the M2 build's rule below 21.5% of the experts), and exact victim selection by partition | 24.54 | 24.13 |
| The pool split into mapped slots and a 16-slot reserve, and cross-layer prefetch of up to 13 experts per layer | 30.44 | 26.88 |
| Built-in defaults that follow the host's RAM (the `16gb-m5` values at 16 GiB or less), and lint fixes | 30.44 | 25.83 |
| Resident experts first in each batched layer, then the rest after the demand reads | 32.06 | 27.31 |

Each row's numbers were measured beside the build before it, in the same session (the held-out 25.83 beside the build
after it); across sessions the numbers drift, by up to about 10% on the scored prompts and 22% on held-out prompts
(single runs of one repeat), so a row can sit below the one before it on held-out prompts. The held-out figures 20.33,
24.60 and 24.13 are medians of three-repeat runs; the others are runs of one repeat, which is the slowest of the
three, so those rows are not comparable with the rest. Measured on one repeat beside it, the build before the prefetch
row gave 19.90 to its 26.88. One user went from 9.20 tok/s at the start to 12.95 after the split path. The gains came
with the pool (9.15 to 10.50 in that session), the eviction rule (10.13 to 10.91) and the exact victim selection
(11.49 to 12.85); none comes from prefetch, which is off for one user.

The run also built and measured, and did not keep: a two-layer-ahead prefetch with a smaller cap (scored 0.988 of
the build before), the first version of the split path (one user 1.7% slower; the kept version leaves one user's
path byte-identical), and more prefetch workers (no faster per read at 2 to 8 workers). Multi-token prediction stays
off, as in the M2 build: under offload, guessing ahead raises the experts read per generated token (by 14 to 33% in
Flash-Next's M2 build).

## Measure it yourself

[`benchmarks/`](benchmarks) has the client behind every number above (its README lists the file
digests), and the same-output check.

With the server from [Server](#server) running in another terminal:

```bash
pip install '.[benchmark]'
python benchmarks/benchmark.py --model-path ~/models/Qwen3.6-35B-A3B-3bit                        # 8 agents
python benchmarks/benchmark.py --model-path ~/models/Qwen3.6-35B-A3B-3bit --heldout --repeats 1  # held out
python benchmarks/benchmark.py --model-path ~/models/Qwen3.6-35B-A3B-3bit --mode interactive \
    --temperature 0 --max-tokens 512 --repeats 3 --output-json greedy.json    # 1 user; text_sha 44e24c591fc59187
```

Pass `--server-pid <pid>` to have the client sample the server's memory; a run whose footprint or swap grows past the
budget is marked invalid. Quit other apps first, and compare two builds in one session, alternating them.

The same-output check compares greedy output with mlx-lm on the same checkpoint. It caches the reference first, then
checks the running server. mlx-lm loads the whole model, so the reference needs a Mac where it fits; on the 16 GB M5
it runs out of memory:

```bash
python benchmarks/accuracy.py reference --model-path ~/models/Qwen3.6-35B-A3B-3bit
python benchmarks/accuracy.py check --model-path ~/models/Qwen3.6-35B-A3B-3bit --url http://127.0.0.1:8080
```

## Tested on

The engine checks each custom kernel against stock MLX when it loads, and runs stock MLX in place of
any that differs.

| Mac | Memory | Configuration | Greedy-512 hash | Decode, 1 user |
|:--|:--|:--|:--|--:|
| M5 MacBook (`applegpu_g17g`), the measured Mac | 16 GB | offload, `--memory-budget-gib 8`, experts streamed from the SSD | `44e24c591fc59187`, all kernel checks passed | 13.6 tok/s |

On the M5, mlx 0.32.2 runs stock's prefill multiplies on the GPU's neural accelerators (`qmm_t_nax`,
`gather_qmm_rhs_nax`), which sum in another order than the M2 build's custom prefill kernels. The M2 build therefore
failed five of its tests here and turned its custom expert prefill off. This build reads which kernel stock
dispatches from stock's own results (`kernels/stock_dispatch.py`), runs its custom prefill kernels only where
stock takes the same path, and elsewhere computes every expert with stock's per-pair multiply in both resident and
offload mode, so offload gives the resident tokens and the greedy hash stays the M2's. This build's unit and
Metal tests pass on the 16 GB M5 (460 passed, 3 skipped).

The M2 build was measured on this Mac too, unmodified (`2c34508`) at its defaults, in one session on 2026-11-24:
offload at 8 GiB gave 10.2 tok/s and at 6 GiB 8.2, each with `44e24c591fc59187` on 3 of 3 repeats. This build has not
been run on other Macs. On a Mac with more than 16 GiB its defaults are the M2 build's, with prefetch off. If you run
it on another Mac, send `doctor --json` and the end-to-end test's output, and we will add a row.
