# Qwen3.6-35B-A3B on a 16 GB M5

An OpenAI-compatible server for Qwen3.6-35B-A3B with 3-bit weights, tuned on a 16 GB M5 MacBook within 8 GiB.

- **32.5 tok/s in total for eight agents** on the scored prompts, against 18.7 for the
  [M2 build](../qwen3.6-35b-a3b-m2) it started from, on the same Mac in the same 8 GiB.
- **13.6 tok/s for one user** on a greedy 512-token reply, against 10.2 for the M2 build and 5.5 for
  llama.cpp with one slot. llama.cpp with eight slots grew swap in both runs, so the client marked them invalid, and
  mlx-lm ran out of GPU memory.
- Made for a Mac with 16 GB. The model (15.2 GB) does not fit in 8 GiB, so most experts stream from an expert pack
  on the SSD. On other Macs it checks its custom kernels against stock MLX when it loads, and runs stock MLX for
  any that disagree.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/serve-qwen36-m5-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/serve-qwen36-m5-light.svg">
    <img src="../../assets/serve-qwen36-m5-light.svg" width="100%" alt="Bar charts of decode speed in tok/s on a 16 GB M5 within 8 GiB. One user, greedy 512-token reply: this engine 13.6, the M2 build 10.2, llama.cpp with one slot 5.5. Eight agents, total over eight requests on held-out prompts: this engine 28.8, the M2 build 18.8. llama.cpp with eight slots has no valid run within 8 GiB, and mlx-lm runs out of memory on this Mac.">
  </picture>
</p>

## Quick start

You need Python 3.14 or newer, 15.2 GB of disk for the model and 14.1 GB for its expert pack. From this directory:

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install ../../runtime ../qwen ../qwen3.6-35b-a3b '.[download]'
hf download andrevp/Qwen3.6-35B-A3B-3bit-MLX --revision 794408c4b69a90c9a7b96d3fce6949cccf08df85 \
    --local-dir ~/models/Qwen3.6-35B-A3B-3bit
jitengine-qwen3.6-35b-a3b-m5 serve --model-path ~/models/Qwen3.6-35B-A3B-3bit --build-expert-pack
```

`serve` with no `--model-path` fetches the checkpoint above, at that revision, into the Hugging Face cache on its first run, so the `hf download` line is optional. `--model-path` takes a model id (`org/name` or `org/name@revision`) as well as a directory, in `serve`, `inspect` and `pack`; a directory is used as it is, and an id with no revision runs the revision this build pins for it, else `main`.

On a Mac with 16 GiB of RAM or less, `serve` with no `--profile` takes the `16gb-m5` profile's values: an 8 GiB
budget, with the experts that do not fit streamed from the SSD. The first start writes the expert pack to
`~/.cache/jitengine`. Close most apps first. Then point any OpenAI client at `http://127.0.0.1:8080/v1`:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages": [{"role": "user", "content": "Hello!"}], "stream": true}'
```

For a coding agent, add `--max-context 32768 --prefix-cache-mib 1024` to `serve`, then run
[`jit-launch pi`](../../launch), or `claude`, `codex` or `opencode`. The 1 GiB prefix cache lets each turn read only the
new part of its prompt. Both come out of the same budget: at 8 GiB they leave 774 expert slots and turn prefetch off.
We did not benchmark agents on the M5.

## Results

Decode speed in tok/s on a 16 GB M5 MacBook, 3-bit, within 8 GiB.

| Server | 1 user | 8 agents | 8 agents, held out | Same-output check |
|:--|--:|--:|--:|:--|
| **This engine** | **13.6** | **32.5** | **28.8** | not run here; same greedy-512 hash as the M2 build |
| The M2 build (`2c34508`), offload, 8 GiB | 10.2 | 18.7 | 18.8 | not run here; passes on the M2 |
| llama.cpp `620d2225c`, 1 slot | 5.5 | | | not run |
| llama.cpp `620d2225c`, 8 slots | | no valid run | no valid run | not run |
| llama.cpp `620d2225c`, 1 slot + MTP | can't run it | | | |
| mlx-lm 0.31.3 | out of memory | out of memory | out of memory | it is the reference |

"8 agents" is the total over eight requests at once on the scored prompts, the benchmark's own draw, and "held out"
uses prompts absent from that draw. The one-user column is a greedy 512-token reply. Every number came through the
same benchmark client, and this engine and the M2 build ran at their defaults (8 slots, 8K context). llama.cpp ran a
3-bit GGUF of about the same size; with 8 slots its footprint reached 8.5 GB and 11.0 GB and swap grew, so the client
marked both runs invalid. Its GGUF has no MTP layers, so `--spec-type draft-mtp` cannot start. mlx-lm loads the whole
model and ran out of GPU memory, so the same-output check, which compares greedy output with mlx-lm's, could not run
on this Mac. Instead, every kept build gives the same greedy-512 hash as the M2 build, `44e24c591fc59187`, and the M2
build passes that check on the M2.
[DETAILS.md](DETAILS.md#results) has how each server ran.

## Why it's fast

At 8 GiB only part of the model fits, so decoding waits on the SSD. In the M2 build's eight-request step on this Mac,
207.9 of 353.5 ms went to reading missing experts with the GPU idle, at 6.43 GB/s, close to the 6.71 GB/s this SSD
reaches for the pattern. Reads could not get much faster, so the tuning run kept changes that read less and that
read while the GPU works, and the total for eight agents went from 17.8 to 32.1 tok/s on the scored prompts in the
sessions that kept them. Three of them:

1. More experts stay in memory. The `16gb-m5` profile sizes its scratch, host and safety allowances from the
   footprint measured at the worst case it admits, and gives what is left to the expert pool: 3,285 of 10,240
   experts instead of 2,471. An eviction rule sized to the pool keeps the experts that batched decode reuses.
   Together, missing experts per step fell from 983 to 496.
2. The next layer's experts are read ahead. Layer L+1's router runs on layer L's input in the same pass, and up to
   13 of the experts it predicts are read into 16 slots that no kernel reads until the read lands. Demand reads per
   step fell from 491 to 291, and the wait for them from 111.7 to 74.4 ms.
3. Experts already in memory run first. In each layer, the pairs whose experts are resident go to the GPU before the
   missing ones are read, and the rest follow. The step fell from 191 to 161 ms, with the same output bit for bit.

Prefetch and the split run only in batched decode, so they give one user nothing. One user went from 9.2 to 12.9
tok/s in those sessions, through the larger pool, the eviction rule and a cheaper way to pick the expert to evict.
[DETAILS.md](DETAILS.md#why-its-fast-in-more-detail) lists the kept changes that were measured, in order.

## Options

`serve --help` lists every option. The ones you would set:

| Option | Default | What it sets |
|:--|:--|:--|
| `--profile` | none: the built-in defaults, which follow the Mac's RAM: `16gb-m5`'s values at 16 GiB or less, else the M2 build's (`24gb-static`'s, prefetch off) | `16gb-m5` (8 GiB, experts read from the SSD, smaller allowances, expert prefetch on), `24gb-static` (18 GiB, with the model in memory when it fits) or `24gb-adaptive` (experts read from the SSD) |
| `--memory-budget-gib` | 8 at 16 GiB of RAM or less, else 18 | the most memory the server may use |
| `--max-slots` | 8 | requests decoded at once |
| `--max-context` | 8192 | prompt plus output tokens |
| `--prefetch-cap N` | 13 at 16 GiB of RAM or less, else 0 | experts of the next layer read ahead per layer in batched decode; 0 turns prefetch off |
| `--host`, `--port` | `127.0.0.1`, `8080` | where the server listens |
| `--allowed-host NAME` | none | a host name clients may use besides `localhost`, IP literals and `--host` (repeatable); a request naming any other host, or sent by a browser page of another origin, gets 403 |

[DETAILS.md](DETAILS.md) has the rest: every option and subcommand, the profiles, how to reproduce
the numbers, and the Macs it was tested on.

## Test

```bash
pip install ../../runtime ../qwen ../qwen3.6-35b-a3b '.[dev]' && pytest     # the Metal and end-to-end tests skip without Metal or the checkpoint
```

A pass is every test passing or skipping. With the checkpoint, the end-to-end test checks that greedy output hashes
to `44e24c591fc59187`, the M2 build's hash. It needs 24 GB; on the 16 GB M5 the same client gave that hash from the
default offload server. [`tests/README.md`](tests/README.md) says what each suite checks.

Built with [SkyDiscover](https://skydiscover-ai.github.io/).
