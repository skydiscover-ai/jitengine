# Tests

From the engine's directory:

```bash
pip install ../../runtime ../qwen ../qwen3.6-35b-a3b '.[dev]' && pytest
```

A pass is every test passing or skipping. With the checkpoint, the end-to-end test checks that greedy output hashes to `44e24c591fc59187`, the M2 build's hash.

| Suite | Checks | Needs |
|:--|:--|:--|
| `tests/unit` | the planner, CLI, configuration (including the built-in defaults that follow the host's RAM, and the `16gb-m5` prefetch tuning), server, scheduler, expert pool and packs, the residency index with its eviction rule, prefetch reserve, routing trace and replay, and the per-step timing in `/stats` | nothing; the tests that run MLX use its CPU build on a machine without an Apple GPU (`pip install 'mlx[cpu]==0.32.2'`) |
| `tests/metal` | each custom kernel against stock MLX, which kernel stock dispatches on this GPU, and the engine on tiny generated checkpoints, token for token: batched against solo, a prefix hit against a cold prompt, offload against resident, resident experts first against one wave, and a routing trace replaying the pool's hits, misses and evictions exactly | a Mac with Metal |
| `tests/e2e` | the greedy-512 test: it starts `serve --profile 24gb-static` and `benchmarks/benchmark.py`, and checks every repeat's text hash, every load-time kernel check, and each dense kernel's per-shape checks, from `/stats` | the 3-bit checkpoint, `pip install ../../runtime ../qwen ../qwen3.6-35b-a3b '.[dev,benchmark]'`, and 24 GB of memory for `24gb-static`; on the 16 GB M5 we ran the same client against the default offload server instead |

A suite skips what it cannot run here. The tiny checkpoints have the real tensor names, layouts and
quantization over random weights, and copy their tokenizer from a real checkpoint when one is found.

```bash
JITENGINE_QWEN3_6_35B_A3B_M5_E2E_CHECKPOINT=~/models/Qwen3.6-35B-A3B-3bit pytest tests/e2e -s
```

## Variables

| Variable | What it sets | Default |
|:--|:--|:--|
| `JITENGINE_QWEN3_6_35B_A3B_M5_E2E_CHECKPOINT` | the e2e test's 3-bit checkpoint directory | unset: the test skips |
| `JITENGINE_QWEN3_6_35B_A3B_M5_E2E_SHA` | the greedy-512 hash the test expects; on another Mac, that Mac's | `44e24c591fc59187`, the M2's |
| `JITENGINE_QWEN3_6_35B_A3B_M5_E2E_MIN_TOKS` | a decode rate, in tok/s, below which the test fails | unset: the rate is only reported |
| `JITENGINE_QWEN3_6_35B_A3B_M5_TEST_CHECKPOINT` | a real checkpoint, which a unit test scans and whose tokenizer the tiny checkpoints copy | `~/models/Qwen3.6-35B-A3B-4bit` |
| `JITENGINE_QWEN3_6_35B_A3B_M5_TEST_TOKENIZER` | another tokenizer directory for the tiny checkpoints | the test checkpoint's |
