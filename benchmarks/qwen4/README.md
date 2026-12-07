# Qwen4 long-context evidence comparison

This is a **client**, not a Qwen4 port. It can measure an independently started
OpenAI-compatible server on the same host; it never installs an engine or
downloads weights. At the time this fixture was added, the
[build registry](../../engines/builds.tsv) did not list Qwen4-35B-A3B.
Until a real Qwen4 JITEngine build is running, its result is **not measured**.
The [published engine workloads](../../engines/qwen3.8-flash-next-m4pro/benchmarks/)
answer a different question (decode and serving performance).

**Question.** Can the deployment retrieve the right records from the beginning,
middle and end of an input and do two small calculations? A fixed generator
produces an assay ledger with a superseded record and irrelevant controls.
For example, if A received 30 and rejected 7, B's draft says 41 but its final
count is 38, and C passed 45 and 27 in disjoint batches, the answer is
`23,38,72`. Exact-answer accuracy and elapsed request time are separate:
a fast wrong answer is still wrong.

## Run a pair

Configure the server for a 65,536-token window, one request at a time, and
disable prefix caching if possible. Use its exact ID from `/v1/models`.
Start just one engine at a time on the same hardware. Example for oMLX:

```sh
python3 benchmarks/qwen4/bench.py \
  --base-url http://127.0.0.1:8000 --model Qwen4-35B-A3B-oQ4e-mtp \
  --label 'oMLX <version>' --revision '<weight commit>' --quant oQ4e \
  --thinking-mode omlx --profile smoke --repeat 1 --run-id paired-example-v1
```

Then change only `--profile smoke --repeat 1` to `--profile long --repeat 3`.
For Ollama use its loopback endpoint, exact model ID, manifest digest, quantization
and `--thinking-mode ollama`. For another server use `server-default` if no
explicit thinking control is supported, and report it separately from forced-off runs.
Run the smoke request before each long series to warm the model. The script does
not classify the first sample as a cold model load. It requires only Python's
standard library on the client; the model server, not the client, needs the GPU.

## Read the result

- Pair by `run_id`, row count, trial ordinal and `prompt_sha256`. Each trial
  changes the first line and the filler. That discourages shared-prefix reuse;
  it does not prove a cache miss. Check the server's own cache counters.
- The long profile requires **60,000–65,536 server-reported input tokens**.
  If a tokenizer misses that band, adjust `--rows` on **both** servers and rerun.
  Compare actual counts and check server-side truncation settings. A token count
  in the band, on its own, cannot exclude silent input clipping.
- Inspect `valid` before using any score. A missing model, changed response ID,
  unfinished generation or missing token count invalidates the run. A completed
  wrong answer is a valid observation, scored zero on exact match. Per-trial
  answers, reference values, component scores and wall times are included.
- Report the machine, memory, OS, server build, weight revision and quantization
  alongside scores and median elapsed time. The revision and quantization are
  supplied by the operator. Matching API IDs do not attest the weight files.
  Distinct quantizations compare **deployments**, not just engines. This is a
  small synthetic check, not a general model ranking or a peak-memory test.
