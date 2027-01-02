# Standard benchmark suite

`BENCHMARKS.md` and the "Measured results" block of `docs/COMMUNITY_BENCHMARKS.md` are generated. Do not edit
them by hand. They are rendered from two inputs:

- `bench/suite.toml`: the suite definition. It holds the tiers, boxes, model builds, workloads, compile checks
  and the frozen prompt corpus in `bench/corpus/`.
- `bench/results/<tier>/<box>/<build>/<version>.json`: one result file per box, build and `warpgrid` version.

## What the suite measures

Each box runs the workloads of its tier (`prose` and `code`) in every mode it declares for a build. Each run goes
up the concurrency ladder `c=1, 8, 32, 64`. Steps that do not fit in the box's usable memory are dropped: the
capacity is computed from the build's footprint and KV size per token.

- **Prose and code speed:** HTTP SSE wall throughput, pure decode, median TTFT, and prefill at `c=1`. All runs
  use `temp=0`, thinking off, and a unique prefix salt per request.
- **Code compile check:** after the speed ladder, a separate `c=1` pass asks each code prompt once more and runs
  the reply through the language's compile command in `suite.toml`. The score is recorded on the `c=1` code run.
  The replies timed on the ladder are not compiled. A compiler that is not installed is reported in the result
  notes and is not counted as a failure.

Long-context NIAH, multi-turn sessions and peak RSS are not part of the standard suite. The figures measured for
them before the suite existed are kept as `legacy` results.

## Between releases: measure a box

1. Check out the release tag (or the commit to measure) on the box. The tree must be clean: the runner records
   `git describe` and refuses a dirty tree.
2. Put the checkpoints where the box's recipe expects them (`MODEL_DIR`, and `DFLASH2_DIR` for `dflash2`; see
   [RECIPES.md](../RECIPES.md)).
3. Run the suite for each build the box lists:

   ```bash
   python3 -m bench.run --box macmini-m4-16gb --build qwen4-35b-a3b-q3
   ```

   The runner starts the box's recipe once per mode, sized for the longest workload. It waits for the server,
   runs every workload over the capped ladder and writes the result file. To measure a server that is already
   running, pass `--attach http://127.0.0.1:8080 --mode <mode>` (one mode per run). A later run for the same
   version merges into the file. The merge is refused if the version, suite, provenance, box or build differ.
4. Compare with the previous release:

   ```bash
   python3 -m bench.store compare --box macmini-m4-16gb --build qwen4-35b-a3b-q3 --version v0.7.6
   ```

   A change worse than the noise band (5% by default) is flagged as a regression.
5. Regenerate the documents and check them:

   ```bash
   make bench-render
   make bench-check
   ```

6. Commit the new result file and both documents together.

## Changing the suite

The prompt corpus is frozen. Every prompt file is pinned by its SHA-256, and `[[suite.history]]` records each
suite version with its corpus digest. To change a prompt, a workload or the corpus, bump `[suite] version` and
append a history entry with the new digest. Results from different suite versions are never compared.

Add a box by adding a `[[box]]` entry with its tier, memory, usable memory, builds, modes and recipes. A box
with `status = "planned"` is listed in the matrix with no results.

## Legacy results

Files with `"provenance": "legacy"` hold figures that were measured by hand before the suite existed. Each one
names its source and keeps its original commit, shape and notes. These files may use free mode and workload
labels and `[low, high]` ranges. They are never compared with suite results. A suite run on the same box
supersedes them as the latest result, and the legacy tables stay in the document as history.

## PR quality + throughput check (`bench.pr_check`)

For day-to-day PRs (including external contributors on 6 GB GPUs as well as Apple Silicon, DGX Spark, and RTX PRO 6000 workstations), run the lightweight standardized PR harness against any live OpenAI-compatible WarpGrid server:

```bash
# Quick profile (~2 min): p512 + p2048 (c=1, 3 repeats -> p50/mean/min + TTFT p50) + quality checks
make bench-pr URL=http://127.0.0.1:8080 PROFILE=quick LABEL="RTX 4050 6GB / Q4_K_M"

# Full profile: adds p4096 (c=1) + c=4 concurrent batching (agg tok/s, turn p50, TTFT p50, error rate)
make bench-pr URL=http://127.0.0.1:8080 PROFILE=full LABEL="DGX Spark / NVFP4"

# A/B comparison for kernel / optimization PRs (exits non-zero on >5% throughput/TTFT or quality regression)
python3 -m bench.pr_check --url http://127.0.0.1:8080 --profile full --label "M5 Max / Q4" --out /tmp/base.json
python3 -m bench.pr_check --url http://127.0.0.1:8080 --profile full --label "M5 Max / Q4" --baseline /tmp/base.json --regression-pct 5.0
```

All throughput runs use `temp=0`, thinking off, and a unique prefix salt per request. Quality checks (enabled by default; disable with `--skip-quality`) verify `/health` and `/v1/models`, SSE (`[DONE]`) vs non-streaming parity, OpenAI string and array `stop` sequences (`finish_reason == "stop"` with zero leaked stop tokens), and deterministic `temp=0` prose coherence + corpus code compilation (gracefully skipping compilers not installed locally). The command prints a copy-paste Markdown PR evidence block.

For releases and quantization changes, maintainers pair `bench.pr_check` and `bench.run` with the full quality gate: `HumanEval` / `HumanEval+`, `gbench` (`avg@3`), `tool-eval-bench` Hard Mode, and `KL(BF16 || Q)` + `PPL`.

## Quality eval harness (`bench.run_quality`)

`bench.run_quality` runs or ingests standardized quality evaluations against any OpenAI-compatible `warpgrid` server and writes normalized JSON files under `bench/evals/<tier>/<box>/<model>/<version>.json`. Whenever `bench/evals/` contains validated results, `python3 -m bench.render` automatically renders a **Quality Evals (`gbench` + TEB Hardmode)** section in `BENCHMARKS.md`.

Supported suites (`--suites gbench,teb-hardmode`):

- **`gbench`**: runs with pinned reproducible defaults:
  - `GBENCH_LCB_INCLUDE_SELF_REPAIR=0` by default (pass `--lcb-self-repair` to opt in)
  - `--max-output-tokens 16384` and `--eval-thinking` by default (override with `--no-eval-thinking` / `--max-output-tokens`)
  - Configurable eval list via `--gbench-evals lcb,cruxeval,ifeval,mmlu_pro`
- **`teb-hardmode`** ([`SeraphimSerapis/tool-eval-bench`](https://github.com/SeraphimSerapis/tool-eval-bench)):
  - Runs `tool-eval-bench run --seed 42 --hardmode --format openai --json-file ...` (109 scenarios including Category P Hard Mode)
  - Install with: `uv tool install git+https://github.com/SeraphimSerapis/tool-eval-bench.git`

```bash
# Preview exact commands and environment overrides without executing
python3 -m bench.run_quality --base-url http://127.0.0.1:8080 --model Qwen/Qwen4-35B-A3B --quant FP8 --box dgx-spark-128gb --dry-run

# Run both gbench and TEB Hardmode live against a running server
python3 -m bench.run_quality --base-url http://127.0.0.1:8080 --model Qwen/Qwen4-35B-A3B --quant FP8 --box dgx-spark-128gb --suites gbench,teb-hardmode

# Ingest verified remote outputs (e.g. from Strix Halo or DGX Spark) into bench/evals/
python3 -m bench.run_quality --box dgx-spark-tp2 --model DeepSeek-V4.1-Flash --quant EXL3-3.07bpw --warpgrid-version v0.11.0 --git-sha 8f00b16 \
  --import-gbench-summary /path/to/summary.json \
  --import-teb-json /path/to/teb.json
```

## Checks

- `make bench-test`: unit tests for the spec, store, runner, PR check harness, and renderer (part of `make test`).
- `make bench-check`: validates every result file and fails if either document differs from a fresh render.
  CI runs both (`.github/workflows/bench.yml`).
- `make bench-pr`: runs `python3 -m bench.pr_check` against a live server (`URL`, `PROFILE`, `LABEL`, `OUT`, `BASELINE`, `REGRESSION_PCT`).

### Muse-Glimmer CUDA batch sampling experiment

Set `WARPGRID_MG_RADIX_SAMPLER=1` before starting the server to try the
experimental sampler for multi-row batches on a single GPU. The default,
single-row dispatch, tensor parallelism and pipeline parallelism are unchanged.
Ambiguous rows use the CPU reference with the same random draw.

Use `WARPGRID_MG_SAMPLER_STATS=1` on both arms and shut the server down
gracefully. The final stderr line reports positive-temperature rows sent to
the batch GPU sampler, rows sent to its radix variant and rows replayed on
the host. These counts exclude direct CPU sampling and include warmup.
Hold model, binary, request order, seeds and server flags constant across
an OFF/ON/ON/OFF comparison. Check output parity before interpreting speed.

Run `make tests/test_muse_glimmer_batch_sampler_exact` and then
`./tests/test_muse_glimmer_batch_sampler_exact` on CUDA. The microbenchmark
times GPU work alone. CPU replays must be measured separately or via HTTP.

### Muse-Glimmer short prompt prefill experiment

Set `WARPGRID_MG_BATCH_PREFILL=exact` to reuse weight dequantization across
eligible text requests on one CUDA GPU. The server keeps individual prompts
on the usual path if they need images, grammar constraints, penalties or log
probabilities. The experiment requires multiple slots, no pipeline or tensor
parallelism, no DFlash2, no KVQSA and no INT2 KV. Both experiments default off.

Add `WARPGRID_MG_PREFILL_BF16_PACK=1` to group MLP gate and up projections
when every segment is contiguous and has 128–255 tokens. The shutdown summary
counts actual packed projections. GEMM rounding can depend on the GPU and
cuBLAS version. Verify with `make tests/test_muse_glimmer_batch_prefill_model_ab`
and `./tests/test_muse_glimmer_batch_prefill_model_ab --model MODEL_DIR`
before timing. Compare serial and grouped prefill with identical sampler
settings and check TTFT and outputs independently.

For a cold-request control, set `WARPGRID_MG_COLD_SLOTS=1` on Muse CUDA.
It discards reusable prefix metadata on slot release, including draft state.
It does not erase device memory. Check reported cached counts on every request.
The separate `--no-prefix-cache` switch controls the radix pool and snapshots.

`WARPGRID_MG_BATCH_PREFILL=nvfp4` is an approximate experiment for contiguous
groups of two or more 128–255 token segments. It uses the existing cuBLASLt
projections with quantized activations, keeping attention and KV per slot.
Unsupported layers retain per-slot projections. The BF16 packing flag applies
only to exact mode. Check the shutdown counter `nvfp4_layers` and compare
quality separately. The CUDA model test measures logit drift and checks
isolation by changing one sequence while holding the second fixed.

## Coding quality under concurrent load with gBench

For real programming questions use gBench's LiveCodeBench suite. Run the
client with a matching tokenizer, the dataset available and gBench's code
sandbox enabled. Use a trusted, isolated sandbox for generated programs.
The example targets a dedicated server with 16 slots and reasoning off.
Use a fresh output directory. Keep the full traces private.

```sh
set -eu
export GBENCH_LCB_VERSION=release_v6 GBENCH_LCB_TEMPERATURE=0.2
export GBENCH_LCB_INCLUDE_TEST_GEN=1 GBENCH_LCB_INCLUDE_SELF_REPAIR=0
out=$(mktemp -d)
for n in 4 16; do
  gbench --evals-only --remote-endpoint http://127.0.0.1:8888/v1 \
    --models muse --tokenizer "$TOKENIZER_DIR" --evals lcb --eval-limit 6 \
    --max-output-tokens 2000 --eval-concurrency "$n" --sandboxes "$n" \
    --results-dir "$out/c$n"
done
python3 -m bench.compare_muse_lcb "$out"/c4/*/eval_lcb_*.json "$out"/c16/*/eval_lcb_*.json
```

Use gBench with full sample traces and an eval limit plan. The check pairs
question keys, messages and attempt numbers independently of completion
order. It fails on missing attempts or mismatched inputs. A zero exit means
the reports paired successfully. Inspect gBench's scores for **each** scenario
and the number of truncated responses, even on successful runs. This small
pilot uses two questions per scenario and ten draws per question. The 60
draws are not 60 independent problems. Concurrency is a client limit. Duration
includes transport and grading. Cache state, stochastic decoding and request
order can affect results. For performance comparisons restart and warm the
server identically and repeat in reverse order.

The synthetic workloads below isolate cache behavior and request scheduling.
They do not measure programming skill.

## Concurrent developer replay

Run against an idle Muse-Glimmer server with at least as many slots as clients.
This optional diagnostic uses independent synthetic issue histories. The existing
`bench_muse_sessions.py` benchmark covers staggered sessions with a shared prefix.

```sh
python3 -m bench.bench_muse_developers --model muse --developers 4 \
  --base-url http://127.0.0.1:8888 --lines 128 --extra-lines 64 > replay.json
```

Each developer reads a ticket, requests a one-line fix after additional CI logs,
then replays the original request byte for byte. All clients start each phase
together and wait for the slowest response before the next phase. Set the model
name to the served ID. Increase both line counts for long-context tests and
check actual prompt lengths in the report against the server context limit.
Use a fresh server for each cold comparison and keep the seed, client count,
model, cache settings and generation budget fixed across runs.

The command uses greedy decoding with reasoning disabled. A successful run
requires overlapping requests from all clients in each phase, exact answers
after stripping outer whitespace, normal stops and complete usage counters.
Generated code is compared as text. Cache hits are observations, never required.
The process exits nonzero on failure. A matching answer alone cannot certify KV
or logit parity. A server may batch fewer requests than the client peak.

Each phase reports output tokens per second over the entire wave, token-weighted
prefix reuse, p95 latency and time to first visible content in seconds. The
latter excludes empty responses, counted separately via `visible`. p95 uses
nearest rank and equals the maximum for fewer than 20 clients. Row timestamps
use the client's monotonic clock. The largest interval between nonempty stream
deltas (`max_sse_gap_s`) includes reasoning and may span multiple tokens.

### Staggered developer capacity sweep

Run this client against a dedicated Muse-Glimmer server. The following example
sets illustrative per-stage budgets of 5 s for first visible text and 45 s for
the full response. Choose budgets before collecting results.

```sh
python3 -m bench.bench_muse_capacity --model muse --levels 1 4 8 16 \
  --stagger 0.25 --cycles 2 --seconds 60 --functions 24 --max-tokens 1024 \
  --ttft-slo 5 --latency-slo 45 --energy-gpu 0 > capacity.json
```

Each closed-loop client starts after its own stagger delay. It completes at
least the specified number of cycles and runs for at least the requested
seconds, finishing the last cycle. A cycle reads a private issue, asks for a
series of threshold functions, returns a local CI result in the conversation,
then replays the first prompt. Histories rotate through 1x, 2x and 3x
`--lines` per client and cycle. Increase `--functions` and `--max-tokens`
together for longer output. Check actual lengths in the JSON. Keep room for
all turns within the context window. The timeout is a socket timeout.

The local test tool recognizes a literal `run_tests()` on the last line. It
checks the restricted function syntax and tests each extracted threshold at
the boundary and on both sides. It never imports or runs model code. A
simulated delay of up to `--pause` seconds precedes CI feedback. This is a
text-based tool protocol, independent of native tool calling.

`--energy-gpu` requires Linux NVML on the same host as the server and takes
a **physical** device index. Omit it on remote clients. The device counter
includes idle time and other GPU activity across the entire level, including
stagger and pauses. Missing or non-increasing requested counters abort the
sweep. If a level fails to complete, the report retains earlier levels and
marks the failed level incomplete. Without metering the energy fields are null.

`highest_passing_level` stops at the first missed level. Each level requires
all client requests to overlap at least once, correct answers and tests, and
both p95 budgets met in every stage. A miss exits nonzero and is retained in
the JSON. Levels share a server and may reuse prefixes. The result describes
the sampled bursts and durations only. Inspect the actual overlap, generation
lengths, cache fraction and pauses before interpreting it as sustained load.
