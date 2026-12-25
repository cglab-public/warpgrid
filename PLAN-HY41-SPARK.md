# Hy4.1-flash-INT4 Batched Decode Plan & Experiment Log (2× DGX Spark TP=2)

**Target:** true batched decode for 2, 4 and 8 concurrent streams, with each stream's greedy output identical to the same
request run alone and no loss of single-stream speed.

**Harness:** 96-token greedy completions over streaming HTTP. Aggregate tok/s is counted only while every stream decodes.
Values are medians of 2 or 3 repetitions. Each repetition at one stream uses a different prompt. Ceilings: `THEORY-HY41-SPARK.md`.
Repeat with `scripts/hy41_batch_bench.py speed` and `parity --require-drafting`.

## Result (base, candidate, base; one server launch each)

| Streams | Base k=0 | Batched k=0 | Ceiling k=0 | % of ceiling | Base `--draft-k 5` | Batched `--draft-k 5` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31.3 / 30.8 | 30.9 | 37.5 | 83% | 47.7 / 48.4 | 54.8 |
| 2 | 30.9 / 30.9 | 53.0 | 63.5 | 83% | 49.3 / 50.8 | 84.6 |
| 4 | 31.0 / 30.8 | 83.6 | 98.2 | 85% | 40.2 / 43.0 | 100.6 |
| 8 | 31.3 / 30.7 | 124.9 | 139.2 | 90% | 36.1 / 36.1 | 134.3 |

The one-stream `--draft-k 5` figures use the two prompts both builds ran. A third prompt, run only on the candidate, gave
36.0 tok/s because the drafter is accepted less often on it. Draft gains depend on the text.

The base build did not reproduce its own output, even with one stream, because MoE sums were accumulated with
order-dependent floating-point atomics. The batched build had no mismatches.

## Experiment log

Every run is in `ledger-hy41-spark.jsonl` under the run name below. Runs F1 to F6 are the result table above. D6 is the first
of its two launches (D6a); the second (D6b) gave 101.6 at c=4.

| Run | Change | c=1 | c=2 | c=4 | c=8 | Verdict |
|---|---|---:|---:|---:|---:|---|
| B0 | Base, k=0 (sequential loop over slots) | 31.1 | 30.9 | 31.0 | 31.0 | Baseline |
| B1 | One forward pass for up to 16 rows from any slots, per-row position and cache, fixed-point MoE sums, k=0 | 31.8 | 51.5 | 77.1 | 106.7 | Kept |
| B2 | Parallel expert dedup and expert kernels that read each distinct expert once, k=0 | 31.7 | 53.3 | 83.8 | 124.6 | Kept |
| D0 | Base, k=5 (slots drafted and verified one by one) | 49.0 | 49.2 | 40.9 | 37.1 | Baseline |
| D1 | B1 with batched drafting and packed verify, k=5 | 49.6 | 74.2 | 87.3 | 105.8 | Kept |
| D2 | B2 with batched drafting, k=5 | 54.3 | 86.3 | 101.5 | 133.4 | Kept |
| D3 | `--draft-k 3` | | 89.2 | 99.5 | 137.5 | Within noise of D2 |
| D4 | `--draft-k 2` | | 85.6 | 97.8 | | Rejected |
| D5 | `--draft-k 1` | | | 92.0 | 132.3 | Rejected |
| D6 | Policy allowing all 16 rows at c=4 (3 drafts per slot rather than 2) | | 85.5 | 100.0 | 135.4 | Rejected: 105.9 for the control launched next |

B2's figures come from the later k=0 run of the same kernels.

## Where the remaining time goes

Plain decode with 8 rows takes 64 ms (from a separate profiled run, which is slower than normal and not in the ledger). The expert gate and up pass takes 20 ms, the expert
down pass 11 ms, and MoE all-reduce 3 to 4 ms. Dense phases barely change with the number of rows.
Three later changes in a row (D3, D5, D6) did not beat run-to-run variation, which is about 5% between launches with drafting on.

## Known limits

- One pass holds at most 16 rows. More active slots are split into several passes.
- The server's shared width policy limits drafting to 3, 2 and 1 tokens per slot at 2, 4 and 8 streams.
- Speed was measured with short prompts. Correctness was also checked across the 512 and 2048 token thresholds.
- `--tp-size 1` was not run: the 201 GB model does not fit in one Spark's 121 GB.
