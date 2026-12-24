# Scope: keep-warm slot + prefill chunk size (NemoChonk CUDA, 1M/1)

Status: keep-warm slot implemented (Tier A + Tier B, as designed below; host-tested,
not yet live-benchmarked). Prefill chunk size (§2) remains scoped, not implemented.
Target: the 1M/1 Tier-3 SSD deployment
(`launch-nemochonk-ssd.sh`, `WARPGRID_NC_SNAPSHOTS=8`, `--max-chunk 1024`).

## Why

Live 1M/1 TTFT is dominated by two costs that scale with context, not
with the new tokens:

1. **Snapshot restore (~20 s at 650K).** Every cache hit calls
   `restore_boundary_snapshot()`, copying the whole cached prefix from
   the shared pool into the slot's private buffers
   (`kv_pool_dsa_*` -> `sl.dsa_*_cache`, ~5 GiB D2D at 650K), even when
   the same session returns to the same slot.
2. **Chunked prefill at depth.** Uncached suffix prefill runs in
   1024-token chunks; each chunk re-scores every query against the full
   history in the DSA indexer and pays a TP AllReduce per layer.

## 1. Keep-warm slot

### Goal
Skip the KV-plane pool->slot copy when the slot still holds this
session's buffers. Target: hit TTFT drops from ~20 s (restore floor) to
< 1 s on continuing turns, with zero change to park/resume semantics.

### Two retention tiers
KV planes are random-access (position-indexed blocks), but GDP
conv/SSM and `mtp_last_hidden` are sequential recurrent state: they
can be kept resident only at the exact sequence end, never rewound
to an arbitrary checkpoint. Hence two tiers:

- **Tier A — sequence-end keep-warm (preferred).** If the next prompt
  extends the retained sequence exactly (append-only conversation:
  previous prompt + previous generation + new messages), resume
  directly from the live slot state at the retained end: no restore
  copy, no GDP/MTP state restore, and no re-prefill of the generated
  tokens. This is the existing in-place pattern
  (`match_inplace_slot_prefix`), decoupled from
  `num_snapshots == 0` so snapshots/SSD stay enabled. Decode writes
  K/V into the slot buffers at each generated position, so the
  retained buffers are already correct up to the retained end.
- **Tier B — checkpoint keep-warm (diverged prompt).** If the prompt
  diverges before the retained end, the KV planes below the hit
  boundary are still identical, so the pool->slot plane copy may be
  skipped — but GDP conv/SSM and `mtp_last_hidden` must be rewound
  from the boundary snapshot (small copies), because the live
  recurrent state is past the hit. Split
  `execute_restore_boundary_snapshot_local` into `restore_kv_planes()`
  (Tier-B skippable) and `restore_state()` (always, Tier B only).

### Validation (all required, else fall back to full restore)
- Tier A: slot is free, retained from a normally completed request,
  and the new prompt extends the retained token vector exactly.
- Tier B: retained prefix tokens match the new prompt exactly up to
  `hit_tokens` (reuse `match_inplace_slot_prefix` semantics; hash
  equality alone is not sufficient), and the slot's block table
  still owns those blocks (no eviction since retention).
- Tier A requires `prefilled_pos == retained end`, no intervening
  request used the slot, and the previous request completed normally
  (cancelled requests keep the rescue-checkpoint path).
- Speculative state reset as today (ngram drafter reset,
  `df2_precommitted_len = 0`, `verify_pending = false`); keep-warm
  applies regardless of spec, since state restore still runs.

### Retention / eviction
- Track per slot: retained token vector + retained `prefilled_pos`,
  replacing the current `use_inplace_cache`-only tracking. Retention
  is decoupled from `num_snapshots == 0`: snapshots, checkpoint
  publishing, and SSD export continue exactly as today.
- Retained blocks are pinned (not returned to `free_blocks_`); they
  count in `blocks_used` — honest, since they are live state.
- At most one warm slot per session; a different session's admission
  evicts the warm slot (release blocks, clear retention) and falls
  back to the radix/SSD path. With `max_slots=1` this is simply
  "next session evicts".
- Process restart naturally clears retention: first turn after boot
  still imports from SSD (verified behaviour, unchanged).

### Interactions with KV-offload (must not regress)
- Checkpoint publishing (`publish_prefix` + `save_boundary_snapshot`
  + `export_prefix_to_ssd`) is untouched; keep-warm only skips the
  restore *copy* on hit.
- `ssd_only_snapshots` invalidation, rescue checkpoints, and
  `import_prefix_from_ssd` are untouched.
- HICACHE-V2 (MTP) entries: MTP planes are part of the skippable KV
  copy; `mtp_last_hidden` restore is part of the always-run state
  restore. V2 import still fills the pools for cold slots.

### Work
- `src/server.hpp`: retention bookkeeping in `release_slot` /
  admission; gate the `restore_boundary_snapshot` call on warm
  validation, else full restore.
- `src/models/nemochonk/cuda/model.cu`: split
  `execute_restore_boundary_snapshot_local` into plane-copy and
  state-restore halves; add a `restore_state_only(slot_id, snap_id)`
  entry point (TP broadcast like the existing restore).
- Tests: host test for the prefix-match gate; live: continuing turn
  TTFT < 1 s with unchanged `cached=` counts; cold-restart test still
  imports from SSD; cancelled-prefill rescue still fires.

## 2. Prefill chunk size

### Current constraint
`d_idx_scores` is allocated once as `Tmax * max_seq_len * 4 B`
(`Tmax = max(max_chunk, …)`): 1024 -> 4 GiB, 2048 -> 8 GiB,
4096 -> 16 GiB at 1M context. The 16 GiB scratch would OOM the
1M/1 load (free ~13-15 GiB after weights + pool). Raising
`--max-chunk` alone is therefore not safe.

### Approach
- Decouple indexer score scratch from chunk size: process indexer
  scoring in fixed 1024-token sub-chunks while MoE/GDP run at the
  full chunk (2048 first, 4096 only if the benchmark justifies it).
- Benchmark 1024 vs 2048 on the live pair (cold 18K prompt and
  650K-depth suffix) before raising the launch default. Benefit is
  fewer TP AllReduces / kernel launches per token; indexer FLOPs
  per token are unchanged.
- **Rescue granularity trade-off:** a cancel rescue checkpoints the
  last completed chunk, so a 4096 chunk loses up to 4096 tokens on
  cancel vs 1024 today. Prefer 2048 as the ceiling unless the
  benchmark shows a clear win at 4096.
- Re-verify pool plan and load memory after any scratch change:
  `d_idx_scores` allocation happens at load, before the pool gate.

### Work
- `src/models/nemochonk/cuda/model.cu`: sub-chunk indexer scoring
  (or cap score allocation at 1024 and loop); keep
  `prefill_mega_chunk_size()` returning the (possibly larger)
  `max_chunk`.
- Launch script: `MAX_CHUNK` default stays 1024 until benchmarked.

## Out of scope
- Block-table-aware decode kernels (eliminating the slot buffers
  entirely) — larger rework; keep-warm captures most of the win
  without it.
- Indexer two-stage pruning / GDP parallel scan — research-level,
  separate efforts.
- DeepSeek's `DeepSeekOpenAIServer` — separate prefill loop.
