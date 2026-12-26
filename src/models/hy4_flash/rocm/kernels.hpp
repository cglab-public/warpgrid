#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ink {
struct Qwen4FitqExpertDesc;
namespace hy4_rocm {

/** Reports the end of a stage inside a launcher. The default hook does nothing. */
struct Hy4StageHook {
    void (*fn)(void* self, const char* stage) = nullptr;
    void* self = nullptr;

    void operator()(const char* stage) const {
        if (fn != nullptr) fn(self, stage);
    }
};

/** Logical position and KV slot of each packed token row. `d_rope_thw[T, 3]` overrides the rotary position only. */
struct Hy4Rows {
    const int32_t* d_pos = nullptr;
    const int32_t* d_slot = nullptr;
    int T = 0;
    const int32_t* d_rope_thw = nullptr;
};

/** One slot's MLA KV cache: BF16 rows, or FP8 E4M3 rows with `[latent, rope]` scales; `cap > 0` makes it a ring. */
struct Hy4KvView {
    __hip_bfloat16* bf16 = nullptr;
    uint8_t* fp8 = nullptr;
    float* scale = nullptr;
    int cap = 0;
};

/** One slot's IndexPool caches: token keys (a ring when `token_cap > 0`) and linear pooled group keys. */
struct Hy4IndexView {
    __hip_bfloat16* token_k = nullptr;
    __hip_bfloat16* pool_k = nullptr;
    int token_cap = 0;
};

/** MLA dimensions and rotary parameters shared by the attention launchers. */
struct Hy4MlaDims {
    int heads = 32;
    int qk_nope = 192;
    int rope_dim = 64;
    int v_dim = 256;
    int kv_rank = 512;
    float rope_theta = 1e7f;
    float eps = 1e-5f;
    int rope_sections[3] = {12, 10, 10};
    /** Channels between the tokens of `q_b`, of `attn_lat`, and of `attn_v` and its gate; 0 leaves no gap. */
    uint32_t ld_q = 0, ld_lat = 0, ld_v = 0;
};

/** Rotary parameters of the trailing channels of IndexPool queries and pooled keys. */
struct Hy4IndexRope {
    int dim = 64;
    float theta = 1e7f;
    int sections[3] = {12, 10, 10};
};

/** Linear map `y[T, N] = x[T, K] W^T + bias` with row-major BF16 `W[N, K]`; writes `y_bf16` or, when it is null, `y_f32`. */
void launch_hy4_linear(
    const __hip_bfloat16* x, const __hip_bfloat16* w, const __hip_bfloat16* bias, __hip_bfloat16* y_bf16, float* y_f32,
    int T, int N, int K, hipStream_t stream);

/**
 * Channels between rows of `n` 16-bit values. Kernels read one column of many rows at once; rows a power of two apart would all
 * compete for the same cache sets and memory channels.
 */
constexpr size_t hy4_padded_row(size_t n) { return n >= 2048u && n % 1024u == 0u ? n + 64u : n; }

/**
 * FITQ2 linear map `[T, N] = [T, K] W^T` with an unrotated output; writes `y_bf16` or, when it is null, `y_f32`. `x_rot`
 * `[T, K]` receives the rotated input as scaled FP16 rows. A row gets the same bits for every `T`. `reuse_rot` keeps the rotation left there by the
 * previous call with the same `x`, `isigns` and `T`.
 */
void launch_hy4_fitq2_linear(
    const __hip_bfloat16* x, const uint32_t* streams, const uint16_t* srow_f16, const uint32_t* isigns, float* x_rot,
    __hip_bfloat16* y_bf16, float* y_f32, uint32_t T, uint32_t N, uint32_t K, uint32_t code_id, float unit, float centre,
    uint32_t rot_in, bool reuse_rot, hipStream_t stream, uint32_t ldx = 0, uint32_t ldy = 0, bool add_to_y = false);

void launch_hy4_fitq2_swiglu_down(
    const __hip_bfloat16* gate, const __hip_bfloat16* up, const uint32_t* streams, const uint16_t* srow_f16,
    const uint32_t* isigns, float* x_rot, __hip_bfloat16* y_bf16, uint32_t T, uint32_t N, uint32_t K, uint32_t code_id,
    float unit, float centre, uint32_t rot_in, hipStream_t stream, bool add_to_y = false);

/** RMSNorms rows `[T, H]` with BF16 weight `w`. */
void launch_hy4_rmsnorm_bf16(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* y, int T, int H, float eps, hipStream_t stream);

/** Reduces `[T, hc, H]` into `y[T, H]` and `post[T, hc]`. Here and below, rows of residuals are `ldx` or `ldr` channels apart, 0 for `hc * H`. */
void launch_hy4_ihc_pre(
    const __hip_bfloat16* x, const float* hc_fn, const float* hc_scale, const float* hc_base,
    __hip_bfloat16* y, float* post, int T, int hc, int H, float magnitude, float hc_eps, float norm_eps,
    hipStream_t stream, uint32_t ldx = 0, const __hip_bfloat16* norm_w = nullptr);

/** Adds `post[t, c] * rmsnorm(sub_out[t])` into `residual[T, hc, H]`; a null `norm_w` skips the norm. */
void launch_hy4_rmsnorm_ihc_post(
    const __hip_bfloat16* sub_out, const __hip_bfloat16* norm_w, const float* post, __hip_bfloat16* residual,
    int T, int hc, int H, float eps, hipStream_t stream, uint32_t ldr = 0);

/** Merges `[T, hc, H]` into `[T, H]` with the iHC head weights. */
void launch_hy4_ihc_head(
    const __hip_bfloat16* x, const float* fn, const float* scale, const float* base, __hip_bfloat16* y,
    int T, int hc, int H, float hc_eps, float norm_eps, hipStream_t stream, uint32_t ldx = 0);

/** Decodes INT4 zero-point-8 Engram rows (one F16 scale per row) and RMSNorms each head; negative buckets give zeros. */
void launch_hy4_engram_lookup_int4(
    const int32_t* hashes, const uint8_t* qweight, const uint16_t* scale_f16, const __hip_bfloat16* head_norms,
    __hip_bfloat16* out, int T, int heads, int D, int64_t n_rows, float eps, hipStream_t stream);

/**
 * Adds `(g + hc_scales[c]) * pre_gamma * rmsnorm(value)` into each stream `c` of `hc_res[T, hc, H]`, where
 * `g = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))` and `s = dot(key, query) / sqrt(H)`. The keys and the value are rows of
 * `proj[T, hc + 1, H]` plus `proj_b`. A NaN score stays NaN. Rows with `skip[t]` set stay unchanged; a null `skip` processes
 * every row.
 */
void launch_hy4_engram_gate_add(
    const __hip_bfloat16* proj, const __hip_bfloat16* proj_b, const __hip_bfloat16* key_norm,
    const __hip_bfloat16* query_norm, const __hip_bfloat16* pre_gamma, const __hip_bfloat16* hc_scales,
    const uint8_t* skip, __hip_bfloat16* hc_res, int T, int hc, int H, float eps, hipStream_t stream, uint32_t ldr = 0);

/** Decodes an input-major FITQ2 matrix `[N, K]` and undoes its input rotation into BF16. */
void launch_hy4_fitq2_unrotate_bf16(
    const uint32_t* streams, const uint16_t* s_row_f16, const uint32_t* sign_in_bits, __hip_bfloat16* out,
    uint32_t N, uint32_t K, uint32_t code_id, float unit, float centre, uint32_t rot_in, hipStream_t stream);

/** RMSNorms the latent, applies RoPE to the key half, and stores each row in its slot's KV view. */
void launch_hy4_mla_prep_kv(
    const __hip_bfloat16* kv_a, const __hip_bfloat16* kv_norm, const Hy4KvView* d_views, Hy4Rows rows,
    const Hy4MlaDims& dims, hipStream_t stream);

/** Absorbs `W_UK` into the content query and applies RoPE, giving `q_mla[T, heads, kv_rank + rope_dim]`, or `[heads, T, ..]` when `by_head`. */
void launch_hy4_mla_absorb_q(
    const __hip_bfloat16* q_b, const __hip_bfloat16* kv_b, __hip_bfloat16* q_mla, Hy4Rows rows,
    const Hy4MlaDims& dims, hipStream_t stream, bool by_head = false);

/**
 * Sink-softmax MLA attention over the full history, a sliding window, or `sparse_topk[T, sparse_k]` once a row's history
 * exceeds `sparse_k`. `max_keys` bounds the keys any row attends. Rows run in groups of
 * `scores_floats / (heads * columns)`, so `scores` needs at least `heads * columns` floats, where `columns` is `max_keys`, plus 15
 * for a sliding window, rounded up to a multiple of 16.
 */
void launch_hy4_mla_attn(
    const __hip_bfloat16* q_mla, const Hy4KvView* d_views, const float* sink, const int32_t* sparse_topk,
    float* scores, size_t scores_floats, __hip_bfloat16* attn_lat, Hy4Rows rows, const Hy4MlaDims& dims,
    int sliding_window, int sparse_k, int max_keys, float softmax_scale, hipStream_t stream, Hy4StageHook stage = {});

/** Bytes of key scratch that `launch_hy4_mla_attn_run` needs for a run whose rows see `max_keys` keys together. */
size_t hy4_run_scratch_bytes(int max_keys, const Hy4MlaDims& dims);

/**
 * `launch_hy4_mla_attn` without sparse keys for `T` rows at consecutive positions from `run_pos` of the slot at `d_view`. It
 * unpacks the shared keys once; a value differs from the single-row result by at most one rounding step. `q_mla` is
 * `[heads, T, kv_rank + rope_dim]`.
 */
void launch_hy4_mla_attn_run(
    const __hip_bfloat16* q_mla, const Hy4KvView* d_view, const float* sink, void* scratch, size_t scratch_bytes, float* scores,
    size_t scores_floats, __hip_bfloat16* attn_lat, int run_pos, int T, const Hy4MlaDims& dims, int sliding_window,
    float softmax_scale, hipStream_t stream, Hy4StageHook stage = {});

/**
 * Absorbs the queries and runs the attention of one layer. `run_slot` is the slot whose consecutive positions from `run_pos` the rows
 * are, or negative. The rows of such a run that see at most `sparse_k` keys, or all of them when `sparse_topk` is null, go through
 * `launch_hy4_mla_attn_run` if there are more than 16. The others go through `launch_hy4_mla_attn`; `sparse_topk` is `[T, sparse_k]`.
 */
void launch_hy4_mla_absorb_and_attn(
    const __hip_bfloat16* q_b, const __hip_bfloat16* kv_b, __hip_bfloat16* q_mla, const Hy4KvView* d_views, const float* sink, const int32_t* sparse_topk,
    void* key_scratch, size_t key_scratch_bytes, float* scores, size_t scores_floats, __hip_bfloat16* attn_lat, Hy4Rows rows, int run_slot,
    int run_pos, const Hy4MlaDims& dims, int sliding_window, int sparse_k, int max_keys, float softmax_scale, hipStream_t stream,
    Hy4StageHook stage = {});

/** Expands `attn_lat` through `W_UV` and multiplies by `sigmoid(gate)` when `gate` is given. */
void launch_hy4_mla_unabsorb_v_gate(
    const __hip_bfloat16* attn_lat, const __hip_bfloat16* kv_b, const __hip_bfloat16* gate, __hip_bfloat16* attn_v,
    int T, const Hy4MlaDims& dims, hipStream_t stream);

/** RMSNorms IndexPool token keys and stores each row in its slot's token-key cache. */
void launch_hy4_indexpool_token_k(
    const __hip_bfloat16* raw_k, const __hip_bfloat16* norm_w, const Hy4IndexView* d_views, Hy4Rows rows,
    int D, float eps, hipStream_t stream);

/**
 * Pools the group each row completes into its slot's pooled keys and rotates the trailing `rope.dim` channels at the
 * position of the group's first token, `d_group_thw[t]` or, when that is null, the first token's index. Rows that
 * complete no group do nothing.
 */
void launch_hy4_indexpool_pool(
    const float* kv_proj, const float* kg_proj, const float* ape, const float* key_norm,
    const Hy4IndexView* d_views, Hy4Rows rows, const int32_t* d_group_thw, int R, int D, const Hy4IndexRope& rope,
    float eps, hipStream_t stream);

/** Rotates the trailing `rope.dim` channels of the index queries `[T, heads, D]` in place at each row's rotary position. */
void launch_hy4_indexpool_query_rope(
    __hip_bfloat16* idx_q, Hy4Rows rows, int heads, int D, const Hy4IndexRope& rope, hipStream_t stream);

/**
 * Writes token positions `[T, candidate_topk]`: the row's own group up to the row, then the best
 * `candidate_topk / R - 1` strictly earlier groups, padded with `-1`. `scores` holds `T * max_groups` floats and
 * `max_groups` bounds the earlier groups of any row.
 */
void launch_hy4_indexpool_topk(
    const __hip_bfloat16* idx_q, const __hip_bfloat16* idx_w, const Hy4IndexView* d_views, float* scores,
    int32_t* out_topk, Hy4Rows rows, int heads, int D, int R, int candidate_topk, int max_groups,
    hipStream_t stream);

/** Selects top-`K` experts by biased sigmoid score and writes their normalized, scaled weights. */
void launch_hy4_latent_moe_route(
    const float* logits, const float* bias, int32_t* ids, float* weights, int T, int E, int K,
    float routed_scaling_factor, bool norm_topk_prob, hipStream_t stream);

/** Returns true when `launch_hy4_fitq2_latent_moe_bf16` decodes experts of this FITQ2 code. */
bool hy4_fitq2_expert_code(uint32_t code_id);

/**
 * Runs routed FITQ2 experts with fused `gate_up_proj` and clamped SwiGLU over latent rows `[T, D]`. A row gets the same
 * bits for every `T`.
 * `act[T * K_top, inter]` receives the activations in the order of the experts and `routed[T * K_top, D]` the outputs by slot; `x_rot`
 * and `act_rot` receive scaled FP16 rows and their scales, `hy4_padded_row(K) / 2 + 1` floats for a row of `K` channels.
 */
void launch_hy4_fitq2_latent_moe_bf16(
    const __hip_bfloat16* x, const int32_t* ids, const float* weights, const ink::Qwen4FitqExpertDesc* descs,
    const uint32_t* gu_streams, const uint16_t* gu_srow_f16, const uint32_t* gu_isigns,
    const uint32_t* dn_streams, const uint16_t* dn_srow_f16, const uint32_t* dn_isigns,
    float* x_rot, __hip_bfloat16* act, float* act_rot, __hip_bfloat16* routed, __hip_bfloat16* out,
    uint32_t T, uint32_t K_top, uint32_t D, uint32_t inter, uint32_t gu_rot_in, uint32_t dn_rot_in,
    float swiglu_limit, hipStream_t stream, Hy4StageHook stage = {}, const uint32_t* out_isigns = nullptr,
    float* out_rot = nullptr, uint32_t out_rot_in = 1u);

/**
 * Fuses each target hidden state `target_hidden[B, H]` into slot 0 of `blocks[B, Q, H]`, and into slots 1 and 2 in
 * `fuse012` mode. `combined` holds `B * 2 * H` values and `fused` `B * H`.
 */
void launch_hy4_dfly_mtp_fusion(
    __hip_bfloat16* blocks, const __hip_bfloat16* target_hidden, const __hip_bfloat16* enorm,
    const __hip_bfloat16* hnorm, const __hip_bfloat16* eh_proj, const __hip_bfloat16* gate,
    const __hip_bfloat16* gate1, const __hip_bfloat16* gate2, __hip_bfloat16* combined, __hip_bfloat16* fused,
    int B, int Q, int H, float eps, bool fuse012, hipStream_t stream);

/** Builds `[Q, topk_len + local_window + Q]` draft attention positions from the target's top-k history. */
void launch_hy4_dfly_reuse_indices(
    const int32_t* target_topk, int32_t* out, int topk_len, int local_window, int Q, int anchor_pos,
    hipStream_t stream, const int32_t* d_anchor_pos = nullptr);

/**
 * Draft MLA attention. Row `t` is draft slot `t % Q` of draft block `t / Q`; it reads its slot's target KV before the
 * block's anchor `d_pos[t] - t % Q` and the BF16 block rows `draft_kv[t / Q]` from the anchor on. A null
 * `reuse_indices[T, reuse_k]` attends the full history. `max_keys` and `scores` follow `launch_hy4_mla_attn`.
 */
void launch_hy4_dfly_attn_reuse(
    const __hip_bfloat16* q_mla, const Hy4KvView* d_views, const __hip_bfloat16* draft_kv, const float* sink,
    const int32_t* reuse_indices, float* scores, size_t scores_floats, __hip_bfloat16* attn_lat, Hy4Rows rows, int Q,
    const Hy4MlaDims& dims, int reuse_k, int max_keys, float softmax_scale, hipStream_t stream);

/** Precomputes the hidden-state half of DFly2.1 logit correction across `N` rows into `gate_h` and `up_h`. */
void launch_hy4_dfly_logit_correction_prep(
    const __hip_bfloat16* slot_hidden, const __hip_bfloat16* hidden_norm, const __hip_bfloat16* gate_w,
    const __hip_bfloat16* up_w, __hip_bfloat16* normed, __hip_bfloat16* gate_h, __hip_bfloat16* up_h, int N, int H, int inter,
    float eps, hipStream_t stream);

/** Finishes DFly2.1 logit correction for `B` rows using precomputed hidden projections `gate_h` and `up_h`. */
void launch_hy4_dfly_logit_correction_step(
    const __hip_bfloat16* prev_embed, const __hip_bfloat16* embed_norm, const __hip_bfloat16* gate_w, const __hip_bfloat16* up_w,
    const __hip_bfloat16* down_w, const __hip_bfloat16* out_w, const __hip_bfloat16* gate_h, const __hip_bfloat16* up_h,
    float slot_scale, __hip_bfloat16* normed, __hip_bfloat16* act, __hip_bfloat16* low, float* logits, int B, int H, int inter,
    int rank, int V, float eps, hipStream_t stream);

/**
 * Adds one BF16 low-rank logit-correction step into `logits[B, V]` and leaves the scaled low vectors in `low[B, rank]`.
 * `combined` holds `B * 2 * H` values and `act` `B * 2 * inter`.
 */
void launch_hy4_dfly_logit_correction(
    const __hip_bfloat16* slot_hidden, const __hip_bfloat16* prev_embed, const __hip_bfloat16* hidden_norm,
    const __hip_bfloat16* embed_norm, const __hip_bfloat16* gate_w, const __hip_bfloat16* up_w,
    const __hip_bfloat16* down_w, const __hip_bfloat16* out_w, float slot_scale, __hip_bfloat16* combined,
    __hip_bfloat16* act, __hip_bfloat16* low, float* logits, int B, int H, int inter, int rank, int V, float eps,
    hipStream_t stream);

/** Writes `sigmoid(proj(concat(slot_hidden, low)))`; a null `low` drops the logit-correction input. */
void launch_hy4_dfly_confidence(
    const __hip_bfloat16* slot_hidden, const __hip_bfloat16* low, const __hip_bfloat16* proj_w,
    const float* proj_bias, float* prob, int H, int rank, hipStream_t stream);

/** BF16 weights of one vision encoder block, matrices in `[out, in]` row-major order. */
struct Hy4VitBlock {
    const __hip_bfloat16 *norm1_w, *norm1_b;
    const __hip_bfloat16 *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b;
    const __hip_bfloat16 *norm2_w, *norm2_b;
    const __hip_bfloat16 *fc1_w, *fc1_b, *fc2_w, *fc2_b;
};

/** Returns the FP32 elements of scratch that one encoder block needs when attention runs `tile_rows` queries at a time. */
constexpr size_t hy4_vit_scratch_floats(int patches, int hidden, int heads, int intermediate, int tile_rows) {
    const size_t n = static_cast<size_t>(patches);
    return n * (4u * static_cast<size_t>(hidden) + static_cast<size_t>(intermediate)) +
           n * static_cast<size_t>(heads) * static_cast<size_t>(tile_rows);
}

/**
 * Bilinearly resamples the learned `[edge * edge + 1, H]` grid, without its class row, to `[rows * cols, H]`. Both
 * axes use the scale `(size + 0.1) / edge`; only an output of exactly `edge` by `edge` is copied unchanged.
 */
void launch_hy4_vit_positions(
    const __hip_bfloat16* position, float* out, int edge, int rows, int cols, int H, hipStream_t stream);

/** Projects `[N, patch_dim]` patches to `[N, H]` and adds the resampled positions. */
void launch_hy4_vit_embed(
    const float* patches, const __hip_bfloat16* w, const __hip_bfloat16* b, const float* positions, float* x,
    int N, int patch_dim, int H, hipStream_t stream);

/** Applies one pre-norm encoder block to `x[N, H]` in place, with full-image attention in `tile_rows` query tiles. */
void launch_hy4_vit_block(
    const Hy4VitBlock& w, float* x, float* scratch, int N, int H, int heads, int intermediate, int tile_rows,
    float eps, hipStream_t stream);

/** Normalizes, merges 2 by 2 patches, projects to the text width and ends every merged row with `newline`. */
void launch_hy4_vit_merge(
    const float* x, const __hip_bfloat16* norm_w, const __hip_bfloat16* proj0_w, const __hip_bfloat16* proj0_b,
    const __hip_bfloat16* proj2_w, const __hip_bfloat16* proj2_b, const __hip_bfloat16* newline, float* scratch,
    __hip_bfloat16* out, int patch_rows, int patch_cols, int H, int out_H, float eps, hipStream_t stream);

/** Replaces token embedding `h[t]` with image embedding `image_rows[t]` where that index is not negative. */
void launch_hy4_image_splice(
    __hip_bfloat16* h, const int32_t* image_rows, const __hip_bfloat16* image_emb, int T, int H, hipStream_t stream);

/** Writes row `ids[t]` of `table[n_rows, H]` to `out[t, 0 .. copies)`; an id outside the table gives zeros. */
void launch_hy4_take_rows(
    const __hip_bfloat16* table, const int32_t* ids, __hip_bfloat16* out, int T, int n_rows, int copies, int H,
    hipStream_t stream, uint32_t ld = 0);

/** Computes `out = silu(gate) * up` over `n` elements. */
void launch_hy4_swiglu_bf16(
    const __hip_bfloat16* gate, const __hip_bfloat16* up, __hip_bfloat16* out, size_t n, hipStream_t stream);

/** Adds `x` to `y` over `n` elements. */
void launch_hy4_add_bf16(__hip_bfloat16* y, const __hip_bfloat16* x, size_t n, hipStream_t stream);

/** Writes the index of the largest value of each row of `logits[T, V]`; ties give the lowest index. */
void launch_hy4_argmax(const float* logits, int32_t* ids, int T, int V, hipStream_t stream);

}
}
