#pragma once
#include "models/hy4_flash/cuda/dfly_kernels.cuh"
#include "models/hy4_flash/batch_plan.hpp"
#include "models/hy4_flash/cuda/dfly_loader.cuh"
#include "models/hy4_flash/cuda/vision.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ink {

void Hy4FlashModel::linear_f32_rows(int T, const __nv_bfloat16* x, const Hy4FlashLinearWeight& W, float* y_local) {
    if (T <= 0) return;
    if (W.bf16 != nullptr) {
        linear_bf16_to_f32(T, x, W.bf16, y_local, vocab_count_loc, cfg.hidden_size);
        return;
    }
    if (W.is_fitq2_packed() && T <= hy4_cuda::kHy4CudaPackedRows) {
        cuda_fitq::launch_fitq2_packed_linear_bf16(
            x, W.fitq2_streams, W.fitq2_srow, W.fitq2_in_signs, W.fitq2_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, nullptr, y_local,
            static_cast<uint32_t>(T), static_cast<uint32_t>(W.rows), static_cast<uint32_t>(W.cols),
            W.fitq2_code_idx, W.fitq2_unit, W.fitq2_centre, W.fitq2_rot_in, W.fitq2_rot_out, stream);
        return;
    }
    if (W.is_fp8_b128() && (cfg.hidden_size & 15) == 0) {
        constexpr int kWarpsPerBlock = 4;
        const int blocks = (vocab_count_loc + kWarpsPerBlock - 1) / kWarpsPerBlock;
        for (int off = 0; off < T; off += hy4_cuda::kHy4MaxShareRows) {
            const int chunk = std::min(hy4_cuda::kHy4MaxShareRows, T - off);
            hy4_cuda::hy4_dispatch_rows<1>(chunk, [&](auto tag) {
                constexpr int kT = decltype(tag)::value;
                hy4_cuda::hy4_dfly_fp8_b128_linear_f32_batch_kernel<kT><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                    x + static_cast<size_t>(off) * cfg.hidden_size, W.fp8_w, W.fp8_scale,
                    y_local + static_cast<size_t>(off) * vocab_count_loc, vocab_count_loc, cfg.hidden_size,
                    W.fp8_block_r, W.fp8_block_c);
            });
        }
        return;
    }
    throw std::runtime_error("Hy4Flash: unsupported lm_head weight format for packed rows");
}

void Hy4FlashModel::execute_rollback_local(int committed_seq_len, int accepted_idx, int slot_id, int row_base) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    auto& slot = slots[static_cast<size_t>(slot_id)];
    slot.seq_len = std::max(0, committed_seq_len);
    if (static_cast<int>(slot.token_history.size()) > slot.seq_len) {
        slot.token_history.resize(static_cast<size_t>(slot.seq_len));
    }
    if (dfly_active() && accepted_idx >= 0) {
        const int H = cfg.hidden_size;
        hy4_cuda_check(
            cudaMemcpyAsync(
                slot.last_target_hidden,
                d_norm + static_cast<size_t>(row_base + accepted_idx) * H,
                static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream),
            "dfly_rb_hidden");
        const int n_dfly = dfly.cfg.num_hidden_layers;
        for (int i = 0; i < n_dfly; ++i) {
            const int k_len = slot.dfly_target_topk_len[static_cast<size_t>(i)];
            if (k_len > 0 && accepted_idx < dfly.max_verify_l) {
                hy4_cuda_check(
                    cudaMemcpyAsync(
                        slot.dfly_target_topk[static_cast<size_t>(i)],
                        slot.dfly_verify_topk_scratch[static_cast<size_t>(i)] +
                            static_cast<size_t>(accepted_idx) * dfly.cfg.target_index_topk,
                        static_cast<size_t>(k_len) * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, stream),
                    "dfly_rb_topk");
            }
        }
    }
}

void Hy4FlashModel::rollback_kv_cache(int committed_seq_len, int accepted_idx, int slot_id) {
    execute_rollback_local(committed_seq_len, accepted_idx, slot_id, 0);
}

void Hy4FlashModel::execute_draft_batch_local(
    const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots,
    int B, int k, int32_t* h_out_drafts, DraftTokenDist* h_out_q) {
    if (!dfly_active() || k <= 0) return;
    const int k_eff = std::min(k, dfly.cfg.max_speculative_tokens());
    const int Q = dfly.cfg.query_width(k_eff);
    std::vector<int> group;
    const size_t group_cap = static_cast<size_t>(std::max(1, hy4_cuda::kHy4CudaPackedRows / Q));
    for (int b = 0; b < B; ++b) {
        if (h_slots[b] < 0 || h_slots[b] >= max_slots) throw std::runtime_error("Hy4FlashDFly invalid slot_id");
        for (int j = 0; j < k; ++j) {
            const size_t o = static_cast<size_t>(b) * k + j;
            if (h_out_drafts != nullptr) h_out_drafts[o] = h_anchors[b];
            if (h_out_q != nullptr) h_out_q[o] = DraftTokenDist{};
        }
        if (h_positions[b] + Q <= max_seq_len) group.push_back(b);
        if (group.size() == group_cap || (b + 1 == B && !group.empty())) {
            draft_group(group, h_anchors, h_positions, h_slots, k, k_eff, h_out_drafts, h_out_q);
            group.clear();
        }
    }
}

void Hy4FlashModel::draft_group(
    const std::vector<int>& group, const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots,
    int k, int k_eff, int32_t* h_out_drafts, DraftTokenDist* h_out_q) {
    const int G = static_cast<int>(group.size());
    const int Q = dfly.cfg.query_width(k_eff);
    const int N = G * Q;
    const int H = cfg.hidden_size;
    const int qk_nope = cfg.qk_nope_head_dim;
    const int rope_dim = cfg.qk_rope_head_dim;
    const int v_dim = cfg.v_head_dim;
    const int kv_rank = cfg.kv_lora_rank;
    const int kv_stride = kv_rank + rope_dim;
    const float eps = dfly.cfg.rms_norm_eps;
    const float rope_theta = cfg.rope_theta_sparse;
    const bool rope_interleaved = cfg.mrope_interleaved;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(qk_nope + rope_dim));
    const int inter_loc = dfly.cfg.intermediate_size / tp_size;
    const size_t n_h = static_cast<size_t>(N) * H;

    int32_t* h_tok = h_pinned_rows;
    int32_t* h_pos = h_pinned_rows + hy4_cuda::kHy4CudaPackedRows;
    int32_t* h_slot = h_pinned_rows + 2 * hy4_cuda::kHy4CudaPackedRows;
    std::vector<int32_t> prev(static_cast<size_t>(G));
    for (int g = 0; g < G; ++g) {
        const int b = group[static_cast<size_t>(g)];
        std::vector<int32_t> q_ids;
        std::vector<int> q_pos;
        hy4_flash_dfly_ref::build_query_block(h_anchors[b], h_positions[b], k_eff, dfly.cfg, q_ids, q_pos);
        for (int q = 0; q < Q; ++q) {
            h_tok[g * Q + q] = q_ids[static_cast<size_t>(q)];
            h_pos[g * Q + q] = h_positions[b] + q;
            h_slot[g * Q + q] = h_slots[b];
        }
        prev[static_cast<size_t>(g)] = h_anchors[b];
    }
    const size_t row_bytes = static_cast<size_t>(N) * sizeof(int32_t);
    hy4_cuda_check(cudaMemcpyAsync(dfly.d_query_tokens, h_tok, row_bytes, cudaMemcpyHostToDevice, stream), "dfly_qtok_h2d");
    hy4_cuda_check(cudaMemcpyAsync(d_row_pos, h_pos, row_bytes, cudaMemcpyHostToDevice, stream), "dfly_qpos_h2d");
    hy4_cuda_check(cudaMemcpyAsync(d_row_slot, h_slot, row_bytes, cudaMemcpyHostToDevice, stream), "dfly_qslot_h2d");
    hy4_cuda::Hy4RowMap rows;
    rows.d_pos = d_row_pos;
    rows.d_row_slot = d_row_slot;
    upload_rope_rows(h_slot, h_pos, N);

    const bool correct = dfly.cfg.enable_logit_correction && dfly.lc_loaded();
    const bool want_conf = h_out_q != nullptr && dfly.conf_proj_w != nullptr;
    const int lc_rank = dfly.cfg.logit_correction_rank;
    const bool single_gpu = (tp_size == 1);

    bool any_reuse = false;
    for (int i = 0; i < dfly.cfg.num_hidden_layers && !any_reuse; ++i) {
        for (int g = 0; g < G; ++g) {
            const int b = group[static_cast<size_t>(g)];
            const auto& slot = slots[static_cast<size_t>(h_slots[b])];
            const int hist_k = slot.dfly_target_topk_len[static_cast<size_t>(i)];
            if (hist_k > 0 && h_positions[b] > dfly.cfg.target_index_topk + dfly.cfg.context_local_window) {
                any_reuse = true;
                break;
            }
        }
    }

    auto run_body = [&](bool use_dev_pos) {
        {
            const dim3 egrid((H + 255) / 256, N);
            hy4_cuda::hy4_dfly_embed_query_kernel<<<egrid, 256, 0, stream>>>(
                dfly.d_query_tokens, embed_w, dfly.d_h, N, H, cfg.vocab_size);
        }
        hy4_cuda::hy4_dfly_mtp_fusion_prep_batch_kernel<<<dim3(2, G), 256, 0, stream>>>(
            dfly.d_h, dfly.d_last_hidden_by_slot, d_row_slot,
            dfly.mtp_enorm, dfly.mtp_hnorm, dfly.d_comb, Q, H, eps);
        linear_proj(G, dfly.d_comb, dfly.mtp_eh_proj, dfly.d_fused);
        hy4_cuda::hy4_dfly_mtp_fusion_add_batch_kernel<<<dim3((H + 255) / 256, G), 256, 0, stream>>>(
            dfly.d_h, dfly.d_fused, dfly.mtp_gate, dfly.mtp_gate1, dfly.mtp_gate2, Q, H, dfly.cfg.is_fuse012());

        for (int i = 0; i < dfly.cfg.num_hidden_layers; ++i) {
            const auto& dl = dfly.layers[static_cast<size_t>(i)];
            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(dfly.d_h, dl.input_layernorm, dfly.d_norm, N, H, eps);
            linear_proj(N, dfly.d_norm, dl.q_a_proj, d_q_a);
            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(
                d_q_a, dl.q_a_layernorm, d_q_a_norm, N, cfg.q_lora_rank, eps);
            linear_proj(N, d_q_a_norm, dl.q_b_proj, d_q_b);
            linear_proj(N, dfly.d_norm, dl.kv_a_proj_with_mqa, d_kv_a);

            if (N >= 2 && N <= 4) {
                const dim3 agrid((kv_rank + 127) / 128, dl.local_heads, 1);
                const size_t smem_a = static_cast<size_t>(N) * qk_nope * sizeof(float);
                hy4_cuda::hy4_dispatch_rows(N, [&](auto tag) {
                    constexpr int kN = decltype(tag)::value;
                    hy4_cuda::hy4_mla_absorb_q_batch_kernel<kN><<<agrid, 128, smem_a, stream>>>(
                        d_q_b, dl.kv_b_proj, d_q_mla, dl.local_heads, qk_nope, rope_dim, v_dim, kv_rank);
                });
            } else if (N > 4) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                const int qk_dim = qk_nope + rope_dim;
                const long long stride_a = static_cast<long long>(qk_nope + v_dim) * kv_rank;
                hy4_cublas_check(
                    cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        kv_rank, N, qk_nope,
                        &alpha,
                        dl.kv_b_proj, CUDA_R_16BF, kv_rank, stride_a,
                        d_q_b, CUDA_R_16BF, dl.local_heads * qk_dim, static_cast<long long>(qk_dim),
                        &beta,
                        d_q_mla, CUDA_R_16BF, dl.local_heads * kv_stride, static_cast<long long>(kv_stride),
                        dl.local_heads,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "dfly_mla_absorb_q_batched");
            } else {
                const dim3 agrid((kv_rank + 127) / 128, dl.local_heads, 1);
                hy4_cuda::hy4_mla_absorb_q_kernel<<<agrid, 128, 0, stream>>>(
                    d_q_b, dl.kv_b_proj, d_q_mla, 1, dl.local_heads, qk_nope, rope_dim, v_dim, kv_rank);
            }
            hy4_cuda::hy4_mla_q_rope_write_kernel<<<dim3(dl.local_heads, N), 32, 0, stream>>>(
                d_q_b, d_q_mla, N, dl.local_heads, rows, qk_nope, rope_dim, kv_rank, rope_theta, rope_interleaved, hy4_rope_rows(d_rope_thw, cfg));

            const int tl = dl.target_kv_layer;
            const int tl_cap = layer_kv_cap[static_cast<size_t>(tl)];
            const bool tl_fp8 = layer_uses_fp8_kv(tl);
            if (!any_reuse && Q >= 2 && Q <= 8 && kv_rank <= 512 && kv_stride <= 768) {
                hy4_cuda::hy4_dfly_prep_kv_rope_local_batch_kernel<<<dim3(Q, G), 256, 0, stream>>>(
                    d_kv_a, dl.kv_a_layernorm, dfly.d_kv_block, d_row_pos, Q,
                    kv_rank, rope_dim, rope_theta, eps, rope_interleaved, hy4_rope_rows(d_rope_thw, cfg));
                const size_t tbl_off = static_cast<size_t>(tl) * static_cast<size_t>(max_slots);
                const size_t smem_q = static_cast<size_t>(Q) * kv_stride * sizeof(__nv_bfloat16);
                hy4_cuda::hy4_dispatch_rows(Q, [&](auto tag) {
                    constexpr int kQ = decltype(tag)::value;
                    if constexpr (kQ <= 8) {
                        if (tl_fp8) {
                            hy4_cuda::hy4_dfly_mla_attn_reuse_batch_fp8_slots_kernel<kQ><<<dim3(dl.local_heads, G), 256, smem_q, stream>>>(
                                d_q_mla, d_kv_fp8_by_slot + tbl_off, d_kv_scale_by_slot + tbl_off,
                                dfly.d_kv_block, dl.learnable_sink, d_attn_lat,
                                d_row_pos, d_row_slot, dl.local_heads, tl_cap, kv_rank, rope_dim, softmax_scale);
                        } else {
                            hy4_cuda::hy4_dfly_mla_attn_reuse_batch_slots_kernel<kQ><<<dim3(dl.local_heads, G), 256, smem_q, stream>>>(
                                d_q_mla, d_kv_by_slot + tbl_off,
                                dfly.d_kv_block, dl.learnable_sink, d_attn_lat,
                                d_row_pos, d_row_slot, dl.local_heads, tl_cap, kv_rank, rope_dim, softmax_scale);
                        }
                    }
                });
            } else {
                for (int g = 0; g < G; ++g) {
                    const int b = group[static_cast<size_t>(g)];
                    auto& slot = slots[static_cast<size_t>(h_slots[b])];
                    const int anchor_pos = h_positions[b];
                    const size_t row0 = static_cast<size_t>(g) * Q;
                    const int32_t* pos_ptr = use_dev_pos ? (d_row_pos + row0) : nullptr;
                    hy4_cuda::hy4_dfly_prep_kv_rope_local_kernel<<<Q, 256, 0, stream>>>(
                        d_kv_a + row0 * kv_stride, dl.kv_a_layernorm, dfly.d_kv_block, Q, anchor_pos, pos_ptr,
                        kv_rank, rope_dim, rope_theta, eps, rope_interleaved, hy4_rope_rows(d_rope_thw, cfg, row0));
                    const __nv_bfloat16* q_mla = d_q_mla + row0 * dl.local_heads * kv_stride;
                    __nv_bfloat16* lat = d_attn_lat + row0 * dl.local_heads * kv_rank;
                    const __nv_bfloat16* target_kv = slot.kv_cache[static_cast<size_t>(tl)];
                    const uint8_t* target_kv_fp8 = slot.kv_cache_fp8[static_cast<size_t>(tl)];
                    const float* target_kv_sc = slot.kv_scale[static_cast<size_t>(tl)];
                    const int hist_k = slot.dfly_target_topk_len[static_cast<size_t>(i)];
                    const int local_window = dfly.cfg.context_local_window;
                    const bool reuse = hist_k > 0 && anchor_pos > dfly.cfg.target_index_topk + local_window;
                    const int reuse_k = reuse ? hist_k + local_window + Q : 0;
                    if (reuse) {
                        hy4_cuda::hy4_dfly_build_reuse_indices_kernel<<<dim3((reuse_k + 255) / 256, Q), 256, 0, stream>>>(
                            slot.dfly_target_topk[static_cast<size_t>(i)], dfly.d_reuse_indices, hist_k, local_window, Q, anchor_pos);
                    }
                    if (tl_fp8) {
                        hy4_cuda::hy4_dfly_mla_attn_reuse_fp8_kernel<<<dim3(dl.local_heads, Q), 256, 0, stream>>>(
                            q_mla, target_kv_fp8, target_kv_sc, dfly.d_kv_block, dl.learnable_sink,
                            reuse ? dfly.d_reuse_indices : nullptr, lat,
                            Q, dl.local_heads, anchor_pos, pos_ptr, tl_cap, kv_rank, rope_dim, reuse_k, softmax_scale);
                    } else {
                        hy4_cuda::hy4_dfly_mla_attn_reuse_kernel<<<dim3(dl.local_heads, Q), 256, 0, stream>>>(
                            q_mla, target_kv, dfly.d_kv_block, dl.learnable_sink, reuse ? dfly.d_reuse_indices : nullptr, lat,
                            Q, dl.local_heads, anchor_pos, pos_ptr, tl_cap, kv_rank, rope_dim, reuse_k, softmax_scale);
                    }
                }
            }

            const bool gated = cfg.gated_mla && dl.linear_gate.is_valid();
            if (gated) linear_proj(N, dfly.d_norm, dl.linear_gate, d_attn_gate);
            {
                constexpr int kWarpsPerBlock = 8;
                const __nv_bfloat16* gate_ptr = gated ? d_attn_gate : nullptr;
                const dim3 ugrid((v_dim + kWarpsPerBlock - 1) / kWarpsPerBlock, dl.local_heads, 1);
                if (N >= 2 && N <= 4 && (kv_rank & 7) == 0) {
                    const size_t smem = static_cast<size_t>(N) * kv_rank * sizeof(__nv_bfloat16);
                    hy4_cuda::hy4_dispatch_rows(N, [&](auto tag) {
                        constexpr int kN = decltype(tag)::value;
                        hy4_cuda::hy4_mla_unabsorb_v_gate_batch_kernel<kN><<<ugrid, kWarpsPerBlock * 32, smem, stream>>>(
                            d_attn_lat, dl.kv_b_proj, gate_ptr, d_attn_v, dl.local_heads, qk_nope, v_dim, kv_rank);
                    });
                } else if (N > 4) {
                    const float alpha = 1.0f;
                    const float beta = 0.0f;
                    const long long stride_a = static_cast<long long>(qk_nope + v_dim) * kv_rank;
                    hy4_cublas_check(
                        cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            v_dim, N, kv_rank,
                            &alpha,
                            dl.kv_b_proj + static_cast<size_t>(qk_nope) * kv_rank, CUDA_R_16BF, kv_rank, stride_a,
                            d_attn_lat, CUDA_R_16BF, dl.local_heads * kv_rank, static_cast<long long>(kv_rank),
                            &beta,
                            d_attn_v, CUDA_R_16BF, dl.local_heads * v_dim, static_cast<long long>(v_dim),
                            dl.local_heads,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "dfly_mla_unabsorb_v_batched");
                    if (gated) {
                        const size_t n_v = static_cast<size_t>(N) * dl.local_heads * v_dim;
                        hy4_cuda::hy4_mul_sigmoid_inplace_bf16_kernel<<<(n_v + 255u) / 256u, 256, 0, stream>>>(
                            d_attn_v, d_attn_gate, n_v);
                    }
                } else {
                    const dim3 tgrid(ugrid.x, ugrid.y, N);
                    hy4_cuda::hy4_mla_unabsorb_v_gate_kernel<<<tgrid, kWarpsPerBlock * 32, 0, stream>>>(
                        d_attn_lat, dl.kv_b_proj, gate_ptr, d_attn_v, N, dl.local_heads, qk_nope, v_dim, kv_rank);
                }
            }

            linear_proj(N, d_attn_v, dl.o_proj, d_attn_out);
            allreduce_bf16(d_attn_out, n_h);
            if (dl.post_proj_norm != nullptr) {
                hy4_cuda::hy4_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(d_attn_out, dl.post_proj_norm, d_attn_out, N, H, eps);
            }
            hy4_cuda::hy4_add_bf16_kernel<<<(n_h + 255) / 256, 256, 0, stream>>>(dfly.d_h, d_attn_out, n_h);

            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(
                dfly.d_h, dl.post_attention_layernorm, dfly.d_norm, N, H, eps);
            if (N >= 2 && N <= hy4_cuda::kHy4MaxShareRows && dl.mlp_gate_proj.is_fp8_b128() && dl.mlp_up_proj.is_fp8_b128() && (H & 15) == 0) {
                launch_fp8_swiglu_batch(N, dfly.d_norm, dl.mlp_gate_proj, dl.mlp_up_proj, d_mlp_act);
            } else {
                linear_proj(N, dfly.d_norm, dl.mlp_gate_proj, d_mlp_gate);
                linear_proj(N, dfly.d_norm, dl.mlp_up_proj, d_mlp_up);
                const size_t n_act = static_cast<size_t>(N) * inter_loc;
                hy4_cuda::hy4_swiglu_bf16_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(
                    d_mlp_gate, d_mlp_up, d_mlp_act, n_act, 0.0f);
            }
            linear_proj(N, d_mlp_act, dl.mlp_down_proj, d_mlp_out);
            allreduce_bf16(d_mlp_out, n_h);
            hy4_cuda::hy4_add_bf16_kernel<<<(n_h + 255) / 256, 256, 0, stream>>>(dfly.d_h, d_mlp_out, n_h);
        }

        hy4_cuda::hy4_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(dfly.d_h, dfly.final_norm, dfly.d_norm, N, H, eps);

        const int steps = G * k_eff;
        hy4_cuda::hy4_dfly_gather_step_hidden_kernel<<<dim3((H + 255) / 256, steps), 256, 0, stream>>>(
            dfly.d_norm, dfly.d_h, G, Q, k_eff, dfly.cfg.slot_offset(), H);
        const __nv_bfloat16* step_h = dfly.d_h;
        linear_f32_rows(steps, step_h, dfly.lm_head, dfly.d_logits_local);

        if (single_gpu) {
            if (correct && dfly.lc_is_bf16()) {
                const int lc_inter_loc = dfly.lc_gate_bf16.rows;
                hy4_cuda::hy4_rmsnorm_bf16_kernel<<<steps, 256, 0, stream>>>(
                    step_h, dfly.lc_hidden_norm, dfly.d_comb, steps, H, eps);
                hy4_cuda::launch_dfly_lc_prep_hidden_bf16(
                    dfly.d_comb, dfly.lc_gate_bf16.bf16, dfly.lc_up_bf16.bf16,
                    dfly.d_lc_gate_h, dfly.d_lc_up_h, steps, H, lc_inter_loc, stream, cublas);
                for (int step = 0; step < k_eff; ++step) {
                    const size_t row0 = static_cast<size_t>(step) * static_cast<size_t>(G);
                    const int32_t* prev_ptr = (step == 0) ? dfly.d_query_tokens : (d_row_argmax + row0 - G);
                    const int prev_stride = (step == 0) ? Q : 1;
                    hy4_cuda::hy4_dfly_lc_embed_norm_batch_kernel<<<G, 256, 0, stream>>>(
                        prev_ptr, prev_stride, embed_w, cfg.vocab_size, dfly.lc_embed_norm, dfly.d_comb, H, eps);
                    hy4_cuda::launch_dfly_lc_step_bf16(
                        dfly.d_comb, dfly.lc_gate_bf16.bf16, dfly.lc_up_bf16.bf16, dfly.lc_down_bf16.bf16,
                        dfly.d_lc_gate_h + row0 * lc_inter_loc, dfly.d_lc_up_h + row0 * lc_inter_loc,
                        dfly.lc_slot_scale, step, dfly.d_lc_act, dfly.d_lc_low, G, H, lc_inter_loc, lc_rank, stream);
                    hy4_cuda::launch_dfly_lc_out_add_batch_bf16(
                        dfly.d_lc_low, dfly.lc_out_bf16.bf16,
                        dfly.d_logits_local + row0 * vocab_count_loc, G, vocab_count_loc, lc_rank, stream);
                    if (want_conf) {
                        hy4_cuda::hy4_dfly_confidence_head_batch_kernel<<<G, 256, 0, stream>>>(
                            step_h + row0 * H, dfly.d_lc_low, dfly.conf_proj_w, dfly.conf_proj_b,
                            dfly.d_conf_prob + row0, H, lc_rank, dfly.cfg.confidence_head_with_lc);
                    }
                    hy4_cuda::hy4_dfly_argmax_batch_f32_kernel<<<G, 256, 0, stream>>>(
                        dfly.d_logits_local + row0 * vocab_count_loc,
                        d_row_max_vals + row0, d_row_argmax + row0, G, vocab_count_loc, vocab_start_loc);
                }
            } else {
                for (int step = 0; step < k_eff; ++step) {
                    const size_t row0 = static_cast<size_t>(step) * static_cast<size_t>(G);
                    auto hidden_at = [&](int g) { return step_h + (row0 + g) * H; };
                    auto logits_at = [&](int g) { return dfly.d_logits_local + (row0 + g) * vocab_count_loc; };
                    auto low_at = [&](int g) { return dfly.d_lc_low + static_cast<size_t>(g) * lc_rank; };
                    if (correct) {
                        const int lc_inter_loc = dfly.lc_gate_proj.rows;
                        const int gs = dfly.cfg.lc_int4_group_size;
                        constexpr int kWarps = 8;
                        for (int g = 0; g < G; ++g) {
                            const int32_t* prev_ptr = (step == 0)
                                ? (dfly.d_query_tokens + static_cast<size_t>(g) * Q)
                                : (d_row_argmax + row0 - G + g);
                            hy4_cuda::hy4_dfly_lc_prep_kernel<<<2, 256, 0, stream>>>(
                                hidden_at(g), embed_w, 0, prev_ptr, cfg.vocab_size,
                                dfly.lc_hidden_norm, dfly.lc_embed_norm, dfly.d_comb, H, eps);
                            hy4_cuda::hy4_dfly_lc_gate_up_swiglu_int4_kernel<<<
                                (lc_inter_loc + kWarps - 1) / kWarps, kWarps * 32, static_cast<size_t>(2 * H) * sizeof(__nv_bfloat16), stream>>>(
                                dfly.d_comb, dfly.lc_gate_proj.packed, dfly.lc_gate_proj.scale,
                                dfly.lc_up_proj.packed, dfly.lc_up_proj.scale, dfly.d_lc_act, lc_inter_loc, 2 * H, gs);
                            hy4_cuda::hy4_dfly_lc_down_int4_kernel<<<
                                (lc_rank + kWarps - 1) / kWarps, kWarps * 32, static_cast<size_t>(lc_inter_loc) * sizeof(__nv_bfloat16), stream>>>(
                                dfly.d_lc_act, dfly.lc_down_proj.packed, dfly.lc_down_proj.scale, low_at(g), lc_rank, lc_inter_loc, gs);
                        }
                        for (int g = 0; g < G; ++g) {
                            if (dfly.lc_slot_scale != nullptr) {
                                hy4_cuda::hy4_dfly_scale_bf16_kernel<<<(lc_rank + 127) / 128, 128, 0, stream>>>(
                                    low_at(g), dfly.lc_slot_scale, step, lc_rank);
                            }
                            hy4_cuda::hy4_dfly_lc_out_add_int4_kernel<<<
                                (vocab_count_loc + kWarps - 1) / kWarps, kWarps * 32, static_cast<size_t>(lc_rank) * sizeof(__nv_bfloat16), stream>>>(
                                low_at(g), dfly.lc_out_proj.packed, dfly.lc_out_proj.scale, logits_at(g), vocab_count_loc, lc_rank, gs);
                        }
                    }
                    if (want_conf) {
                        hy4_cuda::hy4_dfly_confidence_head_batch_kernel<<<G, 256, 0, stream>>>(
                            step_h + row0 * H, correct ? dfly.d_lc_low : nullptr, dfly.conf_proj_w, dfly.conf_proj_b,
                            dfly.d_conf_prob + row0, H, lc_rank, dfly.cfg.confidence_head_with_lc);
                    }
                    hy4_cuda::hy4_dfly_argmax_batch_f32_kernel<<<G, 256, 0, stream>>>(
                        dfly.d_logits_local + row0 * vocab_count_loc,
                        d_row_max_vals + row0, d_row_argmax + row0, G, vocab_count_loc, vocab_start_loc);
                }
            }
        }
    };

    if (single_gpu) {
        static const bool prof_on = []() {
            const char* v = std::getenv("HY41_PROFILE");
            return v != nullptr && v[0] == '1';
        }();
        const bool graph_ok =
            !prof_on &&
            G >= 1 && G <= max_slots &&
            !any_reuse &&
            Q >= 2 && Q <= 8 &&
            kv_rank <= 512 && kv_stride <= 768 &&
            k_eff >= 1 && k_eff < 8;
        const size_t gi = graph_ok
            ? ((static_cast<size_t>(G) * 8u + static_cast<size_t>(k_eff)) * 2u + (want_conf ? 1u : 0u))
            : 0u;
        if (!graph_ok || !draft_graph_warmed[gi]) {
            run_body(graph_ok);
            if (graph_ok) draft_graph_warmed[gi] = true;
        } else {
            if (draft_graphs[gi] == nullptr) {
                hy4_cuda_check(cudaStreamSynchronize(stream), "draft_graph_pre_sync");
                cudaGraph_t graph = nullptr;
                hy4_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "draft_graph_begin");
                run_body(true);
                hy4_cuda_check(cudaStreamEndCapture(stream, &graph), "draft_graph_end");
                hy4_cuda_check(cudaGraphInstantiate(&draft_graphs[gi], graph, nullptr, nullptr, 0), "draft_graph_inst");
                cudaGraphDestroy(graph);
            }
            hy4_cuda_check(cudaGraphLaunch(draft_graphs[gi], stream), "draft_graph_launch");
        }
        const size_t total_out = static_cast<size_t>(G) * static_cast<size_t>(k_eff);
        hy4_cuda_check(
            cudaMemcpyAsync(h_pinned_row_idxs, d_row_argmax, total_out * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
            "dfly_arg_d2h");
        std::vector<float> conf(total_out, 1.0f);
        if (want_conf) {
            hy4_cuda_check(
                cudaMemcpyAsync(conf.data(), dfly.d_conf_prob, total_out * sizeof(float), cudaMemcpyDeviceToHost, stream),
                "dfly_cf_d2h");
        }
        hy4_cuda_check(cudaStreamSynchronize(stream), "dfly_sync");
        for (int step = 0; step < k_eff; ++step) {
            for (int g = 0; g < G; ++g) {
                const size_t out_idx = static_cast<size_t>(step) * G + g;
                const size_t base = static_cast<size_t>(group[static_cast<size_t>(g)]) * k;
                const int32_t tok = h_pinned_row_idxs[out_idx];
                if (h_out_drafts != nullptr) {
                    std::fill(h_out_drafts + base + step, h_out_drafts + base + k, tok);
                }
                if (h_out_q != nullptr) {
                    DraftTokenDist& q = h_out_q[base + step];
                    q.ids[0] = tok;
                    q.probs[0] = 1.0f;
                    q.count = 1;
                    q.pre_conf = conf[out_idx];
                }
            }
        }
        return;
    }

    run_body(false);
    const __nv_bfloat16* step_h = dfly.d_h;
    for (int step = 0; step < k_eff; ++step) {
        const size_t row0 = static_cast<size_t>(step) * static_cast<size_t>(G);
        auto hidden_at = [&](int g) { return step_h + (row0 + g) * H; };
        auto logits_at = [&](int g) { return dfly.d_logits_local + (row0 + g) * vocab_count_loc; };
        auto low_at = [&](int g) { return dfly.d_lc_low + static_cast<size_t>(g) * lc_rank; };
        if (correct) {
            const int lc_inter_loc = dfly.lc_is_bf16() ? dfly.lc_gate_bf16.rows : dfly.lc_gate_proj.rows;
            const int gs = dfly.cfg.lc_int4_group_size;
            constexpr int kWarps = 8;
            for (int g = 0; g < G; ++g) {
                hy4_cuda::hy4_dfly_lc_prep_kernel<<<2, 256, 0, stream>>>(
                    hidden_at(g), embed_w, prev[static_cast<size_t>(g)], nullptr, cfg.vocab_size,
                    dfly.lc_hidden_norm, dfly.lc_embed_norm, dfly.d_comb, H, eps);
                if (dfly.lc_is_bf16()) {
                    hy4_cuda::launch_dfly_lc_low_bf16(
                        dfly.d_comb, dfly.lc_gate_bf16.bf16, dfly.lc_up_bf16.bf16, dfly.lc_down_bf16.bf16,
                        dfly.d_lc_act, low_at(g), lc_inter_loc, 2 * H, lc_rank, stream);
                    continue;
                }
                hy4_cuda::hy4_dfly_lc_gate_up_swiglu_int4_kernel<<<
                    (lc_inter_loc + kWarps - 1) / kWarps, kWarps * 32, static_cast<size_t>(2 * H) * sizeof(__nv_bfloat16), stream>>>(
                    dfly.d_comb, dfly.lc_gate_proj.packed, dfly.lc_gate_proj.scale,
                    dfly.lc_up_proj.packed, dfly.lc_up_proj.scale, dfly.d_lc_act, lc_inter_loc, 2 * H, gs);
                hy4_cuda::hy4_dfly_lc_down_int4_kernel<<<
                    (lc_rank + kWarps - 1) / kWarps, kWarps * 32, static_cast<size_t>(lc_inter_loc) * sizeof(__nv_bfloat16), stream>>>(
                    dfly.d_lc_act, dfly.lc_down_proj.packed, dfly.lc_down_proj.scale, low_at(g), lc_rank, lc_inter_loc, gs);
            }
            allreduce_bf16(dfly.d_lc_low, static_cast<size_t>(G) * lc_rank);
            for (int g = 0; g < G; ++g) {
                if (dfly.lc_slot_scale != nullptr) {
                    hy4_cuda::hy4_dfly_scale_bf16_kernel<<<(lc_rank + 127) / 128, 128, 0, stream>>>(
                        low_at(g), dfly.lc_slot_scale, step, lc_rank);
                }
                if (dfly.lc_is_bf16()) {
                    hy4_cuda::launch_dfly_lc_out_add_bf16(
                        low_at(g), dfly.lc_out_bf16.bf16, logits_at(g), vocab_count_loc, lc_rank, stream);
                    continue;
                }
                hy4_cuda::hy4_dfly_lc_out_add_int4_kernel<<<
                    (vocab_count_loc + kWarps - 1) / kWarps, kWarps * 32, static_cast<size_t>(lc_rank) * sizeof(__nv_bfloat16), stream>>>(
                    low_at(g), dfly.lc_out_proj.packed, dfly.lc_out_proj.scale, logits_at(g), vocab_count_loc, lc_rank, gs);
            }
        }
        for (int g = 0; g < G; ++g) {
            if (want_conf) {
                hy4_cuda::hy4_dfly_confidence_head_kernel<<<1, 256, 0, stream>>>(
                    hidden_at(g), correct ? low_at(g) : nullptr, dfly.conf_proj_w, dfly.conf_proj_b, dfly.d_conf_prob + g,
                    H, lc_rank, dfly.cfg.confidence_head_with_lc);
            }
            hy4_cuda::hy4_dfly_argmax_batch_f32_kernel<<<1, 256, 0, stream>>>(
                logits_at(g), d_row_max_vals + g, d_row_argmax + g, 1, vocab_count_loc, vocab_start_loc);
        }
        std::vector<float> conf(static_cast<size_t>(G), 1.0f);
        if (want_conf) {
            hy4_cuda_check(
                cudaMemcpyAsync(conf.data(), dfly.d_conf_prob, conf.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                "dfly_cf_d2h");
        }
        hy4_cuda_check(cudaGetLastError(), "draft kernel launch");
        prev = reduce_row_argmax(d_row_max_vals, d_row_argmax, G, true);
        for (int g = 0; g < G; ++g) {
            const size_t gi = static_cast<size_t>(g);
            const size_t base = static_cast<size_t>(group[gi]) * k;
            if (h_out_drafts != nullptr) {
                std::fill(h_out_drafts + base + step, h_out_drafts + base + k, prev[gi]);
            }
            if (h_out_q != nullptr) {
                DraftTokenDist& q = h_out_q[base + step];
                q.ids[0] = prev[gi];
                q.probs[0] = 1.0f;
                q.count = 1;
                q.pre_conf = conf[gi];
            }
        }
    }
}

void Hy4FlashModel::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots,
    int B, int k, int32_t* h_out_drafts, const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    (void)sel_params;
    if (B <= 0 || k <= 0) return;
    if (!dfly_active()) {
        for (int i = 0; i < B * k; ++i) {
            if (h_out_drafts != nullptr) h_out_drafts[i] = h_anchors[i / k];
            if (h_out_q != nullptr) h_out_q[i] = DraftTokenDist{};
        }
        return;
    }
    check_batch_args(h_anchors, h_slots, h_positions, nullptr, B);
    DsTpStepCmd cmd{};
    cmd.op = DsTpOp::DsparkDraftBatch;
    cmd.start_pos = k;
    bcast_rows_cmd(cmd, h_anchors, h_slots, h_positions, nullptr, B);
    execute_draft_batch_local(h_anchors, h_positions, h_slots, B, k, h_out_drafts, h_out_q);
}

void Hy4FlashModel::draft_tokens(int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id) {
    draft_tokens(anchor_tok, anchor_pos, k, h_out_drafts, slot_id, nullptr, nullptr);
}

void Hy4FlashModel::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    draft_tokens_batch(&anchor_tok, &anchor_pos, &slot_id, 1, k, h_out_drafts, sel_params, h_out_q);
}

void Hy4FlashModel::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    forward_verify_greedy(h_tokens, T, start_pos, h_out_tokens, 0);
}

void Hy4FlashModel::forward_verify_greedy(
    const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (T <= 0) return;
    forward_batch_verify_greedy(h_tokens, &slot_id, &start_pos, 1, T, h_out_tokens);
}

SpecVerifyResult Hy4FlashModel::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p,
    std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
    int top_k, const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists,
    float min_p, const DryRepetitionTracker* dry_tracker, int slot_id) {
    SpecVerifyResult res{};
    std::mt19937* rng_ptr = &rng;
    forward_batch_verify_sampled(
        h_tokens, &slot_id, &start_pos, 1, T, &temperature, &top_p, &rng_ptr, &think_tracker, &res,
        &top_k, &q_dists, &min_p, &dry_tracker);
    return res;
}

}
