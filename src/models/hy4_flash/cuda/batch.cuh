#pragma once
#include "models/hy4_flash/batch_plan.hpp"
#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/cuda/loader.cuh"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ink {

hy4_flash_batch::EngramHashSpec Hy4FlashModel::engram_hash_spec(const Hy4FlashEngramLayerWeights& eg) const {
    hy4_flash_batch::EngramHashSpec spec;
    spec.token_map = engram_token_map.data();
    spec.vocab_size = static_cast<int>(engram_token_map.size());
    spec.pad_mapped_id = engram_pad_mapped;
    spec.pad_id = cfg.engram_pad_id;
    spec.multipliers = eg.multipliers.data();
    spec.primes = eg.primes.data();
    spec.offsets = eg.offsets.data();
    spec.max_ngram = cfg.engram_max_ngram_size;
    spec.heads_per_ngram = cfg.engram_n_head_per_ngram;
    return spec;
}

void Hy4FlashModel::upload_engram_rows(const hy4_flash_batch::RowPlan& plan) {
    if (!engram_enabled) return;
    const size_t heads = static_cast<size_t>(cfg.engram_total_heads());
    int32_t* dst = h_pinned_eg_hashes;
    for (const auto& lw : layers) {
        if (!lw.engram.present) continue;
        const auto spec = engram_hash_spec(lw.engram);
        for (int s = 0; s < plan.n_seqs; ++s) {
            const size_t si = static_cast<size_t>(s);
            hy4_flash_batch::engram_row_hashes(
                slots[static_cast<size_t>(plan.seq_slot[si])].token_history, plan.seq_pos[si], plan.seq_len[si],
                spec, h_eg_win_scratch, dst);
            skip_engram_rows(plan.tokens.data() + plan.seq_off[si], plan.seq_len[si], dst);
            dst += static_cast<size_t>(plan.seq_len[si]) * heads;
        }
    }
    hy4_cuda_check(
        cudaMemcpyAsync(
            d_engram_hashes_all, h_pinned_eg_hashes,
            static_cast<size_t>(dst - h_pinned_eg_hashes) * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "eg_all_h2d");
}

void Hy4FlashModel::capture_dfly_topk(
    int layer, int T, int slot_id, int end_pos, const int32_t* sparse_ptr, int sparse_k,
    const hy4_flash_batch::RowPlan* plan) {
    const int stride = dfly.cfg.target_index_topk;
    const int copy_k = std::min(sparse_k, stride);
    auto copy_row = [&](int32_t* dst, int row) {
        hy4_cuda_check(
            cudaMemcpyAsync(
                dst, sparse_ptr + static_cast<size_t>(row) * sparse_k,
                static_cast<size_t>(copy_k) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream),
            "dfly_cap_topk");
    };
    for (size_t di = 0; di < static_cast<size_t>(dfly.cfg.num_hidden_layers); ++di) {
        if (dfly.cfg.target_index_layers[di] != layer) continue;
        if (plan == nullptr) {
            auto& slot = slots[static_cast<size_t>(slot_id)];
            const bool sparse = sparse_ptr != nullptr && end_pos > sparse_k;
            slot.dfly_target_topk_len[di] = sparse ? copy_k : 0;
            if (sparse) copy_row(slot.dfly_target_topk[di], T - 1);
            continue;
        }
        for (int s = 0; s < plan->n_seqs; ++s) {
            const size_t si = static_cast<size_t>(s);
            auto& slot = slots[static_cast<size_t>(plan->seq_slot[si])];
            const bool sparse = sparse_ptr != nullptr && plan->seq_pos[si] + plan->seq_len[si] > sparse_k;
            slot.dfly_target_topk_len[di] = sparse ? copy_k : 0;
            for (int t = 0; sparse && t < plan->seq_len[si]; ++t) {
                copy_row(slot.dfly_verify_topk_scratch[di] + static_cast<size_t>(t) * stride, plan->seq_off[si] + t);
            }
        }
    }
}

void Hy4FlashModel::run_forward_rows(const hy4_flash_batch::RowPlan& plan) {
    const int N = plan.n_rows;
    if (N <= 0 || N > hy4_cuda::kHy4CudaPackedRows) throw std::runtime_error("Hy4Flash batch: row count out of range");
    for (int s = 0; s < plan.n_seqs; ++s) {
        const size_t si = static_cast<size_t>(s);
        if (dfly_active() && plan.seq_len[si] > dfly.max_verify_l) {
            throw std::runtime_error("Hy4Flash batch: verify length exceeds DFly block size");
        }
        if (chunk_has_image(plan.seq_slot[si], plan.seq_pos[si], plan.seq_len[si])) {
            throw std::runtime_error("Hy4Flash batch: image tokens must be prefilled, not decoded");
        }
        hy4_flash_batch::record_tokens(
            slots[static_cast<size_t>(plan.seq_slot[si])].token_history,
            plan.tokens.data() + plan.seq_off[si], plan.seq_len[si], plan.seq_pos[si], cfg.engram_pad_id);
    }
    upload_engram_rows(plan);

    const size_t bytes = static_cast<size_t>(N) * sizeof(int32_t);
    int32_t* h_tok = h_pinned_rows;
    int32_t* h_pos = h_pinned_rows + hy4_cuda::kHy4CudaPackedRows;
    int32_t* h_slot = h_pinned_rows + 2 * hy4_cuda::kHy4CudaPackedRows;
    std::memcpy(h_tok, plan.tokens.data(), bytes);
    std::memcpy(h_pos, plan.row_pos.data(), bytes);
    std::memcpy(h_slot, plan.row_slot.data(), bytes);
    hy4_cuda_check(cudaMemcpyAsync(d_tokens, h_tok, bytes, cudaMemcpyHostToDevice, stream), "rows_tok_h2d");
    hy4_cuda_check(cudaMemcpyAsync(d_row_pos, h_pos, bytes, cudaMemcpyHostToDevice, stream), "rows_pos_h2d");
    hy4_cuda_check(cudaMemcpyAsync(d_row_slot, h_slot, bytes, cudaMemcpyHostToDevice, stream), "rows_slot_h2d");
    upload_rope_rows(plan.row_slot.data(), plan.row_pos.data(), N);

    bool collectives_graph_safe = (tp_size == 1);
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size > 1 && tp_comm.rdma.active()) {
        collectives_graph_safe = static_cast<size_t>(N) * static_cast<size_t>((cfg.hc_mult + 1) * cfg.hidden_size) <=
                                 static_cast<size_t>(tp_comm.rdma.max_elems());
    }
#endif
    auto run = [&]() { run_forward_chunk(nullptr, N, 0, plan.seq_slot[0], false, nullptr, &plan); };
    const bool graph_ok = collectives_graph_safe && !hy4_profile_enabled() &&
                          plan.max_end() <= cfg.compressed_indexer_candidate_topk;
    const size_t gi = static_cast<size_t>(N);
    if (!graph_ok || !row_graph_warmed[gi]) {
        run();
        row_graph_warmed[gi] = row_graph_warmed[gi] || graph_ok;
        return;
    }
    if (row_graphs[gi] == nullptr) {
        hy4_cuda_check(cudaStreamSynchronize(stream), "rows_graph_pre_sync");
        cudaGraph_t graph = nullptr;
        hy4_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "rows_graph_begin");
        run();
        hy4_cuda_check(cudaStreamEndCapture(stream, &graph), "rows_graph_end");
        hy4_cuda_check(cudaGraphInstantiate(&row_graphs[gi], graph, nullptr, nullptr, 0), "rows_graph_inst");
        cudaGraphDestroy(graph);
    }
    if (dfly_active()) {
        for (const int32_t s : plan.seq_slot) {
            auto& lens = slots[static_cast<size_t>(s)].dfly_target_topk_len;
            std::fill(lens.begin(), lens.end(), 0);
        }
    }
    hy4_cuda_check(cudaGraphLaunch(row_graphs[gi], stream), "rows_graph_launch");
}

std::vector<int32_t> Hy4FlashModel::reduce_row_argmax(
    const float* d_vals, const int32_t* d_idxs, int n, bool share_with_workers) {
    const size_t un = static_cast<size_t>(n);
    hy4_cuda_check(cudaMemcpyAsync(h_pinned_row_vals, d_vals, un * sizeof(float), cudaMemcpyDeviceToHost, stream), "rows_val_d2h");
    hy4_cuda_check(cudaMemcpyAsync(h_pinned_row_idxs, d_idxs, un * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "rows_idx_d2h");
    hy4_cuda_check(cudaStreamSynchronize(stream), "rows_sync");
    check_rdma_ok();
    std::vector<int32_t> best(h_pinned_row_idxs, h_pinned_row_idxs + n);
    if (tp_size <= 1) return best;
    if (tp_rank != 0) {
        tp_comm.ctrl.send_to_master(h_pinned_row_vals, un * sizeof(float));
        tp_comm.ctrl.send_to_master(h_pinned_row_idxs, un * sizeof(int32_t));
        if (share_with_workers) tp_comm.ctrl.recv_bytes(best.data(), un * sizeof(int32_t));
        return best;
    }
    std::vector<float> best_val(h_pinned_row_vals, h_pinned_row_vals + n);
    std::vector<float> peer_val(un);
    std::vector<int32_t> peer_idx(un);
    for (int r = 1; r < tp_size; ++r) {
        tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), peer_val.data(), un * sizeof(float));
        tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), peer_idx.data(), un * sizeof(int32_t));
        for (size_t i = 0; i < un; ++i) {
            if (peer_val[i] > best_val[i] || (peer_val[i] == best_val[i] && peer_idx[i] < best[i])) {
                best_val[i] = peer_val[i];
                best[i] = peer_idx[i];
            }
        }
    }
    if (share_with_workers) tp_comm.ctrl.broadcast_bytes(best.data(), un * sizeof(int32_t));
    return best;
}

void Hy4FlashModel::gather_row_logits(int n, float* h_out) {
    const size_t loc = static_cast<size_t>(vocab_count_loc);
    const size_t un = static_cast<size_t>(n);
    const float* src = d_row_logits_local;
    if (tp_size > 1) {
        tp_comm.allgather_f32(d_row_logits_local, d_row_logits_all, un * loc, stream);
        src = d_row_logits_all;
    }
    for (int r = 0; h_out != nullptr && r < tp_size; ++r) {
        hy4_cuda_check(
            cudaMemcpy2DAsync(
                h_out + static_cast<size_t>(r) * loc, static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                src + static_cast<size_t>(r) * un * loc, loc * sizeof(float),
                loc * sizeof(float), un, cudaMemcpyDeviceToHost, stream),
            "rows_logits_d2h");
    }
    hy4_cuda_check(cudaStreamSynchronize(stream), "rows_logits_sync");
    check_rdma_ok();
}

void Hy4FlashModel::commit_rows(const hy4_flash_batch::RowPlan& plan, const int32_t* accepted) {
    for (int s = 0; s < plan.n_seqs; ++s) {
        const size_t si = static_cast<size_t>(s);
        const int acc = accepted != nullptr ? accepted[s] : 0;
        execute_rollback_local(plan.seq_pos[si] + acc + 1, acc, plan.seq_slot[si], plan.seq_off[si]);
    }
}

template <typename F>
void Hy4FlashModel::for_each_row_group(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B, F&& f) {
    int off = 0;
    const int row_budget = is_fitq2_model ? hy4_cuda::kHy4CudaPackedRows : hy4_flash_batch::kMaxRows;
    for (const auto& [first, last] : hy4_flash_batch::partition_rows(h_lens, B, row_budget)) {
        const hy4_flash_batch::RowPlan plan = hy4_flash_batch::make_row_plan(
            h_tokens + off, h_slots + first, h_positions + first,
            h_lens != nullptr ? h_lens + first : nullptr, last - first, max_slots, max_seq_len);
        run_forward_rows(plan);
        f(plan, first, off);
        off += plan.n_rows;
    }
}

void Hy4FlashModel::bcast_rows_cmd(
    DsTpStepCmd cmd, const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int B) {
    if (tp_size <= 1 || tp_rank != 0) return;
    cmd.T = B;
    const std::vector<int32_t> wire = hy4_flash_batch::pack_wire(h_tokens, h_slots, h_positions, h_lens, B);
    bcast_tp_cmd(cmd, wire.data(), static_cast<int>(wire.size()));
}

void Hy4FlashModel::check_batch_args(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B) const {
    const auto plan = hy4_flash_batch::make_row_plan(h_tokens, h_slots, h_positions, h_lens, B, max_slots, max_seq_len);
    const int cap = dfly_active() ? dfly.max_verify_l : hy4_cuda::kHy4CudaPackedRows;
    for (const int32_t len : plan.seq_len) {
        if (len > cap) throw std::runtime_error("Hy4Flash batch: verify length exceeds the packed row limit");
    }
}

void Hy4FlashModel::execute_batch_decode_greedy_local(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens) {
    for_each_row_group(h_tokens, h_slots, h_positions, nullptr, B, [&](const auto& plan, int first, int) {
        const std::vector<int32_t> next = reduce_row_argmax(d_row_max_vals, d_row_argmax, plan.n_rows, false);
        commit_rows(plan, nullptr);
        if (h_out_tokens != nullptr) std::copy(next.begin(), next.end(), h_out_tokens + first);
    });
}

void Hy4FlashModel::execute_batch_decode_logits_local(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, float* h_logits) {
    for_each_row_group(h_tokens, h_slots, h_positions, nullptr, B, [&](const auto& plan, int first, int) {
        gather_row_logits(plan.n_rows, h_logits != nullptr ? h_logits + static_cast<size_t>(first) * cfg.vocab_size : nullptr);
        commit_rows(plan, nullptr);
    });
}

void Hy4FlashModel::execute_batch_verify_greedy_local(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B,
    int32_t* h_out_tokens) {
    for_each_row_group(h_tokens, h_slots, h_positions, h_lens, B, [&](const auto& plan, int, int off) {
        const std::vector<int32_t> next = reduce_row_argmax(d_row_max_vals, d_row_argmax, plan.n_rows, true);
        std::vector<int32_t> accepted;
        for (int s = 0; s < plan.n_seqs; ++s) {
            const size_t si = static_cast<size_t>(s);
            const int32_t o = plan.seq_off[si];
            accepted.push_back(hy4_flash_batch::accepted_prefix(plan.tokens.data() + o, next.data() + o, plan.seq_len[si]));
        }
        commit_rows(plan, accepted.data());
        if (h_out_tokens != nullptr) std::copy(next.begin(), next.end(), h_out_tokens + off);
    });
}

void Hy4FlashModel::execute_batch_verify_sampled_local(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B,
    const Hy4FlashRowSampler* samplers, SpecVerifyResult* h_out_results) {
    const size_t V = static_cast<size_t>(cfg.vocab_size);
    for_each_row_group(h_tokens, h_slots, h_positions, h_lens, B, [&](const auto& plan, int first, int) {
        if (tp_rank == 0) h_row_logits.resize(static_cast<size_t>(plan.n_rows) * V);
        gather_row_logits(plan.n_rows, tp_rank == 0 ? h_row_logits.data() : nullptr);
        std::vector<int32_t> accepted(static_cast<size_t>(plan.n_seqs), 0);
        for (int s = 0; tp_rank == 0 && s < plan.n_seqs; ++s) {
            const size_t si = static_cast<size_t>(s);
            const Hy4FlashRowSampler& p = samplers[first + s];
            const int32_t o = plan.seq_off[si];
            const SpecVerifyResult r = speculative_verify_sequence(
                h_row_logits.data() + static_cast<size_t>(o) * V, plan.seq_len[si] - 1, cfg.vocab_size,
                plan.tokens.data() + o + 1, p.temperature, p.top_p, *p.rng, 0.0f, p.q_dists,
                p.think_tracker, p.top_k, p.min_p, p.dry_tracker);
            accepted[si] = r.accepted;
            h_out_results[first + s] = r;
        }
        if (tp_size > 1) {
            const size_t bytes = accepted.size() * sizeof(int32_t);
            if (tp_rank == 0) tp_comm.ctrl.broadcast_bytes(accepted.data(), bytes);
            else tp_comm.ctrl.recv_bytes(accepted.data(), bytes);
        }
        commit_rows(plan, accepted.data());
    });
}

void Hy4FlashModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    check_batch_args(h_tokens, h_slots, h_positions, nullptr, B);
    if (B == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, h_positions[0], h_slots[0]);
        return;
    }
    DsTpStepCmd cmd{};
    cmd.op = DsTpOp::ForwardBatchDecode;
    bcast_rows_cmd(cmd, h_tokens, h_slots, h_positions, nullptr, B);
    execute_batch_decode_greedy_local(h_tokens, h_slots, h_positions, B, h_out_tokens);
}

void Hy4FlashModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    check_batch_args(h_tokens, h_slots, h_positions, nullptr, B);
    if (B == 1) {
        forward_logits(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    h_logits_flat.resize(static_cast<size_t>(B) * cfg.vocab_size);
    DsTpStepCmd cmd{};
    cmd.op = DsTpOp::ForwardBatchDecode;
    cmd.start_pos = 1;
    bcast_rows_cmd(cmd, h_tokens, h_slots, h_positions, nullptr, B);
    execute_batch_decode_logits_local(h_tokens, h_slots, h_positions, B, h_logits_flat.data());
}

void Hy4FlashModel::forward_batch_verify_ragged_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    check_batch_args(h_tokens, h_slots, h_positions, h_lens, B);
    DsTpStepCmd cmd{};
    cmd.op = DsTpOp::ForwardBatchVerifyCommitDraft;
    bcast_rows_cmd(cmd, h_tokens, h_slots, h_positions, h_lens, B);
    execute_batch_verify_greedy_local(h_tokens, h_slots, h_positions, h_lens, B, h_out_tokens);
}

void Hy4FlashModel::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L, int32_t* h_out_tokens) {
    const std::vector<int32_t> lens(static_cast<size_t>(std::max(0, B)), L);
    forward_batch_verify_ragged_greedy(h_tokens, h_slots, h_positions, lens.data(), B, h_out_tokens);
}

void Hy4FlashModel::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* h_out_results, const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* q_dists,
    const float* min_ps, const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0 || L <= 0) return;
    std::vector<Hy4FlashRowSampler> samplers(static_cast<size_t>(B));
    bool all_greedy = true;
    for (int b = 0; b < B; ++b) {
        Hy4FlashRowSampler& p = samplers[static_cast<size_t>(b)];
        if (temps != nullptr) p.temperature = temps[b];
        if (top_ps != nullptr) p.top_p = top_ps[b];
        if (top_ks != nullptr) p.top_k = top_ks[b];
        if (min_ps != nullptr) p.min_p = min_ps[b];
        if (q_dists != nullptr) p.q_dists = q_dists[b];
        if (think_trackers != nullptr) p.think_tracker = think_trackers[b];
        if (dry_trackers != nullptr) p.dry_tracker = dry_trackers[b];
        p.rng = rngs[b];
        all_greedy = all_greedy && p.temperature <= 0.0f && p.think_tracker == nullptr && p.dry_tracker == nullptr;
    }
    if (all_greedy) {
        std::vector<int32_t> out(static_cast<size_t>(B) * L);
        forward_batch_verify_greedy(h_tokens, h_slots, h_positions, B, L, out.data());
        for (int b = 0; b < B; ++b) {
            const size_t o = static_cast<size_t>(b) * L;
            const int acc = hy4_flash_batch::accepted_prefix(h_tokens + o, out.data() + o, L);
            h_out_results[b] = SpecVerifyResult{};
            h_out_results[b].accepted = acc;
            h_out_results[b].next_token = out[o + static_cast<size_t>(acc)];
        }
        return;
    }
    const std::vector<int32_t> lens(static_cast<size_t>(B), L);
    check_batch_args(h_tokens, h_slots, h_positions, lens.data(), B);
    DsTpStepCmd cmd{};
    cmd.op = DsTpOp::ForwardVerifyCommitDraftSampled;
    bcast_rows_cmd(cmd, h_tokens, h_slots, h_positions, lens.data(), B);
    execute_batch_verify_sampled_local(h_tokens, h_slots, h_positions, lens.data(), B, samplers.data(), h_out_results);
}

}
