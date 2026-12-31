#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

struct GqaFp8KvSlot {
    uint8_t* k_fp8 = nullptr;
    uint8_t* v_fp8 = nullptr;
    float* k_scale = nullptr;
    float* v_scale = nullptr;

    bool active() const { return k_fp8 != nullptr; }
};

struct GqaSealKvSlot {
    uint8_t* k_i4 = nullptr;
    uint8_t* v_i4 = nullptr;
    __half* k_scale = nullptr;
    __half* v_scale = nullptr;
    uint8_t* k_mu = nullptr;
    uint8_t* v_mu = nullptr;
    __half* k_mu_scale = nullptr;
    __half* v_mu_scale = nullptr;

    bool active() const { return k_i4 != nullptr; }
};

struct GqaKvAttnScratch {
    float* part_m = nullptr;
    float* part_l = nullptr;
    float* part_o = nullptr;
    int max_rows = 0;
    int max_hq = 0;
    int max_hd = 0;
    int max_splits = 0;
};

void launch_gqa_kv_fp8_write(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaFp8KvSlot& slot,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hkv,
    int HD,
    cudaStream_t stream);

void launch_gqa_kv_fp8_write_batch(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaFp8KvSlot* d_slots,
    const int32_t* d_positions,
    int B,
    int Hkv,
    int HD,
    cudaStream_t stream);

void launch_gqa_attn_fp8(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const GqaFp8KvSlot& slot,
    __nv_bfloat16* out,
    const GqaKvAttnScratch& scratch,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hq,
    int Hkv,
    int HD,
    cudaStream_t stream);

void launch_gqa_attn_fp8_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const GqaFp8KvSlot* d_slots,
    const int32_t* d_positions,
    __nv_bfloat16* out,
    const GqaKvAttnScratch& scratch,
    int B,
    int Hq,
    int Hkv,
    int HD,
    cudaStream_t stream);

void launch_gqa_kv_sealkv_write(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaSealKvSlot& slot,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hkv,
    int HD,
    cudaStream_t stream);

void launch_gqa_kv_sealkv_write_batch(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const GqaSealKvSlot* d_slots,
    const int32_t* d_positions,
    int B,
    int Hkv,
    int HD,
    cudaStream_t stream);

void launch_gqa_attn_sealkv(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const GqaSealKvSlot& slot,
    __nv_bfloat16* out,
    const GqaKvAttnScratch& scratch,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hq,
    int Hkv,
    int HD,
    cudaStream_t stream);

void launch_gqa_attn_sealkv_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const GqaSealKvSlot* d_slots,
    const int32_t* d_positions,
    __nv_bfloat16* out,
    const GqaKvAttnScratch& scratch,
    int B,
    int Hq,
    int Hkv,
    int HD,
    cudaStream_t stream);

}
