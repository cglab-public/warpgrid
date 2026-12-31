#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {

struct GqaFp8KvSlotRocm {
    uint8_t* k_fp8 = nullptr;
    uint8_t* v_fp8 = nullptr;
    float* k_scale = nullptr;
    float* v_scale = nullptr;

    bool active() const { return k_fp8 != nullptr; }
};

struct GqaSealKvSlotRocm {
    uint8_t* k_i4 = nullptr;
    uint8_t* v_i4 = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint8_t* k_mu = nullptr;
    uint8_t* v_mu = nullptr;
    uint16_t* k_mu_scale = nullptr;
    uint16_t* v_mu_scale = nullptr;

    bool active() const { return k_i4 != nullptr; }
};

struct GqaKvAttnScratchRocm {
    float* part_m = nullptr;
    float* part_l = nullptr;
    float* part_o = nullptr;
    int max_rows = 0;
    int max_hq = 0;
    int max_hd = 0;
    int max_splits = 0;
};

void launch_gqa_kv_fp8_write_rocm(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaFp8KvSlotRocm& slot,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hkv,
    int HD,
    hipStream_t stream);

void launch_gqa_kv_fp8_write_batch_rocm(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaFp8KvSlotRocm* d_slots,
    const int32_t* d_positions,
    int B,
    int Hkv,
    int HD,
    hipStream_t stream);

void launch_gqa_attn_fp8_rocm(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const GqaFp8KvSlotRocm& slot,
    __hip_bfloat16* out,
    const GqaKvAttnScratchRocm& scratch,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hq,
    int Hkv,
    int HD,
    hipStream_t stream);

void launch_gqa_attn_fp8_batch_rocm(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const GqaFp8KvSlotRocm* d_slots,
    const int32_t* d_positions,
    __hip_bfloat16* out,
    const GqaKvAttnScratchRocm& scratch,
    int B,
    int Hq,
    int Hkv,
    int HD,
    hipStream_t stream);

void launch_gqa_kv_sealkv_write_rocm(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaSealKvSlotRocm& slot,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hkv,
    int HD,
    hipStream_t stream);

void launch_gqa_kv_sealkv_write_batch_rocm(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const GqaSealKvSlotRocm* d_slots,
    const int32_t* d_positions,
    int B,
    int Hkv,
    int HD,
    hipStream_t stream);

void launch_gqa_attn_sealkv_rocm(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const GqaSealKvSlotRocm& slot,
    __hip_bfloat16* out,
    const GqaKvAttnScratchRocm& scratch,
    int T,
    int start_pos,
    const int32_t* d_pos,
    int Hq,
    int Hkv,
    int HD,
    hipStream_t stream);

void launch_gqa_attn_sealkv_batch_rocm(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const GqaSealKvSlotRocm* d_slots,
    const int32_t* d_positions,
    __hip_bfloat16* out,
    const GqaKvAttnScratchRocm& scratch,
    int B,
    int Hq,
    int Hkv,
    int HD,
    hipStream_t stream);

}
