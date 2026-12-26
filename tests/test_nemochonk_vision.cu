#include "models/nemochonk/config.hpp"
#include "models/nemochonk/cuda/vision.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <thread>

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model_dir out_dir\n", argv[0]); return 2; }
    std::string model_dir = argv[1];
    std::string out_dir = argv[2];
    ink::NemoChonkConfig cfg = ink::NemoChonkConfig::load_from_dir(model_dir);
    printf("vision enabled=%d hidden=%d layers=%d heads=%d head_dim=%d inter=%d patch=%d merge=%d dim=%d\n",
           (int)cfg.vision.enabled, cfg.vision.hidden_size, cfg.vision.num_hidden_layers,
           cfg.vision.num_attention_heads, cfg.vision.head_dim, cfg.vision.intermediate_size,
           cfg.vision.patch_size, cfg.vision.spatial_merge_size, cfg.dim);
    SafetensorsFile st;
    st.open(model_dir);
    std::vector<uint8_t> scratch;
    ink::NemoChonkVisionCuda vision;
    if (!vision.try_load(st, cfg, scratch)) { fprintf(stderr, "vision try_load failed\n"); return 1; }
    void* dummy_alloc = nullptr;
    if (argc > 3) {
        size_t mb = (size_t)atoll(argv[3]);
        cudaError_t e = cudaMalloc(&dummy_alloc, mb * 1024ULL * 1024ULL);
        fprintf(stderr, "dummy cudaMalloc %zu MiB -> %s\n", mb, cudaGetErrorString(e));
        if (e != cudaSuccess) return 1;
    }

    const int gh = 3, gw = 3;
    const int merge = cfg.vision.spatial_merge_size;
    const int hp = gh * merge, wp = gw * merge;
    const int patch = cfg.vision.patch_size;
    const int feat = patch * patch * cfg.vision.num_channels;
    ink::PreprocessedImage img;
    img.grid_h = gh; img.grid_w = gw; img.vit_grid_h = hp; img.vit_grid_w = wp;
    img.total_tokens = gh * gw;
    img.patches_f32.resize((size_t)hp * wp * feat);
    for (size_t i = 0; i < img.patches_f32.size(); ++i) {
        img.patches_f32[i] = std::sin((double)(i % 9973) * 0.017) * 0.6f + std::cos((double)(i % 7919) * 0.011) * 0.3f;
    }
    std::ofstream pf(out_dir + "/patches.bin", std::ios::binary);
    pf.write((const char*)img.patches_f32.data(), (std::streamsize)(img.patches_f32.size() * sizeof(float)));
    pf.close();

    const int D = cfg.dim;
    const int M = gh * gw;
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cublasSetStream(cublas, stream);
    __nv_bfloat16* d_out = nullptr;
    cudaMalloc(&d_out, (size_t)M * D * sizeof(__nv_bfloat16));
    {
        std::thread t([&]() {
            vision.encode_image(img, d_out, cublas, stream);
            cudaDeviceSynchronize();
        });
        t.join();
    }
    std::vector<__nv_bfloat16> h_out((size_t)M * D);
    cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    std::ofstream ef(out_dir + "/embeds_bf16.bin", std::ios::binary);
    ef.write((const char*)h_out.data(), (std::streamsize)(h_out.size() * sizeof(__nv_bfloat16)));
    ef.close();
    printf("embeds[0..7]:");
    for (int i = 0; i < 8; ++i) printf(" %.6f", __bfloat162float(h_out[(size_t)i]));
    printf("\nwrote %s/embeds_bf16.bin (%d x %d)\n", out_dir.c_str(), M, D);
    cudaFree(d_out);
    cublasDestroy(cublas);
    return 0;
}
