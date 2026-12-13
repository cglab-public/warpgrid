#pragma once
#include <string>
#include <vector>

namespace wg3d::cuda {

// Resize RGBA/RGB square cutout (uint8, sz x sz x ch) to S x S and ImageNet-normalize -> CHW [3, S, S].
std::vector<float> normalize_cutout_bilinear(const unsigned char* img, int W, int H, int ch, int S);

// Load a PNG/JPG cutout from disk (via stb_image) and normalize to CHW [3, S, S].
std::vector<float> load_cutout_chw(const std::string& image_path, int S);

// Load an image from disk and produce ImageNet-normalized CHW [3, S, S].
// bg_removal: "none" (direct resize), "auto" (direct if square pre-matted cutout with transparent
// corners, else threshold cutout), or "threshold" (white-bg threshold + 10% margin square crop).
std::vector<float> load_image_chw(const std::string& image_path, int S,
                                  const std::string& bg_removal = "auto");

// Encode CHW [3, S, S] through dinov3.gguf (ViT-L/16, 24 layers, D=1024, 16 heads x 64)
// on CUDA sm_89. Returns token-major [5 + (S/16)^2, 1024] FP32 (matching trellis.cpp layout).
std::vector<float> dinov3_encode_cuda(const std::string& dinov3_gguf_path,
                                      const std::vector<float>& chw, int S);

}  // namespace wg3d::cuda
