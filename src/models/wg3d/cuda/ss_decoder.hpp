#pragma once
#include <array>
#include <string>
#include <vector>

namespace wg3d::cuda {

// Decode dense SS latent z_tok_major [4096, 8] (output of ss_flow) through ss_dec.gguf
// -> dense occupancy logits [64 * 64 * 64] in (x*64 + y)*64 + z order.
std::vector<float> ss_decode_cuda(const std::string& ss_dec_gguf_path,
                                  const std::vector<float>& z_tok_major);

// Extract active coarse coordinates @out_res (e.g. 32) from logits @src_res (e.g. 64).
std::vector<std::array<int, 3>> ss_coords_from_logits(const std::vector<float>& logits,
                                                      int src_res = 64, int out_res = 32);

}  // namespace wg3d::cuda
