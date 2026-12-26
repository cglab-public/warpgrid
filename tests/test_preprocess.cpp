#include "vision_preprocess.hpp"
#include <fstream>
#include <sstream>
#include <cstdio>
int main(int argc, char** argv) {
    std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf();
    ink::PreprocessedImage img;
    if (!ink::decode_and_preprocess_nemochonk_image(ss.str(), img)) { fprintf(stderr, "decode failed\n"); return 1; }
    fprintf(stderr, "grid=%dx%d vit=%dx%d tokens=%d patches=%zu\n", img.grid_h, img.grid_w, img.vit_grid_h, img.vit_grid_w, img.total_tokens, img.patches_f32.size());
    std::ofstream o(argv[2], std::ios::binary);
    o.write((const char*)img.patches_f32.data(), (std::streamsize)(img.patches_f32.size()*sizeof(float)));
    return 0;
}
