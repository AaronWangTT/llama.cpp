#pragma once

// the answer of the "ggml_backend_dev_gfx1103" registry proc of the CUDA / HIP backend (host code without CUDA / HIP types, so that a CPU
// test checks it): 1 = a gfx1103 with wave32, by its exact arch name ("gfx1103", optionally followed by ":<features>"), in a build with
// the gfx1103 specialization; 0 = another device; -1 = this build does not include the gfx1103 specialization (any device)

#include <cstring>

static inline int ggml_cuda_gfx1103_answer(bool specialized_build, int cc, int cc_gfx1103, int warp_size, const char * arch_name) {
    if (!specialized_build) {
        return -1;
    }
    if (cc != cc_gfx1103 || warp_size != 32 || arch_name == nullptr) {
        return 0;
    }
    return std::strncmp(arch_name, "gfx1103", 7) == 0 && (arch_name[7] == '\0' || arch_name[7] == ':') ? 1 : 0;
}

// the answers of n_logical devices: each from the arch name of ITS physical device (physical_of[i]; the arch names are read once per
// physical device), with the cc and the warp size of the logical device; a physical index out of range answers 0
static inline void ggml_cuda_gfx1103_answers(bool specialized_build, int n_logical, const int * physical_of, const int * cc,
        const int * warp_size, int n_physical, const char * const * arch_of_physical, int cc_gfx1103, int * answer) {
    for (int i = 0; i < n_logical; ++i) {
        const int p = physical_of[i];
        answer[i] = p < 0 || p >= n_physical ? 0 :
            ggml_cuda_gfx1103_answer(specialized_build, cc[i], cc_gfx1103, warp_size[i], arch_of_physical[p]);
    }
}
