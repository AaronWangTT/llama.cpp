// ggml_backend_tensor_get_n_staged / set_n_staged: the bytes are those of direct copies, for every size of the staging buffer

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct copy_range {
    int    tensor;
    size_t offset;
    size_t size;
};

int main() {
    const size_t sizes[] = { 1000, 300000, 70001, 6000003 };

    ggml_init_params params = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    std::vector<ggml_tensor *> tensors;
    for (const size_t n : sizes) {
        tensors.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n));
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (buf == nullptr) {
        fprintf(stderr, "no buffer\n");
        return 1;
    }

    std::mt19937 rng(42);
    auto fill = [&](std::vector<uint8_t> & v) {
        for (auto & b : v) {
            b = (uint8_t) rng();
        }
    };

    // copies of whole tensors, of parts, ones larger than most staging sizes, and an empty one; rounds of more than 1 MiB are copied by several threads
    const std::vector<copy_range> ranges = {
        { 0, 0, 1000 }, { 1, 17, 299983 }, { 2, 0, 70001 }, { 1, 0, 0 }, { 2, 63, 1 }, { 0, 500, 129 }, { 3, 5, 5999990 },
    };

    const size_t staging_sizes[] = { 64, 100, 4096, 65536, 1u << 20, 9u << 20 };

    int n_fail = 0;

    for (const size_t staging_size : staging_sizes) {
        std::vector<uint8_t> staging(staging_size);

        // get: the bytes of ggml_backend_tensor_get
        std::vector<std::vector<uint8_t>> content(tensors.size());
        for (size_t i = 0; i < tensors.size(); i++) {
            content[i].resize(sizes[i]);
            fill(content[i]);
            ggml_backend_tensor_set(tensors[i], content[i].data(), 0, sizes[i]);
        }

        std::vector<std::vector<uint8_t>> out(ranges.size());
        std::vector<const ggml_tensor *> t;
        std::vector<void *> data;
        std::vector<size_t> offsets, n;
        for (size_t k = 0; k < ranges.size(); k++) {
            out[k].assign(ranges[k].size, 0xee);
            t.push_back(tensors[ranges[k].tensor]);
            data.push_back(out[k].data());
            offsets.push_back(ranges[k].offset);
            n.push_back(ranges[k].size);
        }
        ggml_backend_tensor_get_n_staged(t.data(), data.data(), offsets.data(), n.data(), t.size(), staging.data(), staging_size);

        for (size_t k = 0; k < ranges.size(); k++) {
            if (ranges[k].size > 0 && memcmp(out[k].data(), content[ranges[k].tensor].data() + ranges[k].offset, ranges[k].size) != 0) {
                fprintf(stderr, "get, staging %zu, copy %zu: bytes differ\n", staging_size, k);
                n_fail++;
            }
        }

        // set: the tensors hold the bytes of direct copies in the same order (copies 0 and 5 overlap, and 2 and 4: the later one wins)
        std::vector<std::vector<uint8_t>> in(ranges.size());
        std::vector<ggml_tensor *> ts;
        std::vector<const void *> cdata;
        for (size_t k = 0; k < ranges.size(); k++) {
            in[k].resize(ranges[k].size);
            fill(in[k]);
            ts.push_back(tensors[ranges[k].tensor]);
            cdata.push_back(in[k].data());
        }
        ggml_backend_tensor_set_n_staged(ts.data(), cdata.data(), offsets.data(), n.data(), ts.size(), staging.data(), staging_size);

        std::vector<std::vector<uint8_t>> expect = content;
        for (size_t k = 0; k < ranges.size(); k++) {
            if (ranges[k].size > 0) {
                memcpy(expect[ranges[k].tensor].data() + ranges[k].offset, in[k].data(), ranges[k].size);
            }
        }
        for (size_t i = 0; i < tensors.size(); i++) {
            std::vector<uint8_t> got(sizes[i]);
            ggml_backend_tensor_get(tensors[i], got.data(), 0, sizes[i]);
            if (got != expect[i]) {
                fprintf(stderr, "set, staging %zu, tensor %zu: bytes differ\n", staging_size, i);
                n_fail++;
            }
        }

        printf("staging %7zu: %s\n", staging_size, n_fail == 0 ? "OK" : "FAIL");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    printf("%s\n", n_fail == 0 ? "all cases passed" : "some cases failed");
    return n_fail == 0 ? 0 : 1;
}
