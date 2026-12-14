// the sum of the per-slot score-check counters of the CUDA / HIP backend (ggml-cuda/score-checks.h): exact up to INT64_MAX, -1 above

#include "ggml-cuda/score-checks.h"

#include <cstdio>
#include <string>
#include <vector>

static int n_checks = 0;
static int n_failed = 0;

static void check(bool ok, const std::string & id, const std::string & text) {
    n_checks++;
    n_failed += ok ? 0 : 1;
    printf("%s %s | %s\n", ok ? "PASS" : "FAIL", id.c_str(), text.c_str());
}

static void case_sum(const std::string & id, std::vector<unsigned long long> c, int stride, int64_t want) {
    const int n = int(c.size())/stride;
    const int64_t got = ggml_cuda_score_check_sum(c.data(), n, stride);
    check(got == want, id, "sum " + std::to_string(got) + ", expected " + std::to_string(want));
}

int main() {
    const unsigned long long max = (unsigned long long) INT64_MAX;
    case_sum("zeros",          std::vector<unsigned long long>(64, 0), 1, 0);
    case_sum("small",          { 1, 2, 3, 4 }, 1, 10);
    case_sum("stride2",        { 5, 100, 7, 100, 9, 100 }, 2, 21);
    case_sum("exactly-max",    { max - 3, 3 }, 1, INT64_MAX);
    case_sum("max-plus-1",     { max, 1 }, 1, -1);
    case_sum("one-slot-2^63",  { max + 1 }, 1, -1);
    case_sum("near-ullong",    { ~0ULL - 5 }, 1, -1);
    printf("checks: %d executed, %d failed\n", n_checks, n_failed);
    return n_failed == 0 && n_checks > 0 ? 0 : 1;
}
