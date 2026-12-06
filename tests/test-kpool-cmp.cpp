// qwen4.qsa_kcompact host records (llama_kpool_cmp_state): a slot that a step reads must hold the current bytes of its row.
// The test models the rows as versions that every graph write bumps and the compact tables as copies of (cell, version),
// and drives the records the way llama_memory_hybrid_idx_context::set_input_kpool does: stamp all writes, then plan.
#include "llama-memory-hybrid-idx.h"

#include <cstdio>
#include <random>
#include <vector>

namespace {

struct pool_ref {
    llama_seq_id s;
    size_t       pi;
    int32_t      cell; // global cell of the rep row
};

struct sim {
    llama_kpool_cmp_state st;

    std::vector<uint64_t> cell_ver;  // content version of every row
    std::vector<int32_t>  slot_cell; // what the table slot holds
    std::vector<uint64_t> slot_ver;

    uint64_t ver = 0;
    int      n_fail = 0;

    sim(uint32_t n_slot_seq, uint32_t n_region, size_t n_cells) {
        st.init(n_slot_seq, n_region, n_cells);
        cell_ver.assign(n_cells, 0);
        slot_cell.assign((size_t) n_slot_seq*n_region, -1);
        slot_ver.assign((size_t) n_slot_seq*n_region, 0);
    }

    // one ubatch: the graph writes rows (cpy_k and the scatter), then the indexer reads or copies the pooled rows
    // returns the number of copies; kernel = false models a graph that failed before the indexer ran
    uint32_t step(const std::vector<int64_t> & writes, const std::vector<pool_ref> & pools, bool commit = true, bool kernel = true,
            bool plan_before_writes = false) {
        st.begin_step();
        std::vector<int32_t> codes(pools.size());
        auto plan = [&]() {
            for (size_t i = 0; i < pools.size(); ++i) {
                const int32_t slot = st.slot_of(pools[i].s, pools[i].pi);
                codes[i] = slot < 0 ? -1 : st.plan(slot, pools[i].cell);
            }
        };
        if (plan_before_writes) {
            plan();
        }
        for (const int64_t c : writes) {
            st.wrote(c);
        }
        if (!plan_before_writes) {
            plan();
        }
        st.inflight = true;
        for (const int64_t c : writes) {
            cell_ver[c] = ++ver;
        }
        if (kernel) {
            for (size_t i = 0; i < pools.size(); ++i) {
                const int32_t v = codes[i];
                if (v >= 0) {
                    if (slot_cell[v] != pools[i].cell || slot_ver[v] != cell_ver[pools[i].cell]) {
                        ++n_fail;
                    }
                } else if (v <= -2) {
                    slot_cell[-2 - v] = pools[i].cell;
                    slot_ver[-2 - v]  = cell_ver[pools[i].cell];
                }
            }
        }
        if (commit) {
            st.inflight = false; // next()
        }
        return st.n_refresh;
    }
};

int g_failed = 0;

void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    g_failed += !ok;
}

// single sequence decode, kpool 4: cell t holds token t, pool p = cells 4p..4p+3, rep 4p+3
std::vector<pool_ref> seq_pools(llama_seq_id s, int64_t n_tok, int32_t cell0 = 0) {
    std::vector<pool_ref> res;
    for (int64_t p = 0; (p + 1)*4 <= n_tok; ++p) {
        res.push_back({ s, (size_t) p, cell0 + int32_t(4*p + 3) });
    }
    return res;
}

void test_append_only() {
    sim m(1024, 1, 4096);
    // prefill of 400 tokens: stamps only, nothing scored
    std::vector<int64_t> w;
    for (int64_t c = 0; c < 400; ++c) w.push_back(c);
    m.step(w, {}, true);
    // first decode step copies every pool once
    const uint32_t first = m.step({ 400 }, seq_pools(0, 401));
    bool ok = first == 100;
    // then one copy per completed pool, none in between
    for (int64_t t = 401; t < 600; ++t) {
        const bool completes = (t % 4) == 3;
        std::vector<int64_t> wr = { t };
        if (completes) wr.push_back(t); // the scatter writes the new rep
        const uint32_t n = m.step(wr, seq_pools(0, t + 1));
        ok = ok && n == (completes ? 1u : 0u);
    }
    check(ok && m.n_fail == 0, "append-only decode copies each new pool once");
}

void test_rep_change() {
    sim m(1024, 1, 4096);
    m.step({}, seq_pools(0, 200));
    // seq_rm drops the last 2 pools, then decode writes new tokens into other cells: pool 48 gets rep 1003
    std::vector<pool_ref> pools = seq_pools(0, 192);
    pools.push_back({ 0, 48, 1003 });
    const uint32_t n1 = m.step({ 1000, 1001, 1002, 1003, 1003 }, pools);
    // the same cell is written again for the same pool: copied again
    const uint32_t n2 = m.step({ 1003 }, pools);
    const uint32_t n3 = m.step({ 1004 }, pools);
    check(n1 == 1 && n2 == 1 && n3 == 0 && m.n_fail == 0, "a new rep or a rewritten rep at the same slot is copied again");
}

void test_shared_rep_two_pass() {
    // seq 0 and seq 1 share their cells (seq_cp); in one step seq 1 re-pools pool 5, whose rep row seq 0 also reads
    for (const bool wrong_order : { false, true }) {
        sim m(64, 2, 1024);
        std::vector<pool_ref> pools = seq_pools(0, 64);
        for (const auto & p : seq_pools(1, 64)) pools.push_back(p);
        m.step({}, pools);
        m.step({ 23 }, pools, true, true, wrong_order);
        if (wrong_order) {
            check(m.n_fail > 0, "negative control: planning before the step's writes reads a stale slot");
            m.n_fail = 0;
            m.step({}, pools);
            check(m.n_fail == 0, "negative control: the next step sees the stamp and copies again");
        } else {
            m.step({}, pools);
            check(m.n_fail == 0, "a shared rep re-pooled by a later sequence refreshes both slots");
        }
    }
}

void test_k_idxs_only() {
    sim m(1024, 1, 4096);
    m.step({}, seq_pools(0, 100));
    // cpy_k rewrites rep row 11 (k_idxs), no re-pool of its pool in this model
    const uint32_t n = m.step({ 11 }, seq_pools(0, 100));
    check(n == 1 && m.n_fail == 0, "a rep row written through k_idxs only is copied again");
}

void test_no_commit() {
    sim m(1024, 1, 4096);
    m.step({}, seq_pools(0, 400));
    // the graph fails: writes happened, the copies did not, next() is not called
    m.step({ 7, 401 }, seq_pools(0, 400), false, false);
    const uint32_t n = m.step({}, seq_pools(0, 400));
    const uint32_t n2 = m.step({}, seq_pools(0, 400));
    check(n == 100 && n2 == 0 && m.n_fail == 0, "a step without next() makes the next step copy every pool");
}

void test_stamp_wrap() {
    sim m(1024, 1, 4096);
    m.st.step = UINT32_MAX - 3;
    bool ok = true;
    uint32_t total = 0;
    for (int i = 0; i < 8; ++i) {
        const uint32_t n = m.step({ 4*i + 3 }, seq_pools(0, 64));
        total += n;
        ok = ok && m.st.step != 0;
    }
    // 16 copies at the start and 16 again at the wrap (all records dropped), one per rep write in the 6 other steps
    check(ok && m.n_fail == 0 && total == 16 + 16 + 6, "the step counter wraps without reading a stale slot");
    printf("     wrap: %u copies over 8 steps, step now %u\n", total, m.st.step);
}

void test_invalidate() {
    sim m(1024, 1, 4096);
    m.step({}, seq_pools(0, 400));
    m.st.invalidate(); // clear, a state_read that reads cells, state_drop, a stream copy
    const uint32_t n = m.step({}, seq_pools(0, 400));
    const uint32_t n2 = m.step({}, seq_pools(0, 400));
    check(n == 100 && n2 == 0 && m.n_fail == 0, "after invalidate() every pool is copied once");
}

void test_regions() {
    llama_kpool_cmp_state st;
    st.init(100, 2, 800);
    bool ok = st.slot_of(0, 0) == 0 && st.slot_of(0, 99) == 99 && st.slot_of(1, 0) == 100 && st.slot_of(1, 99) == 199;
    ok = ok && st.slot_of(2, 0) == -1 && st.slot_of(-1, 0) == -1 && st.slot_of(LLAMA_MAX_SEQ - 1, 0) == -1;
    check(ok, "slot = seq*n_slot_seq + pool; sequences >= n_region get -1");
}

void test_random() {
    std::mt19937 rng(42);
    const uint32_t n_seq = 3, P = 64, n_cells = 3*256;
    sim m(P, n_seq, n_cells);
    // each sequence owns a range of cells; its pools have random reps that change over time
    std::vector<std::vector<int32_t>> reps(n_seq + 1);
    uint64_t total = 0;
    for (int it = 0; it < 4000; ++it) {
        for (uint32_t s = 0; s <= n_seq; ++s) {
            auto & r = reps[s];
            if (r.size() < P && rng() % 3 == 0) r.push_back(int32_t(rng() % n_cells));
            if (!r.empty() && rng() % 11 == 0) r[rng() % r.size()] = int32_t(rng() % n_cells);
            if (!r.empty() && rng() % 29 == 0) r.resize(rng() % r.size());
        }
        std::vector<int64_t> writes;
        for (int k = int(rng() % 6); k > 0; --k) writes.push_back(rng() % n_cells);
        std::vector<pool_ref> pools;
        for (uint32_t s = 0; s <= n_seq; ++s) { // s == n_seq has no region
            if (rng() % 4 == 0) continue;      // not in this ubatch
            for (size_t pi = 0; pi < reps[s].size(); ++pi) pools.push_back({ (llama_seq_id) s, pi, reps[s][pi] });
        }
        const int ev = int(rng() % 50);
        if (ev == 0) m.st.invalidate();
        total += m.step(writes, pools, ev != 1, ev != 1 || rng() % 2 == 0);
    }
    check(m.n_fail == 0, "random multi-sequence steps with failures and invalidations never read a stale slot");
    printf("     random: %llu copies in 4000 steps\n", (unsigned long long) total);
}

} // namespace

int main() {
    test_append_only();
    test_rep_change();
    test_shared_rep_two_pass();
    test_k_idxs_only();
    test_no_commit();
    test_stamp_wrap();
    test_invalidate();
    test_regions();
    test_random();
    if (g_failed) {
        printf("%d checks FAILED\n", g_failed);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
