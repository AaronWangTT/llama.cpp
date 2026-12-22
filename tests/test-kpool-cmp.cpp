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

    sim(uint32_t n_slot_seq, uint32_t n_region, size_t n_cells, uint32_t n_page_slot = 256, uint32_t n_page = 0) {
        st.init(n_slot_seq, n_region, n_cells, n_page_slot, n_page);
        cell_ver.assign(n_cells, 0);
        slot_cell.assign(st.n_slot(), -1);
        slot_ver.assign(st.n_slot(), 0);
    }

    // one ubatch: the graph writes rows (cpy_k and the scatter), then the indexer reads or copies the pooled rows
    // returns the number of copies; kernel = false models a graph that failed before the indexer ran
    // n_pools: the pool count of every sequence, as set_input_kpool gives it to fit() before it plans
    uint32_t step(const std::vector<int64_t> & writes, const std::vector<pool_ref> & pools, bool commit = true, bool kernel = true,
            bool plan_before_writes = false, const std::vector<size_t> * n_pools = nullptr) {
        st.begin_step();
        std::vector<int32_t> codes(pools.size());
        auto plan = [&]() {
            if (n_pools != nullptr) {
                for (size_t s = 0; s < n_pools->size(); ++s) {
                    st.fit((llama_seq_id) s, (*n_pools)[s]);
                }
            }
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
        // the kernel copies and reads in parallel: one slot must stand for one row in a step
        std::vector<int32_t> slot_use(st.n_slot(), -1);
        for (size_t i = 0; i < pools.size(); ++i) {
            const int32_t v = codes[i] >= 0 ? codes[i] : codes[i] <= -2 ? -2 - codes[i] : -1;
            if (v < 0) {
                continue;
            }
            // also for two pools of the same cell: one would copy into the slot while the other reads it
            if ((size_t) v >= slot_use.size() || slot_use[v] >= 0) {
                ++n_fail;
                continue;
            }
            slot_use[v] = pools[i].cell;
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
    st.init(100, 2, 800, 8);
    bool ok = st.n_slot() == 2*13*8;
    // pages in the order of first use, slot % 4 == pool % 4, one page per 8 pools of a sequence
    ok = ok && st.slot_of(0, 0) == 0 && st.slot_of(0, 7) == 7 && st.slot_of(0, 99) == 8 + 3 && st.slot_of(1, 0) == 16;
    ok = ok && st.slot_of(0, 1) == 1 && st.slot_of(0, 98) == 8 + 2 && st.slot_of(1, 9) == 24 + 1;
    ok = ok && st.slot_of(2, 0) == -1 && st.slot_of(-1, 0) == -1 && st.slot_of(LLAMA_MAX_SEQ - 1, 0) == -1;
    check(ok, "slots come in pages taken at first use; sequences >= n_region get -1");

    // distinct (sequence, pool) pairs get distinct slots, groups of 4 pools stay groups of 4 slots
    st.init(100, 3, 800, 8);
    std::vector<int> seen(st.n_slot(), 0);
    ok = true;
    for (uint32_t pi = 0; pi < 100; ++pi) {
        for (llama_seq_id s = 0; s < 3; ++s) {
            const int32_t slot = st.slot_of(s, pi);
            ok = ok && slot >= 0 && (size_t) slot < seen.size() && seen[slot]++ == 0 && slot % 4 == (int32_t) (pi % 4);
        }
    }
    check(ok && st.page_free.empty(), "full regions: every pool of every sequence has its own slot");

    // shared tables: 5 pages of 8 slots for 3 sequences of up to 100 pools
    st.init(100, 3, 800, 8, 5);
    ok = st.n_slot() == 40;
    for (uint32_t pi = 0; pi < 16; ++pi) {
        ok = ok && st.slot_of(0, pi) >= 0;
    }
    // sequence 1 takes the last 3 pages (pools 0..23), its pool 24 finds no free page
    for (uint32_t pi = 0; pi < 25; ++pi) {
        ok = ok && (st.slot_of(1, pi) >= 0) == (pi < 24);
    }
    ok = ok && st.slot_of(2, 0) == -1 && st.slot_of(0, 16) == -1;
    check(ok, "no free page: the pool reads the idx cache (-1)");
    // sequence 1 drops to 9 pools: pages 2 of it go back, sequence 2 takes one
    st.fit(1, 9);
    ok = st.page_free.size() == 1 && st.slot_of(2, 0) >= 0 && st.slot_of(2, 8) == -1 && st.slot_of(1, 8) >= 0;
    st.fit(0, 0);
    ok = ok && st.page_free.size() == 2 && st.slot_of(2, 8) >= 0 && st.slot_of(1, 16) >= 0 && st.page_free.empty();
    st.fit(3, 0); // no region: nothing
    check(ok, "fit() gives back the pages past the pool count, other sequences take them");
}

void test_page_plan() {
    for (const uint32_t n : { 4u, 12u, 256u }) {
        llama_kpool_cmp_state fast, ref;
        fast.init(n, 2, 4097, n, 2);
        ref.init(n, 2, 4097, n, 2);
        std::vector<int32_t> cells(n), codes(n);
        std::iota(cells.begin(), cells.end(), 1024 - (int32_t) n/2);
        bool equal = true;
        auto begin = [&]() {
            fast.begin_step();
            ref.begin_step();
        };
        auto write = [&](int32_t c) {
            fast.wrote(c);
            ref.wrote(c);
        };
        auto page = [&](int32_t start, uint32_t count) {
            fast.plan_page(start, cells.data(), codes.data(), count);
            for (uint32_t i = 0; i < count; ++i) {
                const int32_t expect = ref.plan(start + (int32_t) i, cells[i]);
                equal &= codes[i] == expect;
            }
            equal &= fast.n_refresh == ref.n_refresh && fast.rec_cell == ref.rec_cell && fast.rec_stamp == ref.rec_stamp;
        };
        const int32_t a = fast.page_slot0(0, 0);
        const int32_t b = fast.page_slot0(1, 0);
        begin();
        page(a, n);
        page(b, n);
        begin();
        write(4096);
        page(a, n);
        page(b, n);
        check(fast.n_page_hits == 2 && fast.n_refresh == 0, "unchanged pages hit across a sector boundary");

        begin();
        write(cells.back());
        write(cells.back());
        page(b, n); // another sequence shares the row but does not run until the next step
        begin();
        page(a, n);
        check(fast.n_refresh == 1 && fast.n_page_hits == 0, "a shared rep rewritten twice also invalidates an absent sequence");
        begin();
        page(a, n);
        write(cells.front()); // negative control: a write after the plan must be seen on the next step
        begin();
        page(a, n);
        check(fast.n_refresh == 1 && fast.n_page_hits == 0, "a write after a page hit cannot leave a stale page");
        begin();
        page(a, n);
        write(cells.back());
        begin();
        page(a, n);
        check(fast.n_refresh == 1, "a later write in the checking step blocks reuse");

        begin();
        page(b, n); // confirm the second page with no more writes to its sectors
        fast.fit(0, 0);
        fast.fit(1, 0);
        const int32_t reused = fast.page_slot0(0, 0);
        begin();
        std::swap(cells.front(), cells.back());
        page(reused, n);
        check(reused == b && fast.n_refresh >= 2, "a reassigned page checks every representative in order");
        begin();
        page(reused, n - 1);
        begin();
        page(reused, n);
        check(!fast.n_page_hits, "a partial plan drops the full-page check");
        begin();
        equal &= fast.plan(reused, cells.front()) == ref.plan(reused, cells.front());
        begin();
        page(reused, n);
        check(!fast.n_page_hits, "a scalar plan drops the full-page check");

        fast.inflight = ref.inflight = true;
        begin();
        page(reused, n);
        check(fast.n_refresh == n, "an unconfirmed page is copied in full");
        fast.step = ref.step = UINT32_MAX;
        begin();
        page(reused, n);
        check(fast.step == 1 && fast.n_refresh == n, "step wrap drops all page checks");
        cells[n/2] = 4096;
        begin();
        page(reused, n);
        begin();
        page(reused, n);
        check(!fast.n_page_hits && !fast.n_refresh, "a wide cell span uses per-slot stamps");

        std::mt19937 rng(37 + n);
        for (int i = 0; i < 500; ++i) {
            begin();
            if (rng()%17 == 0) {
                fast.invalidate();
                ref.invalidate();
            }
            if (rng()%3 == 0) cells[rng()%n] = (int32_t) (rng()%4097);
            write(cells[rng()%n]);
            page(a, n);
            page(b, 1 + rng()%n);
            fast.inflight = ref.inflight = rng()%31 == 0;
        }
        check(equal, "page and scalar plans agree on every code, refresh count, cell and stamp");
    }
}

void test_random() {
    for (const uint32_t n_page : { 0u, 7u, 4u }) {
        std::mt19937 rng(42 + n_page);
        const uint32_t n_seq = 3, P = 64, n_cells = 3*256;
        // n_page 0: one region per sequence; 7 pages of 16: the shared tables (some pools read the idx cache); 4: few pages
        sim m(P, n_seq, n_cells, 16, n_page);
        // each sequence owns a range of cells; its pools have random reps that change over time
        std::vector<std::vector<int32_t>> reps(n_seq + 1);
        uint64_t total = 0;
        uint64_t n_none = 0;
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
            std::vector<size_t> n_pools(n_seq + 1);
            for (uint32_t s = 0; s <= n_seq; ++s) n_pools[s] = reps[s].size();
            const int ev = int(rng() % 50);
            if (ev == 0) m.st.invalidate();
            total += m.step(writes, pools, ev != 1, ev != 1 || rng() % 2 == 0, false, &n_pools);
            for (const auto & p : pools) n_none += (uint32_t) p.s < n_seq && m.st.page_of[(size_t) p.s*m.st.n_page_seq + p.pi/16] < 0;
        }
        char what[160];
        snprintf(what, sizeof(what), "random multi-sequence steps with failures and invalidations never read a stale slot (%u pages)", n_page);
        check(m.n_fail == 0 && (n_page != 4 || n_none > 0), what);
        printf("     random: %llu copies in 4000 steps, %llu pool reads without a slot\n", (unsigned long long) total, (unsigned long long) n_none);
    }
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
    test_page_plan();
    test_random();
    if (g_failed) {
        printf("%d checks FAILED\n", g_failed);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
