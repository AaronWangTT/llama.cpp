// the row list of the draft-mtp head (common/speculative-shortlist.h), no model and no backend
// without arguments: synthetic cases and the kept cases. With arguments: token lists of real sessions, one sequence and one begin() per prompt file
//   test-speculative-shortlist <n_vocab> <n_rows> <rank file> <marks file> <prompt file>...   (files: token ids, white space between them)
// kept (--sched-invariant: put(), next(), open(), keep()): the list of a sequence depends only on the tokens that it keeps. A list that
// gets the calls of draft-mtp in the server steps must be equal, after every step, to an oracle list that gets one add() per kept token
// in the order of the positions (step by step, not one begin() of the whole text). The calls of draft-mtp without the switch (every
// token that it sees is added) must differ from the oracle: the positive control. Each check prints a line, the exit code counts them.

#include "speculative-shortlist.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n"); \
            exit(1); \
        } \
    } while (0)

struct sl_checker {
    common_speculative_shortlist sl;
    std::vector<int32_t> marks;
    std::vector<int32_t> rows;
    bool was_cut = false;

    void init(int32_t n_rows, int32_t n_vocab, const std::vector<int32_t> & file_ids, const std::vector<int32_t> & marks_in) {
        marks = marks_in;
        sl.init(n_rows, n_vocab, file_ids, marks);
        check("init");
    }

    void begin(const std::vector<int32_t> & prompt) {
        sl.begin(prompt.data(), prompt.size());
        check("begin");
    }

    // the token must have a row right after the sequence has seen it
    void add(int32_t id) {
        sl.add(id);
        CHECK(sl.in[id] != common_speculative_shortlist::ROW_NONE, "token %d has no row after add()", id);
    }

    // what must hold after every operation
    void check(const char * what) {
        const int32_t n_vocab = (int32_t) sl.in.size();

        sl.rows(rows);
        CHECK((int32_t) rows.size() == sl.n, "%s: %zu rows, want %d", what, rows.size(), sl.n);

        for (const int32_t id : marks) {
            CHECK(sl.in[id] == common_speculative_shortlist::ROW_MARK, "%s: marker %d has no row", what, id);
        }
        for (int32_t r = 0; r < sl.n/4; ++r) {
            CHECK(sl.in[sl.rank[r]] != common_speculative_shortlist::ROW_NONE, "%s: file token of rank %d has no row", what, r);
        }

        // the seen tokens with a row of their own are the most recent ones
        int32_t  n_seen     = 0;
        int32_t  n_seen_all = 0;
        uint64_t oldest_in  = UINT64_MAX;
        uint64_t newest_out = 0;
        for (int32_t id = 0; id < n_vocab; ++id) {
            if (sl.mark[id] || !sl.seen[id]) {
                CHECK(sl.in[id] != common_speculative_shortlist::ROW_SEEN, "%s: token %d has a row of a seen token", what, id);
                continue;
            }
            n_seen_all++;
            if (sl.in[id] == common_speculative_shortlist::ROW_SEEN) {
                n_seen++;
                oldest_in = std::min(oldest_in, sl.stamp[id]);
            } else {
                newest_out = std::max(newest_out, sl.stamp[id]);
            }
        }
        CHECK(n_seen == sl.n_seen, "%s: %d rows of seen tokens, counter %d", what, n_seen, sl.n_seen);
        CHECK(n_seen + sl.n_mark <= sl.n_keep(), "%s: %d rows of seen tokens and markers, limit %d", what, n_seen + sl.n_mark, sl.n_keep());
        CHECK(n_seen == 0 || newest_out < oldest_in, "%s: a seen token without a row is newer than one with a row", what);
        if (n_seen < n_seen_all) {
            was_cut = true;
        }

        // not cut: the list is the markers, all seen tokens and the first other tokens of the file order
        if (n_seen == n_seen_all) {
            int32_t n_cur = sl.n_mark + n_seen;
            for (int32_t r = 0; r < n_vocab; ++r) {
                const int32_t id = sl.rank[r];
                if (sl.mark[id] || sl.seen[id]) {
                    continue;
                }
                const bool want = n_cur < sl.n;
                CHECK((sl.in[id] != common_speculative_shortlist::ROW_NONE) == want, "%s: file token of rank %d: row %d, want %d", what, r, (int) sl.in[id], (int) want);
                n_cur += want;
            }
        }
    }
};

static std::vector<int32_t> iota_ids(int32_t first, int32_t count) {
    std::vector<int32_t> ids(count);
    for (int32_t i = 0; i < count; ++i) {
        ids[i] = first + i;
    }
    return ids;
}

static void test_synthetic() {
    const int32_t n_vocab = 20000;
    const int32_t n_rows  = 1024;

    // the markers are the highest ids, as in the Qwen vocabulary, and the file does not have them
    const std::vector<int32_t> marks = iota_ids(n_vocab - 33, 33);
    std::vector<int32_t> file_ids = iota_ids(0, 6000);
    std::mt19937 rng(1234);
    std::shuffle(file_ids.begin(), file_ids.end(), rng);

    // fewer seen tokens than rows for them: nothing is dropped
    {
        sl_checker c;
        c.init(n_rows, n_vocab, file_ids, marks);
        c.begin(iota_ids(7000, 500));
        CHECK(!c.sl.cut && !c.was_cut, "500 seen tokens were cut");
        for (int32_t i = 0; i < 200; ++i) {
            c.add(9000 + i);
            c.check("add, not cut");
        }
        CHECK(!c.was_cut, "700 seen tokens were cut");
    }

    // more distinct seen tokens than rows: the newest ones and the markers stay
    {
        sl_checker c;
        c.init(n_rows, n_vocab, file_ids, marks);
        c.begin(iota_ids(7000, 3000));
        CHECK(c.sl.cut, "3000 seen tokens were not cut");
        CHECK(c.sl.in[9999] == common_speculative_shortlist::ROW_SEEN, "the last prompt token has no row");
        CHECK(c.sl.in[7000] != common_speculative_shortlist::ROW_SEEN, "the first prompt token kept its row");

        // a cut followed by new tokens: each one gets a row, the list is rebuilt once per n/8 tokens at most
        const uint64_t n_rebuild0 = c.sl.n_rebuild;
        const int32_t  n_new      = 10*n_rows;
        for (int32_t i = 0; i < n_new; ++i) {
            c.add((int32_t) (rng() % (n_vocab - 33)));
            if (i % 97 == 0) {
                c.check("add after a cut");
            }
        }
        c.check("after the new tokens");
        CHECK(c.sl.n_rebuild - n_rebuild0 <= (uint64_t) (n_new/(n_rows/8) + 1), "%d rebuilds for %d tokens", (int) (c.sl.n_rebuild - n_rebuild0), n_new);
    }

    // a sequence that sees many tokens, with new prompts now and then
    {
        sl_checker c;
        c.init(n_rows, n_vocab, file_ids, marks);
        c.begin(iota_ids(6000, 400));
        for (int32_t i = 0; i < 20000; ++i) {
            if (rng() % 2000 == 0) {
                std::vector<int32_t> prompt(100 + rng() % 1500);
                for (auto & id : prompt) {
                    id = (int32_t) (rng() % n_vocab);
                }
                c.begin(prompt);
                continue;
            }
            c.add((int32_t) (rng() % (rng() % 2 ? 3000 : n_vocab)));
            if (i % 61 == 0) {
                c.check("new prompts");
            }
        }
        CHECK(c.was_cut, "the sequence was not cut");
        c.check("new prompts, end");
    }

    // small lists and a list of the whole vocabulary
    for (const int32_t n : { 1, 2, 7, 64, n_vocab }) {
        sl_checker c;
        c.init(n, n_vocab, file_ids, n >= 64 ? iota_ids(n_vocab - 8, 8) : std::vector<int32_t>());
        for (int32_t i = 0; i < 3000; ++i) {
            c.add((int32_t) (rng() % n_vocab));
            if (i % 13 == 0) {
                c.check("small list");
            }
        }
        c.begin(iota_ids(100, 5000));
        c.begin({});
    }

    printf("synthetic cases: OK\n");
}

// the drafts of a sequence must not depend on the other sequences: two sequences, the list of sequence 0 must be the same
// after every step whether sequence 1 sees conversation X or Y (or nothing), in turns with sequence 0 as in a server with two busy slots
static void test_independent() {
    const int32_t n_vocab = 20000;
    const int32_t n_rows  = 1024;

    const std::vector<int32_t> marks = iota_ids(n_vocab - 33, 33);
    std::vector<int32_t> file_ids = iota_ids(0, 6000);
    std::mt19937 rng(42);
    std::shuffle(file_ids.begin(), file_ids.end(), rng);

    std::vector<int32_t> conv_a(4000);
    for (auto & id : conv_a) {
        id = (int32_t) (rng() % (n_vocab - 33));
    }

    // 0: sequence 1 idle, 1: conversation X (other tokens), 2: conversation Y (tokens of the file and the ones of A)
    std::vector<std::vector<std::vector<int32_t>>> lists(3);
    for (int32_t mode = 0; mode < 3; ++mode) {
        std::mt19937 rng_b(100 + mode);
        common_speculative_shortlist s0;
        s0.init(n_rows, n_vocab, file_ids, marks);
        std::vector<common_speculative_shortlist> sl(2, s0);

        auto other = [&](int32_t n) {
            for (int32_t i = 0; i < n && mode > 0; ++i) {
                sl[1].add(mode == 1 ? 6000 + (int32_t) (rng_b() % 10000) : conv_a[rng_b() % conv_a.size()]);
            }
        };

        std::vector<int32_t> rows;
        if (mode > 0) {
            std::vector<int32_t> prompt(3000);
            for (auto & id : prompt) {
                id = mode == 1 ? 6000 + (int32_t) (rng_b() % 10000) : file_ids[rng_b() % 2000];
            }
            sl[1].begin(prompt.data(), prompt.size());
        }
        sl[0].begin(conv_a.data(), 1500);
        for (size_t i = 1500; i < conv_a.size(); ++i) {
            other(1 + (int32_t) (rng_b() % 4));
            sl[0].add(conv_a[i]);
            sl[0].rows(rows);
            lists[mode].push_back(rows);
            if (i == 2500 && mode > 0) {
                // sequence 1 starts a new conversation
                sl[1].begin(conv_a.data(), 800);
            }
        }
    }

    CHECK(lists[0].size() == lists[1].size() && lists[0].size() == lists[2].size(), "step counts");
    for (size_t i = 0; i < lists[0].size(); ++i) {
        CHECK(lists[1][i] == lists[0][i], "step %zu: the list of sequence 0 differs when sequence 1 sees conversation X", i);
        CHECK(lists[2][i] == lists[0][i], "step %zu: the list of sequence 0 differs when sequence 1 sees conversation Y", i);
    }

    printf("independent sequences: OK\n");
}

static std::vector<int32_t> read_ints(const char * path) {
    std::vector<int32_t> ids;
    std::ifstream f(path);
    CHECK(f.good(), "cannot read %s", path);
    std::string word;
    while (f >> word) {
        if (word[0] == '#') {
            std::getline(f, word);
            continue;
        }
        ids.push_back((int32_t) std::strtol(word.c_str(), nullptr, 10));
    }
    return ids;
}

static void test_files(int argc, char ** argv) {
    const int32_t n_vocab = atoi(argv[1]);
    const int32_t n_rows  = atoi(argv[2]);
    const std::vector<int32_t> file_ids = read_ints(argv[3]);
    const std::vector<int32_t> marks    = read_ints(argv[4]);
    const int32_t n_seq = argc - 5;

    std::vector<sl_checker> c(n_seq);
    for (auto & cs : c) {
        cs.init(n_rows, n_vocab, file_ids, marks);
    }

    auto report = [&](int32_t s, const char * what) {
        int32_t n_marks_in = 0;
        for (const int32_t id : marks) {
            n_marks_in += c[s].sl.in[id] != common_speculative_shortlist::ROW_NONE;
        }
        int32_t n_seen_all = 0;
        for (int32_t id = 0; id < n_vocab; ++id) {
            n_seen_all += !c[s].sl.mark[id] && c[s].sl.seen[id];
        }
        printf("N %d seq %d %-28s rows %zu, cut %d, seen tokens %d (with a row of their own %d), markers in the list %d of %zu, rebuilds %d\n",
                c[s].sl.n, s, what, c[s].rows.size(), (int) c[s].sl.cut, n_seen_all, c[s].sl.n_seen, n_marks_in, marks.size(), (int) c[s].sl.n_rebuild);
    };
    report(0, "after init");

    std::vector<std::vector<int32_t>> prompts;
    for (int32_t s = 0; s < n_seq; ++s) {
        prompts.push_back(read_ints(argv[5 + s]));
        c[s].begin(prompts.back());
        const char * name = strrchr(argv[5 + s], '/');
        report(s, name ? name + 1 : argv[5 + s]);
    }

    // then every sequence sees tokens it has not seen: the tokens of the next prompt, in turns
    std::vector<size_t> n_added(n_seq, 0);
    for (size_t i = 0; i < 20000; ++i) {
        for (int32_t s = 0; s < n_seq; ++s) {
            const auto & other = prompts[(s + 1) % n_seq];
            if (i < other.size()) {
                c[s].add(other[other.size() - 1 - i]);
                n_added[s]++;
            }
            if (i % 499 == 0) {
                c[s].check("new tokens");
            }
        }
    }
    for (int32_t s = 0; s < n_seq; ++s) {
        c[s].check("after the new tokens");
        char what[64];
        snprintf(what, sizeof(what), "after %zu more tokens", n_added[s]);
        report(s, what);
    }
}

static int n_kept_fail  = 0;
static int n_kept_check = 0;

static void kept_check(bool ok, const std::string & what) {
    printf("%s: kept: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    n_kept_fail += !ok;
    n_kept_check++;
}

// the state that decides the next lists: the rows, the seen tokens, their clocks, the next file row to go
static bool sl_same(const common_speculative_shortlist & a, const common_speculative_shortlist & b) {
    return a.in == b.in && a.seen == b.seen && a.stamp == b.stamp && a.clock == b.clock && a.victim == b.victim &&
           a.n_seen == b.n_seen && a.n_seen_all == b.n_seen_all && a.cut == b.cut && a.n_rebuild == b.n_rebuild;
}

// one sequence in the server steps: `run` gets the calls of draft-mtp, `oracle` one add() per kept token
// kept = false: the calls of draft-mtp without --sched-invariant
struct kept_seq {
    common_speculative_shortlist run;
    common_speculative_shortlist oracle;
    bool    kept    = true;
    int32_t pos     = 0;  // position of id_last, the next token to decode
    int32_t id_last = -1;
    std::vector<int32_t> rows; // the rows of the last push

    void init(int32_t n_rows, int32_t n_vocab, const std::vector<int32_t> & file_ids, const std::vector<int32_t> & marks, bool kept_in) {
        run.init(n_rows, n_vocab, file_ids, marks);
        oracle = run;
        kept   = kept_in;
    }

    void begin(const std::vector<int32_t> & prompt, int32_t id_first) {
        run.begin(prompt.data(), prompt.size());
        oracle.begin(prompt.data(), prompt.size());
        pos     = (int32_t) prompt.size();
        id_last = id_first;
    }

    // the target decoded toks from pos_beg: draft-mtp process(), the catch-up
    void process(int32_t pos_beg, const std::vector<int32_t> & toks) {
        for (size_t i = 0; i < toks.size(); ++i) {
            if (kept) {
                run.put(pos_beg + (int32_t) i, toks[i]);
            } else {
                run.add(toks[i]);
            }
        }
    }

    // a draft round. mtp: draft-mtp drafts, id_last goes in and the list goes to the context (else another implementation drafts, or
    // none); the oracle gets id_last. Returns whether the list was pushed, same: then the state was the one of the oracle
    bool draft(bool mtp, bool & same) {
        oracle.add(id_last);
        if (!mtp) {
            return false;
        }
        if (kept) {
            run.next(pos, id_last);
        } else {
            run.add(id_last);
        }
        run.rows(rows);
        same = sl_same(run, oracle);
        return true;
    }

    // after the drafts: common_speculative_draft() calls the hook of every implementation for a sequence with a draft
    void hook() {
        if (kept) {
            run.next(pos, id_last);
            run.open(pos);
        }
    }

    void accept(size_t n) {
        if (kept) {
            run.keep(n);
        }
    }

    // the target batch after a draft round: id_last and the draft (empty: no draft); n_keep of the draft are kept (fewer than the
    // accepted ones after a stop), then id_next comes. split: the batch comes in two process() calls. replay: a checkpoint restore, no
    // accept(); the batch with the kept tokens and id_next as draft comes again, then accept(n_keep + 1)
    void verify(const std::vector<int32_t> & draft_toks, size_t n_keep, int32_t id_next, bool split, bool replay) {
        std::vector<int32_t> batch = { id_last };
        batch.insert(batch.end(), draft_toks.begin(), draft_toks.end());
        if (!draft_toks.empty()) {
            hook();
        }
        if (split && batch.size() > 1) {
            const size_t h = batch.size() / 2;
            process(pos,                 std::vector<int32_t>(batch.begin(), batch.begin() + h));
            process(pos + (int32_t) h, std::vector<int32_t>(batch.begin() + h, batch.end()));
        } else {
            process(pos, batch);
        }
        std::vector<int32_t> kept_toks(draft_toks.begin(), draft_toks.begin() + n_keep);
        if (replay && !draft_toks.empty()) {
            kept_toks.push_back(id_next);
            std::vector<int32_t> again = { id_last };
            again.insert(again.end(), kept_toks.begin(), kept_toks.end());
            process(pos, again);
            // made up: the token sampled after id_next
            id_next = (id_next * 7 + 13) % (int32_t) run.in.size();
        }
        if (!draft_toks.empty()) {
            accept(kept_toks.size());
        }
        for (const int32_t id : kept_toks) {
            oracle.add(id);
        }
        pos    += (int32_t) kept_toks.size() + 1;
        id_last = id_next;
    }
};

static void test_kept() {
    // the counterexample: file 0..N-1, no markers, vocabulary larger than N; the kept prefix has no N-1. A verify run proposes N-1, the
    // target rejects it and N comes instead. The list that saw N-1 keeps it (FILE -> SEEN) and N takes the row of N-2; the list of the
    // kept tokens gives the row of N-1 to N.
    {
        const int32_t N = 1024;
        const int32_t n_vocab = 4096;
        std::vector<int32_t> prompt;
        for (int32_t i = 0; i < 100; ++i) {
            prompt.push_back(i * 7 % 900);
        }
        for (const bool kept : { true, false }) {
            kept_seq q;
            q.init(N, n_vocab, iota_ids(0, N), {}, kept);
            q.begin(prompt, 5);
            bool same = false;
            q.draft(true, same);
            q.verify({ N - 1 }, 0, N, false, false);
            q.draft(true, same);
            const bool has_n1 = q.run.in[N - 1] != common_speculative_shortlist::ROW_NONE;
            const bool has_n2 = q.run.in[N - 2] != common_speculative_shortlist::ROW_NONE;
            std::vector<int32_t> rows_oracle;
            q.oracle.rows(rows_oracle);
            if (kept) {
                kept_check(q.rows == rows_oracle && q.rows.size() == (size_t) N,
                        "N-1 proposed and rejected, N kept: the vocab-ID list (" + std::to_string(q.rows.size()) + " rows) is the one of the kept tokens");
                kept_check(!has_n1 && has_n2 && q.run.in[N] == common_speculative_shortlist::ROW_SEEN, "N-1 gave its row to N, N-2 kept its row");
                kept_check(same, "the whole state (rows, seen tokens, clocks, next file row) is the one of the kept tokens");
            } else {
                kept_check(q.rows != rows_oracle && has_n1 && !has_n2, "positive control, without the switch: N-1 kept its row, N-2 lost it");
            }
        }
    }

    // random server steps against the oracle, compared at every push of the list: accept 0, some, all; replay; split verify batches;
    // drafts of another implementation; steps without a draft; the same token at two positions and a draft token equal to id_last;
    // lists that are cut and rebuilt; a new request (begin()) and a reset (drop()) with an open verify run
    for (const int32_t n_rows : { 1024, 4096 }) {
        const int32_t n_vocab = 20000;
        const std::vector<int32_t> marks = iota_ids(n_vocab - 33, 33);
        std::vector<int32_t> file_ids = iota_ids(0, 6000);
        std::mt19937 rng_f(7);
        std::shuffle(file_ids.begin(), file_ids.end(), rng_f);

        int n_cmp[2] = { 0, 0 };
        int n_diff[2] = { 0, 0 };
        int first_diff[2] = { -1, -1 };
        // what the kept run went through
        int n_rej = 0, n_acc_all = 0, n_replay = 0, n_split = 0, n_other = 0, n_plain = 0, n_same = 0, n_begin = 0, n_drop = 0, n_cut = 0;
        for (const bool kept : { true, false }) {
            std::mt19937 rng(1000 + n_rows);
            kept_seq q;
            q.init(n_rows, n_vocab, file_ids, marks, kept);
            auto tok = [&]() { return (int32_t) (rng() % 3 == 0 ? file_ids[rng() % 3000] : rng() % (n_vocab - 33)); };
            auto new_prompt = [&](size_t n) {
                std::vector<int32_t> p(n);
                for (auto & id : p) {
                    id = tok();
                }
                return p;
            };
            q.begin(new_prompt(300), tok());
            for (int it = 0; it < 6000; ++it) {
                const bool mtp = rng() % 5 != 0;
                bool same = true;
                if (q.draft(mtp, same)) {
                    n_cmp[kept]++;
                    if (!same) {
                        n_diff[kept]++;
                        if (first_diff[kept] < 0) {
                            first_diff[kept] = it;
                        }
                    }
                    if (kept && q.run.cut) {
                        n_cut++;
                    }
                }
                std::vector<int32_t> d(rng() % 4);
                for (auto & id : d) {
                    id = rng() % 8 == 0 ? q.id_last : tok();
                }
                const size_t  n_keep  = d.empty() ? 0 : (size_t) (rng() % (d.size() + 1));
                const bool    split   = rng() % 4 == 0;
                const bool    replay  = rng() % 6 == 0 && n_keep < d.size();
                const int32_t id_next = rng() % 10 == 0 ? q.id_last : tok();
                const uint32_t ev = rng() % 200;
                if (ev < 2 && !d.empty()) {
                    // the verify batch is decoded, then the request ends without accept() (ev 0) or the memory of the sequence is
                    // reset (ev 1); the next request starts with begin()
                    q.hook();
                    std::vector<int32_t> batch = { q.id_last };
                    batch.insert(batch.end(), d.begin(), d.end());
                    q.process(q.pos, batch);
                    if (ev == 1 && kept) {
                        q.run.drop();
                    }
                    if (kept) {
                        n_begin += ev == 0;
                        n_drop  += ev == 1;
                    }
                    q.begin(new_prompt(50 + rng() % 400), tok());
                    continue;
                }
                if (kept) {
                    n_rej     += n_keep < d.size();
                    n_acc_all += !d.empty() && n_keep == d.size();
                    n_replay  += replay;
                    n_split   += split && !d.empty();
                    n_other   += !mtp && !d.empty();
                    n_plain   += d.empty();
                    n_same    += id_next == q.id_last;
                }
                q.verify(d, n_keep, id_next, split, replay);
            }
        }
        const std::string tag = "n_rows " + std::to_string(n_rows) + ": ";
        kept_check(n_cmp[1] > 1000 && n_diff[1] == 0, tag + "the list equals the oracle at all " + std::to_string(n_cmp[1]) + " pushes" +
                (n_diff[1] ? " (first difference at step " + std::to_string(first_diff[1]) + ")" : std::string()));
        kept_check(n_diff[0] > 0, tag + "positive control, without the switch: the list differs from the oracle at " + std::to_string(n_diff[0]) +
                " of " + std::to_string(n_cmp[0]) + " pushes");
        printf("kept: %sseen: %d rejections, %d drafts all kept, %d replays, %d split batches, %d drafts of another implementation, %d steps "
               "without a draft, %d tokens equal to the one before, %d begin() and %d drop() with an open run, %d pushes after a cut\n",
               tag.c_str(), n_rej, n_acc_all, n_replay, n_split, n_other, n_plain, n_same, n_begin, n_drop, n_cut);
        kept_check(n_rej > 0 && n_acc_all > 0 && n_replay > 0 && n_split > 0 && n_other > 0 && n_plain > 0 && n_same > 0 && n_begin > 0 &&
                n_drop > 0 && (n_rows > 1024 || n_cut > 0), tag + "every kind of step happened");
    }

    // the same token at the same position twice (the first token of the verify batch after draft(), a replay) is added once;
    // the same token at the next position is added again
    {
        common_speculative_shortlist a;
        a.init(1024, 4096, iota_ids(0, 1024), {});
        a.begin(nullptr, 0);
        a.put(10, 2000);
        const uint64_t c1 = a.clock;
        a.put(10, 2000);
        kept_check(a.clock == c1, "the same token at the same position again: no second add()");
        a.put(11, 2000);
        kept_check(a.clock == c1 + 1, "the same token at the next position: a second add()");
        a.open(11);
        a.put(12, 3000);
        a.put(13, 3001);
        kept_check(a.clock == c1 + 1 && a.in[3000] == common_speculative_shortlist::ROW_NONE, "the draft tokens of an open verify run wait for keep()");
        a.put(12, 3002);
        kept_check(a.pend.size() == 1 && a.pend[0] == 3002, "a verify run that comes again replaces its draft tokens");
        a.next(14, 3003);
        kept_check(a.pos_v == -1 && a.in[3002] == common_speculative_shortlist::ROW_SEEN && a.in[3003] == common_speculative_shortlist::ROW_SEEN,
                "next(): the draft tokens before the position are kept, then the token at the position");
        a.open(14);
        a.put(15, 3004);
        a.drop();
        a.keep(1);
        kept_check(a.in[3004] == common_speculative_shortlist::ROW_NONE, "drop(): the open verify run is gone, keep() after it adds nothing");
    }

    printf("kept cases: %s\n", n_kept_fail == 0 ? "OK" : "FAILED");
}

// the state that decides the lists from here on, without the clock values: the rows, the seen tokens and their order, the counts and
// the next file row, the open verify run and the last token added. why: the parts that differ
static bool sl_same_start(const common_speculative_shortlist & a, const common_speculative_shortlist & b, std::string & why) {
    why.clear();
    auto part = [&](bool same, const char * name) {
        if (!same) {
            why += std::string(why.empty() ? "" : ", ") + name;
        }
    };
    auto order = [](const common_speculative_shortlist & s) {
        std::vector<int32_t> ids;
        for (int32_t id = 0; id < (int32_t) s.seen.size(); ++id) {
            if (s.seen[id]) {
                ids.push_back(id);
            }
        }
        std::sort(ids.begin(), ids.end(), [&](int32_t x, int32_t y) { return s.stamp[x] < s.stamp[y]; });
        return ids;
    };
    part(a.n == b.n && a.rank == b.rank && a.mark == b.mark && a.n_mark == b.n_mark, "init");
    part(a.in == b.in, "rows");
    part(a.seen == b.seen, "seen tokens");
    part(order(a) == order(b), "order of the seen tokens");
    part(a.victim == b.victim && a.n_seen == b.n_seen && a.n_seen_all == b.n_seen_all && a.cut == b.cut && a.dirty == b.dirty, "counts");
    part(a.pos_v == b.pos_v && a.pend == b.pend, "open verify run");
    part(a.pos_last == b.pos_last && a.id_last == b.id_last, "last token added");
    return why.empty();
}

// stale: a new request on a sequence whose request before left an open verify run (its verify batch was processed, no accept()). The
// calls of draft-mtp in the server order: the prompt of the new request is processed (put()), then begin() at DONE_PROMPT.
//   drop:    the run is dropped before the prompt: the reset of the server (prompt_clear() -> common_speculative_reset()) or the
//            process() of a batch that starts at position 0 (draft-mtp resets the sequence there); the new prompt shares nothing
//   no drop: the new request continues after a cached prefix of the request before (its kept tokens), no reset, no position 0: only
//            begin() can drop the run. The server does not reach these calls under --sched-invariant (a run stays open only after a
//            failed call, whose slot is cleared, or a checkpoint replay, which the start refuses); the arm isolates begin().
// After begin() and at the first draft round of the new request (before any rejection in it) the list must equal a new list that
// processed the same prompt from position 0 and began it. The comparison is checked on two lists that differ only in the run and only
// in the order of two seen tokens.
static void test_stale() {
    const int32_t n_vocab = 8000;
    const int32_t n_rows  = 1024;
    const std::vector<int32_t> marks = iota_ids(n_vocab - 16, 16);
    const std::vector<int32_t> file_ids = iota_ids(0, 3000);
    // id_open: id_last of the open verify run, a token of no prompt
    const int32_t id_open = n_vocab - 17;
    std::mt19937 rng(4210);
    auto toks = [&](size_t n) {
        std::vector<int32_t> v(n);
        for (auto & id : v) {
            id = (int32_t) (rng() % (uint32_t) id_open);
        }
        return v;
    };

    // a prompt processed from position 0 (process() resets the sequence there), then begin()
    auto prompt = [](common_speculative_shortlist & s, const std::vector<int32_t> & p, size_t n_past) {
        if (n_past == 0) {
            s.drop();
        }
        for (size_t i = n_past; i < p.size(); ++i) {
            s.put((int32_t) i, p[i]);
        }
        s.begin(p.data(), p.size());
    };

    // the request before: prompt A, 6 rounds with a rejection each (draft(): next(), the hook: next() + open(), process() of the verify
    // batch, accept(): keep()), then a 7th round whose verify batch is processed without accept()
    common_speculative_shortlist before;
    before.init(n_rows, n_vocab, file_ids, marks);
    const std::vector<int32_t> A = toks(300);
    prompt(before, A, 0);
    std::vector<int32_t> kept = A;
    int32_t id_last = toks(1)[0];
    for (int r = 0; r < 7; ++r) {
        const int32_t pos0 = (int32_t) kept.size();
        if (r == 6) {
            id_last = id_open;
        }
        before.next(pos0, id_last);
        const std::vector<int32_t> d = toks(3);
        before.next(pos0, id_last);
        before.open(pos0);
        before.put(pos0, id_last);
        for (size_t i = 0; i < d.size(); ++i) {
            before.put(pos0 + 1 + (int32_t) i, d[i]);
        }
        if (r == 6) {
            break;
        }
        const size_t n_keep = (size_t) r % 3;
        before.keep(n_keep);
        kept.push_back(id_last);
        kept.insert(kept.end(), d.begin(), d.begin() + n_keep);
        id_last = toks(1)[0];
    }
    kept_check(before.pos_v >= 0 && before.pend.size() == 3, "stale: the request before left an open verify run with 3 draft tokens");

    const std::vector<int32_t> P2_new = toks(200);
    std::vector<int32_t> P2_cont = kept;
    {
        const std::vector<int32_t> suffix = toks(40);
        P2_cont.insert(P2_cont.end(), suffix.begin(), suffix.end());
    }

    for (const bool drop : { true, false }) {
        const std::string m = std::string("stale ") + (drop ? "drop" : "no drop") + ": ";
        const std::vector<int32_t> & P2 = drop ? P2_new : P2_cont;

        common_speculative_shortlist s = before;
        prompt(s, P2, drop ? 0 : kept.size());

        common_speculative_shortlist f;
        f.init(n_rows, n_vocab, file_ids, marks);
        prompt(f, P2, 0);

        std::string why;
        if (!drop) {
            kept_check(!sl_same_start(before, f, why), m + "control: the list of the request before differs from the new list (" + why + ")");
        }
        const bool same_begin = sl_same_start(s, f, why);
        kept_check(same_begin, m + "after begin() the list equals a new list of the same prompt" + (same_begin ? std::string() : " (differ: " + why + ")"));

        // the first draft round: draft() of draft-mtp, next() of id_last, then the push of the rows
        const int32_t id0 = toks(1)[0];
        s.next((int32_t) P2.size(), id0);
        f.next((int32_t) P2.size(), id0);
        std::vector<int32_t> rows_s;
        std::vector<int32_t> rows_f;
        s.rows(rows_s);
        f.rows(rows_f);
        const bool same_round = sl_same_start(s, f, why) && rows_s == rows_f;
        kept_check(same_round, m + "the first draft round: the rows and the list equal the new list" + (same_round ? std::string() : " (differ: " + why + ")"));
    }

    // the comparison sees an open run, and the order of two seen tokens
    {
        common_speculative_shortlist f;
        f.init(n_rows, n_vocab, file_ids, marks);
        prompt(f, P2_new, 0);
        common_speculative_shortlist g = f;
        g.open((int32_t) P2_new.size());
        g.put((int32_t) P2_new.size() + 1, 5);
        std::string why;
        kept_check(!sl_same_start(g, f, why) && why == "open verify run", "stale: control: a list with an open run differs from the same list without it (" + why + ")");
        g = f;
        std::swap(g.stamp[P2_new[0]], g.stamp[P2_new[1]]);
        kept_check(P2_new[0] == P2_new[1] || (!sl_same_start(g, f, why) && why == "order of the seen tokens"),
                "stale: control: two seen tokens in the other order differ (" + why + ")");
    }
}

int main(int argc, char ** argv) {
    // LLAMA_TEST_SHORTLIST_CASES=stale: only the stale case
    const char * cases = getenv("LLAMA_TEST_SHORTLIST_CASES");
    if (cases != nullptr && cases[0] != '\0') {
        if (strcmp(cases, "stale") != 0) {
            fprintf(stderr, "LLAMA_TEST_SHORTLIST_CASES=%s: unknown value, the only one is stale\n", cases);
            return 2;
        }
        test_stale();
    } else if (argc >= 6) {
        test_files(argc, argv);
    } else {
        test_synthetic();
        test_independent();
        test_kept();
        test_stale();
    }
    printf("test-speculative-shortlist: %d checks, %d failed\n", n_kept_check, n_kept_fail);
    return n_kept_fail == 0 ? 0 : 1;
}
