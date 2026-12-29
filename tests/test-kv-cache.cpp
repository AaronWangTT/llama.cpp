#include "llama-batch.h"
#include "../ggml/src/ggml-cuda/gfx1103-id.h"
#include "llama-graph.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "llama-sched-piece.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifndef _WIN32
// the allocations of this program: a test can make the at-th allocation of its thread throw std::bad_alloc (n counts them while at > 0)
struct test_alloc_fault {
    int64_t at = 0;
    int64_t n  = 0;
};

static thread_local test_alloc_fault test_alloc;

void * operator new(std::size_t size) {
    if (test_alloc.at > 0 && ++test_alloc.n == test_alloc.at) {
        throw std::bad_alloc();
    }
    if (void * p = std::malloc(size > 0 ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void operator delete(void * p) noexcept {
    std::free(p);
}

void operator delete(void * p, std::size_t) noexcept {
    std::free(p);
}
#endif

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

// llama_kv_cells::seq_rm(seq_id, p0, p1) leaves the cells as the scan over all cells in llama_kv_cache::seq_rm() does
static void test_seq_rm_pos() {
    const uint32_t n_cells = 700;
    const int      n_seq   = 4;

    std::mt19937 rng(1234);

    for (int it = 0; it < 300; ++it) {
        llama_kv_cells a;
        a.resize(n_cells);

        // empty cells, cells without a sequence, shared cells and repeated positions
        for (uint32_t i = 0; i < n_cells; ++i) {
            if (rng() % 5 == 0) {
                continue;
            }
            a.pos_set(i, rng() % 250);
            for (int s = 0; s < n_seq; ++s) {
                if (rng() % 3 == 0) {
                    a.seq_add(i, s);
                }
            }
        }

        llama_kv_cells b = a;

        for (int k = 0; k < 6; ++k) {
            const llama_seq_id seq_id = rng() % n_seq;

            llama_pos p0 = (llama_pos) (rng() % 270) - 10;
            llama_pos p1 = rng() % 4 == 0 ? -1 : (llama_pos) (rng() % 270) - 10;

            // as in llama_kv_cache::seq_rm()
            p0 = std::max(p0, 0);
            p1 = p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1;

            uint32_t head_a = n_cells;
            for (uint32_t i = 0; i < n_cells; ++i) {
                if (a.pos_in(i, p0, p1) && a.seq_has(i, seq_id) && a.seq_rm(i, seq_id) && head_a == n_cells) {
                    head_a = i;
                }
            }

            const uint32_t head_b = b.seq_rm(seq_id, p0, p1);

            GGML_ASSERT(head_a == head_b);
            GGML_ASSERT(a.get_used() == b.get_used() && a.used_min() == b.used_min() && a.used_max_p1() == b.used_max_p1());

            for (uint32_t i = 0; i < n_cells; ++i) {
                GGML_ASSERT(a.is_empty(i) == b.is_empty(i));
                if (!a.is_empty(i)) {
                    GGML_ASSERT(a.pos_get(i) == b.pos_get(i) && a.seq_get_all(i) == b.seq_get_all(i));
                }
            }

            for (int s = 0; s < n_seq; ++s) {
                GGML_ASSERT(a.seq_pos_get(s) == b.seq_pos_get(s));

                std::vector<llama_kv_rows_slice> slices(1);
                slices[0].seq_ids = { s };

                std::vector<int32_t> rows_a(n_cells), rows_b(n_cells);
                a.get_seq_cells(slices, rows_a.data(), n_cells);
                b.get_seq_cells(slices, rows_b.data(), n_cells);
                GGML_ASSERT(rows_a == rows_b);
            }
        }
    }
}

// a ubatch of tokens {seq, second seq or -1, pos, y, x}, the fields that the cache reads; n_pos 4 gives M-RoPE positions (t, y, x, 0)
struct test_ubatch {
    std::vector<llama_token>    token;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id>   seq_data;
    std::vector<llama_seq_id *> seq_id;
    std::vector<llama_seq_id>   seq_unq;
    std::vector<int32_t>        seq_idx;
    std::vector<int8_t>         output;

    llama_ubatch ub = {};

    test_ubatch(const std::vector<std::array<int, 5>> & toks, uint32_t n_pos) {
        const uint32_t n = toks.size();
        token.assign(n, 1);
        pos.assign(n*n_pos, 0);
        n_seq_id.resize(n);
        seq_data.assign(2*n, 0);
        seq_id.resize(n);
        output.assign(n, 1);
        seq_idx.assign(LLAMA_MAX_SEQ, -1);
        for (uint32_t i = 0; i < n; ++i) {
            pos[i] = toks[i][2];
            if (n_pos == 4) {
                pos[i + n]   = toks[i][3];
                pos[i + n*2] = toks[i][4];
            }
            seq_data[2*i]     = toks[i][0];
            seq_data[2*i + 1] = toks[i][1];
            n_seq_id[i]      = toks[i][1] >= 0 ? 2 : 1;
            seq_id[i]        = &seq_data[2*i];
            for (int k = 0; k < n_seq_id[i]; ++k) {
                if (std::find(seq_unq.begin(), seq_unq.end(), seq_id[i][k]) == seq_unq.end()) {
                    seq_unq.push_back(seq_id[i][k]);
                }
            }
        }
        std::sort(seq_unq.begin(), seq_unq.end());
        for (size_t k = 0; k < seq_unq.size(); ++k) {
            seq_idx[seq_unq[k]] = k;
        }
        ub.n_tokens     = n;
        ub.n_seq_tokens = n;
        ub.n_seqs       = 1;
        ub.n_seqs_unq   = seq_unq.size();
        ub.n_pos        = n_pos;
        ub.token        = token.data();
        ub.pos          = pos.data();
        ub.n_seq_id     = n_seq_id.data();
        ub.seq_id       = seq_id.data();
        ub.seq_id_unq   = seq_unq.data();
        ub.seq_idx      = seq_idx.data();
        ub.output       = output.data();
    }
};

// the K/V row lists and the causal KQ mask of decode ubatches (one sequence, runs of several, interleaved, a token of two sequences,
// with M-RoPE: tokens at one position with different 2D positions) against their definition, on random cells with holes and shared cells
static void test_attn_mask_rows(uint32_t n_pos) {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);

    const int n_seq = 4;

    std::mt19937 rng(4321 + n_pos);

    llama_kv_cache kv(*model, true, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, 1024, n_seq, 0, LLAMA_SWA_TYPE_NONE,
            nullptr, nullptr, nullptr, nullptr);

    auto add = [&](const std::vector<std::array<int, 5>> & toks) {
        test_ubatch u(toks, n_pos);
        const auto sinfo = kv.find_slot(u.ub, false);
        if (!sinfo.empty()) {
            kv.apply_ubatch(sinfo, u.ub);
        }
        return !sinfo.empty();
    };

    auto next = [&](int s) { return std::max(kv.seq_pos_max(s) + 1, 0); };

    // a text token has y = x = pos; a block of an image has one position and a grid of 2D positions, in a random order
    auto text  = [&](int s, int s2, llama_pos p) { return std::array<int, 5>{ s, s2, p, p, p }; };
    auto image = [&](std::vector<std::array<int, 5>> & t, int s, llama_pos p, int n) {
        std::vector<int> k(n);
        std::iota(k.begin(), k.end(), 0);
        std::shuffle(k.begin(), k.end(), rng);
        for (int i : k) {
            t.push_back({ s, -1, p, p + i/3, p + i%3 });
        }
    };

    int n_checked = 0;

    for (int step = 0; step < 400; ++step) {
        const int op = rng() % 10;
        if (op < 3) {
            const int s = rng() % n_seq;
            const int n = 1 + rng() % 150;
            std::vector<std::array<int, 5>> t;
            if (n_pos == 4 && rng() % 3 == 0) {
                image(t, s, next(s), 1 + n % 9);
            } else {
                for (int i = 0; i < n; ++i) {
                    t.push_back(text(s, -1, next(s) + i));
                }
            }
            add(t);
        } else if (op < 5) {
            kv.seq_rm(rng() % 5 - 1, rng() % 300, rng() % 2 ? -1 : (llama_pos) (300 + rng() % 100));
        } else if (op < 6) {
            const int a = rng() % n_seq;
            const int b = rng() % n_seq;
            if (a != b) {
                kv.seq_rm(b, -1, -1);
                kv.seq_cp(a, b, -1, -1);
            }
        } else {
            std::vector<int> ss = { (int) (rng() % n_seq) };
            const int kind = rng() % (n_pos == 4 ? 5 : 4);
            if (kind > 0 && kind < 4) {
                for (int s = 0; s < n_seq; ++s) {
                    if (s != ss[0] && rng() % 2) {
                        ss.push_back(s);
                    }
                }
            }
            const int n = 1 + rng() % 5;
            std::vector<std::array<int, 5>> t;
            if (kind == 4) {
                image(t, ss[0], next(ss[0]), 2 + rng() % 6);
            } else if (kind == 3 && ss.size() > 1) {
                t.push_back(text(ss[0], ss[1], std::max(next(ss[0]), next(ss[1]))));
            } else if (kind == 2) {
                for (int i = 0; i < n; ++i) {
                    for (int s : ss) {
                        t.push_back(text(s, -1, next(s) + i));
                    }
                }
            } else {
                for (int s : ss) {
                    for (int i = 0; i < n; ++i) {
                        t.push_back(text(s, -1, next(s) + i));
                    }
                }
            }
            if (!add(t)) {
                continue;
            }

            test_ubatch u(t, n_pos);
            const llama_ubatch & ub = u.ub;

            const auto & cells = kv.get_cells(0);

            const uint32_t n_kv     = kv.get_n_kv_rows(ub);
            const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ub);
            const uint32_t n_tps    = ub.n_tokens/n_slices;

            for (bool block_uniform : { false, true }) {
                ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr ctx(ggml_init(ip));

                llm_attn_mask m;
                m.rows = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_kv, n_slices);
                m.raw  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, n_kv, n_tps, 1, n_slices);
                m.n_kv = n_kv;
                m.block_uniform = block_uniform;

                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
                ggml_backend_buffer_clear(buf.get(), 0x7e);

                kv.set_input_attn_mask(m, &ub, true);

                const int32_t     * rows = (const int32_t *) m.rows->data;
                const ggml_fp16_t * mask = (const ggml_fp16_t *) m.raw->data;

                for (uint32_t s = 0; s < n_slices; ++s) {
                    std::vector<llama_seq_id> seqs = { ub.seq_id[s*n_tps][0] };
                    if (n_slices == 1) {
                        seqs.assign(ub.seq_id_unq, ub.seq_id_unq + ub.n_seqs_unq);
                    }

                    uint32_t c = 0;
                    for (uint32_t j = 0; j < cells.size(); ++j) {
                        bool in = false;
                        for (llama_seq_id x : seqs) {
                            in |= !cells.is_empty(j) && cells.seq_has(j, x);
                        }
                        if (in) {
                            GGML_ASSERT(c < n_kv && rows[s*n_kv + c] == (int32_t) j);
                            c++;
                        }
                    }
                    for (; c < n_kv; ++c) {
                        GGML_ASSERT(rows[s*n_kv + c] == -1);
                    }

                    for (uint32_t i = s*n_tps; i < (s + 1)*n_tps; ++i) {
                        const llama_seq_id x = ub.seq_id[i][0];

                        uint32_t iq = i;
                        if (block_uniform) {
                            for (iq = 0; ub.seq_id[iq][0] != x; ++iq) {
                            }
                        }

                        const llama_pos p1 = ub.pos[iq];

                        for (c = 0; c < n_kv; ++c) {
                            const int32_t j = rows[s*n_kv + c];

                            bool keep = j >= 0 && cells.seq_has(j, x) && cells.pos_get(j) <= p1;
                            if (keep && n_pos == 4 && cells.pos_get(j) == p1) {
                                keep = !cells.ext_get(j).is_2d_gt(ub.pos[iq + ub.n_tokens*2], ub.pos[iq + ub.n_tokens]);
                            }

                            GGML_ASSERT(ggml_fp16_to_fp32(mask[i*n_kv + c]) == (keep ? 0.0f : -INFINITY));
                        }
                    }
                }

                n_checked++;
            }

            if (rng() % 2) {
                for (int s : ss) {
                    kv.seq_rm(s, t[0][2], -1);
                }
            }
        }
    }

    GGML_ASSERT(n_checked > 300);
}

// the cells of a stream and the search head of a cache, as far as a caller sees them
struct test_kv_view {
    std::vector<llama_kv_cells> cells; // per stream, by the sequence that maps to it
    std::vector<std::string>    probe; // the cells that one more token of each sequence would take

    test_kv_view(const llama_kv_cache & kv, int n_seq) {
        for (int s = 0; s < n_seq; ++s) {
            cells.push_back(kv.get_cells(s));
            test_ubatch u({ { s, -1, kv.seq_pos_max(s) + 1, kv.seq_pos_max(s) + 1, kv.seq_pos_max(s) + 1 } }, 1);
            const auto sinfo = kv.find_slot(u.ub, false);
            probe.push_back(sinfo.empty() ? std::string("none") : std::to_string(sinfo.idxs[0][0]));
        }
    }

    // "same", or what differs
    std::string diff(const test_kv_view & o) const {
        std::string res;
        for (size_t s = 0; s < cells.size(); ++s) {
            const llama_kv_cells & a = cells[s];
            const llama_kv_cells & b = o.cells[s];
            bool same = a.size() == b.size() && a.get_used() == b.get_used();
            for (uint32_t i = 0; same && i < a.size(); ++i) {
                same = a.is_empty(i) == b.is_empty(i) && (a.is_empty(i) || (a.pos_get(i) == b.pos_get(i) && a.seq_get_all(i) == b.seq_get_all(i)));
            }
            for (size_t q = 0; same && q < cells.size(); ++q) {
                same = a.seq_pos_get((llama_seq_id) q) == b.seq_pos_get((llama_seq_id) q);
            }
            if (!same) {
                res += (res.empty() ? "" : ", ") + std::string("cells of sequence ") + std::to_string(s);
            }
            if (probe[s] != o.probe[s]) {
                res += (res.empty() ? "" : ", ") + std::string("the next cell of sequence ") + std::to_string(s) + " " + probe[s] + " -> " + o.probe[s];
            }
        }
        return res.empty() ? "same" : res;
    }
};

static int test_n_checks = 0;
static int test_n_failed = 0;

static void test_check(const char * name, bool ok, const std::string & what) {
    printf("%s: test-kv-cache, %s: %s\n", ok ? "OK  " : "FAIL", name, what.c_str());
    test_n_checks++;
    test_n_failed += !ok;
}

// prepare() places the ubatches of a call only to find their slots and then puts every stream back: its cells and its search
// head. In a cache with a stream per sequence a ubatch of sequence 1 alone is local stream 0 of its slot but physical stream 1
static void test_prepare_cursor() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);

    llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, false, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

    auto toks = [](llama_seq_id s, llama_pos p0, int n) {
        std::vector<std::array<int, 5>> t;
        for (int i = 0; i < n; ++i) {
            t.push_back({ s, -1, p0 + i, p0 + i, p0 + i });
        }
        return t;
    };
    auto add = [&](llama_seq_id s, llama_pos p0, int n) {
        test_ubatch u(toks(s, p0, n), 1);
        const auto sinfo = kv.find_slot(u.ub, false);
        GGML_ASSERT(!sinfo.empty());
        kv.apply_ubatch(sinfo, u.ub);
    };

    // stream 1: sequence 1 at 0..7, then 4.. removed (head 4); stream 0: sequence 0 at 0..4 (head 5). The slot of the prepare below
    // moves the head of stream 1 to 6: the old head of the wrong stream would show as 5
    add(1, 0, 8);
    GGML_ASSERT(kv.seq_rm(1, 4, -1));
    add(0, 0, 5);

    const test_kv_view before(kv, 2);
    {
        test_ubatch u(toks(1, 4, 2), 1);
        GGML_ASSERT(kv.prepare({ u.ub }).size() == 1);
    }
    const test_kv_view after(kv, 2);
    test_check("prepare-cursor", after.diff(before) == "same", "the next cells of sequences 0 and 1: " + before.probe[0] + " and " +
        before.probe[1] + " before a prepare of sequence 1 alone in a cache with a stream per sequence, after it: " + before.diff(after));
}

#ifndef _WIN32
// fn() in a child process: its result, or "aborted: <the abort message or the signal>", or "exit <code>"
static std::string test_child(const std::function<std::string()> & fn) {
    int fds[2];
    GGML_ASSERT(pipe(fds) == 0);
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        // an abort message goes to the parent, without a backtrace
        setenv("GGML_NO_BACKTRACE", "1", 1);
        dup2(fds[1], STDERR_FILENO);
        const std::string res = "result " + fn() + "\n";
        const ssize_t w = write(fds[1], res.data(), res.size());
        _exit(w == (ssize_t) res.size() ? 0 : 1);
    }
    close(fds[1]);
    std::string out;
    char buf[1024];
    for (;;) {
        const ssize_t n = read(fds[0], buf, sizeof(buf));
        if (n > 0) {
            out.append(buf, (size_t) n);
        } else if (n == 0 || errno != EINTR) {
            break;
        }
    }
    close(fds[0]);
    int status = 0;
    GGML_ASSERT(waitpid(pid, &status, 0) == pid);
    const size_t r = out.find("result ");
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0 && r != std::string::npos) {
        return out.substr(r + 7, out.find('\n', r) - r - 7);
    }
    if (WIFSIGNALED(status)) {
        const char * msg = "the KV cells cannot be restored";
        return std::string("aborted: ") + (out.find(msg) != std::string::npos ? std::string(msg) : "signal " + std::to_string(WTERMSIG(status)));
    }
    return "exit " + std::to_string(WEXITSTATUS(status));
}

// prepare() of ubs on kv in a child process whose k-th allocation fails: "done" (fewer than k allocations), "threw <the cells after
// it vs before>", "no exception", or "aborted: <the abort message or the signal>"
static std::string test_prepare_child(llama_kv_cache & kv, const std::vector<llama_ubatch> & ubs, int n_seq, int64_t k) {
    return test_child([&]() {
        const test_kv_view before(kv, n_seq);
        bool threw = false;
        test_alloc = { k, 0 };
        try {
            kv.prepare(ubs);
        } catch (...) {
            threw = true;
        }
        const int64_t n = test_alloc.n;
        test_alloc = {};
        return n < k ? std::string("done") : threw ? "threw " + test_kv_view(kv, n_seq).diff(before) : std::string("no exception");
    });
}
#endif

// An SWA cache (window 4, 8 cells per stream) where sequence s holds the positions 3, 1, 2 in cells 0, 1, 2 and 4..8 in cells 3..7.
// A token of s at 9 takes the masked cell 0 (position 3), and apply_ubatch() then purges the positions of s below it: cells 1 and 2,
// outside the slot. A prepare() of s at 9 and 10 must put every cell back, also when one of its allocations fails (each in turn, in a
// child process; an allocation that fails while the cells go back aborts, the stated limit)
static void test_prepare_swa(bool unified) {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);

    const llama_seq_id s   = unified ? 0 : 1;
    const std::string  cfg = unified ? "unified" : "split";

    auto toks = [](llama_seq_id seq, llama_pos p0, int n) {
        std::vector<std::array<int, 5>> t;
        for (int i = 0; i < n; ++i) {
            t.push_back({ seq, -1, p0 + i, p0 + i, p0 + i });
        }
        return t;
    };
    auto make = [&]() {
        auto kv = std::make_unique<llama_kv_cache>(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, unified, 8, 2, 4, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        auto add = [&](llama_pos p0, int n) {
            test_ubatch u(toks(s, p0, n), 1);
            const auto sinfo = kv->find_slot(u.ub, false);
            GGML_ASSERT(!sinfo.empty());
            kv->apply_ubatch(sinfo, u.ub);
        };
        add(0, 1);
        add(1, 2);
        GGML_ASSERT(kv->seq_rm(s, 0, 1));
        add(3, 1);
        add(4, 5);
        const llama_kv_cells & c = kv->get_cells(s);
        const llama_pos want[8] = { 3, 1, 2, 4, 5, 6, 7, 8 };
        for (uint32_t i = 0; i < 8; ++i) {
            GGML_ASSERT(c.pos_get(i) == want[i] && c.seq_has(i, s) && c.seq_count(i) == 1);
        }
        return kv;
    };

    // what a placement of s at 9 does
    std::string place;
    {
        auto kv = make();
        test_ubatch u(toks(s, 9, 1), 1);
        const auto sinfo = kv->find_slot(u.ub, false);
        GGML_ASSERT(!sinfo.empty());
        const llama_kv_cells c0 = kv->get_cells(s);
        kv->apply_ubatch(sinfo, u.ub);
        const llama_kv_cells & c1 = kv->get_cells(s);
        place = "a placement of sequence " + std::to_string(s) + " at 9 takes cell " + std::to_string(sinfo.idxs[0][0]) + " and empties cells";
        for (uint32_t i = 0; i < c1.size(); ++i) {
            if (!c0.is_empty(i) && c1.is_empty(i)) {
                place += " " + std::to_string(i);
            }
        }
    }

    std::vector<test_ubatch> us;
    us.reserve(2);
    us.emplace_back(toks(s, 9, 1), 1);
    us.emplace_back(toks(s, 10, 1), 1);
    const std::vector<llama_ubatch> ubs = { us[0].ub, us[1].ub };

    {
        auto kv = make();
        const test_kv_view before(*kv, 2);
        GGML_ASSERT(kv->prepare(ubs).size() == 2);
        const test_kv_view after(*kv, 2);
        test_check(("prepare-swa-" + cfg).c_str(), after.diff(before) == "same", place + "; a prepare of it at 9 and 10 leaves the cells: " +
            before.diff(after));
    }

#ifndef _WIN32
    {
        auto kv = make();
        int64_t n_threw = 0;
        int64_t n_abort = 0;
        int64_t k       = 1;
        std::string bad;
        for (; k < 100000; ++k) {
            const std::string r = test_prepare_child(*kv, ubs, 2, k);
            if (r == "done") {
                break;
            }
            if (r == "threw same") {
                n_threw++;
            } else if (r == "aborted: the KV cells cannot be restored") {
                n_abort++;
            } else {
                bad = "at allocation " + std::to_string(k) + ": " + r;
                break;
            }
        }
        const std::string head = "a failed allocation at each allocation of that prepare (in child processes): ";
        test_check(("prepare-swa-throw-" + cfg).c_str(), bad.empty() && n_threw > 0, head + (!bad.empty() ? bad :
            std::to_string(k - 1) + " allocations, " + std::to_string(n_threw) + " threw and left the cells as they were, " +
            std::to_string(n_abort) + " aborted while the cells went back"));
    }
#endif
}

// the state of a cache in host memory: a write copies the bytes of a tensor at once, a read writes them into the tensor at once (as a
// state file does; the context readers of a buffer apply the tensor writes after the whole state and drop them on a failure)
struct test_io_write : llama_io_write_i {
    std::vector<uint8_t> buf;

    void write(const void * src, size_t size) override {
        buf.insert(buf.end(), (const uint8_t *) src, (const uint8_t *) src + size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t at = buf.size();
        buf.resize(at + size);
        ggml_backend_tensor_get(tensor, buf.data() + at, offset, size);
    }

    size_t n_bytes() override {
        return buf.size();
    }
};

struct test_io_read : llama_io_read_i {
    const std::vector<uint8_t> & buf;
    size_t pos = 0;

    explicit test_io_read(const std::vector<uint8_t> & buf) : buf(buf) {}

    void read(void * dst, size_t size) override {
        if (size > buf.size() - pos) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, buf.data() + pos, size);
        pos += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf.size() - pos) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ggml_backend_tensor_set(tensor, buf.data() + pos, offset, size);
        pos += size;
    }

    size_t n_bytes() override {
        return pos;
    }
};

// a sequence restore into a unified SWA cache (8 cells, window 4) whose slot takes a cell of another sequence outside its window
// and removes a lower position of it, then the memory refuses the state: sequence 0 at 2, 1, 3..6 in cells 0..5, cells 6 and 7 free,
// the search head at 6; a state of sequence 1 (3 cells, its K rows other bytes than those of the cache) placed in 6, 7 and 0 removes
// position 1 of sequence 0 from cell 1. Refused after the restore (the memory removes 1 and calls state_read_undo) or inside it (a
// state that ends inside the rows): the cells, every row (the whole state of the cache) and the next cell of each sequence (the
// search head) are as before, also when an allocation of the restore fails. Control: the restore accepted takes cells 0 and 1 from
// sequence 0
static void test_import_swa() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);

    auto toks = [](llama_seq_id seq, llama_pos p0, int n) {
        std::vector<std::array<int, 5>> t;
        for (int i = 0; i < n; ++i) {
            t.push_back({ seq, -1, p0 + i, p0 + i, p0 + i });
        }
        return t;
    };
    auto make = [&](llama_seq_id s, const std::vector<std::array<int, 2>> & adds, uint8_t fill) {
        auto kv = std::make_unique<llama_kv_cache>(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 8, 2, 4, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        for (const auto & a : adds) {
            if (a[1] < 0) {
                GGML_ASSERT(kv->seq_rm(s, 0, -a[1]));
                continue;
            }
            test_ubatch u(toks(s, a[0], a[1]), 1);
            const auto sinfo = kv->find_slot(u.ub, false);
            GGML_ASSERT(!sinfo.empty());
            kv->apply_ubatch(sinfo, u.ub);
        }
        ggml_tensor * k = kv->get_k_storage(0);
        std::vector<uint8_t> rows(ggml_nbytes(k));
        for (size_t i = 0; i < rows.size(); ++i) {
            rows[i] = (uint8_t) (fill + i);
        }
        ggml_backend_tensor_set(k, rows.data(), 0, rows.size());
        return kv;
    };
    // sequence 0: 0, 1 in cells 0, 1; 0 removed (the head goes to 0); 2 in cell 0; 3..6 in cells 2..5
    auto target = [&]() {
        auto kv = make(0, { { 0, 2 }, { 0, -1 }, { 2, 1 }, { 3, 4 } }, 0x10);
        const llama_kv_cells & c = kv->get_cells(0);
        const llama_pos want[8] = { 2, 1, 3, 4, 5, 6, -1, -1 };
        for (uint32_t i = 0; i < 8; ++i) {
            GGML_ASSERT(c.pos_get(i) == want[i] && (want[i] < 0 || c.seq_has(i, 0)));
        }
        return kv;
    };
    auto whole = [](const llama_kv_cache & kv) {
        test_io_write io;
        kv.state_write(io, -1);
        return io.buf;
    };

    std::vector<uint8_t> st;
    {
        auto src = make(1, { { 0, 3 } }, 0x80);
        test_io_write io;
        src->state_write(io, 1);
        st = io.buf;
    }

    {
        auto kv = target();
        const test_kv_view before(*kv, 2);
        test_io_read io(st);
        kv->state_read(io, 1);
        const llama_kv_cells & c = kv->get_cells(0);
        const bool taken = !c.seq_has(0, 0) && !c.seq_has(1, 0) && c.seq_has(0, 1) && kv->seq_pos_min(0) == 3;
        test_check("import-swa-control", taken && io.n_bytes() == st.size(), std::string("control: a state of sequence 1 (3 cells) accepted takes ") +
            "cells 0 and 1 of sequence 0 (positions 2 and 1): " + (taken ? "yes" : "no") + ", after it " + before.diff(test_kv_view(*kv, 2)));
    }
    {
        auto kv = target();
        const test_kv_view         before(*kv, 2);
        const std::vector<uint8_t> rows = whole(*kv);
        test_io_read io(st);
        kv->state_read_sinfo(io, 1, 0, nullptr, nullptr);
        GGML_ASSERT(kv->seq_rm(1, -1, -1));
        kv->state_read_undo();
        const test_kv_view after(*kv, 2);
        const bool same = whole(*kv) == rows;
        test_check("import-swa-undo", after.diff(before) == "same" && same, "the same state refused after the restore (1 removed, then "
            "state_read_undo): cells and next cells " + before.diff(after) + ", rows " + (same ? "same" : "differ"));
    }
    {
        auto kv = target();
        const test_kv_view         before(*kv, 2);
        const std::vector<uint8_t> rows = whole(*kv);
        const std::vector<uint8_t> cut(st.begin(), st.end() - 1);
        test_io_read io(cut);
        std::string err = "no exception";
        try {
            kv->state_read(io, 1);
        } catch (const std::exception & e) {
            err = e.what();
        }
        const test_kv_view after(*kv, 2);
        const bool same = whole(*kv) == rows;
        test_check("import-swa-cut", err == "failed to restore kv cache" && after.diff(before) == "same" && same, "the state cut inside its rows: " +
            err + ", cells and next cells " + before.diff(after) + ", rows " + (same ? "same" : "differ"));
    }
#ifndef _WIN32
    // the same restore with a failed allocation at each of its allocations in turn (in child processes), also the ones that keep the
    // slot for state_read_undo() before it is placed: every refused restore leaves the cells, the next cells and every row as before
    {
        auto kv = target();
        int64_t n_threw = 0;
        int64_t k       = 1;
        std::string bad;
        for (; k < 100000; ++k) {
            const std::string r = test_child([&]() {
                const test_kv_view         before(*kv, 2);
                const std::vector<uint8_t> rows = whole(*kv);
                test_io_read io(st);
                bool threw = false;
                test_alloc = { k, 0 };
                try {
                    kv->state_read(io, 1);
                } catch (...) {
                    threw = true;
                }
                const int64_t n = test_alloc.n;
                test_alloc = {};
                if (n < k) {
                    return std::string("done");
                }
                if (!threw) {
                    return std::string("no exception");
                }
                return "threw, cells and next cells " + before.diff(test_kv_view(*kv, 2)) + ", rows " + (whole(*kv) == rows ? "same" : "differ");
            });
            if (r == "done") {
                break;
            }
            if (r == "threw, cells and next cells same, rows same") {
                n_threw++;
            } else {
                bad = "at allocation " + std::to_string(k) + ": " + r;
                break;
            }
        }
        test_check("import-swa-throw", bad.empty() && n_threw > 0, "a failed allocation at each allocation of that restore (in child processes): " +
            (!bad.empty() ? bad : std::to_string(k - 1) + " allocations, each threw and left the cells, the next cells and every row as they were"));
    }
#endif
}

// Randomized equivalence test: seq_pos_tok_le_sorted() must match seq_pos_tok_le() identically
// across empty sequences, holes, duplicate (M-RoPE) positions, p < 0, and large gaps (> 64).
static void test_seq_pos_tok_le_sorted() {
    std::mt19937 rng(0x5017ed42u);
    for (int trial = 0; trial < 200; ++trial) {
        llama_kv_cells cells;
        cells.resize(256);
        const llama_seq_id s = trial % 4;

        // Populate cells with a mix of empty trial (trial == 0), duplicate positions, and holes
        if (trial > 0) {
            const int n_ins = 1 + (int) (rng() % 180);
            for (int c = 0; c < n_ins; ++c) {
                llama_pos p = (llama_pos) (rng() % 400);
                if (rng() % 4 == 0 && c > 0) {
                    // Force duplicate positions (M-RoPE style)
                    p = (llama_pos) ((c / 3) * 5);
                }
                const llama_token tok = (llama_token) (1000 + c * 7 + (trial % 13));
                cells.pos_set((uint32_t) c, p);
                cells.seq_add((uint32_t) c, s);
                cells.ext_set((uint32_t) c, { 0, 0, tok });
            }
            // Also inject some deletions to create holes
            if (rng() % 2 == 0) {
                const llama_pos p0 = (llama_pos) (rng() % 200);
                const llama_pos p1 = p0 + 1 + (llama_pos) (rng() % 120);
                for (uint32_t c = 0; c < cells.size(); ++c) {
                    if (!cells.is_empty(c) && cells.seq_has(c, s) && cells.pos_get(c) >= p0 && cells.pos_get(c) < p1) {
                        cells.rm(c);
                    }
                }
            }
        }

        const uint32_t n_tokens = 1 + (uint32_t) (rng() % 96);
        const uint32_t n_prev   = 1 + (uint32_t) (rng() % 5);
        std::vector<llama_pos> pos_arr(n_tokens);
        llama_pos cur = (llama_pos) (rng() % 5); // starts near 0 so pos - d hits p < 0
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const int step_kind = rng() % 10;
            if (step_kind == 0) {
                // duplicate query position
            } else if (step_kind < 7) {
                cur += 1 + (llama_pos) (rng() % 3);
            } else {
                // large jump > 64 to exercise the upper_bound re-seed branch
                cur += 65 + (llama_pos) (rng() % 90);
            }
            pos_arr[i] = cur;
        }

        std::vector<llama_token> got((size_t) n_tokens * n_prev, LLAMA_TOKEN_NULL);
        cells.seq_pos_tok_le_sorted(s, pos_arr.data(), n_tokens, n_prev, got.data());

        for (uint32_t i = 0; i < n_tokens; ++i) {
            for (uint32_t j = 0; j < n_prev; ++j) {
                const llama_pos p = pos_arr[i] - (llama_pos) (n_prev - j);
                const llama_token want = p < 0 ? LLAMA_TOKEN_NULL : cells.seq_pos_tok_le(s, p);
                GGML_ASSERT(got[(size_t) i * n_prev + j] == want);
            }
        }
    }
}

// the tokens p0 .. p0 + n - 1 of sequence s
static std::vector<std::array<int, 5>> seq_tokens(llama_seq_id s, llama_pos p0, int n) {
    std::vector<std::array<int, 5>> t;
    for (int i = 0; i < n; ++i) {
        t.push_back({ s, -1, p0 + i, p0 + i, p0 + i });
    }
    return t;
}

// write them into one cache of a memory
static void put_tokens(llama_kv_cache * kv, llama_seq_id s, llama_pos p0, int n) {
    test_ubatch u(seq_tokens(s, p0, n), 1);
    const auto sinfo = kv->find_slot(u.ub, false);
    GGML_ASSERT(!sinfo.empty());
    kv->apply_ubatch(sinfo, u.ub);
}

static void put_tokens(llama_memory_recurrent * rs, llama_seq_id s, llama_pos p0, int n) {
    test_ubatch u(seq_tokens(s, p0, n), 1);
    u.ub.b_equal_seqs = 1;
    GGML_ASSERT(rs->find_slot(u.ub));
}

static void test_paired_slot() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);
    constexpr int piece = 1024;
    constexpr int slots = 4;
    llama_kv_cache kv(*model, true, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, 4*piece, slots, 0,
            LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
    auto compare = [&](llama_seq_id seq, const char * label, uint32_t tail = 1024) {
        const test_kv_view before(kv, slots);
        const llama_pos start = kv.seq_pos_max(seq) + 1;
        test_ubatch first(seq_tokens(seq, start, piece), 1);
        test_ubatch next(seq_tokens(seq, start + piece, tail), 1);
        const auto pair = kv.find_paired_slot(seq, piece, tail);
        const auto ref = kv.prepare({ first.ub, next.ub });
        test_check("paired-slot", !pair.empty() && pair.size() == piece + tail && ref.size() == 2 &&
                std::equal(ref[0].idxs[0].begin(), ref[0].idxs[0].end(), pair.idxs[0].begin()) &&
                std::equal(ref[1].idxs[0].begin(), ref[1].idxs[0].end(), pair.idxs[0].begin() + piece) &&
                before.diff(test_kv_view(kv, slots)) == "same", label);
    };
    put_tokens(&kv, 0, 0, 300);
    put_tokens(&kv, 3, 0, 33);
    compare(3, "nonzero owner after a live neighbor");
    put_tokens(&kv, 1, 0, 512);
    GGML_ASSERT(kv.seq_rm(0, 0, -1));
    compare(3, "fill holes across other live sequences");
    put_tokens(&kv, 2, 0, 2*piece);
    test_check("paired-slot", kv.find_paired_slot(3, piece).empty(), "no room for a pair");

    // A high search head can restart at zero for one piece but not for two.
    kv.clear(false);
    test_ubatch at_end(seq_tokens(1, 0, 1), 1);
    auto slot = kv.find_slot(at_end.ub, false);
    slot.idxs[0][0] = 3*piece;
    kv.apply_ubatch(slot, at_end.ub);
    test_check("paired-slot", kv.find_paired_slot(3, piece).empty(), "keep the original placement when the searches start differently");
    for (uint32_t tail : { 256u, 511u, 512u, 769u, 1023u }) {
        kv.clear(false);
        compare(0, "empty cache, unequal pieces", tail);
        slot.idxs[0][0] = 2*tail;
        kv.apply_ubatch(slot, at_end.ub);
        compare(3, "last head before a short second search restarts", tail);
        kv.clear(false);
        slot.idxs[0][0] = 2*tail + 1;
        kv.apply_ubatch(slot, at_end.ub);
        test_check("paired-slot", kv.find_paired_slot(3, piece, tail).empty(), "restart only on the short piece");
    }
    test_check("paired-slot", kv.find_paired_slot(3, piece, 0).empty() && kv.find_paired_slot(3, piece, piece + 1).empty(), "invalid tail");

    kv.clear(false);
    const auto & cells = kv.get_cells(3);
    test_check("paired-slot", llama_sched_short_prefix(cells, 3, 0), "empty prefix");
    put_tokens(&kv, 3, 0, 512);
    compare(3, "shallow prefix at the pool budget", 512);
    test_check("paired-slot", llama_sched_short_prefix(cells, 3, 512), "exclusive prefix");
    auto hole = cells;
    hole.pos_add(256, 1);
    test_check("paired-slot", !llama_sched_short_prefix(hole, 3, 512), "duplicate position hides a gap");
    kv.seq_cp(3, 1, 256, 257);
    test_check("paired-slot", cells.get_used() == 512 && cells.seq_count(256) == 2 && !llama_sched_short_prefix(cells, 3, 512), "shared interior cell");
    GGML_ASSERT(kv.seq_rm(1, 0, -1));
    put_tokens(&kv, 1, 0, 1);
    test_check("paired-slot", !llama_sched_short_prefix(cells, 3, 512), "occupied neighbor");
}

// llama_memory_seq_ends_at() of each memory of more than one cache: true only if each cache that holds positions ends at pos_end
// sequence 1 is checked, sequence 0 holds 0..2 in each cache
static void test_seq_ends_at() {
    using put_fn = std::function<void(llama_seq_id, llama_pos, int)>;

    struct mem_parts {
        std::unique_ptr<llama_memory_i> mem;
        std::vector<std::pair<std::string, put_fn>> parts;
    };

    // two layers, the second one SWA, an indexer of head size 4, no recurrent and no compressed layer: the caches keep only cells
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 2);
    model->hparams.n_swa              = 4;
    model->hparams.swa_type           = LLAMA_SWA_TYPE_STANDARD;
    model->hparams.is_swa_impl[1]     = 1;
    model->hparams.n_embd_head_k_swa  = 4;
    model->hparams.n_embd_head_v_swa  = 4;
    model->hparams.indexer_head_size  = 4;

    const llama_model & m = *model;

    const uint32_t kv_size  = 256;
    const uint32_t n_seq    = 2;
    const uint32_t n_ubatch = 16;
    const ggml_type t16     = GGML_TYPE_F16;
    const ggml_type t32     = GGML_TYPE_F32;

    const auto kv = [](llama_kv_cache * c) { return put_fn([c](llama_seq_id s, llama_pos p0, int n) { put_tokens(c, s, p0, n); }); };
    const auto rs = [](llama_memory_recurrent * c) { return put_fn([c](llama_seq_id s, llama_pos p0, int n) { put_tokens(c, s, p0, n); }); };

    const std::vector<std::pair<std::string, std::function<mem_parts()>>> types = {
        { "hybrid", [&]() {
            auto * mem = new llama_memory_hybrid(m, false, t16, t16, false, kv_size, 0, LLAMA_SWA_TYPE_NONE, t32, t32, n_seq, n_seq, 0, false, false, true);
            return mem_parts{ std::unique_ptr<llama_memory_i>(mem), { { "attn", kv(mem->get_mem_attn()) }, { "recr", rs(mem->get_mem_recr()) } } };
        } },
        { "hybrid_iswa", [&]() {
            auto * mem = new llama_memory_hybrid_iswa(m, false, t16, t16, false, false, kv_size, n_ubatch, t32, t32, n_seq, n_seq, 0, false, true);
            return mem_parts{ std::unique_ptr<llama_memory_i>(mem), { { "base", kv(mem->get_mem_attn()->get_base()) },
                { "swa", kv(mem->get_mem_attn()->get_swa()) }, { "recr", rs(mem->get_mem_recr()) } } };
        } },
        { "hybrid_idx", [&]() {
            auto * mem = new llama_memory_hybrid_idx(m, false, t16, t16, false, kv_size, 0, LLAMA_SWA_TYPE_NONE, t32, t32, n_seq, n_seq, 0, false, false, true,
                    nullptr, nullptr, [](int32_t) { return true; });
            return mem_parts{ std::unique_ptr<llama_memory_i>(mem), { { "attn", kv(mem->get_mem_attn()) }, { "recr", rs(mem->get_mem_recr()) },
                { "idx", kv(mem->get_mem_idx()) } } };
        } },
        { "iswa", [&]() {
            auto * mem = new llama_kv_cache_iswa(m, false, t16, t16, false, false, false, true, kv_size, n_seq, n_ubatch, nullptr, nullptr, nullptr, nullptr);
            return mem_parts{ std::unique_ptr<llama_memory_i>(mem), { { "base", kv(mem->get_base()) }, { "swa", kv(mem->get_swa()) } } };
        } },
        { "dsa", [&]() {
            auto * mem = new llama_kv_cache_dsa(m, false, t16, t16, false, false, true, kv_size, n_seq, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr);
            return mem_parts{ std::unique_ptr<llama_memory_i>(mem), { { "mla", kv(mem->get_mla()) }, { "lid", kv(mem->get_lid()) } } };
        } },
        { "dsa_iswa", [&]() {
            auto * mem = new llama_kv_cache_dsa_iswa(m, false, t16, t16, false, false, false, true, kv_size, n_seq, n_ubatch, nullptr, nullptr, nullptr);
            return mem_parts{ std::unique_ptr<llama_memory_i>(mem), { { "mla", kv(mem->get_dsa()->get_mla()) }, { "lid", kv(mem->get_dsa()->get_lid()) },
                { "swa", kv(mem->get_swa()) } } };
        } },
        { "msa", [&]() {
            auto * mem = new llama_kv_cache_msa(m, false, t16, t16, false, false, true, kv_size, n_seq, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr);
            return mem_parts{ std::unique_ptr<llama_memory_i>(mem), { { "base", kv(mem->get_base()) }, { "idx", kv(mem->get_idx()) } } };
        } },
        { "dsv4", [&]() {
            // the raw cache keeps a KV stream per sequence; the compressed caches hold no positions
            auto * mem = new llama_kv_cache_dsv4(m, false, t16, t16, false, false, false, true, kv_size, n_seq, n_ubatch, 0, nullptr, nullptr);
            return mem_parts{ std::unique_ptr<llama_memory_i>(mem), { { "raw.base", kv(mem->get_raw()->get_base()) },
                { "raw.swa", kv(mem->get_raw()->get_swa()) } } };
        } },
    };

    const llama_seq_id s = 1;

    int n_check = 0;
    int n_fail  = 0;

    // a state: the end of sequence s in each cache (-1: no tokens); sequence 0 holds 0..2 in each cache
    const auto run = [&](const std::string & type, const std::function<mem_parts()> & make, const std::string & state,
            const std::vector<llama_pos> & ends, const std::vector<std::pair<llama_pos, bool>> & want) {
        mem_parts mp = make();
        GGML_ASSERT(mp.parts.size() == ends.size());
        for (size_t i = 0; i < ends.size(); ++i) {
            mp.parts[i].second(0, 0, 3);
            if (ends[i] >= 0) {
                mp.parts[i].second(s, 0, ends[i] + 1);
            }
        }
        for (const auto & [pos_end, exp] : want) {
            const bool got = llama_memory_seq_ends_at(mp.mem.get(), s, pos_end);
            n_check++;
            if (got != exp) {
                n_fail++;
                printf("FAIL seq_ends_at %s %s: pos_end %d gives %d, expected %d\n", type.c_str(), state.c_str(), pos_end, got, exp);
            }
        }
        n_check++;
        if (!llama_memory_seq_ends_at(mp.mem.get(), 0, 2)) {
            n_fail++;
            printf("FAIL seq_ends_at %s %s: sequence 0 does not end at 2\n", type.c_str(), state.c_str());
        }
    };

    for (const auto & [type, make] : types) {
        std::vector<std::string> names;
        for (const auto & p : make().parts) {
            names.push_back(p.first);
        }
        const size_t n_part = names.size();

        run(type, make, "empty", std::vector<llama_pos>(n_part, -1), { { -1, true }, { 0, false } });
        run(type, make, "0..7 in each cache", std::vector<llama_pos>(n_part, 7), { { 7, true }, { 6, false }, { 8, false }, { -1, false } });

        for (size_t i = 0; i < n_part; ++i) {
            std::vector<llama_pos> ends(n_part, 7);
            ends[i] = 8;
            run(type, make, names[i] + " ends at 8, the other caches at 7", ends, { { 7, false }, { 8, false } });
            ends[i] = -1;
            run(type, make, names[i] + " empty, the other caches end at 7", ends, { { -1, false }, { 7, false } });
        }
    }

    printf("seq_ends_at: %d checks, %d failed\n", n_check, n_fail);
    fflush(stdout);
    GGML_ASSERT(n_fail == 0);
}

// llama_kqv_wmma_risk: only attention without flash attention and with an F16/BF16 V on an AMD WMMA device; each guard alone turns it off
static void test_kqv_wmma_risk() {
    for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        GGML_ASSERT( llama_kqv_wmma_risk(false, type_v, true,  true,  true));
        GGML_ASSERT(!llama_kqv_wmma_risk(true,  type_v, true,  true,  true));
        GGML_ASSERT(!llama_kqv_wmma_risk(false, type_v, false, true,  true));
        GGML_ASSERT(!llama_kqv_wmma_risk(false, type_v, true,  false, true));
        GGML_ASSERT(!llama_kqv_wmma_risk(false, type_v, true,  true,  false));
    }
    for (ggml_type type_v : { GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_F8_E4M3 }) {
        GGML_ASSERT(!llama_kqv_wmma_risk(false, type_v, true, true, true));
    }
}

// llama_qwen4_cfg_u: the configuration of a qwen4exp context that splits per sequence by default has no reason bit; each reason alone sets
// its bit, also at the bounds (2 KV streams, a k-pool of 5 cells, mixed or other K / V types)
static void test_qwen4_cfg_u() {
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        for (uint32_t kpool : { 0u, 1u, 4u }) {
            GGML_ASSERT(llama_qwen4_cfg_u(true, true, false, 1, t, t, kpool) == 0);
        }
    }
    GGML_ASSERT(llama_qwen4_cfg_u(false, true,  false, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4) == LLAMA_QWEN4_CFG_U_DEVICE);
    GGML_ASSERT(llama_qwen4_cfg_u(true,  false, false, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4) == LLAMA_QWEN4_CFG_U_NO_FA);
    GGML_ASSERT(llama_qwen4_cfg_u(true,  true,  true,  1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4) == LLAMA_QWEN4_CFG_U_EVAL_CB);
    GGML_ASSERT(llama_qwen4_cfg_u(true,  true,  false, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4) == LLAMA_QWEN4_CFG_U_N_STREAM);
    GGML_ASSERT(llama_qwen4_cfg_u(true,  true,  false, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 5) == LLAMA_QWEN4_CFG_U_KPOOL);
    for (auto [k, v] : std::vector<std::pair<ggml_type, ggml_type>>{ { GGML_TYPE_Q8_0, GGML_TYPE_F16 }, { GGML_TYPE_F16, GGML_TYPE_Q8_0 },
            { GGML_TYPE_BF16, GGML_TYPE_BF16 }, { GGML_TYPE_F32, GGML_TYPE_F32 }, { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 } }) {
        GGML_ASSERT(llama_qwen4_cfg_u(true, true, false, 1, k, v, 4) == LLAMA_QWEN4_CFG_U_KV_TYPE);
    }
    const uint32_t all = llama_qwen4_cfg_u(false, false, true, 4, GGML_TYPE_F32, GGML_TYPE_F16, 8);
    GGML_ASSERT(all == (LLAMA_QWEN4_CFG_U_DEVICE | LLAMA_QWEN4_CFG_U_NO_FA | LLAMA_QWEN4_CFG_U_EVAL_CB | LLAMA_QWEN4_CFG_U_N_STREAM |
                        LLAMA_QWEN4_CFG_U_KV_TYPE | LLAMA_QWEN4_CFG_U_KPOOL));
    GGML_ASSERT(llama_qwen4_cfg_u_str(0).empty());
    GGML_ASSERT(llama_qwen4_cfg_u_str(LLAMA_QWEN4_CFG_U_N_STREAM) == "more than one KV stream");
    GGML_ASSERT(llama_qwen4_cfg_u_str(all).find("a k-pool of more than 4 cells") != std::string::npos);
    GGML_ASSERT(llama_qwen4_cfg_u_str(LLAMA_QWEN4_CFG_U_BUILD) == "a build that does not include the gfx1103 specialization");
}

// the gfx1103 answer of the CUDA / HIP backend (gfx1103-id.h, host code): the exact arch name, wave32 and the specialized build; each
// logical device answers from ITS physical device (two logical devices on one physical device both answer for it)
static void test_gfx1103_answer() {
    const int CC = 0x1103 + 0x1000000, CC_OTHER = 0x1100 + 0x1000000;
    GGML_ASSERT(ggml_cuda_gfx1103_answer(true,  CC, CC, 32, "gfx1103") == 1);
    GGML_ASSERT(ggml_cuda_gfx1103_answer(true,  CC, CC, 32, "gfx1103:sramecc-:xnack-") == 1);
    GGML_ASSERT(ggml_cuda_gfx1103_answer(true,  CC, CC, 32, "gfx1103x") == 0);
    GGML_ASSERT(ggml_cuda_gfx1103_answer(true,  CC, CC, 32, "gfx11030") == 0);
    GGML_ASSERT(ggml_cuda_gfx1103_answer(true,  CC, CC, 32, "gfx110") == 0);
    GGML_ASSERT(ggml_cuda_gfx1103_answer(true,  CC, CC, 32, nullptr) == 0);
    GGML_ASSERT(ggml_cuda_gfx1103_answer(true,  CC, CC, 64, "gfx1103") == 0);
    GGML_ASSERT(ggml_cuda_gfx1103_answer(true,  CC_OTHER, CC, 32, "gfx1103") == 0);
    GGML_ASSERT(ggml_cuda_gfx1103_answer(false, CC, CC, 32, "gfx1103") == -1);
    {
        // two logical devices on one physical gfx1103: both 1 (the property of physical 0 for both)
        const int physical_of[2] = { 0, 0 }, cc[2] = { CC, CC }, ws[2] = { 32, 32 };
        const char * arch[1] = { "gfx1103:xnack-" };
        int answer[2] = { 7, 7 };
        ggml_cuda_gfx1103_answers(true, 2, physical_of, cc, ws, 1, arch, CC, answer);
        GGML_ASSERT(answer[0] == 1 && answer[1] == 1);
    }
    {
        // three logical devices round-robin on a gfx1103 and a gfx1100: 1, 0, 1
        const int physical_of[3] = { 0, 1, 0 }, cc[3] = { CC, CC_OTHER, CC }, ws[3] = { 32, 32, 32 };
        const char * arch[2] = { "gfx1103", "gfx1100" };
        int answer[3] = { 7, 7, 7 };
        ggml_cuda_gfx1103_answers(true, 3, physical_of, cc, ws, 2, arch, CC, answer);
        GGML_ASSERT(answer[0] == 1 && answer[1] == 0 && answer[2] == 1);
        ggml_cuda_gfx1103_answers(false, 3, physical_of, cc, ws, 2, arch, CC, answer);
        GGML_ASSERT(answer[0] == -1 && answer[1] == -1 && answer[2] == -1);
    }
    {
        // a physical index out of range answers 0
        const int physical_of[1] = { 1 }, cc[1] = { CC }, ws[1] = { 32 };
        const char * arch[1] = { "gfx1103" };
        int answer[1] = { 7 };
        ggml_cuda_gfx1103_answers(true, 1, physical_of, cc, ws, 1, arch, CC, answer);
        GGML_ASSERT(answer[0] == 0);
    }
}

int main() {
    test_kqv_wmma_risk();
    test_qwen4_cfg_u();
    test_gfx1103_answer();

    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }
    test_seq_rm_pos();
    test_seq_pos_tok_le_sorted();

    llama_backend_init();

    test_seq_ends_at();

    test_attn_mask_rows(1);
    test_attn_mask_rows(4);

    test_prepare_cursor();
    test_paired_slot();
    test_prepare_swa(true);
    test_prepare_swa(false);
    test_import_swa();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    llama_backend_free();

    printf("test-kv-cache: %d checks, %d failed\n", test_n_checks, test_n_failed);
    return test_n_failed == 0 ? 0 : 1;
}
