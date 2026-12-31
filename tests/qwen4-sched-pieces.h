#pragma once

#include "../src/llama-ext.h"
#include "json.h"

// Unlike prefill(), the logical prompt calls here are identical in both contexts.
// Keep the reference in host memory and release the model before loading the next arm.
namespace sched_pieces {

constexpr int piece = 1024;
constexpr int capacity = 2*piece;

struct sample {
    std::vector<std::vector<float>> hidden;
    std::map<int, std::vector<float>> logits;
    std::map<std::pair<llama_seq_id, int>, rowset> states;
    rowset verify;
    std::vector<bytes> checkpoints;
};

struct scenario {
    std::string name;
    std::vector<int> calls;
    size_t resume = 0;   // number of calls before the checkpoint to restore, or 0 for no replay
    size_t endpoint = 0; // aligned prompt ends after this call, before any append
    int slots = 1;
    size_t split = 0;    // 1-based call expected to fall back in the paired arm
    bool interleave = false;
};

static std::vector<scenario> cases(const std::string & suite) {
    if (suite == "multi2" || suite == "multi4") {
        const int slots = suite == "multi2" ? 2 : 4;
        // At prefix 4 the second piece needs scores. With a neighbor inside the window only the second piece exceeds 4096 cells.
        return {{ "live-neighbor", { capacity, capacity, 4 }, 1, 0, slots },
                { "route-change", { 4, capacity, 4 }, 0, 0, slots, 2 },
                { "short-neighbor", { 1536, 4 }, 1, 0, slots, 1 },
                { "interleaved", { capacity, capacity, capacity, 4 }, 1, 0, slots, 2, true }};
    }
    if (suite == "grid") {
        return {{ "grid", { 2048, 2048 }, 1, 2 }, { "grid-append", { 2048, 2048, 4 }, 2, 2 },
                { "grid-12k", std::vector<int>(6, capacity), 0, 6, 1, 4 }}; // prefix 6144 crosses the top-k selector boundary
    }
    if (suite == "unequal") {
        return {{ "tail-min", { 1280 } }, { "tail-max", { 2047 } },
                { "tail-min-append", { 1280, 4 }, 1 }, { "tail-min-odd", { 1281 } },
                { "tail-511", { 1535 } }, { "tail-511-append", { 1535, 4 }, 1 },
                { "tail-512", { 1536 } }, { "tail-append", { 2047, 4 }, 1 },
                { "tail-odd", { 1793, 4 }, 1 }, { "tail-small", { 1279 }, 0, 0, 1, 1 },
                { "tail-prefix", { 512, 1536, 4 }, 1 }, { "tail-prefix-min", { 768, 1280 } },
                { "tail-over", { 4, 2047 }, 0, 0, 1, 2 }, { "tail-unaligned", { 511, 1536 }, 0, 0, 1, 2 },
                { "tail-full", { 2048 } }};
    }
    if (suite == "ring-tail") {
        return {{ "ring-tail", { 511, 512, 513, 519, 520, 521, 4 } }};
    }
    if (suite == "turn") {
        return {{ "turn", { 2048, 1020, 1024, 4 }, 2 }, { "short", { 1, 4, 1024, 1025, 4 } },
                { "partial", { 2047, 4 } }, { "with-output", { 2048 } }, { "one-token", { 1 } }};
    }
    if (suite == "depth") {
        return {{ "12k", { 2048, 2048, 2048, 2048, 2048, 1020, 1024, 4 } }};
    }
    std::vector<int> starts;
    if (suite == "shallow") {
        starts = { 1, 2, 3, 4, 1027, 1028, 2048, 2049, 3072, 3073 };
    } else if (suite == "indexer") {
        starts = { 5887, 5888, 6911, 6912 };
    } else if (suite == "append") {
        starts = { 32769 };
    } else if (suite == "deep") {
        starts = { 105001 };
    }
    std::vector<scenario> res;
    for (int start : starts) {
        scenario s = { "prefix-" + std::to_string(start), {} };
        for (int left = start; left > 0; left -= capacity) {
            s.calls.push_back(std::min(left, capacity));
        }
        s.calls.push_back(capacity);
        s.calls.push_back(4);
        res.push_back(std::move(s));
    }
    return res;
}

static bool checkpoint(llama_context * tgt, llama_context * dft, common_speculative * spec, llama_seq_id seq, std::vector<bytes> & out) {
    for (auto * ctx : { tgt, dft }) {
        const auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        const size_t size = llama_state_seq_get_size_ext(ctx, seq, flags);
        out.emplace_back(size);
        const size_t used = size ? llama_state_seq_get_data_ext(ctx, out.back().data(), size, seq, flags) : 0;
        if (!used || used > size) {
            return false;
        }
        out.back().resize(used);
    }
    out.emplace_back();
    return common_speculative_get_state(spec, seq, out.back()) && !out.back().empty();
}

static bool restore(llama_context * tgt, llama_context * dft, common_speculative * spec, llama_seq_id seq, const bytes * checkpoint, int pos) {
    for (auto * ctx : { tgt, dft }) {
        const bytes & data = *checkpoint++;
        if (llama_state_seq_set_data_ext(ctx, data.data(), data.size(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != data.size()) {
            return false;
        }
    }
    common_speculative_reset(spec, seq);
    common_speculative_set_state(spec, seq, *checkpoint);
    for (auto * ctx : { tgt, dft }) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), seq, pos, -1) || !llama_memory_seq_ends_at(llama_get_memory(ctx), seq, pos - 1)) {
            return false;
        }
    }
    bytes pending;
    return common_speculative_get_state(spec, seq, pending) && pending == *checkpoint;
}

static bool check_state(llama_context * tgt, llama_context * dft, common_speculative * spec, const scenario & s,
        llama_seq_id seq, int pos, int width, const std::vector<float> & hidden, bool record, sample & ref) {
    llama_synchronize(dft);
    rowset states;
    std::string err;
    for (auto * ctx : { tgt, dft }) {
        bytes data;
        if (!state_get(ctx, seq, data) || !state_records(data, seq, pos, ctx == tgt ? "target/" : "draft/", states, err, nullptr, true)) {
            return false;
        }
    }
    bytes & pending = states["pending"];
    if (!common_speculative_get_state(spec, seq, pending) || pending.size() != (size_t) width*sizeof(float) ||
            hidden.size() < (size_t) width || memcmp(pending.data(), hidden.data() + hidden.size() - width, pending.size())) {
        fprintf(stderr, "PIECE mismatch pending case=%s pos=%d\n", s.name.c_str(), pos);
        return false;
    }
    const auto key = std::make_pair(seq, pos);
    if (record) {
        return ref.states.emplace(key, std::move(states)).second;
    }
    const auto expected = ref.states.find(key);
    if (expected == ref.states.end()) {
        return false;
    }
    if (states != expected->second) {
        fprintf(stderr, "PIECE mismatch state case=%s pos=%d\n", s.name.c_str(), pos);
        for (const auto & entry : states) {
            const auto it = expected->second.find(entry.first);
            if (it == expected->second.end() || it->second != entry.second) {
                fprintf(stderr, "PIECE mismatch component=%s\n", entry.first.c_str());
                break;
            }
        }
        return false;
    }
    return true;
}

static bool bytes_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return !a.empty() && a.size() == b.size() && !memcmp(a.data(), b.data(), a.size()*sizeof(float));
}

// Count only target dispatches between llama_process and its synchronization. The draft follows later.
static bool test_down_q6 = false;
static int fusion_hits = 0;
static int graph_count = 0;
static int eligible_graphs = 0;
static int wide_ring = 0, wide_down = 0;
static std::vector<std::pair<int, int>> dispatches; // (sequence, width) in the current call

static bool check_widths(llama_seq_id seq, int n, bool wide) {
    const bool ok = wide ? dispatches.size() == 1 && dispatches[0] == std::make_pair(int(seq), n) :
                           dispatches.size() == 2 && dispatches[0] == std::make_pair(int(seq), piece) &&
                           dispatches[1] == std::make_pair(int(seq), n - piece);
    if (!ok) {
        fprintf(stderr, "PIECE expected %s for slot %d, observed %zu dispatches\n", wide ? "one pair" : "two pieces", int(seq), dispatches.size());
    }
    return ok;
}

// Insert one real draft and verify step of slot 0 between two prompt calls of the last slot.
static bool verify_neighbor(common_speculative * spec, const llama_tokens & tokens, int & pos, std::vector<float> & hidden,
        float temp, bool record, sample & ref) {
    pm_seq q;
    q.hist.assign(tokens.begin(), tokens.begin() + pos);
    q.id_last = tokens[pos];
    common_speculative_begin(spec, 0, q.hist);
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp = {};
    dp.drafting = true;
    dp.n_max = N_DRAFT;
    dp.pos0 = pos;
    dp.id_last = q.id_last;
    dp.prompt = &q.hist;
    dp.result = &q.res;
    dp.result_q = &q.resq;
    dp.temp = temp;
    dp.seed = 1234;
    const bool drafted = common_speculative_draft(spec);
    dp = {};
    if (!drafted || q.res.size() != N_DRAFT || q.resq.size() != q.res.size() || !llama_memory_seq_rm(llama_get_memory(E.ctx_dft), 0, pos, -1)) {
        return false;
    }
    run_t r;
    r.name = "interleaved";
    r.len[0] = pos;
    r.spec = spec;
    rec(r, "draft", q.res.data(), q.res.size()*sizeof(llama_token));
    for (size_t j = 0; j < q.resq.size(); ++j) {
        if (q.resq[j].empty()) {
            return false;
        }
        rec(r, "candidates/" + std::to_string(j), q.resq[j].data(), q.resq[j].size()*sizeof(llama_token_data));
    }
    common_params_sampling params;
    params.temp = temp;
    params.seed = 4321;
    common_sampler_ptr sampler(common_sampler_init(llama_get_model(E.ctx), params));
    q.smpl = sampler.get();
    if (!q.smpl || !pm_verify_call(r, &q, { 0 }, "verify")) {
        return false;
    }
    pos += (int) q.acc.size();
    common_speculative_accept(spec, 0, (uint16_t) (q.acc.size() - 1));
    if (!mem_rm(0, pos, r.name) || !llama_get_embeddings_nextn_rows(E.ctx, q.idxs[q.acc.size() - 1], 1, hidden.data())) {
        return false;
    }
    fprintf(stderr, "PIECE neighbor verify drafts=%zu accepted=%zu\n", q.res.size(), q.acc.size() - 1);
    if (record) {
        ref.verify = std::move(r.rows);
        return true;
    }
    return r.rows == ref.verify;
}

static bool run_case(llama_context * tgt, llama_context * dft, common_speculative * spec, const scenario & s,
        const llama_tokens & tokens, int end, bool paired, sample & ref, bool check_fusion, bool check_dispatch, bool alone = false) {
    int start = end;
    for (int n : s.calls) {
        start -= n;
    }
    if (start < 0 || end > (int) tokens.size()) {
        return false;
    }
    const auto * model = llama_get_model(tgt);
    const int width = llama_model_n_embd_out(model);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (width <= 0 || width > 32768 || nv <= 0 || nv > (1 << 22)) {
        return false;
    }
    llama_memory_clear(llama_get_memory(tgt), true);
    llama_memory_clear(llama_get_memory(dft), true);
    const llama_seq_id seq = s.slots - 1;
    for (llama_seq_id k = 0; k <= seq; ++k) {
        common_speculative_reset(spec, k);
    }
    const int n_neighbors = alone ? 0 : seq;
    constexpr int neighbor_len = 32;
    const int stride = neighbor_len + 1;
    if (start < seq*stride) {
        return false;
    }
    std::vector<int> lengths(seq, neighbor_len);
    std::vector<std::vector<float>> neighbors(seq);
    for (llama_seq_id k = 0; k < n_neighbors; ++k) {
        const auto first = tokens.begin() + k*stride;
        if (std::equal(first, first + neighbor_len, tokens.begin() + start)) {
            return false;
        }
        common_batch other(tgt);
        for (int j = 0; j < neighbor_len; ++j) {
            other.add(first[j], j, k, j + 1 == neighbor_len);
        }
        if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, other.get()) != 0) {
            return false;
        }
        llama_synchronize(tgt);
        neighbors[k].resize(width);
        if (!llama_get_embeddings_nextn_rows(tgt, neighbor_len - 1, 1, neighbors[k].data()) ||
                !common_speculative_process(spec, other) ||
                !check_state(tgt, dft, spec, s, k, neighbor_len, width, neighbors[k], !paired, ref)) {
            return false;
        }
    }
    std::vector<bytes> checkpoints;
    int pos = 0, resume_pos = 0;
    size_t saved = 0;
    bool equal = true;
    for (int pass = 0; pass <= int(s.resume != 0); ++pass) {
        const bool record = !alone && !paired && !pass;
        if (pass) {
            pos = resume_pos;
            if (saved < 3 || saved > checkpoints.size() || s.resume >= s.calls.size() ||
                    !restore(tgt, dft, spec, seq, checkpoints.data() + saved - 3, pos)) {
                return false;
            }
            // Replace the endpoint snapshot with the one produced after replay from the penultimate checkpoint.
            if (s.endpoint) {
                checkpoints.resize(saved);
            }
        }
        for (size_t i = pass ? s.resume : 0; i < s.calls.size(); ++i) {
            const int n = s.calls[i];
            const bool last = i + 1 == s.calls.size() || i + 1 == s.endpoint;
            common_batch b(tgt);
            for (int j = 0; j < n; ++j) {
                b.add(tokens[start + pos + j], pos + j, seq, last && j + 1 == n);
            }
            fprintf(stderr, "PIECE case=%s paired=%d restore=%d pos=%d n=%d out=%d\n", s.name.c_str(), int(paired), pass, pos, n, int(last));
            const int before = graph_count, eligible = eligible_graphs, hits = fusion_hits;
            const bool check_pair = check_dispatch && n > piece && n <= capacity;
            const bool wide = paired && i + 1 != s.split;
            wide_ring = wide_down = 0;
            dispatches.clear();
            if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                return false;
            }
            llama_synchronize(tgt);
            if (check_pair && (!check_widths(seq, n, wide) || wide_ring != (wide ? 30 : 0) || wide_down != (wide ? 24 : 0))) {
                fprintf(stderr, "PIECE target case=%s pos=%d expected_wide=%d wide_ring=%d wide_down=%d\n", s.name.c_str(), pos, int(wide), wide_ring, wide_down);
                return false;
            }
            // The split reference switches away from the ring below 512. Check the narrow call too.
            if (check_pair && n < capacity && fusion_hits - hits != 30*(1 + int(!wide && n - piece >= 512))) {
                fprintf(stderr, "PIECE ring count case=%s pos=%d n=%d hits=%d\n", s.name.c_str(), pos, n, fusion_hits - hits);
                return false;
            }
            if (check_fusion) {
                const int want = paired ? (test_down_q6 ? 24 : 30)*(eligible_graphs - eligible) : 0;
                if (graph_count == before || fusion_hits - hits != want) {
                    fprintf(stderr, "fusion reach mismatch case=%s pos=%d got=%d want=%d\n", s.name.c_str(), pos, fusion_hits - hits, want);
                    return false;
                }
            }
            std::vector<float> hidden((size_t) width*n);
            if (!llama_get_embeddings_nextn_rows(tgt, 0, n, hidden.data())) {
                return false;
            }
            if (record) {
                ref.hidden.push_back(std::move(hidden));
            } else if (i >= ref.hidden.size() || !bytes_equal(ref.hidden[i], hidden)) {
                fprintf(stderr, "PIECE mismatch hidden case=%s pos=%d\n", s.name.c_str(), pos);
                equal = false;
            }
            if (last) {
                const float * l = llama_get_logits_ith(tgt, n - 1);
                if (!l) {
                    return false;
                }
                auto & logits = ref.logits[pos + n];
                if (record) {
                    logits.assign(l, l + nv);
                } else if ((int) logits.size() != nv || memcmp(logits.data(), l, nv*sizeof(float))) {
                    fprintf(stderr, "PIECE mismatch logits case=%s pos=%d\n", s.name.c_str(), pos + n);
                    equal = false;
                }
            }
            dispatches.clear();
            if (!common_speculative_process(spec, b)) {
                return false;
            }
            if (check_pair) {
                llama_synchronize(dft);
                if (!check_widths(seq, n, false)) {
                    return false;
                }
            }
            if (s.interleave && !alone && i == 0) {
                if (!verify_neighbor(spec, tokens, lengths[0], neighbors[0], s.slots == 2 ? 0.6f : 1.0f, record, ref) ||
                        !check_state(tgt, dft, spec, s, 0, lengths[0], width, neighbors[0], record, ref)) {
                    return false;
                }
            }
            pos += n;
            const bool snapshot = s.endpoint ? i + 2 == s.endpoint || i + 1 == s.endpoint : s.resume && !last && !pass;
            if (snapshot) {
                if (!checkpoint(tgt, dft, spec, seq, checkpoints)) {
                    return false;
                }
                if (s.endpoint) {
                    const bytes & pending = checkpoints.back();
                    if (!llama_memory_seq_ends_at(llama_get_memory(tgt), seq, pos - 1) ||
                            !llama_memory_seq_ends_at(llama_get_memory(dft), seq, pos - 1) ||
                            pending.size() != (size_t) width*sizeof(float) || i >= ref.hidden.size() ||
                            ref.hidden[i].size() != (size_t) n*width ||
                            memcmp(pending.data(), ref.hidden[i].data() + (size_t) (n - 1)*width, pending.size())) {
                        return false;
                    }
                    fprintf(stderr, "GRID_CHECKPOINT case=%s paired=%d restore=%d pos=%d\n", s.name.c_str(), int(paired), pass, pos);
                }
                if (i + 1 == s.resume) {
                    resume_pos = pos;
                    saved = checkpoints.size();
                }
            }
            if (last && (i >= ref.hidden.size() || !check_state(tgt, dft, spec, s, seq, pos, width, ref.hidden[i], record, ref))) {
                return false;
            }
        }
        for (llama_seq_id k = 0; k < n_neighbors; ++k) {
            if (!check_state(tgt, dft, spec, s, k, lengths[k], width, neighbors[k], false, ref)) {
                return false;
            }
        }
        if (ref.hidden.size() != s.calls.size() || (s.endpoint && checkpoints.size() != 6)) {
            return false;
        }
        if (record) {
            ref.checkpoints = checkpoints;
        } else if (checkpoints != ref.checkpoints) {
            fprintf(stderr, "PIECE mismatch checkpoints case=%s\n", s.name.c_str());
            equal = false;
        }
        printf("PIECE result case=%s paired=%d restore=%d rows=%d logits=%d checkpoints=%zu ok=%d\n",
                s.name.c_str(), int(paired), pass, pos, nv, checkpoints.size(), int(equal));
    }
    return equal;
}

static void log_piece(ggml_log_level level, const char * text, void * data) {
    log_cb(level, text, data);
    if (level == GGML_LOG_LEVEL_INFO && strstr(text, "DISPATCH_WITNESS llama id=")) {
        const char * width = strstr(text, " n=");
        int n = 0;
        if (width && sscanf(width, " n=%d", &n) == 1 && n > 0) {
            const char * owner = strstr(text, " seq=");
            int seq = -1;
            if (owner) {
                sscanf(owner, " seq=%d", &seq);
            }
            dispatches.emplace_back(seq, n);
            ++graph_count;
            const int minimum = test_down_q6 ? 64 : 512;
            eligible_graphs += n >= minimum && n <= capacity;
        }
    }
    if (level == GGML_LOG_LEVEL_INFO) {
        const char * tokens = strstr(text, " tokens=");
        int n = 0;
        if (tokens && sscanf(tokens, " tokens=%d", &n) == 1 && n > piece && n <= capacity) {
            wide_ring += strstr(text, "QWEN4_GDN_RING_HIT ") != nullptr;
            wide_down += strstr(text, "QWEN4_DOWN_Q6_HIT ") != nullptr;
        }
    }
    if (level == GGML_LOG_LEVEL_INFO && strstr(text, test_down_q6 ? "QWEN4_DOWN_Q6_HIT " : "QWEN4_GDN_RING_HIT ")) {
        ++fusion_hits;
        fputs(text, stderr);
    }
    if (level == GGML_LOG_LEVEL_INFO && (strstr(text, "QWEN4_PLE_ORDER_HIT ") || strstr(text, "QWEN4_QUERY_ORDER_HIT ") ||
            strstr(text, "QWEN4_PREFILL_EVENT_HIT ") ||
            strstr(text, "LLAMA_CTX_WITNESS ") || strstr(text, "QWEN4_QSA_TOK_") || strstr(text, "QWEN4_MTP_EH_Q8_HIT ") ||
            strstr(text, "DISPATCH_WITNESS llama id="))) {
        fputs(text, stderr);
    }
}

static bool run_arm(const char * model, const char * shortlist, llama_tokens & tokens, const std::string & corpus, int end,
        const std::vector<scenario> & group, bool paired, std::vector<sample> & ref, int test_width) {
    fprintf(stderr, "PIECE arm paired=%d\n", int(paired));
    // With --ring-* or --down-q6-* the arm number selects the reference or the trial, not the physical width.
    const bool wide = test_width ? test_width == capacity : paired;
    g_log_witness.clear();
    g_log_offload.clear();
    common_params p;
    p.model.path = model;
    p.n_ctx = 524288;
    p.n_batch = capacity;
    p.n_ubatch = wide ? capacity : piece;
    p.n_parallel = group.front().slots;
    p.kv_unified = p.sched_invariant = p.no_host = true;
    p.cache_type_k = p.cache_type_v = GGML_TYPE_Q8_0;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.n_gpu_layers = 999;
    p.fit_params = false;
    p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    auto & d = p.speculative.draft;
    d.n_max = N_DRAFT;
    d.n_ubatch = piece;
    d.p_min = 0.0f;
    d.probabilistic = d.shortlist_kept = true;
    d.shortlist = shortlist;
    d.shortlist_n = 32768;
    const auto lim = common_speculative_get_output_limits(p.n_batch, p.n_parallel, d.n_max);
    p.n_outputs_max = lim.total;
    p.n_outputs_max_per_seq = lim.per_seq;
    postprocess_cpu_params(p.cpuparams, nullptr);
    postprocess_cpu_params(p.cpuparams_batch, &p.cpuparams);
    postprocess_cpu_params(d.cpuparams, &p.cpuparams);
    postprocess_cpu_params(d.cpuparams_batch, &p.cpuparams_batch);
    auto init = common_init_from_params(p);
    if (!init || !init->context() || !init->model()) {
        return false;
    }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(init->model()));
    if (!paired && !corpus.empty()) {
        tokens = common_tokenize(init->context(), corpus, false, true);
        if (tokens.size() < (size_t) end) {
            return false;
        }
        tokens.resize(end);
    }
    if (!std::all_of(tokens.begin(), tokens.end(), [nv](llama_token t) { return t >= 0 && t < nv; })) {
        return false;
    }
    common_params pd = common_base_params_to_speculative(p);
    auto draft = common_speculative_init_from_params(pd, init->model(), init->context());
    if (!draft || !draft->context()) {
        return false;
    }
    d.ctx_tgt = init->context();
    d.ctx_dft = draft->context();
    common_speculative_ptr spec(common_speculative_init(p.speculative, p.n_parallel));
    int loaded = 0, total = 0;
    const char * offload = strstr(g_log_offload.c_str(), "offloaded ");
    if (!spec || !offload || sscanf(offload, "offloaded %d/%d", &loaded, &total) != 2 || loaded <= 0 || loaded != total ||
            llama_n_seq_max(d.ctx_tgt) != (uint32_t) p.n_parallel || llama_n_seq_max(d.ctx_dft) != (uint32_t) p.n_parallel ||
            g_log_witness.size() != 2 || llama_n_ctx(d.ctx_tgt) != (uint32_t) p.n_ctx || llama_n_batch(d.ctx_tgt) != capacity ||
            llama_n_ubatch(d.ctx_tgt) != (uint32_t) p.n_ubatch || llama_n_ubatch(d.ctx_dft) != piece ||
            llama_set_sched_piece(d.ctx_tgt, piece/2) || llama_set_sched_piece(d.ctx_tgt, capacity) ||
            llama_set_sched_piece(d.ctx_dft, piece) || llama_set_sched_piece(d.ctx_tgt, piece) != wide) {
        return false;
    }
    if (test_width && !paired && fusion_hits) {
        return false;
    }
    // Use the co-batching fixture's verification and suffix removal on this arm's contexts.
    E.ctx = d.ctx_tgt;
    E.ctx_dft = d.ctx_dft;
    E.n_vocab = nv;
    E.n_embd_h = llama_model_n_embd_out(init->model());
    fusion_hits = 0;
    bool ok = true;
    for (size_t i = 0; i < group.size(); ++i) {
        const bool check_dispatch = !test_width && (group[i].slots > 1 || !corpus.empty());
        if (!run_case(d.ctx_tgt, d.ctx_dft, spec.get(), group[i], tokens, end, paired, ref[i], test_width != 0, check_dispatch)) {
            fprintf(stderr, "PIECE case failed: %s paired=%d\n", group[i].name.c_str(), int(paired));
            ok = false;
            if (!paired) {
                break;
            }
        }
        // Keep the same sequence ID for byte comparisons, but clear both caches and leave all other slots empty.
        if (!paired && group[i].slots > 1) {
            fprintf(stderr, "PIECE isolated reference case=%s\n", group[i].name.c_str());
            if (!run_case(d.ctx_tgt, d.ctx_dft, spec.get(), group[i], tokens, end, false, ref[i], false, true, true)) {
                ok = false;
                break;
            }
        }
        if (paired) {
            ref[i] = {};
        }
    }
    if (test_width) {
        fprintf(stderr, "%s arm=%d width=%d hits=%d\n", test_down_q6 ? "DOWN_Q6" : "RING", int(paired), test_width, fusion_hits);
        ok = ok && (fusion_hits > 0) == paired;
    }
    E.ctx = E.ctx_dft = nullptr;
    return ok;
}

static int run(int argc, char ** argv) {
    int end = 0;
    const bool text = (argc == 8 || argc == 9) && !strcmp(argv[argc - 1], "--corpus");
    const int nargs = argc - int(text);
    test_down_q6 = nargs == 8 && (!strcmp(argv[7], "--down-q6-1024") || !strcmp(argv[7], "--down-q6-2048"));
    const int test_width = nargs == 8 && (!strcmp(argv[7], "--ring-2048") || !strcmp(argv[7], "--down-q6-2048")) ? capacity :
                           nargs == 8 && (!strcmp(argv[7], "--ring-1024") || !strcmp(argv[7], "--down-q6-1024")) ? piece : 0;
    if ((nargs != 7 && !test_width) || !parse_num(argv[5], end) || end < 1 || end > 1000000 || getenv("LLAMA_BATCH_DEBUG")) {
        fprintf(stderr, "usage: --check-pieces MODEL SHORTLIST INPUT END turn|shallow|indexer|depth|append|grid|unequal|deep|ring-tail|multi2|multi4 [--ring-1024|--ring-2048|--down-q6-1024|--down-q6-2048] [--corpus]\n");
        fprintf(stderr, "INPUT is a token array in JSON, or plain text with --corpus\n");
        return 2;
    }
    const auto group = cases(argv[6]);
    const bool multi = !group.empty() && group.front().slots > 1;
    const bool unequal = !strcmp(argv[6], "unequal");
    if (unequal && !text) {
        fprintf(stderr, "unequal requires --corpus and dispatch checks\n");
        return 2;
    }
    const bool compare_turn = text && test_width && !strcmp(argv[6], "turn");
    if (text && !multi && !unequal && !compare_turn && strcmp(argv[6], "grid")) {
        fprintf(stderr, "--corpus requires grid, unequal, multi2, multi4 or turn with --ring-* or --down-q6-*\n");
        return 2;
    }
    if ((multi || text) && ((test_width && !compare_turn) || getenv("LLAMA_TEST_FLAG") ||
            !getenv("GGML_DISPATCH_WITNESS") || strcmp(getenv("GGML_DISPATCH_WITNESS"), "1") || !getenv("GGML_KPERF_TRACE"))) {
        fprintf(stderr, "dispatch checks require GGML_DISPATCH_WITNESS=1 GGML_KPERF_TRACE=qwen4.gdn_ring,qwen4.down_q6 without test overrides\n");
        return 2;
    }
    std::ifstream f(argv[4], std::ios::binary | std::ios::ate);
    std::streamoff n = f.tellg();
    if (text) {
        n = std::min<std::streamoff>(n, 16*1024*1024);
    }
    if (group.empty() || n <= 0 || n > 16*1024*1024) {
        return 2;
    }
    std::string data((size_t) n, '\0');
    if (!f.seekg(0).read(data.data(), n)) {
        return 2;
    }
    llama_tokens tokens;
    if (!text) {
        const auto json = common_json::parse_no_throw(data);
        if (!json.is_array() || json.size() < (size_t) end) {
            return 2;
        }
        for (int i = 0; i < end; ++i) {
            if (!json[i].is_number_integer()) {
                return 2;
            }
            const auto id = json[i].get<long long>();
            if (id < 0 || id > INT32_MAX) {
                return 2;
            }
            tokens.push_back((llama_token) id);
        }
        data.clear();
    }
    llama_log_set(log_piece, nullptr);
    llama_backend_init();
    // Test-only proc: requires tracing of the selected path, and can suppress but never force a fusion.
    using reference_fn = bool (*)(bool);
    reference_fn reference = nullptr;
    if (test_width) {
        auto * dev = ggml_backend_dev_by_name("ROCm0");
        if (dev) {
            const char * proc = test_down_q6 ? "ggml_backend_qwen4_down_q6_reference" : "ggml_backend_qwen4_gdn_ring_reference";
            reference = (reference_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), proc);
        }
        if (!reference || !reference(true)) {
            fprintf(stderr, "comparison requires gfx1103, GGML_DISPATCH_WITNESS=1 and GGML_KPERF_TRACE=%s\n",
                    test_down_q6 ? "qwen4.down_q6" : "qwen4.gdn_ring");
            llama_backend_free();
            return 2;
        }
    }
    std::vector<sample> ref(group.size());
    const bool recorded = run_arm(argv[2], argv[3], tokens, data, end, group, false, ref, test_width);
    const bool ok = (!reference || reference(false)) && recorded &&
                    run_arm(argv[2], argv[3], tokens, data, end, group, true, ref, test_width) && g_log_errors.empty() && n_harness_err == 0;
    llama_backend_free();
    printf("PIECE %s %s\n", argv[6], ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace sched_pieces
