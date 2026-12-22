#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-qsa-tok-route.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"
#include "llama-score-checks.h"
#include "llama-qsa-tok-list.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <functional>
#include <map>
#include <vector>

struct llama_model;
class llama_memory_recurrent;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    // the output rows of the last call (0 after a failed call); tests read it, the row getters abort on an invalid id without NDEBUG
    uint32_t get_n_outputs() const { return n_outputs; }

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    // seq_id < 0: the list of every sequence
    bool set_logits_rows(llama_seq_id seq_id, const llama_token * rows, int32_t n_rows);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    bool set_sched_piece(uint32_t piece);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);
    int decode_impl(const llama_batch_ext & batch_inp);

    // the owners of a failed call leave the memory: each (sequence, position) of owners is trimmed from that position,
    // and a sequence whose memory refuses the trim, or with a position < 0, is removed as a whole. Every owner is tried, also after one
    // failed or threw (a removal that threw is not tried again). An owner that is not gone makes the context unusable for good (no
    // allocation, a later call that removes every owner does not clear it). Returns usable() afterwards - the state of the context, not a
    // result per owner. A cleanup of a whole outer call (nonfin's fault route) passes every owner of the call as (s, -1).
    bool fail_owners(const std::vector<std::pair<llama_seq_id, llama_pos>> & owners) noexcept;

    // false once a failed call left cells that no graph computed: every later decode and encode then returns -3 before it runs (also
    // through llama_decode / llama_encode), every state save and load and the staging reserve fail at their entry (the C functions before
    // they synchronize) without touching the caller's outputs. The memory API on llama_get_memory() takes no context and still runs
    bool usable() const noexcept { return !poisoned; }

    // why the context is unusable, "" while it is usable (a constant: no allocation)
    const char * unusable_reason() const noexcept;

    // logs and returns true when the context is unusable: the entry of every state function (no exception, also when the log throws)
    bool state_refused(const char * func) const noexcept;

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // the state in blocks of block_size bytes (not with LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)
    size_t state_seq_get_data_blocks(llama_seq_id seq_id,       uint8_t * const * blocks, size_t block_size, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data_blocks(llama_seq_id seq_id, const uint8_t * const * blocks, size_t block_size, size_t size, llama_state_seq_flags flags);

    // the staging buffer of LLAMA_STATE_SEQ_FLAGS_STAGED now, not at its first use; false if the context has none
    bool state_staging_reserve() { return state_staging() != nullptr; }

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // qwen35moe.gdn_replay (llama_memory_recurrent::gdn_replay)
    //

    // the recurrent memory of the context, also inside a hybrid memory
    llama_memory_recurrent * rs_mem() const;

    // turns the replay form on when the device takes its ops, and makes the replay graphs and their inputs
    void rs_replay_init();

    // one graph of the replay op gdnm for the items of mr (rs_items) on the device backend; false if the compute fails
    bool rs_replay_run(llama_memory_recurrent * mr);

    // gives the cells that seq_cp() shared the rows of the snapshot form (llama_memory_recurrent::rs_fix_items), then without fix replays
    // the kept tokens of the cells that a state write of seq_id (-1: all) reads into the rows that it reads (rs_replay_items).
    // false if a replay fails: the cells still wait for the fix, a new call does it again.
    bool rs_replay_resolve(llama_seq_id seq_id, bool fix);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // qwen4exp: the route lines of qwen4.qsa_tok of this context, once (outside any timed region: at the end of the context, or earlier
    // by a caller that times; later calls print nothing)
    void print_qsa_tok_routes() noexcept;

    // qwen4exp: the ubatch that set_inputs staged in the route counters settles after its compute: computed (it counts) or not (failed)
    void qsa_tok_routes_settle(bool computed) noexcept;

    // qwen4exp: the eval callback of the user as seen by the scheduler of a context with route counters; an observe call that returns
    // false cancels the rest of the compute while the scheduler returns success, so it sets eval_cb_cancelled
    static bool eval_cb_seen(ggml_tensor * t, bool ask, void * user_data);

    // the eval callback of the scheduler: eval_cb_seen with route counters, else cparams.cb_eval
    void sched_set_eval_cb();

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched, ggml_backend_sched_t runner = nullptr);

    // GGML_DISPATCH_WITNESS=1: one log line for the ubatch before its graph is computed (a failure gives a line that marks it lost)
    void dispatch_witness(uint64_t id, const llama_ubatch & ubatch, ggml_cgraph * gf, const char * event, int32_t n_replan) const noexcept;

    // reserve a graph with a dummy ubatch of the specified size; seq_one >= 0: a one-sequence ubatch of that sequence (with or without
    // a backend sampler), else the sequences 0 .. n_seqs - 1
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr,
        llama_seq_id seq_one = -1);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();
    llm_graph_result * prepare_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, const llama_memory_context_i * mctx,
            bool mirror, bool & reuse, ggml_status & ret);

    // host.graph_cache: no graph counts as built (the scheduler or the memory were reset)
    void gf_cache_forget();
    // host.graph_cache: after the first allocation of the graph i, its node backends, number of splits and compute tensors
    void gf_cache_record(size_t i);
    // host.graph_cache: allocate the built graph i again as its first split placed it; false (the scheduler is reset and no
    // graph is active) if the allocation fails or the split differs, then the graph has to be built again
    bool gf_cache_realloc(size_t i);
    void gf_cache_test_permute(ggml_cgraph * gf);
    int  gf_cache_test_fail(const llm_graph_result * res, bool cached);

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb(ggml_backend_sched_t runner) const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler can serve any graph of up to max_nodes nodes
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload
                && max_nodes  <= other.max_nodes;
        }
    };

    ggml_backend_sched_ptr make_sched(const sched_params & params);

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // Only two whole logical pieces of the current call can share a target graph.
    bool can_pair_prompt(const llama_batch_ext & batch) const;

    // qwen4exp under sched_invariant: throws when the configuration is not the one the switch is for
    void check_sched_invariant(const llama_context_params & params, uint32_t cfg_u, uint32_t n_stream);

    // the configuration witness line of this context (LLAMA_CTX_WITNESS ...)
    void log_witness(uint32_t cfg_u) const;
    std::string attn_devs;             // the devices of the attention layers of this context's role, as the split decision saw them
    // the split decision of the constructor (the final cparams.ubatch_one_seq, the qwen4exp configuration): set by the constructor, run
    // once by the first sched_reserve after flash attention is resolved and before any graph is reserved, so that no reserve sees another
    // split; the constructor applies it after the first reserve
    std::function<void()> split_decide;
    bool reserve_one_seq = false; // the final cparams.ubatch_one_seq as split_decide decided it (the reserves skip the mixed states)
    std::string sched_arm   = "none";  // the test arm of the sched_invariant check
    bool        split_override = false; // tests: LLAMA_TEST_ONE_SEQ_OFF turned the split of this context off
    std::string sched_check = "n/a";   // its result

    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // qwen4exp: the route counters of qwen4.qsa_tok (cparams.qsa_tok_routes points here)
    llama_qsa_tok_routes qsa_tok_routes;

    // an eval callback cancelled the last graph_compute (eval_cb_seen)
    bool eval_cb_cancelled = false;

    // the graphs that a reserve of n_tokens tokens takes (sched_reserve, memory_update)
    struct reserve_shape {
        bool     store_only;   // qwen35moe.mtpstore_reserve: the graphs without outputs only store K and V (graph_store_only)
        uint32_t n_outputs_pp; // outputs of the pp graph: 0 with store_only, else min(n_tokens, n_outputs_max)
        uint32_t n_tokens_tg;  // tokens (all outputs) of the tg graph: max(n_seqs, min(n_tokens, n_outputs_max)) with store_only, else n_seqs
    };
    reserve_shape get_reserve_shape(uint32_t n_tokens, uint32_t n_seqs) const;

    // throws when the context is unusable (the state functions refuse at their entry first)
    void throw_if_unusable() const;

    // the error line of a refused entry; a log callback that throws is ignored
    void log_unusable(const char * func) const noexcept;

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_buffer(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, const char * func);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    bool poisoned = false; // see usable(): set by fail_owners, never cleared

    // the owners of the current ubatch, taken before it changes the memory (fail_owners then allocates nothing in a catch)
    std::vector<std::pair<llama_seq_id, llama_pos>> ubatch_owners;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    // GGML_DISPATCH_WITNESS: the creation ordinal of the context in the process and the re-plans the scheduler reported (all of them)
    int32_t witness_ctx_id = -1;
    int32_t n_replans      = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;
    // a backend of this context takes no abort callback (its registry has no ggml_backend_set_abort_callback): decode() polls the
    // callback on the host before each ubatch
    bool                abort_poll_ubatch   = false;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // score checks of the indexer (qwen4exp): a visible non-finite score fails the decode call that computed it
    bool     score_check_on  = false;
    uint64_t score_check_ctx = 0; // the context's instance id in the counter lines, unique in the process
    llama_fault_checks          score_checks;     // one source per backend with the proc
    std::vector<ggml_backend_t> score_check_none; // backends of the context without score checks (named in the final lines)
    // backends with the information counters of the qwen4.qsa_tok lists (the QWEN4_QSA_TOK_LIST lines)
    std::vector<std::pair<ggml_backend_t, ggml_backend_get_qsa_tok_info_t>> qsa_tok_info_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes
    std::vector<size_t>                     backend_buf_seen;     // buffer sizes after the last reserve or growth, see decode

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    // [0], [1]: the graphs without / with outputs; [2..]: host.graph_cache (n_gf_cache more graphs, made when first needed), so
    // the graphs of alternating batch shapes (speculative decoding: verify and catch-up batches, draft steps) stay built
    std::vector<llm_graph_result_ptr> gf_res_prev;

    // host.graph_cache: the state of each graph of gf_res_prev
    struct gf_cache_entry {
        uint64_t used = 0; // last use (gf_res_clock), 0 - not built
        // the nodes in the order as built: a backend may reorder the nodes of the graph when the scheduler splits it (the split
        // graphs are views of gf->nodes, e.g. the CUDA graph_optimize moves the shared expert next to the routed experts)
        std::vector<ggml_tensor *> nodes;
        // the sources of nodes[k] as built: the split of the scheduler points sources at its copies of inputs from other
        // backends, which its next reset frees, so a graph that is allocated again gets its own sources back first
        std::vector<ggml_tensor *> src;
        // the backend of nodes[k] after the first split (with the ones set while the graph was built, which a reset of the
        // scheduler forgets) and the number of splits: a graph allocated again gets the backends back and must split the same
        std::vector<ggml_backend_t> backend;
        int n_splits = 0;
        // the tensors of the arena of the graph that the first allocation placed in compute buffers (nodes, leafs, views): a
        // graph allocated again clears exactly these, without reading their buffers, which may be freed since
        std::vector<ggml_tensor *> compute;
    };
    std::vector<gf_cache_entry> gf_cache;
    // the built graph that the backend samplers with graph inputs were applied to last (llm_graph_result::sampling_has_inputs)
    llm_graph_result * gf_res_sampling = nullptr;
    uint64_t gf_res_clock = 0;
    uint32_t n_gf_cache   = 0;
    bool     gf_cache_permute = false; // LLAMA_GRAPH_CACHE_PERMUTE=1, tests only: see gf_cache_test_permute()
    // LLAMA_GRAPH_CACHE_FAIL=<n>[,<m>], tests only: see gf_cache_test_fail()
    struct {
        bool     on       = false;
        uint32_t n        = 0; // every n-th allocation of a cached graph fails
        uint32_t m        = 0; // the m-th allocation of a new graph fails
        uint32_t n_cached = 0; // the allocations of cached graphs so far
        uint32_t n_new    = 0; // the allocations of new graphs so far
        uint32_t n_failed = 0; // the failed allocations of cached graphs so far
    } gf_cache_fail;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // The mirror has one private graph and compute arena. Backends and MTP memory are still shared.
    struct {
        bool enabled = false;
        ggml_backend_sched_ptr sched;
        llm_graph_result_ptr result;
        llm_graph_result * active = nullptr;
    } mtp_mirror;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // device buffer with the vocabulary rows of the logits, I32 [n_rows, n_seq_max] (see llama_set_logits_rows())
    ggml_context_ptr        ctx_logits_rows;
    ggml_backend_buffer_ptr buf_logits_rows;
    ggml_tensor *           logits_rows = nullptr;

    // qwen35moe.gdn_replay: made once by rs_replay_init(), so that a replay allocates nothing. Graph n - 1 replays n items, with views of the
    // first n entries of the inputs ids and rep (rs_replay_inp is their host copy).
    ggml_context_ptr           ctx_rs_replay;
    ggml_backend_buffer_ptr    buf_rs_replay;
    ggml_backend_t             rs_replay_backend = nullptr;
    ggml_tensor *              rs_replay_ids     = nullptr;
    ggml_tensor *              rs_replay_rep     = nullptr;
    std::vector<ggml_cgraph *> rs_replay_gf;
    std::vector<int32_t>       rs_replay_inp;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    // LLAMA_STATE_SEQ_FLAGS_STAGED and host.slot_io_pool: pinned host memory for the copies of states between the device and pageable host memory,
    // allocated at the first use; nullptr when the model has no host buffer type or the allocation failed
    ggml_backend_buffer_ptr buf_state_staging;
    bool state_staging_failed = false;
    static constexpr size_t state_staging_size = 32u*1024*1024;

    uint8_t * state_staging();

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
