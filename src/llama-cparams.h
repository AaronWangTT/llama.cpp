#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_qsa_tok_routes;

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t sched_piece = 0; // logical prompt piece; 0 keeps the normal n_ubatch split
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool ubatch_one_seq;     // every ubatch of llama_decode() holds the tokens of one sequence set
    bool sched_invariant;    // set by the caller (common: --sched-invariant); implies ubatch_one_seq
    std::string ubatch_one_seq_why; // why ubatch_one_seq has its value (for the log)
    bool pipeline_parallel;
    bool optimizer_graph = false; // Includes partial-context optimizer runs, for inference-only operators.
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_mtp_hnorm_type mtp_hnorm_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;

    // model whose token embedding and output head the graphs use when this model has none (qwen4exp MTP draft with no_tok_embd_output)
    const llama_model * model_io = nullptr;

    // qwen4exp: the configuration reasons of this context that keep every ubatch off the per-token attention qwen4.qsa_tok (not every
    // attention layer on a gfx1103 wave32 device, no flash attention, an eval callback, ...), 0 when there is none; UINT32_MAX until the
    // context has computed them, which also keeps every ubatch off qwen4.qsa_tok
    uint32_t qwen4_cfg_u = UINT32_MAX;

    // qwen4exp: the scheduler-only CPU fixture arm of the sched_invariant check is in effect (LLAMA_TEST_SCHED_ARM=sched-only, acted on
    // only with LLAMA_TEST_FLAG=1 and sched_invariant): every ubatch runs class U with the one reason LLAMA_QSA_TOK_MISS_SCHED_ONLY,
    // whatever the configuration; false in every other context
    bool qwen4_sched_only = false;

    // qwen4exp: the route counters of qwen4.qsa_tok of this context (llama-qsa-tok-route.h), counted by the k-pool input of each
    // computed routed graph; null for other models
    llama_qsa_tok_routes * qsa_tok_routes = nullptr;
};

// attention without flash attention multiplies the masked +0 weights with an F16/BF16 V on AMD WMMA (MMF, hipBLAS):
// a result can then depend on masked cells and on the cells of other sequences
bool llama_kqv_wmma_risk(bool flash_attn, ggml_type type_v, bool offload_kqv, bool layer_on_rocm, bool rocm_wmma);

// qwen4exp: why a context does not split its calls per sequence by default (one bit per reason, 0: it splits); the default split needs
// gfx1103 wave32, flash attention, one KV stream, Q8_0 or F16 K and V and a k-pool of at most 4 cells
enum llama_qwen4_cfg_u : uint32_t {
    LLAMA_QWEN4_CFG_U_DEVICE   = 1u << 0, // not every attention layer of the context on a gfx1103 wave32 device
    LLAMA_QWEN4_CFG_U_NO_FA    = 1u << 1, // no flash attention
    LLAMA_QWEN4_CFG_U_EVAL_CB  = 1u << 2, // an eval callback
    LLAMA_QWEN4_CFG_U_N_STREAM = 1u << 3, // more than one KV stream
    LLAMA_QWEN4_CFG_U_KV_TYPE  = 1u << 4, // K and V not both Q8_0 or both F16
    LLAMA_QWEN4_CFG_U_KPOOL    = 1u << 5, // k-pool of more than 4 cells
    LLAMA_QWEN4_CFG_U_BUILD    = 1u << 6, // a device of an attention layer runs a build without the gfx1103 specialization
};

uint32_t llama_qwen4_cfg_u(bool attn_gfx1103, bool flash_attn, bool cb_eval, uint32_t n_stream, ggml_type type_k, ggml_type type_v, uint32_t kpool);
std::string llama_qwen4_cfg_u_str(uint32_t cfg_u);

// tests only: LLAMA_TEST_FLAG=1 (exactly "1") lets the test-only switches act (LLAMA_TEST_ONE_SEQ_OFF=1, LLAMA_TEST_SCHED_ARM, the U25
// switch below); without it they are ignored with a warning
bool llama_test_flag(void);

// qwen4exp, the U25 switch of the per-token attention qwen4.qsa_tok (tests only): the kperf entries qwen4.qsa_tok and qwen4.qsa_tok_body
// (GGML_KPERF_OFF) turn class F off, and LLAMA_TEST_KPOOL_FORCE=scored (the mode force) makes a ROWS_ONLY ubatch of class F SCORED, each
// only with the test flag; without it each is ignored with a warning, so a context without the flag never runs them off
struct llama_qwen4_u25 {
    bool        qsa_tok_off      = false; // the states that act
    bool        qsa_tok_body_off = false;
    bool        force_scored     = false;
    bool        off_ignored      = false; // qwen4.qsa_tok or qwen4.qsa_tok_body is off but acts not (no test flag)
    std::string ignored;                  // what was set and does not act (no test flag, or not a mode force), for the warning
};

// the EFFECTIVE state of the U25 switch of a qwen4exp context, apart from the process test flag: "acts" (it turns qwen4.qsa_tok off:
// every graph class U), "body" (it turns only qwen4.qsa_tok_body off: a ubatch with a prompt body is class U, the others keep their
// class), "ignored" (an entry is off, but without the test flag it does not act: class F as with both on), "idle" (both entries on); the
// witness line prints it as u25=, n/a for another model
static inline const char * llama_qwen4_u25_state(const llama_qwen4_u25 & u) {
    return u.qsa_tok_off ? "acts" : u.qsa_tok_body_off ? "body" : u.off_ignored ? "ignored" : "idle";
}

// the class field of the witness line of a qwen4exp context: F when a graph of it can be class F - no configuration reason, qwen4.qsa_tok
// not off by the switch, not the scheduler-only fixture arm; qwen4.qsa_tok_body off by the switch keeps F (only a ubatch with a prompt body
// is U, LLAMA_QSA_TOK_MISS_BODY_OFF in the route lines), as do the other reasons of a ubatch
static inline const char * llama_qwen4_witness_class(uint32_t cfg_u, const llama_qwen4_u25 & u, bool sched_only) {
    return cfg_u == 0 && !u.qsa_tok_off && !sched_only ? "F" : "U";
}

// the states from the test flag, the two entries (on: not turned off) and the value of LLAMA_TEST_KPOOL_FORCE (null or empty: not set)
llama_qwen4_u25 llama_qwen4_u25_of(bool test_flag, bool tok_on, bool body_on, const char * force);

// the states of the process, read once (one warning for what is ignored); a graph reads them when it is built
const llama_qwen4_u25 & llama_qwen4_u25_get(void);
