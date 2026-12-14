#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"

#include <functional>
#include <memory>
#include <vector>

//
// llama_memory_hybrid
//

// utilizes instances of llama_memory_recurrent and llama_kv_cache to
//   support models where each layer may be either attention-based or recurrent

class llama_memory_hybrid : public llama_memory_i {
public:
    llama_memory_hybrid(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr);

    ~llama_memory_hybrid() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    // with a single attention stream, the recurrent topologies of decode other than n_seq_max sequences on all cells (push_recr_alt)
    std::vector<llama_memory_reserve> init_full_alt() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;
    bool      seq_ends_at(llama_seq_id seq_id, llama_pos pos_end) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid specific API
    //

    llama_kv_cache * get_mem_attn() const;
    llama_memory_recurrent * get_mem_recr() const;

    // the full context of a ubatch of one sequence (init_full_alt, llama_graph_reserve): its recurrent part spans one cell, as in decode
    virtual llama_memory_context_ptr init_full_one_seq();

    // appends the reserve states of the recurrent topologies a ubatch can have in decode besides n_seq_max sequences on all cells, each
    // made by make(one_seq) (one_seq: the recurrent part spans one cell, else all cells):
    // - one sequence (find_slot gives it one cell): a prompt (the ubatch of the reserve) and a verification ubatch of every T in
    //   2 .. rs_replay_t_max() (the replay graph of qwen35moe.gdn_replay, the few-token graphs: other nodes than a prompt);
    // - k sequences, 2 <= k < the cells: find_slot gives them the cells from the first to the last tail of their sequences, so up to all
    //   cells, and the cells past the k sequences are extra rows whose states, snapshots and (gdn_replay) pend rows the graph gathers;
    //   a state on all cells (the most extra rows) at the largest ubatch of k sequences, one per k (a larger k has more rows of its own
    //   and fewer extra rows, no k bounds another); with rollback snapshots also one at n_rs_seq + 1 tokens per sequence, the longest
    //   ubatch that keeps them (the delta net with n_rs_seq + 1 slots per sequence; a longer one takes the prompt kernel without them,
    //   qwen35moe.gdnpf, so the largest ubatch does not bound it). For k >= 2 that is the bound, not rs_replay_t_max(): the few-token
    //   limit only applies to one sequence. A context whose ubatches are all one sequence reserves none of these (llama_context)
    void push_recr_alt(std::vector<llama_memory_reserve> & res, const std::function<llama_memory_context_ptr(bool one_seq)> & make) const;

private:
    const llama_hparams & hparams;

    const std::unique_ptr<llama_kv_cache> mem_attn;
    const std::unique_ptr<llama_memory_recurrent> mem_recr;
};

class llama_memory_hybrid_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // init failure
    explicit llama_memory_hybrid_context(llama_memory_status status);

    // init full
    // n_kv_max > 0: the attention cells end there (see llama_kv_cache_context); one_seq: a ubatch of one sequence (init_full_one_seq)
    explicit llama_memory_hybrid_context(llama_memory_hybrid * mem, uint32_t n_kv_max = 0, bool one_seq = false);

    // init update
    explicit llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize);

    // init success
    llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_context() = default;

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_hybrid_context
    //

    const llama_kv_cache_context * get_attn() const;
    const llama_memory_recurrent_context * get_recr() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_attn;
    const llama_memory_context_ptr ctx_recr;

    const llama_memory_status status;
};
