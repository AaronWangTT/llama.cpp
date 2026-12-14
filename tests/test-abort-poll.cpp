// The abort callback of a context that has a device backend without ggml_backend_set_abort_callback in its registry (as a GPU backend):
// llama_context::decode() polls the callback on the host before each ubatch and takes the aborted path (rc 2, the positions of the
// ubatch removed); a CPU-only context is unchanged (only the CPU backend polls it, between the nodes of its graph).
// The device here is a fake that this test registers: it computes every node of its graphs on a CPU backend of its own that never gets
// the callback, so only the poll of decode() can see it.
//   test-abort-poll -m MODEL      (MODEL: a dense model of test-llama-archs, f.ex. llama-dense.gguf)
// Cases (one batch of 32 tokens of sequence 0 at positions 0..31, n_batch 32, n_ubatch 16, so two ubatches):
//   fake     the fake device first (no layer offloaded, it takes the nodes by its buffer type); the callback returns true at its 2nd
//            call: decode returns 2 after 2 calls, the memory holds positions 0..15 (the first ubatch), not 16..31
//   control  the CPU only; the callback returns true at its 1st call: decode returns 2, the memory holds no position (the CPU backend
//            stopped the first ubatch)
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_n = 0, g_fail = 0;

static void check(bool ok, const std::string & what) {
    g_n++;
    if (!ok) {
        g_fail++;
    }
    printf("%s %s\n", ok ? "OK  " : "FAIL", what.c_str());
}

// the fake device: no abort proc in its registry, every node computed by a CPU backend of its own

static const char * fake_backend_name(ggml_backend_t) {
    return "FAKE";
}

static void fake_backend_free(ggml_backend_t backend) {
    ggml_backend_free((ggml_backend_t) backend->context);
    delete backend;
}

static enum ggml_status fake_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    return ggml_backend_graph_compute((ggml_backend_t) backend->context, cgraph);
}

static ggml_guid_t fake_guid() {
    static ggml_guid guid = { 0x5a, 0x7e, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e };
    return &guid;
}

static ggml_backend_dev_t cpu_dev() {
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

static const char * fake_dev_name(ggml_backend_dev_t) {
    return "FAKE0";
}

static const char * fake_dev_description(ggml_backend_dev_t) {
    return "a device without an abort callback proc (test)";
}

static void fake_dev_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = size_t(1) << 30;
    *total = size_t(1) << 30;
}

static enum ggml_backend_dev_type fake_dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void fake_dev_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    memset(props, 0, sizeof(*props));
    props->name        = fake_dev_name(dev);
    props->description = fake_dev_description(dev);
    fake_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
}

static ggml_backend_t fake_dev_init(ggml_backend_dev_t dev, const char *) {
    ggml_backend_i iface = {};
    iface.get_name      = fake_backend_name;
    iface.free          = fake_backend_free;
    iface.graph_compute = fake_graph_compute;
    ggml_backend_t inner = ggml_backend_dev_init(cpu_dev(), nullptr);
    if (inner == nullptr) {
        return nullptr;
    }
    return new ggml_backend { fake_guid(), iface, dev, inner };
}

static ggml_backend_buffer_type_t fake_dev_buft(ggml_backend_dev_t) {
    return ggml_backend_dev_buffer_type(cpu_dev());
}

static bool fake_dev_supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) {
    return ggml_backend_dev_supports_op(cpu_dev(), op);
}

// every host buffer type (the CPU buffer type and the mmap one of the weights): the fake takes the nodes of every weight
static bool fake_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);
}

static const char * fake_reg_name(ggml_backend_reg_t) {
    return "FAKE";
}

static size_t fake_reg_count(ggml_backend_reg_t) {
    return 1;
}

static ggml_backend_device g_fake_dev;

static ggml_backend_dev_t fake_reg_dev(ggml_backend_reg_t, size_t) {
    return &g_fake_dev;
}

// no proc at all: in particular no ggml_backend_set_abort_callback
static void * fake_reg_proc(ggml_backend_reg_t, const char *) {
    return nullptr;
}

static ggml_backend_reg g_fake_reg;

static void register_fake() {
    ggml_backend_device_i di = {};
    di.get_name        = fake_dev_name;
    di.get_description = fake_dev_description;
    di.get_memory      = fake_dev_memory;
    di.get_type        = fake_dev_type;
    di.get_props       = fake_dev_props;
    di.init_backend    = fake_dev_init;
    di.get_buffer_type = fake_dev_buft;
    di.supports_op     = fake_dev_supports_op;
    di.supports_buft   = fake_dev_supports_buft;
    ggml_backend_reg_i ri = {};
    ri.get_name         = fake_reg_name;
    ri.get_device_count = fake_reg_count;
    ri.get_device       = fake_reg_dev;
    ri.get_proc_address = fake_reg_proc;
    g_fake_reg = { GGML_BACKEND_API_VERSION, ri, nullptr };
    g_fake_dev = { di, &g_fake_reg, nullptr };
    ggml_backend_register(&g_fake_reg);
}

// the callback: counts its calls, true from call stop_at on
struct abort_state {
    int n_calls = 0;
    int stop_at = 0;
};

static bool abort_cb(void * data) {
    auto * st = (abort_state *) data;
    st->n_calls++;
    return st->n_calls >= st->stop_at;
}

static void run_case(const char * name, const char * path, bool fake, int stop_at, int want_rc, int want_calls, llama_pos want_pos_max) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { &g_fake_dev, nullptr };
    ggml_backend_dev_t none[1] = { nullptr };
    mp.devices         = fake ? devs : none;
    mp.n_gpu_layers    = 0;
    mp.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (model == nullptr) {
        check(false, std::string(name) + ": the model loads");
        return;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 64;
    cp.n_batch   = 32;
    cp.n_ubatch  = 16;
    cp.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        check(false, std::string(name) + ": the context is made");
        llama_model_free(model);
        return;
    }
    abort_state st;
    st.stop_at = stop_at;
    llama_set_abort_callback(ctx, abort_cb, &st);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    int rc = 0;
    {
        common_batch batch(ctx);
        for (int i = 0; i < 32; i++) {
            batch.add((llama_token) ((7 + 13*i) % n_vocab), i, 0, i == 31);
        }
        rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    }
    const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    printf("%s: decode rc %d, abort callback called %d times, positions of sequence 0 up to %d\n", name, rc, st.n_calls, (int) pos_max);
    check(rc == want_rc, std::string(name) + ": decode returns " + std::to_string(want_rc));
    check(st.n_calls == want_calls, std::string(name) + ": the abort callback is called " + std::to_string(want_calls) + " times");
    check(pos_max == want_pos_max, std::string(name) + ": the memory holds positions up to " + std::to_string(want_pos_max));

    llama_free(ctx);
    llama_model_free(model);
}

int main(int argc, char ** argv) {
    const char * path = nullptr;
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "-m") == 0) {
            path = argv[i + 1];
        }
    }
    if (path == nullptr) {
        fprintf(stderr, "usage: %s -m MODEL\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    register_fake();

    // the poll before the second ubatch stops it: the first one stays
    run_case("fake", path, true, 2, 2, 2, 15);
    // the CPU backend stops the first ubatch at its first poll: nothing stays
    run_case("control", path, false, 1, 2, 1, -1);

    llama_backend_free();
    printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail == 0 ? 0 : 1;
}
