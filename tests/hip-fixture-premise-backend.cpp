// Test only (hip-fixture-premise.sh): a backend with one GPU device and no device code, loaded through GGML_BACKEND_PATH, so that the
// device premise of the gfx1103 fixtures runs on the host. Its proc ggml_backend_device_arch answers as HIP_FIXTURE_PREMISE says:
//   "<arch>:<wave>"  the arch name and the wave size (e.g. "gfx1100:32"); "fail" (or unset) the query fails; "none" the backend has no such proc.
// The hook procs that the five fixtures look up are stand-ins with the exact type of the fixture's typedef: each prints "premise-backend:
// a hook was called" and ends the process with exit code 70, so a run shows whether a fixture went past its premise. Any other proc
// name gives no proc. Buffers are host buffers (ggml_backend_cpu_buffer_type).
#include "ggml-backend-impl.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static const char * premise_arch(ggml_backend_t backend, char * arch, size_t n, int * warp_size) {
    const char * want = getenv("HIP_FIXTURE_PREMISE");
    if (backend == nullptr || arch == nullptr || warp_size == nullptr) {
        return "no backend or no output buffer";
    }
    if (want == nullptr || strcmp(want, "fail") == 0) {
        return "the premise backend gives no answer";
    }
    const char * colon = strchr(want, ':');
    if (colon == nullptr || colon == want || (size_t) (colon - want) + 1 > n) {
        return "HIP_FIXTURE_PREMISE is not <arch>:<wave>";
    }
    memcpy(arch, want, colon - want);
    arch[colon - want] = '\0';
    *warp_size = atoi(colon + 1);
    return nullptr;
}

[[noreturn]] static void premise_hook_called() {
    printf("premise-backend: a hook was called\n");
    fflush(stdout);
    _Exit(70);
}

// the proc types of the fixtures (as their typedefs): a fixture calls the proc through this type, so the stand-in must have it
typedef const char * (*wmma_facts_fn)(ggml_backend_t, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *);
typedef const char * (*qsa_tok_attn_fn)(ggml_backend_t, int, float, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                        const ggml_tensor *, const ggml_tensor *, ggml_tensor *, int, float *);
typedef const char * (*qsa_tok_fy_fn)(ggml_backend_t, int, float, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                      const ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, int, float *);
typedef const char * (*qsa_tok_body_fn)(ggml_backend_t, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                        const ggml_tensor *, ggml_tensor *, float, int, float *);
typedef const char * (*qsa_tok_body_wit_fn)(ggml_backend_t, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                            const ggml_tensor *, const ggml_tensor *, ggml_tensor *, float, ggml_tensor *);
typedef const char * (*dz_build_fn)(ggml_backend_t, int64_t, int64_t, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                    ggml_tensor *, ggml_tensor *, ggml_tensor *, int, float *);
typedef const char * (*gf4n_fn)(ggml_backend_t, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                const ggml_tensor *, ggml_tensor *, float, int, float *);

template <typename F> struct premise_hook;
template <typename R, typename... A> struct premise_hook<R (*)(A...)> {
    [[noreturn]] static R fn(A...) { premise_hook_called(); }
};

static const char * premise_backend_name(ggml_backend_t) { return "PREMISE"; }
static void premise_backend_free(ggml_backend_t backend) { delete backend; }

static const char * premise_dev_name(ggml_backend_dev_t) { return "PREMISE0"; }
static const char * premise_dev_description(ggml_backend_dev_t) { return "premise test device (no device code)"; }
static void premise_dev_memory(ggml_backend_dev_t, size_t * mem_free, size_t * mem_total) { *mem_free = 0; *mem_total = 0; }
static enum ggml_backend_dev_type premise_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void premise_dev_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = premise_dev_name(dev);
    props->description = premise_dev_description(dev);
    props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id   = nullptr;
    premise_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {};
}
static ggml_backend_t premise_dev_init(ggml_backend_dev_t dev, const char *);
static ggml_backend_buffer_type_t premise_dev_buft(ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); }
static bool premise_dev_supports_op(ggml_backend_dev_t, const struct ggml_tensor *) { return false; }
static bool premise_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == ggml_backend_cpu_buffer_type(); }

static const char * premise_reg_name(ggml_backend_reg_t) { return "PREMISE"; }
static size_t premise_reg_count(ggml_backend_reg_t) { return 1; }
static ggml_backend_dev_t premise_reg_device(ggml_backend_reg_t reg, size_t index);
static void * premise_reg_proc(ggml_backend_reg_t, const char * name) {
    if (strcmp(name, "ggml_backend_device_arch") == 0) {
        const char * want = getenv("HIP_FIXTURE_PREMISE");
        return want != nullptr && strcmp(want, "none") == 0 ? nullptr : (void *) premise_arch;
    }
    static const struct {
        const char * name;
        void *       fn;
    } hooks[] = {
        { "ggml_backend_wmma_facts",              (void *) premise_hook<wmma_facts_fn>::fn       },
        { "ggml_backend_qwen4_qsa_tok_attn",      (void *) premise_hook<qsa_tok_attn_fn>::fn     },
        { "ggml_backend_qwen4_qsa_tok_fy_v2",     (void *) premise_hook<qsa_tok_fy_fn>::fn       },
        { "ggml_backend_qwen4_qsa_tok_body",      (void *) premise_hook<qsa_tok_body_fn>::fn     },
        { "ggml_backend_qwen4_qsa_tok_body_wit",  (void *) premise_hook<qsa_tok_body_wit_fn>::fn },
        { "ggml_backend_qwen4_qsa_tok_dz_build",  (void *) premise_hook<dz_build_fn>::fn         },
        { "ggml_backend_qwen4_qsa_tok_gf4n",      (void *) premise_hook<gf4n_fn>::fn             },
    };
    for (const auto & h : hooks) {
        if (strcmp(name, h.name) == 0) {
            return h.fn;
        }
    }
    return nullptr;
}

static ggml_backend_reg premise_reg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ { premise_reg_name, premise_reg_count, premise_reg_device, premise_reg_proc },
    /* .context     = */ nullptr,
};

static ggml_backend_device premise_dev = {
    /* .iface   = */ {
        /* .get_name             = */ premise_dev_name,
        /* .get_description      = */ premise_dev_description,
        /* .get_memory           = */ premise_dev_memory,
        /* .get_type             = */ premise_dev_type,
        /* .get_props            = */ premise_dev_props,
        /* .init_backend         = */ premise_dev_init,
        /* .get_buffer_type      = */ premise_dev_buft,
        /* .get_host_buffer_type = */ nullptr,
        /* .buffer_from_host_ptr = */ nullptr,
        /* .supports_op          = */ premise_dev_supports_op,
        /* .supports_buft        = */ premise_dev_supports_buft,
        /* .offload_op           = */ nullptr,
        /* .event_new            = */ nullptr,
        /* .event_free           = */ nullptr,
        /* .event_synchronize    = */ nullptr,
    },
    /* .reg     = */ &premise_reg,
    /* .context = */ nullptr,
};

static ggml_backend_dev_t premise_reg_device(ggml_backend_reg_t, size_t index) {
    return index == 0 ? &premise_dev : nullptr;
}

static ggml_backend_t premise_dev_init(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x70, 0x72, 0x65, 0x6d, 0x69, 0x73, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01 };
    ggml_backend_i iface = {};
    iface.get_name = premise_backend_name;
    iface.free     = premise_backend_free;
    return new ggml_backend { &guid, iface, dev, nullptr };
}

extern "C" __attribute__((visibility("default"))) ggml_backend_reg_t ggml_backend_init(void);

extern "C" __attribute__((visibility("default"))) ggml_backend_reg_t ggml_backend_init(void) {
    return &premise_reg;
}
