// GGML_DISPATCH_WITNESS: the topo digest of a graph (llama_dispatch_witness_digest) does not depend on where the process loaded its
// objects. A node of GGML_OP_CUSTOM or GGML_OP_MAP_CUSTOM1..3 keeps the pointers of its function and of its user data at the start of its
// op params; the digest counts them by the object that holds them and the offset in it, never by their values. The program runs itself
// again as a child process (other load addresses under ASLR); both build the same graphs (not allocated, not computed):
//   p1  the child loaded the program at another address (else the processes cannot show it: the test is skipped, rc 77)
//   p2  a graph with custom ops (functions and user data of the program, user data on the heap, a null user data, a parameter word
//       after the head as the ops of qwen4 set it, a map_custom1 node): the same topo in the two processes
//   p3  a graph without custom ops: the same topo in the two processes (control)
// In one process the topo still tells apart what the ops compute:
//   c1  the same graph built twice: the same topo
//   c2  another function: another topo
//   c3  another task count: another topo
//   c4  another user data object of the program, a null user data: another topo
//   c5  another parameter word after the head: another topo
//   c6  an op that is not custom keeps every op param word, word 0 too (where a custom op keeps its function): ggml_scale by 0.5 and
//       by 0.25 give two topos
//   test-dispatch-witness-topo [--child]
#include "llama-witness.h"

#include "ggml.h"

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static int n_check = 0;
static int n_fail  = 0;

static void check(bool ok, const std::string & what) {
    n_check++;
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    if (!ok) {
        n_fail++;
    }
}

// the functions of the custom ops (never called: the graphs are not computed; the bodies differ so that no build folds them into one)
// and two user data objects of the program
static int g_calls[3] = { 0, 0, 0 };
static int g_ud_a[4]  = { 1, 2, 3, 4 };
static int g_ud_b[4]  = { 5, 6, 7, 8 };

static void fun_a(ggml_tensor * /*dst*/, int ith, int /*nth*/, void * /*userdata*/) {
    g_calls[0] += ith;
}

static void fun_b(ggml_tensor * /*dst*/, int ith, int nth, void * /*userdata*/) {
    g_calls[1] += ith * nth;
}

static void fun_1(ggml_tensor * /*dst*/, const ggml_tensor * /*a*/, int /*ith*/, int nth, void * /*userdata*/) {
    g_calls[2] += nth;
}

static ggml_context * new_ctx() {
    ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        fprintf(stderr, "test-dispatch-witness-topo: ggml_init failed\n");
        exit(2);
    }
    return ctx;
}

// the graph with custom ops; spec: what the first custom node holds
struct spec {
    ggml_custom_op_t fun     = fun_a;
    int              n_tasks = 2;
    void           * ud      = g_ud_a;
    int32_t          word8   = 7;
};

static uint64_t topo_custom(const spec & s, void * heap_ud) {
    ggml_context * ctx = new_ctx();
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_set_name(a, "a");
    ggml_tensor * args_c[] = { a };
    ggml_tensor * c = ggml_custom_4d(ctx, GGML_TYPE_F32, 8, 4, 1, 1, args_c, 1, s.fun, s.n_tasks, s.ud);
    c->op_params[8] = s.word8;
    ggml_tensor * args_d[] = { c, a };
    ggml_tensor * d = ggml_custom_4d(ctx, GGML_TYPE_F32, 8, 4, 1, 1, args_d, 2, fun_b, 1, heap_ud);
    ggml_tensor * args_e[] = { d };
    ggml_tensor * e = ggml_custom_4d(ctx, GGML_TYPE_F32, 8, 4, 1, 1, args_e, 1, fun_a, GGML_N_TASKS_MAX, nullptr);
    ggml_tensor * m = ggml_map_custom1(ctx, e, fun_1, 1, g_ud_b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, m);
    const uint64_t topo = llama_dispatch_witness_digest(gf).topo;
    ggml_free(ctx);
    return topo;
}

static uint64_t topo_plain(float scale) {
    ggml_context * ctx = new_ctx();
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_set_name(a, "a");
    ggml_tensor * r = ggml_add(ctx, ggml_scale(ctx, a, scale), a);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, r);
    const uint64_t topo = llama_dispatch_witness_digest(gf).topo;
    ggml_free(ctx);
    return topo;
}

// what the two processes compare: the address of fun_a (to see other load addresses) and the topos of the two graphs
struct seen {
    unsigned long long addr  = 0;
    unsigned long long tc    = 0;
    unsigned long long tp    = 0;
    int                lines = 0;
};

static seen measure(void * heap_ud) {
    seen r;
    r.addr  = (unsigned long long) reinterpret_cast<uintptr_t>(&fun_a);
    r.tc    = topo_custom(spec(), heap_ud);
    r.tp    = topo_plain(0.5f);
    r.lines = 3;
    return r;
}

static void print_seen(const seen & r) {
    printf("addr %llx\ntopo-custom %016llx\ntopo-plain %016llx\n", r.addr, r.tc, r.tp);
}

static seen parse_seen(const std::string & out) {
    seen r;
    size_t pos = 0;
    while (pos < out.size()) {
        size_t end = out.find('\n', pos);
        if (end == std::string::npos) {
            end = out.size();
        }
        const std::string l = out.substr(pos, end - pos);
        pos = end + 1;
        unsigned long long v = 0;
        if (sscanf(l.c_str(), "addr %llx", &v) == 1) {
            r.addr = v;
            r.lines++;
        } else if (sscanf(l.c_str(), "topo-custom %llx", &v) == 1) {
            r.tc = v;
            r.lines++;
        } else if (sscanf(l.c_str(), "topo-plain %llx", &v) == 1) {
            r.tp = v;
            r.lines++;
        }
    }
    return r;
}

// runs this program with --child, its stdout in out; false if it could not be started
static bool run_child(const char * self, std::string & out, int & status) {
    int fd[2];
    if (pipe(fd) != 0) {
        return false;
    }
    fflush(stdout);
    const pid_t pid = fork();
    if (pid < 0) {
        close(fd[0]);
        close(fd[1]);
        return false;
    }
    if (pid == 0) {
        dup2(fd[1], STDOUT_FILENO);
        close(fd[0]);
        close(fd[1]);
        char * const args[] = { const_cast<char *>(self), const_cast<char *>("--child"), nullptr };
        execv("/proc/self/exe", args);
        execvp(self, args);
        _exit(127);
    }
    close(fd[1]);
    char buf[4096];
    for (;;) {
        const ssize_t n = read(fd[0], buf, sizeof(buf));
        if (n > 0) {
            out.append(buf, (size_t) n);
        } else if (n == 0 || errno != EINTR) {
            break;
        }
    }
    close(fd[0]);
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            return false;
        }
    }
    return true;
}

static std::string hex(unsigned long long v) {
    char b[32];
    snprintf(b, sizeof(b), "%016llx", v);
    return b;
}

int main(int argc, char ** argv) {
    bool child = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--child")) {
            child = true;
        } else {
            fprintf(stderr, "usage: %s [--child]\n", argv[0]);
            return 2;
        }
    }

    // user data on the heap: another address in each process
    void * heap_ud = malloc(64);
    if (heap_ud == nullptr) {
        return 2;
    }

    if (child) {
        print_seen(measure(heap_ud));
        free(heap_ud);
        return 0;
    }

    const spec s0;
    const uint64_t t0 = topo_custom(s0, heap_ud);
    check(topo_custom(s0, heap_ud) == t0, "c1 the same graph built twice: the same topo " + hex(t0));
    {
        spec s = s0;
        s.fun = fun_b;
        check(topo_custom(s, heap_ud) != t0, "c2 another function: another topo");
    }
    {
        spec s = s0;
        s.n_tasks = 3;
        check(topo_custom(s, heap_ud) != t0, "c3 another task count: another topo");
    }
    {
        spec s = s0;
        s.ud = g_ud_b;
        const uint64_t t_b = topo_custom(s, heap_ud);
        s.ud = nullptr;
        const uint64_t t_null = topo_custom(s, heap_ud);
        check(t_b != t0 && t_null != t0 && t_null != t_b, "c4 another user data object, a null user data: other topos");
    }
    {
        spec s = s0;
        s.word8 = 8;
        check(topo_custom(s, heap_ud) != t0, "c5 another parameter word after the head: another topo");
    }
    check(topo_plain(0.5f) != topo_plain(0.25f), "c6 an op that is not custom keeps its op param word 0: ggml_scale 0.5 vs 0.25");

    const seen me = measure(heap_ud);
    free(heap_ud);
    std::string out;
    int status = 0;
    const bool started = run_child(argv[0], out, status);
    const seen ch = parse_seen(out);
    const bool child_ok = started && WIFEXITED(status) && WEXITSTATUS(status) == 0 && ch.lines == 3;
    check(child_ok, "the child ran: " + std::string(started ? "started" : "not started") + ", status " + std::to_string(status) + ", " +
          std::to_string(ch.lines) + " of 3 lines");
    if (child_ok) {
        printf("this process: fun_a at %llx, topo-custom %s, topo-plain %s\n", me.addr, hex(me.tc).c_str(), hex(me.tp).c_str());
        printf("the child:    fun_a at %llx, topo-custom %s, topo-plain %s\n", ch.addr, hex(ch.tc).c_str(), hex(ch.tp).c_str());
        if (ch.addr == me.addr) {
            printf("SKIP: the child loaded the program at the same address (ASLR off?): p2 and p3 cannot show anything\n");
            printf("test-dispatch-witness-topo: %d checks, %d failed\n", n_check, n_fail);
            return n_fail == 0 ? 77 : 1;
        }
        check(true, "p1 the child loaded the program at another address");
        check(ch.tc == me.tc, "p2 a graph with custom ops: the same topo in the two processes");
        check(ch.tp == me.tp, "p3 a graph without custom ops: the same topo in the two processes");
    }

    printf("test-dispatch-witness-topo: %d checks, %d failed\n", n_check, n_fail);
    return n_fail == 0 ? 0 : 1;
}
