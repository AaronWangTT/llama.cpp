// profiles in router presets: "<profile>.<key> = value" options that the "profile" key turns on

#include "arg.h"
#include "preset.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

// a new file in the temporary directory, made by mkstemps so that no other user can create it first (Windows: a fixed name)
static std::filesystem::path write_ini(const std::string & name, const std::string & text) {
#ifndef _WIN32
    std::string path = (std::filesystem::temp_directory_path() / (name + "-XXXXXX.ini")).string();
    const int fd = mkstemps(path.data(), 4);
    assert(fd >= 0);
    close(fd);
#else
    const auto path = std::filesystem::temp_directory_path() / (name + ".ini");
#endif
    std::ofstream(path) << text;
    return path;
}

// the presets of a file after the [*] cascade, as the router builds them
static common_presets load(const common_preset_context & ctx, const std::string & text) {
    common_preset global;
    // the file is removed also when the load throws
    struct ini_file {
        std::filesystem::path path;
        ~ini_file() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } file { write_ini("test-preset-profile", text) };
    common_presets presets = ctx.load_from_ini(file.path, global);
    return ctx.cascade(global, presets);
}

static std::string opt(const common_preset & p, const char * env) {
    std::string v;
    return p.get_option(env, v) ? v : "<unset>";
}

static bool has_arg(const std::vector<std::string> & args, const std::string & a) {
    for (const auto & x : args) {
        if (x == a) {
            return true;
        }
    }
    return false;
}

static bool throws(const common_preset_context & ctx, const std::string & text) {
    try {
        load(ctx, text);
    } catch (const std::exception & e) {
        printf("  expected error: %s\n", e.what());
        return true;
    }
    return false;
}

static const char * N_MAX = "LLAMA_ARG_SPEC_DRAFT_N_MAX";
static const char * P_MIN = "LLAMA_ARG_SPEC_DRAFT_P_MIN";
static const char * UB    = "LLAMA_ARG_UBATCH";

static const std::string BODY =
    "[big]\n"
    "model = /nonexistent/big.gguf\n"
    "spec-draft-n-max = 3\n"
    "ubatch-size = 1024\n"
    "env = A=1\n"
    "agent.spec-draft-n-max = 7\n"
    "agent.spec-draft-p-min = 0.6\n"
    "agent.env = GGML_X=1 A=2\n"
    "agent.no-kv-unified = true\n"
    "ub.ubatch-size = 2048\n"
    "\n"
    "[small]\n"
    "model = /nonexistent/small.gguf\n";

int main() {
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);

    printf("test-preset-profile: default off, profile options stay apart\n");
    {
        auto presets = load(ctx, BODY);
        auto & big = presets.at("big");
        assert(big.active_profiles().empty());
        std::vector<std::string> log;
        big.apply_profiles(log);
        assert(log.empty());
        assert(opt(big, N_MAX) == "3");
        assert(opt(big, P_MIN) == "<unset>");
        assert(opt(big, UB) == "1024");
        assert(opt(big, COMMON_ARG_PRESET_ENV) == "A=1");
        assert(big.profiles.at("agent").size() == 4);
        assert(big.profiles.at("ub").size() == 1);
        const auto args = big.to_args();
        assert(!(has_arg(args, "--spec-draft-p-min") || has_arg(args, "--draft-p-min")));
        assert(!has_arg(args, "--no-kv-unified"));
        // to_ini keeps the profile lines
        const std::string ini = big.to_ini();
        assert(ini.find("agent.spec-draft-n-max = 7") != std::string::npos);
        assert(ini.find("ub.ubatch-size = 2048") != std::string::npos);
        // unset_option reaches the profiles too (reserved options, env in the model listing)
        common_preset copy = big;
        copy.unset_option(COMMON_ARG_PRESET_ENV);
        assert(copy.to_ini().find("GGML_X") == std::string::npos);
        assert(copy.profiles.at("agent").size() == 3);
    }

    printf("test-preset-profile: master switch in [*] turns the profile on for every model\n");
    {
        auto presets = load(ctx, "[*]\nprofile = agent\n\n" + BODY);
        auto & big = presets.at("big");
        std::vector<std::string> log;
        big.apply_profiles(log);
        for (const auto & l : log) {
            printf("  big: %s\n", l.c_str());
        }
        assert(opt(big, N_MAX) == "7");
        assert(opt(big, P_MIN) == "0.6");
        assert(opt(big, UB) == "1024"); // profile ub is off
        assert(opt(big, COMMON_ARG_PRESET_ENV) == "A=1 GGML_X=1 A=2");
        assert(opt(big, "LLAMA_ARG_KV_UNIFIED") == "false");
        const auto args = big.to_args();
        assert((has_arg(args, "--spec-draft-p-min") || has_arg(args, "--draft-p-min")));
        assert(has_arg(args, "--no-kv-unified"));
        assert(!has_arg(args, "--profile") && !has_arg(args, "profile"));
        // the env log line names variables only
        bool env_line = false;
        for (const auto & l : log) {
            if (l.find("env adds GGML_X A") != std::string::npos) {
                env_line = true;
            }
            assert(l.find("=1") == std::string::npos);
        }
        assert(env_line);

        auto & small = presets.at("small");
        log.clear();
        small.apply_profiles(log);
        assert(log.size() == 1 && log[0].find("no option") != std::string::npos);
        assert(opt(small, N_MAX) == "<unset>");
    }

    printf("test-preset-profile: a model turns the master switch off for itself\n");
    {
        std::string text = "[*]\nprofile = agent\n\n" + BODY;
        text.replace(text.find("[big]\n"), 6, "[big]\nprofile = none\n");
        auto presets = load(ctx, text);
        auto & big = presets.at("big");
        assert(big.active_profiles().empty());
        std::vector<std::string> log;
        big.apply_profiles(log);
        assert(log.empty());
        assert(opt(big, N_MAX) == "3");
    }

    printf("test-preset-profile: one option on its own, without the profile\n");
    {
        std::string text = BODY;
        text.replace(text.find("ubatch-size = 1024\n"), 19, "ubatch-size = 1024\nspec-draft-p-min = 0.5\n");
        auto presets = load(ctx, text);
        auto & big = presets.at("big");
        std::vector<std::string> log;
        big.apply_profiles(log);
        assert(opt(big, P_MIN) == "0.5");
        assert(opt(big, N_MAX) == "3");
    }

    printf("test-preset-profile: two profiles, later wins\n");
    {
        std::string text = "[*]\nprofile = agent, ub\n\n" + BODY;
        text.replace(text.find("ub.ubatch-size = 2048\n"), 22, "ub.ubatch-size = 2048\nub.spec-draft-n-max = 5\n");
        auto presets = load(ctx, text);
        auto & big = presets.at("big");
        auto active = big.active_profiles();
        assert(active.size() == 2 && active[0] == "agent" && active[1] == "ub");
        std::vector<std::string> log;
        big.apply_profiles(log);
        assert(opt(big, UB) == "2048");
        assert(opt(big, N_MAX) == "5");
        assert(opt(big, P_MIN) == "0.6");
    }

    printf("test-preset-profile: profile option in [*], model value of the same profile wins\n");
    {
        auto presets = load(ctx,
            "[*]\nprofile = agent\nagent.spec-draft-p-min = 0.5\n\n"
            "[big]\nmodel = /nonexistent/big.gguf\nagent.spec-draft-p-min = 0.6\n\n"
            "[small]\nmodel = /nonexistent/small.gguf\n");
        std::vector<std::string> log;
        presets.at("big").apply_profiles(log);
        presets.at("small").apply_profiles(log);
        assert(opt(presets.at("big"), P_MIN) == "0.6");
        assert(opt(presets.at("small"), P_MIN) == "0.5");
    }

    printf("test-preset-profile: a name listed twice counts at its last place\n");
    {
        std::string text = "[*]\nprofile = ub, agent, ub\n\n" + BODY;
        text.replace(text.find("ub.ubatch-size = 2048\n"), 22, "ub.ubatch-size = 2048\nub.spec-draft-n-max = 5\n");
        auto presets = load(ctx, text);
        auto & big = presets.at("big");
        auto active = big.active_profiles();
        assert(active.size() == 2 && active[0] == "agent" && active[1] == "ub");
        std::vector<std::string> log;
        big.apply_profiles(log);
        assert(opt(big, N_MAX) == "5");
    }

    printf("test-preset-profile: an option the router command line also sets is marked in the log\n");
    {
        common_preset cli;
        cli.set_option(ctx, UB, "512");
        cli.set_option(ctx, "LLAMA_ARG_HOST", "127.0.0.1");
        std::string text = BODY;
        text.replace(text.find("ub.ubatch-size = 2048\n"), 22, "agent.ubatch-size = 2048\n");
        auto presets = load(ctx, "[*]\nprofile = agent\n\n" + text);
        std::vector<std::string> log;
        presets.at("big").apply_profiles(log, &cli);
        int marked = 0;
        for (const auto & l : log) {
            printf("  big: %s\n", l.c_str());
            if (l.find("command line of the router") != std::string::npos) {
                assert(l.find("ubatch-size = 2048") != std::string::npos);
                assert(l.find("512") == std::string::npos); // the command line value is not shown
                marked++;
            }
        }
        assert(marked == 1);
    }

    printf("test-preset-profile: env items that are not NAME=VALUE are not shown\n");
    {
        auto presets = load(ctx, "[*]\nprofile = agent\n\n[big]\nmodel = /nonexistent/big.gguf\nagent.env = SECRET X=1\n");
        std::vector<std::string> log;
        presets.at("big").apply_profiles(log);
        assert(log.size() == 1);
        assert(log[0].find("SECRET") == std::string::npos && log[0].find(" X") != std::string::npos);
    }

    printf("test-preset-profile: errors\n");
    assert(throws(ctx, "[big]\nagent.no-such-option = 1\n"));
    assert(throws(ctx, "[big]\nagent.profile = ub\n"));
    assert(throws(ctx, "[big]\nagent.load-on-startup = true\n"));
    assert(throws(ctx, "[big]\nnone.ubatch-size = 2048\n"));
    assert(throws(ctx, "[big]\noff.ubatch-size = 2048\n"));
    // an empty profile name or a space: the INI parser already rejects these keys
    assert(throws(ctx, "[big]\n.ubatch-size = 2048\n"));
    assert(throws(ctx, "[big]\nag ent.ubatch-size = 2048\n"));
    {
        // an unknown dotted key is reported with its full name, as any unknown key
        bool full_name = false;
        try {
            load(ctx, "[big]\nfim-qwen-1.5b-defualt = true\n");
        } catch (const std::exception & e) {
            full_name = std::string(e.what()).find("'fim-qwen-1.5b-defualt'") != std::string::npos;
        }
        assert(full_name);
    }
    {
        // a shared config file (unknown keys ignored) warns instead of stopping the program
        common_preset_context ctx_cfg(LLAMA_EXAMPLE_SERVER);
        ctx_cfg.ignore_unknown_keys = true;
        auto presets = load(ctx_cfg, "[big]\nmodel = /nonexistent/big.gguf\nagent.load-on-startup = true\nnone.ubatch-size = 1\nagent.no-such-option = 1\nagent.ubatch-size = 2048\n");
        assert(presets.at("big").profiles.at("agent").size() == 1);
        assert(presets.at("big").profiles.size() == 1);
    }
    {
        // an ordinary option name that contains a dot is still a plain key
        auto presets = load(ctx, "[big]\nmodel = /nonexistent/big.gguf\nfim-qwen-1.5b-default = true\n");
        assert(presets.at("big").profiles.empty());
        assert(presets.at("big").options.size() == 2);
    }

    printf("test-preset-profile: OK\n");
    return 0;
}
