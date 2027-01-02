#pragma once

// Standalone request-scoped experiment switch registry & normalized env helpers.
// IMPORTANT: Do NOT include this header from src/core/types.hpp so heavy CUDA
// translation units (parse_ir.cu, decl_pass.cu) are never forced to recompile.

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gpucc {
namespace experiments {

enum class Experiment : uint32_t {
    None     = 0u,
    Manifest = 1u << 0,
    Replay   = 1u << 1,
    Patch    = 1u << 2,
    Parse    = 1u << 3,
    Inline   = 1u << 4,
    Decl     = 1u << 5,
    Bfs      = 1u << 6,
    Headers  = 1u << 7,
    Views    = 1u << 8,
    Writev   = 1u << 9,
    Pipeline = 1u << 10,
    Startup  = 1u << 11,
};

struct ExperimentDef {
    const char* name;
    Experiment  flag;
};

inline constexpr ExperimentDef kAllExperiments[] = {
    {"manifest", Experiment::Manifest},
    {"replay",   Experiment::Replay},
    {"patch",    Experiment::Patch},
    {"parse",    Experiment::Parse},
    {"inline",   Experiment::Inline},
    {"decl",     Experiment::Decl},
    {"bfs",      Experiment::Bfs},
    {"headers",  Experiment::Headers},
    {"views",    Experiment::Views},
    {"writev",   Experiment::Writev},
    {"pipeline", Experiment::Pipeline},
    {"startup",  Experiment::Startup},
};

inline constexpr size_t kAllExperimentCount =
    sizeof(kAllExperiments) / sizeof(kAllExperiments[0]);

inline std::string valid_experiment_names_csv() {
    std::string out = "none";
    for (size_t i = 0; i < kAllExperimentCount; ++i) {
        out.push_back(',');
        out.append(kAllExperiments[i].name);
    }
    return out;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

struct ExperimentConfig {
    uint32_t mask          = 0u;
    bool     explicit_none = false;

    bool has(Experiment e) const noexcept {
        return (mask & static_cast<uint32_t>(e)) != 0u;
    }

    bool empty() const noexcept {
        return mask == 0u;
    }

    std::vector<std::string> to_names() const {
        std::vector<std::string> names;
        for (size_t i = 0; i < kAllExperimentCount; ++i) {
            if (has(kAllExperiments[i].flag)) {
                names.emplace_back(kAllExperiments[i].name);
            }
        }
        return names;
    }

    std::string to_canonical_string() const {
        if (mask == 0u) return "none";
        std::string out;
        for (size_t i = 0; i < kAllExperimentCount; ++i) {
            if (has(kAllExperiments[i].flag)) {
                if (!out.empty()) out.push_back(',');
                out.append(kAllExperiments[i].name);
            }
        }
        return out;
    }

    std::string to_json_array() const {
        std::string out = "[";
        bool first = true;
        for (size_t i = 0; i < kAllExperimentCount; ++i) {
            if (has(kAllExperiments[i].flag)) {
                if (!first) out.push_back(',');
                first = false;
                out.push_back('"');
                out.append(kAllExperiments[i].name);
                out.push_back('"');
            }
        }
        out.push_back(']');
        return out;
    }
};

namespace detail {

inline std::string trim_ascii(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline bool iequals_ascii(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (std::tolower(static_cast<unsigned char>(*a)) !=
            std::tolower(static_cast<unsigned char>(*b))) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline thread_local ExperimentConfig tls_active_config{};
inline thread_local bool             tls_active_config_set = false;

} // namespace detail

inline bool parse_experiments(const char* raw, ExperimentConfig& out, std::string& err) {
    out = ExperimentConfig{};
    err.clear();
    if (!raw) return true;

    std::string full = detail::trim_ascii(raw);
    if (full.empty()) return true;

    std::vector<std::string> tokens;
    size_t pos = 0;
    while (true) {
        size_t comma = full.find(',', pos);
        std::string piece = (comma == std::string::npos)
                                ? full.substr(pos)
                                : full.substr(pos, comma - pos);
        std::string tok = detail::trim_ascii(piece);
        if (tok.empty()) {
            err = "empty token in GPUCC_EXPERIMENTS ('" + full + "')";
            return false;
        }
        tokens.push_back(std::move(tok));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }

    bool saw_none = false;
    uint32_t mask = 0u;
    for (const auto& tok : tokens) {
        if (tok == "none") {
            saw_none = true;
            continue;
        }
        bool matched = false;
        for (size_t i = 0; i < kAllExperimentCount; ++i) {
            if (tok == kAllExperiments[i].name) {
                mask |= static_cast<uint32_t>(kAllExperiments[i].flag);
                matched = true;
                break;
            }
        }
        if (!matched) {
            err = "unknown experiment '" + tok + "' in GPUCC_EXPERIMENTS (valid: " +
                  valid_experiment_names_csv() + ")";
            return false;
        }
    }

    if (saw_none) {
        if (tokens.size() > 1u) {
            err = "'none' cannot be combined with other tokens in GPUCC_EXPERIMENTS ('" + full + "')";
            return false;
        }
        out.mask = 0u;
        out.explicit_none = true;
        return true;
    }

    out.mask = mask;
    out.explicit_none = false;

    // Validate inter-experiment dependencies.
    if (out.has(Experiment::Replay) && !out.has(Experiment::Manifest)) {
        err = "experiment 'replay' requires 'manifest' in GPUCC_EXPERIMENTS";
        return false;
    }
    if (out.has(Experiment::Patch) && !out.has(Experiment::Manifest)) {
        err = "experiment 'patch' requires 'manifest' in GPUCC_EXPERIMENTS";
        return false;
    }

    return true;
}

inline bool parse_experiments_from_env(ExperimentConfig& out, std::string& err) {
    return parse_experiments(std::getenv("GPUCC_EXPERIMENTS"), out, err);
}

struct ActiveExperimentsGuard {
    ExperimentConfig prev_cfg{};
    bool             prev_set = false;

    explicit ActiveExperimentsGuard(const ExperimentConfig& cfg) noexcept
        : prev_cfg(detail::tls_active_config), prev_set(detail::tls_active_config_set) {
        detail::tls_active_config = cfg;
        detail::tls_active_config_set = true;
    }

    ~ActiveExperimentsGuard() noexcept {
        detail::tls_active_config = prev_cfg;
        detail::tls_active_config_set = prev_set;
    }

    ActiveExperimentsGuard(const ActiveExperimentsGuard&) = delete;
    ActiveExperimentsGuard& operator=(const ActiveExperimentsGuard&) = delete;
};

inline ExperimentConfig current_config() {
    if (detail::tls_active_config_set) return detail::tls_active_config;
    ExperimentConfig cfg;
    std::string ignored;
    (void)parse_experiments_from_env(cfg, ignored);
    return cfg;
}

inline bool is_enabled(Experiment e) {
    return current_config().has(e);
}

// Normalized boolean env var parsing:
// unset / "" / "0" / "false" / "off" / "no" (case-insensitive) => false
// any other non-empty value (e.g. "1", "true", "yes", "on")    => true
inline bool parse_bool_env_value(const char* val) {
    if (!val || val[0] == '\0') return false;
    if (std::strcmp(val, "0") == 0) return false;
    if (detail::iequals_ascii(val, "false") ||
        detail::iequals_ascii(val, "off") ||
        detail::iequals_ascii(val, "no")) {
        return false;
    }
    return true;
}

inline bool env_flag_enabled(const char* name) {
    if (!name || !name[0]) return false;
    return parse_bool_env_value(std::getenv(name));
}

inline bool is_known_bool_env_key(const char* key) {
    if (!key || !key[0]) return false;
    static const char* const kBoolKeys[] = {
        "GPUCC_TRACE",
        "GPUCC_NO_PCH",
        "GPUCC_NO_COMP_PCH",
        "GPUCC_KEEP_ASM",
        "GPUCC_NO_INPROC_ASM",
        "GPUCC_NO_TAIL_SCHED",
        "GPUCC_VERIFY",
        "GPUCC_ENABLE_LEAN",
        "GPUCC_NO_LEAN",
        "GPUCC_DUAL_LEAN",
        "GPUCC_NO_PAR_SPLIT",
        "GPUCC_NO_ICF",
        "GPUCC_FORCE_HOST_LD",
        "GPUCC_NO_CACHE",
        "GPUCC_COLD_CACHE",
        "GPUCC_NO_MICROBATCH",
        "GPUCC_NO_TU_CACHE",
        "GPUCC_NO_GPU_BZIMAGE",
        "GPUCC_NO_MINIGAS_CACHE",
        "GPUCC_ENABLE_L2_CACHE",
        "GPUCC_NO_KLINK_PARSE_CACHE",
        "GPUCC_NO_ELASTIC_BATCH",
        "GPUCC_MANIFEST_SHADOW",
        "GPUCC_MANIFEST_FORCE_UNCERTAIN",
        "GPUCC_FORCE_NO_REFLINK",
        "GPUCC_TRACE_STARTUP",
        "GPUCC_TRACE_SYNC",
    };
    for (const char* k : kBoolKeys) {
        if (std::strcmp(key, k) == 0) return true;
    }
    return false;
}

// Per-invocation path telemetry emitted in `--profile` via `[gpucc stats] {...}`.
struct CompilePathStats {
    uint32_t                 requested     = 0u;
    uint32_t                 dirty         = 0u;
    uint32_t                 preprocessed  = 0u;
    uint32_t                 pp_visits     = 0u;
    uint32_t                 compiled      = 0u;
    uint32_t                 reused        = 0u;
    uint32_t                 restored_disk = 0u;
    std::vector<std::string> fallbacks;
};

} // namespace experiments
} // namespace gpucc
