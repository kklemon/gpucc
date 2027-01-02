#pragma once
#include "core/experiments.hpp"

namespace gpucc::exp_i {

struct ExpFlags {
    bool startup  = false;
    bool pipeline = false;
    bool any_set  = false;
};

// Delegate to canonical request-scoped GPUCC_EXPERIMENTS registry in src/core/experiments.hpp.
inline ExpFlags parse_experiments() {
    ExpFlags f{};
    const auto cfg = gpucc::experiments::current_config();
    f.startup  = cfg.has(gpucc::experiments::Experiment::Startup);
    f.pipeline = cfg.has(gpucc::experiments::Experiment::Pipeline);
    f.any_set  = !cfg.empty() || cfg.explicit_none;
    return f;
}

inline bool startup_enabled() {
    return gpucc::experiments::is_enabled(gpucc::experiments::Experiment::Startup);
}

inline bool pipeline_enabled() {
    return gpucc::experiments::is_enabled(gpucc::experiments::Experiment::Pipeline);
}

} // namespace gpucc::exp_i
