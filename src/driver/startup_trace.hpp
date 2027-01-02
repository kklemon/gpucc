#pragma once
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace gpucc::strace {

using Clock = std::chrono::steady_clock;

inline Clock::time_point& proc_t0() {
    static Clock::time_point t0 = Clock::now();
    return t0;
}

inline bool enabled() {
    const char* s = std::getenv("GPUCC_TRACE_STARTUP");
    return s && s[0] && s[0] != '0';
}

inline bool sync_enabled() {
    const char* s = std::getenv("GPUCC_TRACE_SYNC");
    return s && s[0] && s[0] != '0';
}

inline double since_start_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now() - proc_t0()).count();
}

inline void log(const char* phase, double dur_ms, const char* fmt = nullptr, ...) {
    if (!enabled()) return;
    double t_now = since_start_ms();
    fprintf(stderr, "[TRACE-STARTUP t=%7.2fms dt=%6.2fms] %s", t_now, dur_ms, phase);
    if (fmt && fmt[0]) {
        fprintf(stderr, " ");
        va_list ap;
        va_start(ap, fmt);
        vfprintf(stderr, fmt, ap);
        va_end(ap);
    }
    fprintf(stderr, "\n");
    fflush(stderr);
}

struct ScopedPhase {
    const char* name;
    bool active;
    Clock::time_point t0;
    explicit ScopedPhase(const char* n) : name(n), active(enabled()) {
        if (active) t0 = Clock::now();
    }
    ~ScopedPhase() {
        if (active) {
            double dt = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            log(name, dt);
        }
    }
};

inline void log_sync(const char* site, double wait_ms, size_t bytes = 0, const char* kind = "D2H") {
    if (!sync_enabled()) return;
    fprintf(stderr, "[TRACE-SYNC] %-38s kind=%-6s bytes=%8zu wait=%7.3fms\n", site, kind, bytes, wait_ms);
}

#define GPUCC_TIMED_SYNC(site, bytes, kind, expr) do { \
    if (__builtin_expect(gpucc::strace::sync_enabled(), 0)) { \
        auto _st0 = gpucc::strace::Clock::now(); \
        expr; \
        double _sdt = std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - _st0).count(); \
        gpucc::strace::log_sync(site, _sdt, (size_t)(bytes), kind); \
    } else { \
        expr; \
    } \
} while (0)

} // namespace gpucc::strace
