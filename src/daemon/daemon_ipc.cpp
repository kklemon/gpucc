#include "core/experiments.hpp"
#include "daemon/daemon_ipc.hpp"
#include "daemon/daemon_state.hpp"
#include "daemon/protocol.h"
#include "driver/cli.hpp"
#include "driver/experiments_i.hpp"
#include "driver/wave_runner.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <deque>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t t[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    b.insert(b.end(), t, t + 4);
}

void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u32(b, (uint32_t)s.size());
    b.insert(b.end(), s.begin(), s.end());
}

int read_str_fd_timeout(int fd, std::string& out, int64_t deadline_ms) {
    uint32_t len = 0;
    int r = gpucc_read_u32_fd_timeout(fd, &len, deadline_ms);
    if (r != 1) return r;
    if (len > (64u << 20)) return 0;
    out.resize(len);
    if (len > 0) {
        r = gpucc_read_all_fd_timeout(fd, &out[0], len, deadline_ms);
        if (r != 1) return r;
    }
    return 1;
}

void send_daemon_resp(int cfd, int rc, const std::string& out_s, const std::string& err_s) {
    size_t resp_len = 12u + out_s.size() + err_s.size();
    uint8_t stack_resp[16384];
    std::vector<uint8_t> heap_resp;
    uint8_t* rp = stack_resp;
    if (resp_len > sizeof(stack_resp)) {
        heap_resp.resize(resp_len);
        rp = heap_resp.data();
    }
    auto put_u32 = [](uint8_t* p, uint32_t v) {
        p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
        p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
    };
    size_t off = 0;
    put_u32(rp + off, (uint32_t)(int32_t)rc); off += 4;
    put_u32(rp + off, (uint32_t)out_s.size()); off += 4;
    if (!out_s.empty()) { memcpy(rp + off, out_s.data(), out_s.size()); off += out_s.size(); }
    put_u32(rp + off, (uint32_t)err_s.size()); off += 4;
    if (!err_s.empty()) { memcpy(rp + off, err_s.data(), err_s.size()); off += err_s.size(); }
    gpucc_write_all_fd(cfd, rp, off);
    ::close(cfd);
}

struct ReqBufReader {
    int fd;
    uint8_t buf[16384];
    size_t pos = 0;
    size_t len = 0;

    bool fill() {
        pos = 0;
        len = 0;
        for (;;) {
            ssize_t r = ::read(fd, buf, sizeof(buf));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            len = (size_t)r;
            return true;
        }
    }
    bool read_exact(void* dst, size_t n) {
        uint8_t* p = (uint8_t*)dst;
        size_t got = 0;
        while (got < n) {
            if (pos == len && !fill()) return false;
            size_t take = (n - got < len - pos) ? (n - got) : (len - pos);
            memcpy(p + got, buf + pos, take);
            pos += take;
            got += take;
        }
        return true;
    }
    bool read_u32(uint32_t& out) {
        uint8_t t[4];
        if (!read_exact(t, 4)) return false;
        out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) |
              ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
        return true;
    }
    bool read_str(std::string& out) {
        uint32_t slen = 0;
        if (!read_u32(slen) || slen > (64u << 20)) return false;
        out.resize(slen);
        return (slen == 0) || read_exact(&out[0], slen);
    }
};

struct DaemonReq {
    int cfd = -1;
    uint32_t cmd = 0;
    std::string cwd;
    std::vector<std::pair<std::string, std::string>> envs;
    std::vector<std::string> args;
    CliOpts opt;
    bool opt_parsed = false;
    bool opt_ok = false;
};

bool accept_and_read_req(int srv, DaemonReq& req) {
    for (;;) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        ReqBufReader rr{};
        rr.fd = cfd;
        uint32_t magic = 0, cmd = 0;
        if (!rr.read_u32(magic) || magic != GPUCC_DAEMON_MAGIC || !rr.read_u32(cmd)) {
            ::close(cfd);
            return false;
        }
        req = DaemonReq{};
        req.cfd = cfd;
        req.cmd = cmd;
        if (cmd == GPUCC_DCMD_STOP) return true;
        if (cmd != GPUCC_DCMD_COMPILE) {
            ::close(cfd);
            return false;
        }
        uint32_t nenv = 0, rargc = 0;
        if (!rr.read_str(req.cwd) || !rr.read_u32(nenv)) { ::close(cfd); return false; }
        req.envs.resize(nenv);
        bool ok = true;
        for (uint32_t i = 0; i < nenv && ok; i++) ok = rr.read_str(req.envs[i].first) && rr.read_str(req.envs[i].second);
        if (ok) ok = rr.read_u32(rargc);
        req.args.resize(rargc);
        for (uint32_t i = 0; i < rargc && ok; i++) ok = rr.read_str(req.args[i]);
        if (!ok) { ::close(cfd); return false; }
        if (req.envs.size() > 1) {
            std::sort(req.envs.begin(), req.envs.end());
        }
        return true;
    }
}

void ensure_req_parsed(DaemonReq& req) {
    if (req.opt_parsed) return;
    req.opt_parsed = true;
    std::vector<char*> cargv(req.args.size());
    for (size_t i = 0; i < req.args.size(); i++) cargv[i] = &req.args[i][0];
    req.opt = CliOpts{};
    req.opt_ok = parse_cli_opts((int)req.args.size(), cargv.data(), req.opt);
}

bool is_batchable_compile(const CliOpts& o) {
    return o.compile_only &&
           o.inputs.size() == 1 &&
           !o.dump_pp && !o.dump_tokens && !o.dump_ir &&
           !o.dep_only && !o.dump_macros_dM &&
           !o.show_help && !o.profile &&
           !o.query_verbose && !o.has_immediate_query() &&
           o.emit_archive.empty() &&
           !o.has_link_payload_items() &&
           (o.compile_flags & CF_SYNTAX_ONLY) == 0u;
}

bool batch_opts_compatible(const CliOpts& a, const CliOpts& b) {
    return a.compile_flags == b.compile_flags &&
           a.is_c11 == b.is_c11 &&
           a.nostdinc == b.nostdinc &&
           a.builtin_inc == b.builtin_inc &&
           a.inc_dirs == b.inc_dirs &&
           a.iquote_dirs == b.iquote_dirs &&
           a.isystem_dirs == b.isystem_dirs &&
           a.idirafter_dirs == b.idirafter_dirs &&
           a.defines == b.defines &&
           a.macro_ops == b.macro_ops &&
           a.force_includes == b.force_includes &&
           a.out_dir == b.out_dir &&
           a.dep_gen == b.dep_gen &&
           a.dep_only == b.dep_only &&
           a.dep_exclude_sys == b.dep_exclude_sys &&
           a.dep_phony == b.dep_phony &&
           a.dep_missing_gen == b.dep_missing_gen &&
           a.verify_ir == b.verify_ir &&
           a.verify_elf == b.verify_elf &&
           a.verify_braces == b.verify_braces;
}

std::string resolve_single_out_path(const CliOpts& o) {
    if (!o.out_file.empty()) return o.out_file;
    std::string full, rel;
    make_obj_names(o.inputs[0], o.out_dir, 0, false, full, rel);
    return full;
}

std::string resolve_single_dep_path(const CliOpts& o, const std::string& out_o) {
    if (!o.dep_file.empty()) return o.dep_file;
    return replace_ext_with_d(out_o);
}

bool poll_fd_readable_us(int fd, int64_t wait_us) {
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    struct timespec ts{};
    if (wait_us > 0) {
        ts.tv_sec  = wait_us / 1000000LL;
        ts.tv_nsec = (wait_us % 1000000LL) * 1000LL;
    }
    int r = ::ppoll(&pfd, 1, &ts, nullptr);
    return (r > 0 && (pfd.revents & POLLIN) != 0);
}

} // namespace

std::string default_daemon_sock() {
    char buf[256];
    gpucc_default_daemon_sock(buf, sizeof(buf));
    return std::string(buf);
}

int run_daemon_client(int argc, char** argv, const std::string& sock_path, bool stop_cmd) {
    int timeout_ms = gpucc_default_timeout_ms();
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--timeout-ms") == 0 && i + 1 < argc) {
            timeout_ms = gpucc_parse_timeout_ms(argv[++i]);
        } else if (strncmp(argv[i], "--timeout-ms=", 13) == 0) {
            timeout_ms = gpucc_parse_timeout_ms(argv[i] + 13);
        }
    }

    int fd = -1;
    if (stop_cmd) {
        fd = gpucc_connect_daemon_sock(sock_path.c_str());
    } else {
        char exe_path[4096];
        ssize_t el = ::readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
        if (el > 0) exe_path[el] = '\0';
        fd = gpucc_connect_or_spawn_daemon(sock_path.c_str(), (el > 0) ? exe_path : nullptr);
    }
    if (fd < 0) {
        if (stop_cmd) {
            gpucc_unlink_daemon_lock(sock_path.c_str());
            return 0;
        }
        fprintf(stderr, "gpucc --client: cannot connect to daemon at %s\n", sock_path.c_str());
        return 1;
    }

    std::vector<uint8_t> req;
    req.reserve(1024);
    write_u32(req, GPUCC_DAEMON_MAGIC);
    write_u32(req, stop_cmd ? GPUCC_DCMD_STOP : GPUCC_DCMD_COMPILE);

    if (!stop_cmd) {
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        write_str(req, cwd);

        std::vector<std::pair<std::string, std::string>> envs;
        for (size_t i = 0; i < GPUCC_DAEMON_ENV_KEY_COUNT; i++) {
            if (const char* v = getenv(GPUCC_DAEMON_ENV_KEYS[i])) envs.emplace_back(GPUCC_DAEMON_ENV_KEYS[i], v);
        }
        write_u32(req, (uint32_t)envs.size());
        for (const auto& kv : envs) { write_str(req, kv.first); write_str(req, kv.second); }

        write_u32(req, (uint32_t)argc);
        for (int i = 0; i < argc; i++) write_str(req, argv[i]);
    }

    int64_t deadline_ms = (timeout_ms > 0) ? (gpucc_now_ms() + (int64_t)timeout_ms) : 0;

    int wr = gpucc_write_all_fd_timeout(fd, req.data(), req.size(), deadline_ms);
    if (wr != 1) {
        ::close(fd);
        if (wr < 0) {
            gpucc_kill_wedged_daemon(sock_path.c_str(), timeout_ms);
            _exit(124);
        }
        return 1;
    }

    uint32_t rc_u = 1;
    std::string out_s, err_s;
    int r1 = gpucc_read_u32_fd_timeout(fd, &rc_u, deadline_ms);
    int r2 = (r1 == 1) ? read_str_fd_timeout(fd, out_s, deadline_ms) : r1;
    int r3 = (r2 == 1) ? read_str_fd_timeout(fd, err_s, deadline_ms) : r2;
    if (r3 != 1) {
        ::close(fd);
        if (r3 < 0) {
            gpucc_kill_wedged_daemon(sock_path.c_str(), timeout_ms);
            _exit(124);
        }
        return 1;
    }
    ::close(fd);
    if (!out_s.empty()) gpucc_write_all_fd(STDOUT_FILENO, out_s.data(), out_s.size());
    if (!err_s.empty()) gpucc_write_all_fd(STDERR_FILENO, err_s.data(), err_s.size());
    _exit((int)(int32_t)rc_u);
}

int run_daemon_server(const std::string& sock_path) {
    signal(SIGPIPE, SIG_IGN);
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);

    const bool fast_startup = gpucc::exp_i::startup_enabled();
    DaemonState daemon;
    if (!fast_startup) {
        daemon.init_once();
    }

    std::string pid_path = sock_path + ".pid";
    ::unlink(sock_path.c_str());
    ::unlink(pid_path.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) { perror("gpucc --daemon socket"); return 1; }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        fprintf(stderr, "gpucc --daemon: socket path too long\n");
        ::close(srv);
        return 1;
    }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        perror("gpucc --daemon bind");
        ::close(srv);
        return 1;
    }
    {
        int pfd = ::open(pid_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (pfd >= 0) {
            char pbuf[32];
            int plen = snprintf(pbuf, sizeof(pbuf), "%ld\n", (long)::getpid());
            if (plen > 0) gpucc_write_all_fd(pfd, pbuf, (size_t)plen);
            ::close(pfd);
        }
    }
    if (::listen(srv, 256) != 0) {
        perror("gpucc --daemon listen");
        ::close(srv);
        ::unlink(sock_path.c_str());
        ::unlink(pid_path.c_str());
        return 1;
    }

    int orig_out = ::dup(STDOUT_FILENO);
    int orig_err = ::dup(STDERR_FILENO);
    int mf_out = (int)::syscall(SYS_memfd_create, "gpucc_out", 0);
    int mf_err = (int)::syscall(SYS_memfd_create, "gpucc_err", 0);
    bool prev_out_dirty = false;
    bool prev_err_dirty = false;
    for (size_t i = 0; i < GPUCC_DAEMON_ENV_KEY_COUNT; i++) ::unsetenv(GPUCC_DAEMON_ENV_KEYS[i]);

    const bool daemon_debug = gpucc::experiments::env_flag_enabled("GPUCC_DAEMON_DEBUG");
    std::deque<DaemonReq> pending_reqs;

    if (fast_startup && !poll_fd_readable_us(srv, 5000)) {
        // Manual daemon launch (no immediate auto-spawn client): warm CUDA in background while idle
        daemon.start_init_async();
    }

    struct SavedEnvEntry {
        std::string key;
        bool        had_value = false;
        std::string value;
    };

    // RAII per-request environment & CWD guard: snapshots every forwarded/managed
    // key before applying the request, normalizes boolean toggle flags ("0"/"false"
    // -> unset), and unconditionally restores the baseline environment on scope exit
    // (including error returns, invalid experiments, and micro-batched requests).
    struct ScopedRequestEnv {
        DaemonState&               daemon_ref;
        std::vector<SavedEnvEntry> saved;

        ScopedRequestEnv(const DaemonReq& r, DaemonState& d) : daemon_ref(d) {
            // Never mutate process environ concurrently with bg_init_thr's cudaFree(0)/getenv()!
            if (daemon_ref.bg_init_thr.joinable()) daemon_ref.ensure_cuda_ready();

            std::unordered_set<std::string> seen;
            seen.reserve(GPUCC_DAEMON_ENV_KEY_COUNT + r.envs.size() + 4);
            saved.reserve(GPUCC_DAEMON_ENV_KEY_COUNT + r.envs.size());

            auto snapshot_key = [&](const char* k) {
                if (!k || !k[0]) return;
                if (!seen.insert(k).second) return;
                SavedEnvEntry e;
                e.key = k;
                if (const char* cur = ::getenv(k)) {
                    e.had_value = true;
                    e.value = cur;
                }
                saved.push_back(std::move(e));
            };

            for (size_t i = 0; i < GPUCC_DAEMON_ENV_KEY_COUNT; i++) {
                snapshot_key(GPUCC_DAEMON_ENV_KEYS[i]);
            }
            for (const auto& kv : r.envs) {
                snapshot_key(kv.first.c_str());
            }

            // Start every request from a clean unset slate for all managed keys.
            for (const auto& e : saved) {
                ::unsetenv(e.key.c_str());
            }

            // Apply request environment (normalizing boolean off values to unset
            // so downstream getenv(k) != nullptr checks remain consistent).
            for (const auto& kv : r.envs) {
                if (gpucc::experiments::is_known_bool_env_key(kv.first.c_str())) {
                    if (gpucc::experiments::parse_bool_env_value(kv.second.c_str())) {
                        ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
                    } else {
                        ::unsetenv(kv.first.c_str());
                    }
                } else {
                    ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
                }
            }

            if (!r.cwd.empty()) {
                if (::chdir(r.cwd.c_str()) != 0) {}
            }
        }

        ~ScopedRequestEnv() {
            // Ensure background init thread finishes before restoring process environ
            if (daemon_ref.bg_init_thr.joinable()) daemon_ref.ensure_cuda_ready();
            for (const auto& e : saved) {
                if (e.had_value) {
                    ::setenv(e.key.c_str(), e.value.c_str(), 1);
                } else {
                    ::unsetenv(e.key.c_str());
                }
            }
        }

        ScopedRequestEnv(const ScopedRequestEnv&) = delete;
        ScopedRequestEnv& operator=(const ScopedRequestEnv&) = delete;
    };

    auto read_memfd = [](int mfd, bool& dirty) -> std::string {
        off_t sz = ::lseek(mfd, 0, SEEK_END);
        std::string s;
        if (sz > 0) {
            dirty = true;
            s.resize((size_t)sz);
            ::lseek(mfd, 0, SEEK_SET);
            gpucc_read_all_fd(mfd, &s[0], (size_t)sz);
        }
        return s;
    };

    auto run_captured = [&](const CliOpts& opt, bool opt_ok, int& out_rc,
                            std::string& out_s, std::string& err_s, bool& fatal_cuda) {
        if (prev_out_dirty) {
            if (::ftruncate(mf_out, 0) != 0) {}
            ::lseek(mf_out, 0, SEEK_SET);
            prev_out_dirty = false;
        }
        if (prev_err_dirty) {
            if (::ftruncate(mf_err, 0) != 0) {}
            ::lseek(mf_err, 0, SEEK_SET);
            prev_err_dirty = false;
        }
        fflush(stdout); fflush(stderr);
        ::dup2(mf_out, STDOUT_FILENO);
        if (!daemon_debug) ::dup2(mf_err, STDERR_FILENO);

        if (!opt_ok) {
            print_usage(opt.show_help ? stdout : stderr);
            out_rc = opt.show_help ? 0 : 1;
        } else {
            out_rc = run_compile_and_link(opt, &daemon);
        }

        fflush(stdout); fflush(stderr);
        ::dup2(orig_out, STDOUT_FILENO);
        ::dup2(orig_err, STDERR_FILENO);

        out_s = read_memfd(mf_out, prev_out_dirty);
        err_s = read_memfd(mf_err, prev_err_dirty);

        daemon.ensure_cuda_ready();
        cudaError_t cerr = cudaGetLastError();
        if (cerr == cudaSuccess) {
            cudaError_t qerr = cudaStreamQuery(0);
            if (qerr == cudaErrorNotReady) cerr = cudaDeviceSynchronize();
            else if (qerr != cudaSuccess) cerr = qerr;
        }
        fatal_cuda = (cerr != cudaSuccess);
        if (fatal_cuda) {
            char fbuf[256];
            snprintf(fbuf, sizeof(fbuf), "[GPUCC_DAEMON_FATAL] Sticky CUDA error (%s); recycling daemon\n",
                     cudaGetErrorString(cerr));
            err_s.append(fbuf);
            out_rc = 1;
        }
    };

    auto recycle_and_exit = [&]() {
        while (!pending_reqs.empty()) {
            send_daemon_resp(pending_reqs.front().cfd, 1, "", "[GPUCC_DAEMON_FATAL] Daemon recycling\n");
            pending_reqs.pop_front();
        }
        ::close(srv);
        ::unlink(sock_path.c_str());
        ::unlink(pid_path.c_str());
        _exit(1);
    };

    while (true) {
        DaemonReq first;
        if (!pending_reqs.empty()) {
            first = std::move(pending_reqs.front());
            pending_reqs.pop_front();
        } else {
            if (!accept_and_read_req(srv, first)) {
                // Retry on malformed client; exit only if listening socket broke
                struct pollfd spfd{srv, POLLERR | POLLNVAL, 0};
                if (::poll(&spfd, 1, 0) > 0 && (spfd.revents & (POLLERR | POLLNVAL))) break;
                continue;
            }
        }

        if (first.cmd == GPUCC_DCMD_STOP) {
            daemon.ensure_cuda_ready();
            uint8_t stop_resp[12] = {};
            gpucc_write_all_fd(first.cfd, stop_resp, sizeof(stop_resp));
            ::close(first.cfd);
            break;
        }

        ScopedRequestEnv req_env_guard(first, daemon);
        if (fast_startup && !daemon.cuda_ready && !daemon.bg_init_thr.joinable()) {
            // Auto-spawned daemon: environ is now finalized for Request 1 -> overlap cudaFree(0)
            // with CLI parse + VFS validation/build with zero setenv/getenv concurrency!
            daemon.start_init_async();
        }
        ensure_req_parsed(first);

        const bool allow_microbatch =
            first.opt_ok &&
            is_batchable_compile(first.opt) &&
            !gpucc::experiments::env_flag_enabled("GPUCC_NO_MICROBATCH");

        if (!allow_microbatch) {
            int rc = 1;
            std::string out_s, err_s;
            bool fatal_cuda = false;
            run_captured(first.opt, first.opt_ok, rc, out_s, err_s, fatal_cuda);
            send_daemon_resp(first.cfd, rc, out_s, err_s);
            if (fatal_cuda) recycle_and_exit();
            continue;
        }

        // gpuvmd-inspired Concurrent Request Micro-Batcher (coalesces make -jN into 1 GPU wave!)
        static constexpr size_t  MAX_MICROBATCH  = 64u;
        static constexpr int64_t INITIAL_WAIT_US = 750;  // 0.75 ms initial coalesce window
        static constexpr int64_t SLIDING_WAIT_US = 1200; // 1.20 ms sliding window once in a make -j burst
        static constexpr int64_t MAX_TOTAL_US    = 5000; // 5.00 ms hard ceiling

        std::vector<DaemonReq> batch;
        batch.reserve(MAX_MICROBATCH);
        std::unordered_set<std::string> seen_outs;
        std::unordered_set<std::string> seen_deps;
        seen_outs.reserve(MAX_MICROBATCH * 2u);
        seen_deps.reserve(MAX_MICROBATCH * 2u);
        std::string first_out = resolve_single_out_path(first.opt);
        seen_outs.insert(first_out);
        if (first.opt.dep_gen) seen_deps.insert(resolve_single_dep_path(first.opt, first_out));
        batch.push_back(std::move(first));

        // 1. First coalesce any compatible already-queued requests from pending_reqs
        if (!pending_reqs.empty()) {
            std::deque<DaemonReq> remaining;
            while (!pending_reqs.empty()) {
                DaemonReq cand = std::move(pending_reqs.front());
                pending_reqs.pop_front();
                if (batch.size() < MAX_MICROBATCH &&
                    cand.cmd == GPUCC_DCMD_COMPILE &&
                    cand.cwd == batch[0].cwd &&
                    cand.envs == batch[0].envs) {
                    ensure_req_parsed(cand);
                    if (cand.opt_ok && is_batchable_compile(cand.opt) &&
                        batch_opts_compatible(batch[0].opt, cand.opt)) {
                        std::string co = resolve_single_out_path(cand.opt);
                        std::string cd = cand.opt.dep_gen ? resolve_single_dep_path(cand.opt, co) : std::string();
                        bool dep_ok = !cand.opt.dep_gen || (cd != "-" && seen_deps.find(cd) == seen_deps.end());
                        if (dep_ok && seen_outs.insert(co).second) {
                            if (cand.opt.dep_gen) seen_deps.insert(std::move(cd));
                            batch.push_back(std::move(cand));
                            continue;
                        }
                    }
                }
                remaining.push_back(std::move(cand));
            }
            pending_reqs = std::move(remaining);
        }

        // 2. Poll listening socket within micro-batch window for sibling make -jN connections
        using SteadyClock = std::chrono::steady_clock;
        auto batch_t0 = SteadyClock::now();
        auto hard_end = batch_t0 + std::chrono::microseconds(MAX_TOTAL_US);
        auto cur_end  = batch_t0 + std::chrono::microseconds(batch.size() > 1 ? SLIDING_WAIT_US : INITIAL_WAIT_US);
        if (cur_end > hard_end) cur_end = hard_end;

        while (batch.size() < MAX_MICROBATCH) {
            // Fast non-blocking drain first, then bounded ppoll up to cur_end
            bool ready = poll_fd_readable_us(srv, 0);
            if (!ready) {
                auto now = SteadyClock::now();
                if (now >= cur_end) break;
                int64_t rem_us = std::chrono::duration_cast<std::chrono::microseconds>(cur_end - now).count();
                if (rem_us <= 0) break;
                ready = poll_fd_readable_us(srv, rem_us);
                if (!ready) break;
            }
            DaemonReq cand;
            if (!accept_and_read_req(srv, cand)) continue;
            if (cand.cmd == GPUCC_DCMD_COMPILE &&
                cand.cwd == batch[0].cwd &&
                cand.envs == batch[0].envs) {
                ensure_req_parsed(cand);
                if (cand.opt_ok && is_batchable_compile(cand.opt) &&
                    batch_opts_compatible(batch[0].opt, cand.opt)) {
                    std::string co = resolve_single_out_path(cand.opt);
                    std::string cd = cand.opt.dep_gen ? resolve_single_dep_path(cand.opt, co) : std::string();
                    bool dep_ok = !cand.opt.dep_gen || (cd != "-" && seen_deps.find(cd) == seen_deps.end());
                    if (dep_ok && seen_outs.insert(co).second) {
                        if (cand.opt.dep_gen) seen_deps.insert(std::move(cd));
                        batch.push_back(std::move(cand));
                        auto next_end = SteadyClock::now() + std::chrono::microseconds(SLIDING_WAIT_US);
                        cur_end = (next_end < hard_end) ? next_end : hard_end;
                        continue;
                    }
                }
            }
            // Non-matching request or STOP: preserve in pending_reqs and stop coalescing immediately
            pending_reqs.push_back(std::move(cand));
            break;
        }

        if (batch.size() == 1) {
            int rc = 1;
            std::string out_s, err_s;
            bool fatal_cuda = false;
            run_captured(batch[0].opt, true, rc, out_s, err_s, fatal_cuda);
            send_daemon_resp(batch[0].cfd, rc, out_s, err_s);
            if (fatal_cuda) recycle_and_exit();
            continue;
        }

        // Canonicalize batch order by input filename so concurrent make -jN runs hit Tier-1 VFS+PCH LRU!
        std::sort(batch.begin(), batch.end(), [](const DaemonReq& a, const DaemonReq& b) {
            return a.opt.inputs[0] < b.opt.inputs[0];
        });

        // Coalesced Multi-TU Wave Execution!
        CliOpts merged = batch[0].opt;
        merged.out_file.clear();
        merged.dep_file.clear();
        merged.dep_targets.clear();
        merged.inputs.clear();
        merged.inputs.reserve(batch.size());
        merged.batch_out_files.clear();
        merged.batch_out_files.reserve(batch.size());
        merged.batch_dep_files.clear();
        merged.batch_dep_targets.clear();
        if (merged.dep_gen) {
            merged.batch_dep_files.reserve(batch.size());
            merged.batch_dep_targets.reserve(batch.size());
        }
        for (const auto& r : batch) {
            merged.inputs.push_back(r.opt.inputs[0]);
            std::string out_o = resolve_single_out_path(r.opt);
            merged.batch_out_files.push_back(out_o);
            if (merged.dep_gen) {
                merged.batch_dep_files.push_back(resolve_single_dep_path(r.opt, out_o));
                if (!r.opt.dep_targets.empty()) {
                    merged.batch_dep_targets.push_back(r.opt.dep_targets);
                } else {
                    merged.batch_dep_targets.push_back({DepTargetSpec{out_o, true}});
                }
            }
        }
        if (merged.batch_size < (uint32_t)merged.inputs.size()) {
            merged.batch_size = (uint32_t)merged.inputs.size();
        }

        int rc = 1;
        std::string out_s, err_s;
        bool fatal_cuda = false;
        run_captured(merged, true, rc, out_s, err_s, fatal_cuda);

        if (fatal_cuda) {
            for (const auto& r : batch) send_daemon_resp(r.cfd, 1, out_s, err_s);
            recycle_and_exit();
        }

        const bool trace_on = gpucc::experiments::env_flag_enabled("GPUCC_TRACE");
        if (rc == 0 && out_s.empty() && (err_s.empty() || trace_on)) {
            if (trace_on) {
                char tbuf[128];
                snprintf(tbuf, sizeof(tbuf), "[TRACE-BATCH] Coalesced %zu concurrent -c clients into 1 GPU wave!\n", batch.size());
                err_s.insert(0, tbuf);
            }
            // Fast path: all B TUs succeeded cleanly -> reply to all B clients immediately!
            for (size_t i = 0; i < batch.size(); i++) {
                send_daemon_resp(batch[i].cfd, 0, "", (trace_on && i == 0) ? err_s : "");
            }
        } else {
            // Soundness fallback: diagnostics/errors occurred -> replay individually so each
            // client receives its exact own exit code and stdout/stderr with zero cross-bleed!
            for (size_t i = 0; i < batch.size(); i++) {
                int irc = 1;
                std::string iout, ierr;
                bool ifatal = false;
                run_captured(batch[i].opt, true, irc, iout, ierr, ifatal);
                send_daemon_resp(batch[i].cfd, irc, iout, ierr);
                if (ifatal) {
                    for (size_t j = i + 1; j < batch.size(); j++) {
                        send_daemon_resp(batch[j].cfd, 1, "", ierr);
                    }
                    recycle_and_exit();
                }
            }
        }
    }

    while (!pending_reqs.empty()) {
        ::close(pending_reqs.front().cfd);
        pending_reqs.pop_front();
    }
    ::close(srv);
    ::unlink(sock_path.c_str());
    ::unlink(pid_path.c_str());
    gpucc_unlink_daemon_lock(sock_path.c_str());
    _exit(0);
}
