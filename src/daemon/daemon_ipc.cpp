#include "daemon/daemon_ipc.hpp"
#include "daemon/daemon_state.hpp"
#include "daemon/protocol.h"
#include "driver/cli.hpp"
#include "driver/wave_runner.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>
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

    DaemonState daemon;
    daemon.init_once();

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
    if (::listen(srv, 64) != 0) {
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
    std::string last_cwd;
    std::vector<std::string> prev_env_keys;
    for (size_t i = 0; i < GPUCC_DAEMON_ENV_KEY_COUNT; i++) ::unsetenv(GPUCC_DAEMON_ENV_KEYS[i]);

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

    const bool daemon_debug = (getenv("GPUCC_DAEMON_DEBUG") != nullptr);

    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        ReqBufReader rr{};
        rr.fd = cfd;
        uint32_t magic = 0, cmd = 0;
        if (!rr.read_u32(magic) || magic != GPUCC_DAEMON_MAGIC || !rr.read_u32(cmd)) {
            ::close(cfd);
            continue;
        }
        if (cmd == GPUCC_DCMD_STOP) {
            uint8_t stop_resp[12] = {};
            gpucc_write_all_fd(cfd, stop_resp, sizeof(stop_resp));
            ::close(cfd);
            break;
        }
        if (cmd != GPUCC_DCMD_COMPILE) { ::close(cfd); continue; }

        std::string cwd;
        uint32_t nenv = 0, rargc = 0;
        if (!rr.read_str(cwd) || !rr.read_u32(nenv)) { ::close(cfd); continue; }
        std::vector<std::pair<std::string, std::string>> envs(nenv);
        bool ok = true;
        for (uint32_t i = 0; i < nenv && ok; i++) ok = rr.read_str(envs[i].first) && rr.read_str(envs[i].second);
        if (ok) ok = rr.read_u32(rargc);
        std::vector<std::string> args(rargc);
        for (uint32_t i = 0; i < rargc && ok; i++) ok = rr.read_str(args[i]);
        if (!ok) { ::close(cfd); continue; }

        // Apply client env & cwd (skip redundant unsetenv/chdir on steady-state daemon calls!)
        for (const auto& k : prev_env_keys) ::unsetenv(k.c_str());
        prev_env_keys.clear();
        for (const auto& kv : envs) {
            ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
            prev_env_keys.push_back(kv.first);
        }
        if (!cwd.empty() && cwd != last_cwd) {
            if (::chdir(cwd.c_str()) == 0) last_cwd = cwd;
        }

        // Capture stdout & stderr into persistent zero-deadlock in-RAM memfds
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

        std::vector<char*> cargv(rargc);
        for (uint32_t i = 0; i < rargc; i++) cargv[i] = &args[i][0];
        CliOpts opt;
        int rc = 1;
        if (!parse_cli_opts((int)rargc, cargv.data(), opt)) {
            print_usage(opt.show_help ? stdout : stderr);
            rc = opt.show_help ? 0 : 1;
        } else {
            rc = run_compile_and_link(opt, &daemon);
        }

        fflush(stdout); fflush(stderr);
        ::dup2(orig_out, STDOUT_FILENO);
        ::dup2(orig_err, STDERR_FILENO);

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
        std::string out_s = read_memfd(mf_out, prev_out_dirty);
        std::string err_s = read_memfd(mf_err, prev_err_dirty);

        cudaError_t cerr = cudaGetLastError();
        if (cerr == cudaSuccess) {
            cudaError_t qerr = cudaStreamQuery(0);
            if (qerr == cudaErrorNotReady) cerr = cudaDeviceSynchronize();
            else if (qerr != cudaSuccess) cerr = qerr;
        }
        bool fatal_cuda = (cerr != cudaSuccess);
        if (fatal_cuda) {
            char fbuf[256];
            snprintf(fbuf, sizeof(fbuf), "[GPUCC_DAEMON_FATAL] Sticky CUDA error (%s); recycling daemon\n",
                     cudaGetErrorString(cerr));
            err_s.append(fbuf);
            rc = 1;
        }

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

        if (fatal_cuda) {
            ::close(srv);
            ::unlink(sock_path.c_str());
            ::unlink(pid_path.c_str());
            _exit(1);
        }
    }

    ::close(srv);
    ::unlink(sock_path.c_str());
    ::unlink(pid_path.c_str());
    gpucc_unlink_daemon_lock(sock_path.c_str());
    _exit(0);
}
