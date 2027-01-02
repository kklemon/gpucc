#include "daemon/daemon_ipc.hpp"
#include "driver/cli.hpp"
#include "driver/startup_trace.hpp"
#include "driver/wave_runner.hpp"
#include <cstdio>
#include <cstdlib>
#include <errno.h>
#include <fcntl.h>
#include <string>
#include <sys/file.h>
#include <unistd.h>

namespace {

// Bound concurrent standalone CUDA processes (e.g. `make -j24 CC=gpucc` without daemon)
// so simultaneous CUDA context allocations never exhaust GPU VRAM.
int acquire_standalone_gpu_slot() {
    static constexpr int N_SLOTS = 2;
    const char* dir = (::access("/dev/shm", W_OK | X_OK) == 0) ? "/dev/shm" : "/tmp";
    unsigned uid = (unsigned)::getuid();
    int start = (int)((unsigned)::getpid() % (unsigned)N_SLOTS);
    for (int k = 0; k < N_SLOTS; k++) {
        int slot = (start + k) % N_SLOTS;
        char path[128];
        snprintf(path, sizeof(path), "%s/.gpucc_standalone_slot_%u_%d.lock", dir, uid, slot);
        int fd = ::open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0) continue;
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0) return fd;
        ::close(fd);
    }
    char path[128];
    snprintf(path, sizeof(path), "%s/.gpucc_standalone_slot_%u_%d.lock", dir, uid, start);
    int fd = ::open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd >= 0) {
        while (::flock(fd, LOCK_EX) != 0 && errno == EINTR) {}
    }
    return fd;
}

} // namespace

int main(int argc, char** argv) {
    gpucc::strace::proc_t0() = gpucc::strace::Clock::now();
    // Check daemon / client / stop mode BEFORE any CUDA initialization (client takes <0.5ms)
    bool is_daemon = false, is_client = false, is_stop = false;
    std::string sock_path = default_daemon_sock();
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--daemon") is_daemon = true;
        else if (a == "--client") is_client = true;
        else if (a == "--daemon-stop") is_stop = true;
        else if (a == "--daemon-sock" && i + 1 < argc) sock_path = argv[++i];
    }
    if (!is_daemon && !is_stop && !is_client) {
        const char* env_d = getenv("GPUCC_DAEMON");
        if (env_d && env_d[0] && env_d[0] != '0') is_client = true;
    }

    if (is_stop)   return run_daemon_client(argc, argv, sock_path, true);
    if (is_client) return run_daemon_client(argc, argv, sock_path, false);
    if (is_daemon) return run_daemon_server(sock_path);

    CliOpts opt;
    if (!parse_cli_opts(argc, argv, opt)) {
        print_usage(opt.show_help ? stdout : stderr);
        return opt.show_help ? 0 : 1;
    }

    if (opt.has_immediate_query()) {
        return handle_driver_query(opt);
    }

    int slot_fd = acquire_standalone_gpu_slot();

    // Enable lazy CUDA module loading BEFORE first CUDA runtime call
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);

    int rc = run_compile_and_link(opt, nullptr);
    if (slot_fd >= 0) ::close(slot_fd);
    return rc;
}
