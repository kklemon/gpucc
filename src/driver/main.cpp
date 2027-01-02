#include "daemon/daemon_ipc.hpp"
#include "driver/cli.hpp"
#include "driver/startup_trace.hpp"
#include "driver/wave_runner.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>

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

    // Enable lazy CUDA module loading BEFORE first CUDA runtime call
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);

    CliOpts opt;
    if (!parse_cli_opts(argc, argv, opt)) {
        print_usage(opt.show_help ? stdout : stderr);
        return opt.show_help ? 0 : 1;
    }

    return run_compile_and_link(opt, nullptr);
}
