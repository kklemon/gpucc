#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>
#include "compiler.hpp"

namespace {
using namespace gpucc;
using std::runtime_error;
using std::string;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

string read_source(const string& name, const std::vector<string>& cpp) {
    if (fs::path(name).extension() == ".i") {
        std::ifstream in(name, std::ios::binary);
        if (!in) throw runtime_error("cannot open " + name);
        auto size = fs::file_size(name);
        if (size >= (1u << 30)) throw runtime_error("input too large");
        string result(size, 0);
        if (!in.read(result.data(), size)) throw runtime_error("cannot read " + name);
        return result;
    }
    // Only the preprocessor is external. Never pass filenames through a shell.
    // Match gpucc's user-space feature set. In particular, GCC/Clang feature
    // tests otherwise enable unsupported glibc binary128 declarations and
    // __atomic_* builtins in libraries such as SQLite.
    std::vector<const char*> args{"clang", "-target", "x86_64-unknown-linux-gnu",
        "-E", "-P", "-std=gnu99", "-x", "c", "-Wno-builtin-macro-redefined",
        "-U__GNUC__", "-U__clang__", "-U__clang_major__", "-U__has_extension"};
    for (auto& s : cpp) args.push_back(s.c_str());
    args.insert(args.end(), {"--", name.c_str(), nullptr});
    int fd[2];
    if (pipe(fd)) throw runtime_error("cannot open preprocessor pipe");
    pid_t pid = fork();
    if (!pid) {
        close(fd[0]);
        if (dup2(fd[1], STDOUT_FILENO) < 0) _exit(126);
        close(fd[1]);
        execvp("clang", const_cast<char* const*>(args.data()));
        _exit(127);
    }
    close(fd[1]);
    if (pid < 0) { close(fd[0]); throw runtime_error("fork failed"); }
    string result;
    char buf[16384];
    ssize_t n;
    while ((n = read(fd[0], buf, sizeof(buf))) != 0) {
        if (n < 0) { if (errno == EINTR) continue; break; }
        result.append(buf, n);
    }
    close(fd[0]);
    int status;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) throw runtime_error("waitpid failed");
    }
    if (n < 0 || !WIFEXITED(status) || WEXITSTATUS(status))
        throw runtime_error("preprocessing failed for " + name);
    return result;
}

// Reuse compiler scratch across benchmark iterations. Jobs own disjoint TUs.
class Workers {
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable ready, done;
    size_t epoch = 0, active = 0, count = 0;
    std::atomic<size_t> next{0};
    bool stop = false;
    std::function<void(size_t)> job;
    std::exception_ptr error;

    void loop() {
        std::unique_lock lock(mutex);
        size_t seen = 0;
        for (;;) {
            ready.wait(lock, [&]{ return stop || seen != epoch; });
            if (stop) return;
            seen = epoch;
            lock.unlock();
            try {
                for (size_t i; (i = next++) < count;) job(i);
            } catch (...) {
                std::lock_guard guard(mutex);
                if (!error) error = std::current_exception();
            }
            lock.lock();
            if (!--active) done.notify_one();
        }
    }
public:
    explicit Workers(size_t n) {
        if (n <= 1) return;
        try {
            while (n--) threads.emplace_back([this]{ loop(); });
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~Workers() { shutdown(); }
    void shutdown() {
        { std::lock_guard lock(mutex); stop = true; }
        ready.notify_all();
        for (auto& t : threads) t.join();
    }
    void run(size_t n, std::function<void(size_t)> fn) {
        if (threads.empty()) {
            for (size_t i = 0; i < n; ++i) fn(i);
            return;
        }
        std::unique_lock lock(mutex);
        count = n; next = 0; job = std::move(fn);
        active = threads.size(); ++epoch;
        ready.notify_all();
        done.wait(lock, [&]{ return !active; });
        if (error) std::rethrow_exception(error);
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size()/2] + v[(v.size()-1)/2]) * 0.5;
}

int run(int argc, char** argv) {
    const auto start = Clock::now();
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
    unsigned copies = 1, repeat = 0;
    uint32_t flags = 0;
    bool check = false, lex_only = false;
#ifdef __APPLE__
    bool metal = true;
#else
    bool metal = false;
#endif
    string out;
    std::vector<string> files, cpp;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        auto value = [&]() -> string {
            if (++i == argc) throw runtime_error("missing argument to " + arg);
            return argv[i];
        };
        auto number = [&] {
            string s = value();
            size_t end;
            int n = std::stoi(s, &end);
            if (n < 1 || end != s.size()) throw runtime_error("invalid count for " + arg);
            return unsigned(n);
        };
        if (arg == "-o") out = value();
        else if (arg == "-c") continue;
        else if (arg == "-j") jobs = number();
        else if (arg == "--cpu") metal = false;
        else if (arg == "--metal") metal = true;
        else if (arg == "-mcmodel=kernel") flags |= CF_KERNEL_MODEL;
        else if (arg == "-mno-sse") flags |= CF_NO_SSE;
        else if (arg == "-funsigned-char") flags |= CF_UNSIGNED_CHAR;
        else if (arg == "--check") check = true;
        else if (arg == "--lex-only") lex_only = true;
        else if (arg == "--bench") repeat = number();
        else if (arg == "--copies") copies = number();
        else if (arg == "-I" || arg == "-D") cpp.push_back(arg + value());
        else if (arg.rfind("-I", 0) == 0 || arg.rfind("-D", 0) == 0) cpp.push_back(arg);
        else if (arg == "-h" || arg == "--help") {
            std::cout << "gpucc [--metal|--cpu] [-j N] [-Ipath] [-Dname] [-c] file.c|file.i ... [-o file.o]\n"
                         "      [--check] [--lex-only] [--bench N [--copies N]]\n"
                         "Target Linux x86-64 ELF. --bench skips object writes.\n";
            return 0;
        } else if (arg[0] == '-') throw runtime_error("unknown option " + arg);
        else files.push_back(arg);
    }
    if (files.empty()) throw runtime_error("no input files (see --help)");
    if (!out.empty() && (files.size() != 1 || lex_only || repeat)) throw runtime_error("invalid -o");
    if (!repeat && copies != 1) throw runtime_error("--copies requires --bench");
    if (jobs > 256) throw runtime_error("too many workers");
    std::vector<string> sources;
    std::vector<fs::path> outputs;
    if (!lex_only && !repeat) {
        std::set<fs::path> unique;
        for (const auto& file : files) {
            fs::path path = out.empty() ? fs::path(file).filename().replace_extension(".o") : fs::path(out);
            if (!unique.insert(path).second) throw runtime_error("duplicate output " + path.string());
            if (fs::exists(path) && fs::equivalent(file, path))
                throw runtime_error("output would overwrite input " + file);
            outputs.push_back(path);
        }
    }
    if (flags & CF_UNSIGNED_CHAR) cpp.push_back("-funsigned-char");
    if (flags & CF_NO_SSE) cpp.push_back("-mno-sse");
    if (flags & CF_KERNEL_MODEL) cpp.push_back("-mcmodel=kernel");
    for (auto& f : files) sources.push_back(read_source(f, cpp));
    size_t input_size = 0;
    for (const auto& s : sources) input_size += s.size()+1;
    if (input_size * copies >= (1u << 30)) throw runtime_error("split inputs into batches below 1 GiB");
    for (unsigned j = 1; j < copies; ++j)
        for (size_t i = 0; i < files.size(); ++i) sources.push_back(sources[i]);
    Batch b;
    b.init(sources);
    if (!lex_only) {
        b.match.resize(b.ts.cap_tokens);
        b.ts.d_match = b.match.data();
    }
    sources.clear();
#ifdef __APPLE__
    std::unique_ptr<MetalLexer> gpu;
    if (metal) gpu = std::make_unique<MetalLexer>(b);
#else
    if (metal) throw runtime_error("Metal requires macOS");
#endif
    if (!metal) b.host_storage();
    const size_t n = b.units.size();
    jobs = std::min<size_t>(jobs, n);
    Workers workers(jobs);
    std::vector<Bytes> objects(n);
    std::vector<double> totals, lex, device;
    const auto prepared = Clock::now();
    auto ms = [](auto a, auto z){ return std::chrono::duration<double,std::milli>(z-a).count(); };
    for (unsigned pass = 0; pass <= repeat; ++pass) {
        const auto t0 = Clock::now();
        double gpu_ms = 0;
#ifdef __APPLE__
        if (metal) gpu_ms = gpu->run();
#endif
        workers.run(n, [&](size_t i){
            if (metal) b.finish_metal(i);
            else b.lex_cpu(i);
        });
        auto t1 = Clock::now();
        if (!lex_only) workers.run(n, [&](size_t i){
            b.index_tokens(i);
            objects[i] = compile(b.ts, b.units[i], flags);
        });
        auto t2 = Clock::now();
        if (!pass && check) workers.run(n, [&](size_t i){ b.verify(i); });
        if (!pass && repeat) continue;
        lex.push_back(ms(t0, t1));
        totals.push_back(ms(t0, t2));
        device.push_back(gpu_ms);
    }
    if (!lex_only && !repeat) {
        for (size_t i = 0; i < n; ++i) {
            const auto& path = outputs[i];
            std::ofstream stream(path, std::ios::binary);
            stream.write(reinterpret_cast<const char*>(objects[i].data()), objects[i].size());
            stream.close();
            if (!stream) throw runtime_error("cannot write " + path.string());
        }
    }
    size_t tokens = 0;
    for (auto& td : b.units) tokens += td.tok_count;
    double mb = (b.ts.src_size - n) / 1e6;
    printf("%s jobs=%u units=%zu bytes=%zu tokens=%zu samples=%zu gpu_ms=%.3f lex_ms=%.3f "
           "lex_MB/s=%.2f total_ms=%.3f MB/s=%.2f setup_ms=%.3f wall_ms=%.3f%s\n",
           metal ? "metal" : "cpu", jobs, n, b.ts.src_size-n, tokens, totals.size(),
           median(device), median(lex), 1000*mb/median(lex), median(totals), 1000*mb/median(totals),
           ms(start,prepared), ms(start,Clock::now()), check ? " verified" : "");
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try { return run(argc,argv); }
    catch (const std::exception& e) { fprintf(stderr, "gpucc: %s\n", e.what()); return 1; }
}
