#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <filesystem>
#include <cstdio>
#include <functional>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <set>
#include <stdexcept>
#include <thread>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include "compiler.hpp"
#include "daemon.hpp"
#include "preprocess.hpp"
extern char** environ;

namespace {
using namespace gpucc;
using std::runtime_error;
using std::string;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr auto close_file = [](FILE* f){ fclose(f); };
using File = std::unique_ptr<FILE, decltype(close_file)>;

string preprocess(const string& name, const std::vector<string>& cpp, string& diagnostics) {
    // Use clang -E here. Never pass filenames through a shell.
    // Match gpucc's user-space feature set. In particular, GCC/Clang feature
    // tests otherwise enable unsupported glibc binary128 declarations and
    // __atomic_* builtins in libraries such as SQLite. Clang also
    // advertises SIMD intrinsics that gpucc's scalar front end lacks.
    std::vector<const char*> args{"clang", "-target", "x86_64-unknown-linux-gnu",
        "-E", "-P", "-std=gnu99", "-x", "c", "-Wno-builtin-macro-redefined",
        "-U__GNUC__", "-U__clang__", "-U__clang_major__", "-U__has_extension",
        "-U__has_builtin", "-U__SSE2__", "-U__SSE__", "-U__MMX__"};
    for (auto& s : cpp) args.push_back(s.c_str());
    args.insert(args.end(), {"--", name.c_str(), nullptr});
    int fd[2];
    // Do not let a concurrent clang inherit this pipe's write end and
    // delay EOF until an unrelated translation unit finishes.
#ifdef __APPLE__
    if (pipe(fd)) throw runtime_error("cannot open preprocessor pipe");
#else
    if (pipe2(fd, O_CLOEXEC)) throw runtime_error("cannot open preprocessor pipe");
#endif
    // The daemon may have active Metal and worker threads. Spawn without
    // running user code in a forked copy of the compiler.
    File errors(tmpfile(), close_file);
    if (!errors) {
        close(fd[0]); close(fd[1]);
        throw runtime_error("cannot capture preprocessor diagnostics");
    }
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    pid_t pid;
    if (!rc) {
        rc = posix_spawn_file_actions_addclose(&actions, fd[0]);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, fd[1], STDOUT_FILENO);
        if (!rc) rc = posix_spawn_file_actions_addclose(&actions, fd[1]);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, fileno(errors.get()), STDERR_FILENO);
        posix_spawnattr_t attr;
        if (!rc) rc = posix_spawnattr_init(&attr);
        if (!rc) {
#ifdef __APPLE__
            rc = posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
#endif
            if (!rc) rc = posix_spawnp(&pid, "clang", &actions, &attr, const_cast<char* const*>(args.data()), environ);
            posix_spawnattr_destroy(&attr);
        }
        posix_spawn_file_actions_destroy(&actions);
    }
    close(fd[1]);
    if (rc) { close(fd[0]); throw runtime_error("cannot start clang"); }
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
    rewind(errors.get());
    while (auto len = fread(buf, 1, sizeof(buf), errors.get())) {
        diagnostics.append(buf, len);
        if (diagnostics.size() >= (4 << 20)) break;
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
    size_t epoch = 0, active = 0, limit = 0, count = 0;
    std::atomic<size_t> next{0};
    bool stop = false;
    std::function<void(size_t)> job;
    std::exception_ptr error;

    void loop(size_t id, size_t seen) {
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock, [&]{ return stop || (active && id < limit && seen != epoch); });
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
    void reserve(size_t n) {
        std::lock_guard lock(mutex);
        limit = n;
        while (n > 1 && threads.size() < n)
            threads.emplace_back([this, id=threads.size(), seen=epoch]{ loop(id, seen); });
    }
    ~Workers() {
        { std::lock_guard lock(mutex); stop = true; }
        ready.notify_all();
        for (auto& t : threads) t.join();
    }
    void run(size_t n, std::function<void(size_t)> fn) {
        if (limit <= 1) {
            for (size_t i = 0; i < n; ++i) fn(i);
            return;
        }
        std::unique_lock lock(mutex);
        count = n; next = 0; job = std::move(fn);
        error = nullptr; active = limit; ++epoch;
        ready.notify_all();
        done.wait(lock, [&]{ return !active; });
        job = {};
        if (error) std::rethrow_exception(error);
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size()/2] + v[(v.size()-1)/2]) * 0.5;
}

struct Session {
    Batch batch;
    HeaderCache cache;
    struct Estimate {
        double ms = 0;
        uint32_t tokens = 0, ops = 0;
    };
    // Hints may be stale (even the same relative name in another cwd).
    // They affect worker order and initial capacities only.
    std::unordered_map<string, Estimate> hints;
    Workers workers;
    std::vector<UnitIR> programs;
#ifdef __APPLE__
    std::unique_ptr<MetalBackend> gpu;
#endif
};

void run(Session& session, const Request& argv, string& result, string& diagnostics) {
    const size_t argc = argv.size();
    const auto start = Clock::now();
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
    unsigned copies = 1, repeat = 0;
    uint32_t flags = 0;
    bool native = false, check = false, lex_only = false, index_only = false, host_codegen = false;
#ifdef __APPLE__
    bool metal = true;
#else
    bool metal = false;
#endif
    string out;
    std::vector<string> files, cpp;
    for (size_t i = 1; i < argc; ++i) {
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
        if (arg == "--daemon-sock") { value(); continue; }
        if (arg == "-o") out = value();
        else if (arg == "-c") continue;
        else if (arg == "-j") jobs = number();
        else if (arg == "--cpu") metal = false;
        else if (arg == "--metal") metal = true;
        else if (arg == "--native-pp") native = true;
        else if (arg == "--host-codegen") host_codegen = true;
        else if (arg == "-mcmodel=kernel") flags |= CF_KERNEL_MODEL;
        else if (arg == "-mno-sse") flags |= CF_NO_SSE;
        else if (arg == "-funsigned-char") flags |= CF_UNSIGNED_CHAR;
        else if (arg == "--check") check = true;
        else if (arg == "--lex-only") lex_only = true;
        else if (arg == "--index-only") index_only = true;
        else if (arg == "--bench") repeat = number();
        else if (arg == "--copies") copies = number();
        else if (arg == "-I" || arg == "-D") cpp.push_back(arg + value());
        else if (arg.rfind("-I", 0) == 0 || arg.rfind("-D", 0) == 0) cpp.push_back(arg);
        else if (arg == "-h" || arg == "--help") {
            result = "gpucc [--metal|--cpu] [--host-codegen] [--native-pp] [-j N] [-Ipath] [-Dname] [-c] file.c|file.i ... [-o file.o]\n"
                         "      [-mcmodel=kernel] [-mno-sse] [-funsigned-char]\n"
                         "      [--check] [--lex-only|--index-only] [--bench N [--copies N]]\n"
                         "gpucc --daemon [--daemon-sock PATH]  (use gpucc-client to submit or stop)\n"
                         "Target Linux x86-64 ELF. --bench skips object writes.\n";
            return;
        } else if (arg[0] == '-') throw runtime_error("unknown option " + arg);
        else files.push_back(arg);
    }
    if (files.empty()) throw runtime_error("no input files (see --help)");
    if (index_only && lex_only) throw runtime_error("choose one stopping stage");
    const bool codegen = !lex_only && !index_only;
    if (!out.empty() && (files.size() != 1 || !codegen || repeat)) throw runtime_error("invalid -o");
    if (!repeat && copies != 1) throw runtime_error("--copies requires --bench");
    if (jobs > 256) throw runtime_error("too many workers");
    std::vector<string> sources(files.size());
    std::vector<fs::path> outputs;
    bool fresh = true;
    if (codegen && !repeat) {
        std::set<fs::path> unique;
        for (const auto& file : files) {
            fs::path path = out.empty() ? fs::path(file).filename().replace_extension(".o") : fs::path(out);
            if (!unique.insert(path).second) throw runtime_error("duplicate output " + path.string());
            if (fs::exists(path)) {
                fresh = false;
                if (fs::equivalent(file, path)) throw runtime_error("output would overwrite input " + file);
            }
            outputs.push_back(path);
        }
    }
    if (flags & CF_UNSIGNED_CHAR) cpp.push_back("-funsigned-char");
    if (flags & CF_NO_SSE) cpp.push_back("-mno-sse");
    if (flags & CF_KERNEL_MODEL) cpp.push_back("-mcmodel=kernel");
    auto& workers = session.workers;
    std::vector<size_t> sizes(files.size()), raw;
    for (size_t i = 0; i < files.size(); ++i) {
        if (fs::path(files[i]).extension() == ".i") sizes[i] = fs::file_size(files[i]);
        else raw.push_back(i);
    }
    native = native && !raw.empty();
    auto& b = session.batch;
#ifdef __APPLE__
    if (metal && !session.gpu) session.gpu = std::make_unique<MetalBackend>(b);
#endif
    const auto pp_start = Clock::now();
    std::vector<PpPlan> plans(native ? files.size() : 0);
    if (!raw.empty()) {
        // Limit concurrent Clang processes and open descriptors. The
        // in-process path shares immutable headers among all workers.
        if (native) session.cache.begin(cpp);
        workers.reserve(std::min<size_t>({raw.size(), jobs, native ? jobs : 8u}));
        std::vector<string> messages(raw.size());
        std::vector<std::exception_ptr> failures(raw.size());
        workers.run(raw.size(), [&](size_t k) {
            auto i = raw[k];
            try {
                if (native) {
                    session.cache.plan(files[i], plans[i], messages[k]);
                    if (!metal) sources[i] = plans[i].render();
                } else sources[i] = preprocess(files[i], cpp, messages[k]);
                sizes[i] = sources[i].size();
            } catch (...) {
                failures[k] = std::current_exception();
            }
        });
        if (native) session.cache.finish();
        for (size_t k = 0; k < raw.size(); ++k) {
            diagnostics.append(messages[k], 0, (4 << 20) - diagnostics.size());
            if (failures[k]) std::rethrow_exception(failures[k]);
        }
    }
    size_t candidates = 0;
    for (auto& p : plans) candidates += p.candidates;
    MetalStats gpu;
    double pp_gpu = 0;
#ifdef __APPLE__
    // Mixed input needs host writes between expansion and lexing. Bench
    // mode deliberately expands once, then times repeated front ends.
    if (native && metal)
        pp_gpu = session.gpu->preprocess(plans, sizes, copies, !repeat && raw.size() == files.size(), gpu);
#endif
    const auto pp_end = Clock::now();
    b.layout(sizes, copies);
    if (!lex_only && !metal) {
        if (b.match.size() < b.ts.cap_tokens) b.match.resize(b.ts.cap_tokens);
        b.ts.d_match = b.match.data();
    }
    bool lower = metal && codegen && !host_codegen;
#ifdef __APPLE__
    if (metal) gpu.allocations += session.gpu->prepare(!lex_only);
#else
    if (metal) throw runtime_error("Metal requires macOS");
#endif
    if (!metal) b.host_storage();
    const size_t n = b.units.size();
    jobs = std::min<size_t>(jobs, n);
    workers.reserve(jobs);
    if (!gpu.pp_fused) {
        // Raw native Metal units already occupy their final input slices.
        workers.run(files.size(), [&](size_t i){
            char* dest = b.ts.d_src + b.units[i].pp_off;
            if (fs::path(files[i]).extension() == ".i") {
                // Read the whole file directly into its slice. The macOS
                // filebuf path spends most of a large batch copying input.
                File in(fopen(files[i].c_str(), "rb"), close_file);
                if (!in || fread(dest, 1, sizes[i], in.get()) != sizes[i] ||
                    fgetc(in.get()) != EOF || ferror(in.get()))
                    throw runtime_error("cannot read input or size changed: " + files[i]);
            } else if (native && metal) {
                if (check) {
                    auto ref = plans[i].render();
                    if (sizes[i] != ref.size() || memcmp(dest, ref.data(), sizes[i]))
                        throw runtime_error("Metal preprocessor mismatch: " + files[i]);
                }
            } else memcpy(dest, sources[i].data(), sizes[i]);
            if (memchr(dest, 0, sizes[i])) throw runtime_error("embedded NUL in " + files[i]);
            dest[sizes[i]] = 0;
        });
        size_t bytes = b.ts.src_size / copies;
        for (size_t j = 1; j < copies; ++j)
            memcpy(b.ts.d_src + bytes*j, b.ts.d_src, bytes);
        memset(b.ts.d_src + b.ts.src_size, 0, 16);
    }
    std::vector<Bytes> objects(n);
    std::vector<CompileStats> counts(n);
    auto& programs = session.programs;
    std::vector<size_t> selected(check && lower ? n : 0);
    std::vector<double> totals, lex, device, lowering, record, staging, lower_wall, elf_prep, assembly;
    size_t ir_ops = 0, staged_ops = 0;
    // Start expensive TUs early, especially those needing an external
    // assembler. The history affects scheduling only, never input order.
    const bool schedule = codegen && n > jobs && jobs > 1;
    std::vector<size_t> order(schedule ? n : 0);
    std::vector<double> cost(order.size());
    const auto prepared = Clock::now();
    auto ms = [](auto a, auto z){ return std::chrono::duration<double,std::milli>(z-a).count(); };
    for (unsigned pass = 0; pass <= repeat; ++pass) {
        const auto t0 = Clock::now();
        double gpu_ms = 0, lower_ms = 0, stage_ms = 0, prep_ms = 0;
        auto prepare_codegen = [&] {
            if (!pass && (schedule || lower)) {
                if (lower) programs.resize(n);
                if (session.hints.size() + files.size() > 4096) session.hints.clear();
                std::iota(order.begin(), order.end(), 0);
                for (size_t i = 0; i < n; ++i) {
                    auto it = session.hints.find(files[i % files.size()]);
                    Session::Estimate estimate;
                    if (it != session.hints.end()) estimate = it->second;
                    if (schedule) cost[i] = estimate.ms;
                    if (lower) {
                        programs[i].tokens = estimate.tokens;
                        programs[i].capacity = estimate.ops;
                    }
                }
            }
            if (schedule) {
                std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
                    return cost[i] > cost[j];
                });
            }
#ifdef __APPLE__
            if (lower) session.gpu->map_ir(programs);
#endif
        };
#ifdef __APPLE__
        // These tasks need no lexer outputs. The encoder reads its own
        // staged copies of the preprocessing data throughout this work.
        if (metal) gpu_ms = session.gpu->run(gpu, [&] {
            prepare_codegen();
            if (gpu.pp_fused && check)
                workers.run(n, [&](size_t i){ sources[i] = plans[i].render(); });
            plans.clear();
        });
#endif
        workers.run(n, [&](size_t i){
            if (gpu.pp_fused && check) {
                const auto& td = b.units[i];
                if (td.pp_len != sources[i].size() ||
                    memcmp(b.ts.d_src + td.pp_off, sources[i].data(), td.pp_len))
                    throw runtime_error("Metal preprocessor mismatch: " + files[i]);
            }
            if (metal) b.finish_metal(i);
            else b.lex_cpu(i);
        });
        if (!metal && !lex_only) workers.run(n, [&](size_t i){ b.index_tokens(i); });
        auto t1 = Clock::now();
        if (!metal) prepare_codegen();
        if (codegen) workers.run(n, [&](size_t k){
            auto i = schedule ? order[k] : k;
            auto start_unit = schedule ? Clock::now() : t1;
            try {
                objects[i] = compile(b.ts, b.units[i], flags, lower ? &programs[i] : nullptr, counts[i]);
                if (schedule) cost[i] = ms(start_unit, Clock::now());
            } catch (const std::exception& e) {
                throw runtime_error(files[i % files.size()] + ": " + e.what());
            }
        });
        auto recorded = Clock::now();
        auto lowered = recorded;
#ifdef __APPLE__
        if (lower) {
            auto stats = session.gpu->lower(programs, gpu, [&] {
                auto begin = Clock::now();
                workers.run(n, [&](size_t i){ programs[i].prepare_elf(); });
                prep_ms = ms(begin, Clock::now());
            });
            lower_ms = stats.gpu_ms;
            stage_ms = stats.stage_ms;
            ir_ops = stats.ops;
            staged_ops = stats.staged;
            lowered = Clock::now();
            workers.run(n, [&](size_t i){
                try {
                    objects[i] = programs[i].assemble(b.ts.d_src);
                } catch (const std::exception& e) {
                    throw runtime_error(files[i % files.size()] + ": " + e.what());
                }
            });
        }
#endif
        auto t2 = Clock::now();
        if (!pass && check) workers.run(n, [&](size_t i){
            b.verify(i);
            if (lower) {
                // Count only final, submitted operations. Recording a count
                // before constant folding would include discarded expressions.
                const auto& u = programs[i];
                if (u.count) {
                    selected[i] = std::count_if(u.mapped, u.mapped + u.count, [](const IrOp& op) {
                        return op.op == IR_INT_CAST || op.op == IR_INT_BINARY || op.op == IR_INT_IMM;
                    });
                }
                CompileStats reference;
                if (objects[i] != compile(b.ts, b.units[i], flags, nullptr, reference))
                    throw runtime_error("GPU codegen differs from host for " + files[i % files.size()]);
            }
        });
        if (!pass && repeat) continue;
        lex.push_back(ms(t0, t1));
        totals.push_back(ms(t0, t2));
        device.push_back(gpu_ms+lower_ms);
        lowering.push_back(lower_ms);
        record.push_back(ms(t1, recorded));
        staging.push_back(stage_ms);
        elf_prep.push_back(prep_ms);
        lower_wall.push_back(ms(recorded, lowered));
        assembly.push_back(ms(lowered, t2));
    }
    if ((schedule || lower) && files.size() <= 4096) {
        for (size_t i = 0; i < files.size(); ++i) {
            auto& estimate = session.hints[files[i]];
            if (schedule) estimate.ms = cost[i];
            if (lower) {
                estimate.tokens = b.units[i].tok_count;
                estimate.ops = programs[i].count;
            }
        }
    }
    const auto compiled = Clock::now();
    if (codegen && !repeat) {
        // Only publish after all codegen and verification have succeeded.
        // Exclusive creation prevents aliases on case-insensitive volumes
        // from racing one another. Keep overwrites in input order.
        const bool parallel = fresh && n > 1 && jobs > 1;
        auto write_object = [&](size_t i) {
            const auto& path = outputs[i];
            int fd = open(path.c_str(), O_WRONLY | O_CLOEXEC | O_CREAT | (parallel ? O_EXCL : O_TRUNC), 0666);
            if (fd < 0) throw runtime_error("cannot open " + path.string() + ": " + strerror(errno));
            const auto& obj = objects[i];
            size_t done = 0;
            while (done < obj.size()) {
                auto wrote = write(fd, obj.data() + done, obj.size() - done);
                if (wrote < 0 && errno == EINTR) continue;
                if (wrote <= 0) break;
                done += wrote;
            }
            if (close(fd) || done != obj.size()) throw runtime_error("cannot write " + path.string());
        };
        if (parallel) {
            // Above four writers directory contention dominated on APFS.
            workers.reserve(std::min(jobs, 4u));
            workers.run(n, write_object);
        } else {
            for (size_t i = 0; i < n; ++i) write_object(i);
        }
    }
    double write_ms = ms(compiled, Clock::now());
    size_t functions = 0, assembled = 0, external = 0;
    for (auto c : counts) {
        functions += c.functions;
        assembled += c.assembled;
        external += c.external;
    }
    size_t tokens = 0;
    for (auto& td : b.units) tokens += td.tok_count;
    double mb = (b.ts.src_size - n) / 1e6;
    char line[1024];
    snprintf(line, sizeof(line), "%s jobs=%u units=%zu bytes=%zu tokens=%zu samples=%zu gpu_ms=%.3f front_ms=%.3f "
           "front_MB/s=%.2f total_ms=%.3f MB/s=%.2f setup_ms=%.3f wall_ms=%.3f metal_allocs=%zu gpu_functions=%zu functions=%zu asm_functions=%zu asm_external_tus=%zu lower_ms=%.3f write_ms=%.3f%s\n",
           metal ? "metal" : "cpu", jobs, n, b.ts.src_size-n, tokens, totals.size(),
           median(device), median(lex), 1000*mb/median(lex), median(totals), 1000*mb/median(totals),
           ms(start,prepared), ms(start,Clock::now()), gpu.allocations, lower ? functions-assembled : size_t(0), functions, assembled, external, median(lowering), write_ms, check ? " verified" : "");
    result = line;
    snprintf(line, sizeof(line), " metal_submits=%zu metal_wait_ms=%.3f pp_fused=%d",
             gpu.submissions, gpu.wait_ms, int(gpu.pp_fused));
    result.insert(result.size()-1, line);
    if (lower) {
        snprintf(line, sizeof(line), " ir_ops=%zu staged_ops=%zu record_ms=%.3f stage_ms=%.3f lower_wall_ms=%.3f elf_prep_ms=%.3f elf_ms=%.3f",
                 ir_ops, staged_ops, median(record), median(staging), median(lower_wall), median(elf_prep), median(assembly));
        result.insert(result.size()-1, line);
    }
    if (!raw.empty()) {
        snprintf(line, sizeof(line), " pp=%s pp_ms=%.3f pp_gpu_ms=%.3f pp_candidates=%zu pp_headers=%zu pp_hits=%zu",
                 native ? "native" : "clang", ms(pp_start, pp_end), pp_gpu, candidates,
                 native ? session.cache.headers() : 0, native ? session.cache.hits() : 0);
        result.insert(result.size()-1, line);
    }
    if (!selected.empty()) {
        size_t count = 0;
        for (size_t k : selected) count += k;
        result.insert(result.size() - 1, " gpu_integer_ops=" + std::to_string(count));
    }
}
} // namespace

int main(int argc, char** argv) {
    Session session;
    string out, err;
    try {
        Request args(argv, argv+argc);
        if (argc >= 2 && args[1] == "--daemon") {
            const char* env = getenv("GPUCC_DAEMON_SOCK");
            string path = env && *env ? env : "/tmp/gpucc_metal_" + std::to_string(getuid()) + ".sock";
            if (argc == 4 && args[2] == "--daemon-sock") path = args[3];
            else if (argc != 2) throw runtime_error("usage: gpucc --daemon [--daemon-sock PATH]");
            serve(path, [&](const Request& request, string& output, string& errors){
                run(session, request, output, errors);
            });
        } else {
            run(session, args, out, err);
            std::cout << out;
            std::cerr << err;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << err << "gpucc: " << e.what() << "\n";
        return 1;
    }
}
