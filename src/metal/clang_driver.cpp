#include "clang_driver.hpp"
#include "arm64_macho.hpp"
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

extern char** environ;

namespace gpucc {
using std::runtime_error;
using std::string;
namespace fs = std::filesystem;

constexpr auto close_file = [](FILE* f){ fclose(f); };
using File = std::unique_ptr<FILE, decltype(close_file)>;

static string run_clang(const std::vector<const char*>& args, string& diagnostics, const string& failure) {
    int fd[2];
    // Do not let a concurrent clang inherit this pipe's write end and
    // delay EOF until an unrelated translation unit finishes.
#ifdef __APPLE__
    if (pipe(fd)) throw runtime_error("cannot open clang pipe");
#else
    if (pipe2(fd, O_CLOEXEC)) throw runtime_error("cannot open clang pipe");
#endif
    // The daemon may have active Metal and worker threads. Spawn without
    // running user code in a forked copy of the compiler.
    File errors(tmpfile(), close_file);
    if (!errors) {
        close(fd[0]); close(fd[1]);
        throw runtime_error("cannot capture clang diagnostics");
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
        throw runtime_error(failure);
    return result;
}

string clang_input(const string& name, const std::vector<string>& cpp, string& diagnostics,
                   bool arm64, bool assembly, bool arm_linux) {
    // Clang only preprocesses C. Standalone assembler sources use the
    // integrated assembler, with preprocessing for uppercase .S.
    // Never pass filenames through a shell.
    // Match gpucc's user-space feature set. In particular, GCC/Clang feature
    // tests otherwise enable unsupported glibc binary128 declarations and
    // __atomic_* builtins in libraries such as SQLite. Clang also
    // advertises SIMD intrinsics that gpucc's scalar front end lacks.
    std::vector<const char*> args{"clang", "-target", arm_linux ? "aarch64-linux-gnu" : arm64 ? "arm64-apple-macos11" : "x86_64-unknown-linux-gnu"};
    if (assembly) {
        args.insert(args.end(), {"-c", arm_linux ? "-fno-pic" : "-fPIC", "-Qunused-arguments", "-x",
            fs::path(name).extension() == ".S" ? "assembler-with-cpp" : "assembler", "-o", "-"});
    } else args.insert(args.end(), {"-E", "-P", "-std=gnu99", "-x", "c"});
#ifdef __APPLE__
    // Use the same resource directory for Clang preprocessing and native
    // SDK path discovery (-v). Explicit user -I directories take precedence.
    if (arm64 && !arm_linux && !assembly) {
        static const string headers = [] {
            uint32_t size = 0;
            _NSGetExecutablePath(nullptr,&size);
            std::vector<char> path(size);
            if (!size || _NSGetExecutablePath(path.data(),&size)) return string();
            return (fs::canonical(path.data()).parent_path()/"gpucc-include").string();
        }();
        if (!headers.empty()) args.insert(args.end(),{"-isystem",headers.c_str()});
    }
#endif
    if (arm_linux && !assembly) args.insert(args.end(), {"-ffreestanding","-fshort-wchar","-mgeneral-regs-only","-fno-pic"});
    if (!arm64) args.insert(args.end(), {"-Wno-builtin-macro-redefined",
        "-U__GNUC__", "-U__clang__", "-U__clang_major__", "-U__has_extension",
        "-U__has_builtin", "-U__SSE2__", "-U__SSE__", "-U__MMX__"});
    for (auto& s : cpp)
        if (!assembly || s.rfind("-I",0) == 0 || s.rfind("-D",0) == 0 || s.rfind("-F",0) == 0) args.push_back(s.c_str());
    args.insert(args.end(), {"--", name.c_str(), nullptr});
    return run_clang(args,diagnostics,(assembly ? "assembly failed for " : "preprocessing failed for ") + name);
}

void write_object(const fs::path& path, const Bytes& obj, bool exclusive) {
    int fd = open(path.c_str(), O_WRONLY | O_CLOEXEC | O_CREAT | (exclusive ? O_EXCL : O_TRUNC), 0666);
    if (fd < 0) throw runtime_error("cannot open " + path.string() + ": " + strerror(errno));
    size_t done = 0;
    while (done < obj.size()) {
        auto wrote = write(fd, obj.data() + done, obj.size() - done);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) break;
        done += wrote;
    }
    if (close(fd) || done != obj.size()) throw runtime_error("cannot write " + path.string());
}

void DarwinLink::prepare(std::vector<string>& files, const string& name) {
#ifndef __APPLE__
    throw runtime_error("Darwin linking requires macOS");
#else
    output = fs::absolute(name);
    auto status = fs::symlink_status(output);
    if (fs::exists(status) && !fs::is_regular_file(status))
        throw runtime_error("expected regular executable path");
    std::vector<string> sources;
    for (const auto& file : files) {
        if (fs::exists(status) && fs::equivalent(output,file))
            throw runtime_error("executable would overwrite input " + file);
        auto ext = fs::path(file).extension();
        if (ext == ".o" || ext == ".a" || ext == ".dylib" || ext == ".tbd") {
            inputs.push_back(fs::absolute(file).string());
        } else {
            inputs.emplace_back();
            sources.push_back(file);
        }
    }
    files.swap(sources);
#endif
}

void DarwinLink::publish(const std::vector<Bytes>& objects, string& diagnostics) {
    // Keep the private staging directory on the destination filesystem.
    // A failed link cannot truncate an existing executable. Number the
    // temporary objects so equal basenames in different directories work.
    string dir = (output.parent_path()/".gpucc-link-XXXXXX").string();
    if (!mkdtemp(dir.data())) throw runtime_error("cannot stage executable " + output.string());
    struct Cleanup {
        const string& dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir,ec); }
    } cleanup{dir};
    size_t generated = 0;
    for (auto& file : inputs) {
        if (!file.empty()) continue;
        file = dir+"/"+std::to_string(generated)+".o";
        write_object(file,objects.at(generated++),true);
    }
    string executable = dir+"/program";
    std::vector<const char*> args{"clang","-target","arm64-apple-macos11","-o",executable.c_str()};
    for (auto& file : inputs) args.push_back(file.c_str());
    for (auto& opt : options) args.push_back(opt.c_str());
    args.push_back(nullptr);
    auto start = std::chrono::steady_clock::now();
    run_clang(args,diagnostics,"Darwin link failed for "+output.string());
    elapsed = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();

    Bytes header(32);
    File input(fopen(executable.c_str(),"rb"),close_file);
    MachReader reader{header};
    if (!input || fread(header.data(),1,header.size(),input.get()) != header.size() ||
        reader.word(0) != 0xfeedfacf || reader.word(4) != 0x0100000c || reader.word(12) != 2)
        throw runtime_error("expected ARM64 Mach-O executable");
    input.reset();
    if (rename(executable.c_str(),output.c_str())) throw runtime_error("cannot publish " + output.string());
}
} // namespace gpucc
