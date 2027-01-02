#include "driver/cli.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

CliOpts::CliOpts() : builtin_inc(resolve_builtin_inc()) {}

std::string resolve_builtin_inc() {
    if (const char* env_inc = getenv("GPUCC_INCLUDE_DIR")) {
        if (env_inc[0] && std::filesystem::is_directory(env_inc)) return env_inc;
    }
    char exe[4096];
    ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        std::filesystem::path dir = std::filesystem::path(exe).parent_path();
        std::error_code ec;
        if (std::filesystem::is_directory(dir / ".." / "include", ec)) {
            return std::filesystem::weakly_canonical(dir / ".." / "include", ec).string();
        }
        if (std::filesystem::is_directory(dir / "include", ec)) {
            return (dir / "include").string();
        }
    }
    return "include";
}

std::string fast_stem(const std::string& p) {
    size_t slash = p.find_last_of('/');
    size_t start = (slash == std::string::npos) ? 0 : (slash + 1);
    size_t dot = p.find_last_of('.');
    if (dot != std::string::npos && dot > start) {
        return p.substr(start, dot - start);
    }
    return p.substr(start);
}

std::string replace_ext_with_d(const std::string& p) {
    size_t slash = p.find_last_of('/');
    size_t dot = p.find_last_of('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        return p.substr(0, dot) + ".d";
    }
    return p + ".d";
}

void make_obj_names(
    const std::string& src, const std::string& out_dir,
    uint32_t idx, bool has_dup_stem,
    std::string& out_full, std::string& out_rel)
{
    std::string stem = fast_stem(src);
    if (has_dup_stem) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%04u_", idx);
        out_rel = std::string(buf) + stem + ".o";
    } else {
        out_rel = stem + ".o";
    }
    if (!out_dir.empty()) {
        out_full.reserve(out_dir.size() + 1 + out_rel.size());
        out_full = out_dir;
        if (out_full.back() != '/') out_full.push_back('/');
        out_full.append(out_rel);
    } else {
        out_full = out_rel;
    }
}

bool has_suffix(const std::string& s, const char* suf) {
    size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool is_shared_lib_path(const std::string& s) {
    if (s.empty() || s[0] == '-') return false;
    if (has_suffix(s, ".so")) return true;
    size_t p = s.find(".so.");
    return p != std::string::npos && p > 0;
}

void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: gpucc [options] file1.c [file2.c ...] [obj.o ...] [lib.a ...] [@filelist.txt]\n"
        "\n"
        "Common options:\n"
        "  -o <file>              Output executable (or object file with -c)\n"
        "  -c                     Compile to .o object file(s) without linking\n"
        "  -O0/-O1/-O2/-O3/-Os    Set optimization level (-Ofast enables -O3 + -ffast-math)\n"
        "  -g, -g1, -g0           Emit DWARF debug info (-g/-g2 full, -g1 line-tables-only, -g0 off)\n"
        "  -s, -S                 Strip all symbols (-s/--strip-all) or debug info (-S/--strip-debug)\n"
        "  --outdir <dir>         Write compiled .o files into <dir>\n"
        "  --emit-archive <a.a>   Write compiled objects directly to a GNU ar archive\n"
        "  -I<dir>, -isystem <d>  Add header search path\n"
        "  -D<name[=val]>         Define preprocessor macro\n"
        "  -include <header>      Force-include header before compilation\n"
        "  -l<lib>, -L<dir>       Pass library / search path to linker\n"
        "  -T <script>            Use custom linker script (e.g. vmlinux.lds)\n"
        "  -e <entry>             Set executable entry symbol\n"
        "  --whole-archive        Include all members of subsequent archives\n"
        "  --no-whole-archive     Stop including all members of subsequent archives\n"
        "  --start-group / -(     Start archive rescan group\n"
        "  --end-group / -)       End archive rescan group\n"
        "  --gpu-ld / --host-ld   Use GPU in-VRAM linker (default) or host cc linker\n"
        "  --gpu-kallsyms         Generate Linux kallsyms on GPU during kernel link\n"
        "  --gpu-sorttable        Sort Linux __ex_table + ORC tables on GPU\n"
        "  --emit-bzimage <path>  Package linked vmlinux into bootable x86 bzImage\n"
        "  --linux-tree <dir>     Linux kernel tree path for bzImage packaging\n"
        "  --exclude-archive-objs Exclude specified/compiled objects from input archives\n"
        "  --profile              Print per-stage GPU pipeline timings\n"
        "  -E, --dump-pp          Preprocess only and dump preprocessed source\n"
        "  --dump-tokens          Run frontend and dump token stream + brace matching\n"
        "  --dump-ir              Dump optimized per-function micro-op IR\n"
        "  --verify               Enable frontend brace, IR, and ELF64 verification\n"
        "  --verify-ir            Verify micro-op IR invariants\n"
        "  --verify-elf           Verify emitted ELF64 object file invariants\n"
        "  -h, --help             Show this help message\n"
        "\n"
        "Advanced & daemon options:\n"
        "  --batch-size <N>       Max translation units per GPU wave (default: 96)\n"
        "  --daemon               Run persistent GPU compiler daemon\n"
        "  --client               Compile via resident daemon (or set GPUCC_DAEMON=1)\n"
        "  --daemon-stop          Stop running daemon\n"
        "  --daemon-sock <path>   Custom Unix socket path for daemon\n"
        "  --timeout-ms <N>       Client socket timeout in ms (default: 30000, 0=none)\n"
    );
}

void print_driver_verbose_banner(FILE* fp) {
    fprintf(fp,
        "Target: x86_64-linux-gnu\n"
        "Thread model: posix\n"
        "gcc version 4.2.1 (gpucc)\n");
}

namespace {

std::vector<std::string> discover_sys_lib_dirs(const CliOpts& opt) {
    std::vector<std::string> dirs;
    auto push_if_dir = [&](const std::string& d) {
        struct stat st{};
        if (!d.empty() && ::stat(d.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            if (std::find(dirs.begin(), dirs.end(), d) == dirs.end()) dirs.push_back(d);
        }
    };
    for (const auto& d : opt.lib_dirs) push_if_dir(d);

    // Probe /usr/lib/gcc/x86_64-linux-gnu/<highest_ver>
    const char* gcc_base = "/usr/lib/gcc/x86_64-linux-gnu";
    if (DIR* dp = ::opendir(gcc_base)) {
        std::vector<std::pair<int, std::string>> vers;
        struct dirent* de = nullptr;
        while ((de = ::readdir(dp)) != nullptr) {
            if (de->d_name[0] >= '0' && de->d_name[0] <= '9') {
                vers.emplace_back(atoi(de->d_name), std::string(gcc_base) + "/" + de->d_name);
            }
        }
        ::closedir(dp);
        std::sort(vers.begin(), vers.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        for (const auto& v : vers) push_if_dir(v.second);
    }

    push_if_dir("/usr/lib/x86_64-linux-gnu");
    push_if_dir("/lib/x86_64-linux-gnu");
    push_if_dir("/usr/lib64");
    push_if_dir("/usr/lib");
    push_if_dir("/lib");
    return dirs;
}

std::string find_file_in_dirs(const std::string& name, const std::vector<std::string>& dirs) {
    if (name.empty()) return name;
    for (const auto& d : dirs) {
        std::string cand = d;
        if (!cand.empty() && cand.back() != '/') cand.push_back('/');
        cand.append(name);
        struct stat st{};
        if (::stat(cand.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            return cand;
        }
    }
    return name;
}

std::string find_prog_in_path(const std::string& name) {
    if (name.empty()) return name;
    auto check_dir = [&](const std::string& d) -> std::string {
        if (d.empty()) return "";
        std::string cand = d;
        if (cand.back() != '/') cand.push_back('/');
        cand.append(name);
        struct stat st{};
        if (::stat(cand.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(cand.c_str(), X_OK) == 0) {
            return cand;
        }
        return "";
    };
    if (const char* path_env = getenv("PATH")) {
        const char* p = path_env;
        while (*p) {
            const char* c = strchr(p, ':');
            std::string dir = c ? std::string(p, (size_t)(c - p)) : std::string(p);
            std::string hit = check_dir(dir);
            if (!hit.empty()) return hit;
            if (!c) break;
            p = c + 1;
        }
    }
    std::string hit = check_dir("/usr/bin");
    if (!hit.empty()) return hit;
    hit = check_dir("/bin");
    if (!hit.empty()) return hit;
    return name;
}

} // namespace

int handle_driver_query(const CliOpts& opt) {
    if (opt.query_version) {
        printf("gpucc (GCC-compatible GPU C Compiler) 4.2.1\n");
        fflush(stdout);
        return 0;
    }
    if (opt.query_dumpversion) {
        printf("4.2.1\n");
        fflush(stdout);
        return 0;
    }
    if (opt.query_dumpmachine || opt.query_print_multiarch) {
        printf("x86_64-linux-gnu\n");
        fflush(stdout);
        return 0;
    }
    if (opt.query_print_search_dirs) {
        auto lib_dirs = discover_sys_lib_dirs(opt);
        std::string install_dir = (!lib_dirs.empty() && lib_dirs[0].find("/usr/lib/gcc/") == 0)
                                      ? (lib_dirs[0] + "/")
                                      : "/usr/lib/gcc/x86_64-linux-gnu/13/";
        std::string libs_joined;
        for (size_t i = 0; i < lib_dirs.size(); i++) {
            if (i > 0) libs_joined.push_back(':');
            libs_joined.append(lib_dirs[i]);
            if (libs_joined.back() != '/') libs_joined.push_back('/');
        }
        printf("install: %s\nprograms: =/usr/bin/:/bin/\nlibraries: =%s\n",
               install_dir.c_str(), libs_joined.c_str());
        fflush(stdout);
        return 0;
    }
    if (opt.query_print_libgcc) {
        auto lib_dirs = discover_sys_lib_dirs(opt);
        std::string hit = find_file_in_dirs("libgcc.a", lib_dirs);
        printf("%s\n", hit.c_str());
        fflush(stdout);
        return 0;
    }
    if (!opt.query_print_file_name.empty()) {
        auto lib_dirs = discover_sys_lib_dirs(opt);
        std::string hit = find_file_in_dirs(opt.query_print_file_name, lib_dirs);
        printf("%s\n", hit.c_str());
        fflush(stdout);
        return 0;
    }
    if (!opt.query_print_prog_name.empty()) {
        std::string hit = find_prog_in_path(opt.query_print_prog_name);
        printf("%s\n", hit.c_str());
        fflush(stdout);
        return 0;
    }
    if (opt.query_verbose) {
        print_driver_verbose_banner(stderr);
        fflush(stderr);
        return 0;
    }
    return 0;
}

namespace {

struct LinkParseState {
    bool whole_archive = false;
    bool in_group      = false;
};

void record_input_file(
    const std::string& path, CliOpts& opt, const LinkParseState& st,
    const std::string& cur_x_lang = "")
{
    bool force_c = (cur_x_lang == "c" || cur_x_lang == "c-header" || cur_x_lang == "cpp-output");
    if (!force_c && (has_suffix(path, ".o") || has_suffix(path, ".lo"))) {
        opt.link_inputs.push_back(path);
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::ObjectFile, path, UINT32_MAX, st.whole_archive, st.in_group
        });
    } else if (!force_c && has_suffix(path, ".a")) {
        opt.link_inputs.push_back(path);
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::ArchiveFile, path, UINT32_MAX, st.whole_archive, st.in_group
        });
    } else if (!force_c && is_shared_lib_path(path)) {
        opt.link_inputs.push_back(path);
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::SharedLib, path, UINT32_MAX, st.whole_archive, st.in_group
        });
    } else {
        uint32_t tu_idx = (uint32_t)opt.inputs.size();
        opt.inputs.push_back(path);
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::CompiledTu, path, tu_idx, st.whole_archive, st.in_group
        });
    }
}

// Parse a single linker-domain option token (either direct or unpacked from -Wl,...).
// Returns true if the token was consumed as a linker option/item.
bool parse_linker_token(
    const std::string& a,
    const std::vector<std::string>& stream,
    size_t& idx,
    bool from_wl,
    CliOpts& opt,
    LinkParseState& st)
{
    auto has_next = [&]() -> bool { return idx + 1 < stream.size(); };

    if (a == "--whole-archive") {
        st.whole_archive = true;
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::WholeArchive, "", UINT32_MAX, true, st.in_group
        });
        opt.link_flags.push_back("-Wl,--whole-archive");
        return true;
    }
    if (a == "--no-whole-archive") {
        st.whole_archive = false;
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::NoWholeArchive, "", UINT32_MAX, false, st.in_group
        });
        opt.link_flags.push_back("-Wl,--no-whole-archive");
        return true;
    }
    if (a == "--start-group" || a == "-(") {
        st.in_group = true;
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::StartGroup, "", UINT32_MAX, st.whole_archive, true
        });
        opt.link_flags.push_back("-Wl,--start-group");
        return true;
    }
    if (a == "--end-group" || a == "-)") {
        st.in_group = false;
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::EndGroup, "", UINT32_MAX, st.whole_archive, false
        });
        opt.link_flags.push_back("-Wl,--end-group");
        return true;
    }
    if (a == "-T" && has_next()) {
        opt.linker_script = stream[++idx];
        opt.link_flags.push_back("-Wl,-T," + opt.linker_script);
        return true;
    }
    if (a.rfind("-T", 0) == 0 && a.size() > 2 &&
        a.rfind("-Ttext", 0) != 0 && a.rfind("-Tdata", 0) != 0 && a.rfind("-Tbss", 0) != 0) {
        opt.linker_script = a.substr(2);
        opt.link_flags.push_back("-Wl,-T," + opt.linker_script);
        return true;
    }
    if (a == "--script" && has_next()) {
        opt.linker_script = stream[++idx];
        opt.link_flags.push_back("-Wl,-T," + opt.linker_script);
        return true;
    }
    if (a.rfind("--script=", 0) == 0) {
        opt.linker_script = a.substr(9);
        opt.link_flags.push_back("-Wl,-T," + opt.linker_script);
        return true;
    }
    if (a == "-e" && has_next()) {
        opt.entry_symbol = stream[++idx];
        opt.link_flags.push_back("-Wl,-e," + opt.entry_symbol);
        return true;
    }
    if (from_wl && a.rfind("-e", 0) == 0 && a.size() > 2 && a.rfind("-export", 0) != 0) {
        opt.entry_symbol = a.substr(2);
        opt.link_flags.push_back("-Wl,-e," + opt.entry_symbol);
        return true;
    }
    if (a == "--entry" && has_next()) {
        opt.entry_symbol = stream[++idx];
        opt.link_flags.push_back("-Wl,-e," + opt.entry_symbol);
        return true;
    }
    if (a.rfind("--entry=", 0) == 0) {
        opt.entry_symbol = a.substr(8);
        opt.link_flags.push_back("-Wl,-e," + opt.entry_symbol);
        return true;
    }
    if (a == "-L" && has_next()) {
        std::string dir = stream[++idx];
        opt.lib_dirs.push_back(dir);
        opt.link_flags.push_back("-L" + dir);
        return true;
    }
    if (a.rfind("-L", 0) == 0 && a.size() > 2) {
        std::string dir = a.substr(2);
        opt.lib_dirs.push_back(dir);
        opt.link_flags.push_back(a);
        return true;
    }
    if (a == "-l" && has_next()) {
        std::string lib = stream[++idx];
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::LibraryFlag, lib, UINT32_MAX, st.whole_archive, st.in_group
        });
        opt.link_flags.push_back("-l" + lib);
        return true;
    }
    if (a.rfind("-l", 0) == 0 && a.size() > 2) {
        std::string lib = a.substr(2);
        opt.link_items.push_back(LinkInputItem{
            LinkInputKind::LibraryFlag, lib, UINT32_MAX, st.whole_archive, st.in_group
        });
        opt.link_flags.push_back(a);
        return true;
    }
    if (a == "-z" && has_next()) {
        std::string zopt = stream[++idx];
        opt.z_options.push_back(zopt);
        opt.link_flags.push_back("-Wl,-z," + zopt);
        return true;
    }
    if (a.rfind("-z", 0) == 0 && a.size() > 2) {
        std::string zopt = a.substr(2);
        opt.z_options.push_back(zopt);
        opt.link_flags.push_back("-Wl,-z," + zopt);
        return true;
    }
    if (a == "--build-id") {
        opt.build_id = "sha1";
        opt.link_flags.push_back("-Wl,--build-id");
        return true;
    }
    if (a.rfind("--build-id=", 0) == 0) {
        opt.build_id = a.substr(11);
        opt.link_flags.push_back("-Wl," + a);
        return true;
    }
    if (a == "--orphan-handling" && has_next()) {
        opt.orphan_handling = stream[++idx];
        opt.link_flags.push_back("-Wl,--orphan-handling=" + opt.orphan_handling);
        return true;
    }
    if (a.rfind("--orphan-handling=", 0) == 0) {
        opt.orphan_handling = a.substr(18);
        opt.link_flags.push_back("-Wl," + a);
        return true;
    }
    if (a == "--no-warn-rwx-segments") {
        opt.no_warn_rwx_segments = true;
        opt.link_flags.push_back("-Wl,--no-warn-rwx-segments");
        return true;
    }
    if (a == "--no-dynamic-linker") {
        opt.no_dynamic_linker = true;
        opt.link_flags.push_back("-Wl,--no-dynamic-linker");
        return true;
    }
    if (a == "-m" && has_next()) {
        opt.ld_emulation = stream[++idx];
        opt.link_flags.push_back("-Wl,-m," + opt.ld_emulation);
        return true;
    }
    if (a == "-melf_x86_64" || a == "-melf_i386") {
        opt.ld_emulation = a.substr(2);
        opt.link_flags.push_back("-Wl,-m," + opt.ld_emulation);
        return true;
    }
    if (a == "-nostdlib") {
        opt.nostdlib = true;
        opt.link_flags.push_back(a);
        return true;
    }
    if (a == "-nolibc") {
        opt.nolibc = true;
        opt.link_flags.push_back(a);
        return true;
    }
    if (a == "-nodefaultlibs") {
        opt.nodefaultlibs = true;
        opt.link_flags.push_back(a);
        return true;
    }
    if (a == "-static" || a == "-Bstatic") {
        opt.is_static = true;
        opt.link_flags.push_back(from_wl ? ("-Wl," + a) : a);
        return true;
    }
    if (a == "-no-pie" || a == "-nopie") {
        opt.no_pie = true;
        opt.is_pie = false;
        opt.link_flags.push_back(from_wl ? ("-Wl," + a) : "-no-pie");
        return true;
    }
    if (a == "-pie") {
        opt.is_pie = true;
        opt.no_pie = false;
        opt.link_flags.push_back(from_wl ? "-Wl,-pie" : "-pie");
        return true;
    }
    if (a == "-shared") {
        opt.is_shared = true;
        opt.link_flags.push_back(from_wl ? "-Wl,-shared" : "-shared");
        return true;
    }
    if (a == "-r" || a == "--relocatable") {
        opt.is_relocatable = true;
        opt.link_flags.push_back(from_wl ? "-Wl,-r" : "-r");
        return true;
    }
    if (a == "-rdynamic" || a == "--export-dynamic" || a == "-export-dynamic" || (from_wl && a == "-E")) {
        opt.is_rdynamic = true;
        opt.link_flags.push_back(from_wl ? "-Wl,--export-dynamic" : "-rdynamic");
        return true;
    }
    if ((a == "-soname" || a == "--soname" || (from_wl && a == "-h")) && has_next()) {
        opt.soname = stream[++idx];
        opt.link_flags.push_back("-Wl,-soname," + opt.soname);
        return true;
    }
    if (a.rfind("-soname=", 0) == 0) {
        opt.soname = a.substr(8);
        opt.link_flags.push_back("-Wl,-soname," + opt.soname);
        return true;
    }
    if (a.rfind("--soname=", 0) == 0) {
        opt.soname = a.substr(9);
        opt.link_flags.push_back("-Wl,-soname," + opt.soname);
        return true;
    }
    if (from_wl && a.rfind("-h", 0) == 0 && a.size() > 2 && a.rfind("-hash", 0) != 0) {
        opt.soname = a.substr(2);
        opt.link_flags.push_back("-Wl,-soname," + opt.soname);
        return true;
    }
    if ((a == "-rpath" || a == "--rpath" || (from_wl && a == "-R")) && has_next()) {
        std::string rp = stream[++idx];
        opt.rpaths.push_back(rp);
        opt.link_flags.push_back("-Wl,-rpath," + rp);
        return true;
    }
    if (a.rfind("-rpath=", 0) == 0) {
        std::string rp = a.substr(7);
        opt.rpaths.push_back(rp);
        opt.link_flags.push_back("-Wl,-rpath," + rp);
        return true;
    }
    if (a.rfind("--rpath=", 0) == 0) {
        std::string rp = a.substr(8);
        opt.rpaths.push_back(rp);
        opt.link_flags.push_back("-Wl,-rpath," + rp);
        return true;
    }
    if (from_wl && a.rfind("-R", 0) == 0 && a.size() > 2) {
        std::string rp = a.substr(2);
        opt.rpaths.push_back(rp);
        opt.link_flags.push_back("-Wl,-rpath," + rp);
        return true;
    }
    if ((a == "-rpath-link" || a == "--rpath-link") && has_next()) {
        std::string rp = stream[++idx];
        opt.rpath_links.push_back(rp);
        opt.link_flags.push_back("-Wl,-rpath-link," + rp);
        return true;
    }
    if (a.rfind("-rpath-link=", 0) == 0) {
        std::string rp = a.substr(12);
        opt.rpath_links.push_back(rp);
        opt.link_flags.push_back("-Wl,-rpath-link," + rp);
        return true;
    }
    if (a.rfind("--rpath-link=", 0) == 0) {
        std::string rp = a.substr(13);
        opt.rpath_links.push_back(rp);
        opt.link_flags.push_back("-Wl,-rpath-link," + rp);
        return true;
    }
    if (a == "-Bsymbolic") {
        opt.bsymbolic = true;
        opt.link_flags.push_back("-Wl,-Bsymbolic");
        return true;
    }
    if (a == "-Bsymbolic-functions") {
        opt.bsymbolic_functions = true;
        opt.link_flags.push_back("-Wl,-Bsymbolic-functions");
        return true;
    }
    if (a == "--no-undefined") {
        opt.no_undefined = true;
        opt.link_flags.push_back("-Wl,--no-undefined");
        return true;
    }
    if (a == "--allow-shlib-undefined") {
        opt.no_undefined = false;
        opt.link_flags.push_back("-Wl,--allow-shlib-undefined");
        return true;
    }
    if (a == "--as-needed") {
        opt.link_flags.push_back("-Wl,--as-needed");
        return true;
    }
    if (a == "--no-as-needed") {
        opt.link_flags.push_back("-Wl,--no-as-needed");
        return true;
    }
    if (a == "--disable-new-dtags") {
        opt.disable_new_dtags = true;
        opt.link_flags.push_back("-Wl,--disable-new-dtags");
        return true;
    }
    if (a == "--enable-new-dtags") {
        opt.disable_new_dtags = false;
        opt.link_flags.push_back("-Wl,--enable-new-dtags");
        return true;
    }
    if (a == "-s" || a == "--strip-all") {
        opt.strip_all = true;
        opt.link_flags.push_back(from_wl ? ("-Wl," + a) : (a == "-s" ? "-s" : "-Wl,--strip-all"));
        return true;
    }
    if (a == "-S" || a == "--strip-debug") {
        opt.strip_debug = true;
        opt.link_flags.push_back(from_wl ? ("-Wl," + a) : "-Wl,--strip-debug");
        return true;
    }
    if (from_wl) {
        // Inside -Wl,..., also recognize positional .o / .a / .so inputs (e.g. -Wl,--whole-archive,foo.a,--no-whole-archive)
        if (!a.empty() && a[0] != '-' &&
            (has_suffix(a, ".o") || has_suffix(a, ".lo") || has_suffix(a, ".a") || is_shared_lib_path(a))) {
            record_input_file(a, opt, st);
            return true;
        }
        // Preserve any unrecognized -Wl,<flag> verbatim for host fallback
        opt.extra_wl_flags.push_back(a);
        opt.link_flags.push_back("-Wl," + a);
        return true;
    }
    return false;
}

void parse_wl_group(const std::string& payload, CliOpts& opt, LinkParseState& st) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= payload.size()) {
        size_t comma = payload.find(',', start);
        if (comma == std::string::npos) {
            if (start < payload.size()) parts.push_back(payload.substr(start));
            break;
        }
        parts.push_back(payload.substr(start, comma - start));
        start = comma + 1;
    }
    for (size_t k = 0; k < parts.size(); k++) {
        if (parts[k].empty()) continue;
        parse_linker_token(parts[k], parts, k, true, opt, st);
    }
}

} // namespace

bool parse_cli_opts(int argc, char** argv, CliOpts& opt) {
    std::vector<std::string> args;
    args.reserve((size_t)(argc > 1 ? argc - 1 : 0));
    for (int i = 1; i < argc; i++) args.emplace_back(argv[i]);

    LinkParseState lstate;
    std::string cur_x_lang;
    bool explicit_fast_math = false;
    auto set_opt_level = [&](uint32_t lvl_bits, bool opt_sz, bool is_ofast) {
        uint32_t clr = CF_OPT_LEVEL_MASK | CF_OPT_SIZE;
        if (!is_ofast && !explicit_fast_math) clr |= CF_FAST_MATH;
        uint32_t add = CF_OPT_EXPLICIT | lvl_bits;
        if (opt_sz) add |= CF_OPT_SIZE;
        if (is_ofast) add |= CF_FAST_MATH;
        opt.compile_flags = (opt.compile_flags & ~clr) | add;
    };

    for (size_t i = 0; i < args.size(); i++) {
        const std::string& a = args[i];
        auto has_next = [&]() -> bool { return i + 1 < args.size(); };

        if (a == "-h" || a == "--help") { opt.show_help = true; return false; }
        if (a == "--client" || a == "--daemon" || a == "--daemon-stop") continue;
        if (a == "--daemon-sock" && has_next()) { i++; continue; }
        if (a == "--timeout-ms" && has_next()) { i++; continue; }
        if (a.rfind("--timeout-ms=", 0) == 0) continue;

        // GCC Driver Compatibility Query Flags
        if (a == "--version") { opt.query_version = true; continue; }
        if (a == "-v") { opt.query_verbose = true; continue; }
        if (a == "-dumpversion" || a == "-dumpfullversion") { opt.query_dumpversion = true; continue; }
        if (a == "-dumpmachine") { opt.query_dumpmachine = true; continue; }
        if (a == "-print-multiarch") { opt.query_print_multiarch = true; continue; }
        if (a == "-print-search-dirs") { opt.query_print_search_dirs = true; continue; }
        if (a == "-print-libgcc-file-name") { opt.query_print_libgcc = true; continue; }
        if (a.rfind("-print-file-name=", 0) == 0) { opt.query_print_file_name = a.substr(17); continue; }
        if (a == "-print-file-name" && has_next()) { opt.query_print_file_name = args[++i]; continue; }
        if (a.rfind("-print-prog-name=", 0) == 0) { opt.query_print_prog_name = a.substr(17); continue; }
        if (a == "-print-prog-name" && has_next()) { opt.query_print_prog_name = args[++i]; continue; }

        if (a == "-c") { opt.compile_only = true; }
        else if (a == "-E" || a == "--dump-pp") { opt.dump_pp = true; }
        else if (a == "-dM") { opt.dump_macros_dM = true; }
        else if (a == "--dump-tokens") { opt.dump_tokens = true; }
        else if (a == "--dump-ir") { opt.dump_ir = true; }
        else if (a == "--verify-ir") { opt.verify_ir = true; }
        else if (a == "--verify-elf") { opt.verify_elf = true; }
        else if (a == "--verify") { opt.verify_ir = true; opt.verify_elf = true; opt.verify_braces = true; }
        else if (a == "-nostdinc") { opt.nostdinc = true; }
        // Depfile (.d) generation flags
        else if (a == "-MD") { opt.dep_gen = true; opt.dep_exclude_sys = false; }
        else if (a == "-MMD") { opt.dep_gen = true; opt.dep_exclude_sys = true; }
        else if (a == "-M") { opt.dep_gen = true; opt.dep_only = true; opt.dep_exclude_sys = false; opt.dump_pp = true; }
        else if (a == "-MM") { opt.dep_gen = true; opt.dep_only = true; opt.dep_exclude_sys = true; opt.dump_pp = true; }
        else if (a == "-MP") { opt.dep_phony = true; }
        else if (a == "-MG") { opt.dep_missing_gen = true; }
        else if (a == "-MF" && has_next()) { opt.dep_file = args[++i]; }
        else if (a.rfind("-MF", 0) == 0 && a.size() > 3) { opt.dep_file = a.substr(3); }
        else if (a == "-MT" && has_next()) { opt.dep_targets.push_back({args[++i], false}); }
        else if (a.rfind("-MT", 0) == 0 && a.size() > 3) { opt.dep_targets.push_back({a.substr(3), false}); }
        else if (a == "-MQ" && has_next()) { opt.dep_targets.push_back({args[++i], true}); }
        else if (a.rfind("-MQ", 0) == 0 && a.size() > 3) { opt.dep_targets.push_back({a.substr(3), true}); }
        else if (a == "-x" && has_next()) {
            cur_x_lang = args[++i];
            if (cur_x_lang == "none") cur_x_lang.clear();
        }
        else if (a.rfind("-x", 0) == 0 && a.size() > 2) {
            cur_x_lang = a.substr(2);
            if (cur_x_lang == "none") cur_x_lang.clear();
        }
        else if (a == "-o" && has_next()) { opt.out_file = args[++i]; }
        else if (a.rfind("-o", 0) == 0 && a.size() > 2 && a[2] != '-') { opt.out_file = a.substr(2); }
        else if (a == "--outdir" && has_next()) { opt.out_dir = args[++i]; }
        else if (a == "--emit-archive" && has_next()) { opt.emit_archive = args[++i]; }
        else if (a == "--batch-size" && has_next()) {
            opt.batch_size = (uint32_t)atoi(args[++i].c_str());
            if (opt.batch_size < 1) opt.batch_size = 1;
        }
        else if (a == "--profile") { opt.profile = true; }
        else if (a == "--arch=D" || a == "--arch=d") { /* default IR pipeline */ }
        else if (a.rfind("--arch=", 0) == 0) {
            fprintf(stderr, "gpucc: legacy backend '%s' has been removed; only the default Arch D IR pipeline is supported.\n", a.c_str());
            return false;
        }
        // GPU Linker & Kernel Packaging CLI Options
        else if (a == "--gpu-ld") { opt.use_gpu_ld = true; opt.force_host_ld = false; }
        else if (a == "--host-ld") { opt.use_gpu_ld = false; opt.force_host_ld = true; }
        else if (a == "--gpu-kallsyms") { opt.gpu_kallsyms = true; }
        else if (a == "--gpu-sorttable") { opt.gpu_sorttable = true; }
        else if (a == "--emit-bzimage" && has_next()) { opt.emit_bzimage = args[++i]; }
        else if (a.rfind("--emit-bzimage=", 0) == 0) { opt.emit_bzimage = a.substr(15); }
        else if (a == "--linux-tree" && has_next()) { opt.linux_tree = args[++i]; }
        else if (a.rfind("--linux-tree=", 0) == 0) { opt.linux_tree = a.substr(13); }
        else if (a == "--exclude-archive-objs" && has_next()) {
            opt.exclude_archive_objs.push_back(args[++i]);
        }
        else if (a.rfind("--exclude-archive-objs=", 0) == 0) {
            opt.exclude_archive_objs.push_back(a.substr(23));
        }
        else if (a == "--no-auto-dedup-archive-objs") {
            opt.auto_dedup_archive_objs = false;
        }
        // Preprocessor & compiler flags
        else if (a == "-iquote" && has_next()) { opt.iquote_dirs.push_back(args[++i]); }
        else if (a.rfind("-iquote", 0) == 0 && a.size() > 7) { opt.iquote_dirs.push_back(a.substr(7)); }
        else if (a == "-I" && has_next()) { opt.inc_dirs.push_back(args[++i]); }
        else if (a.rfind("-I", 0) == 0) { opt.inc_dirs.push_back(a.substr(2)); }
        else if (a == "-isystem" && has_next()) { opt.isystem_dirs.push_back(args[++i]); }
        else if (a.rfind("-isystem", 0) == 0 && a.size() > 8) { opt.isystem_dirs.push_back(a.substr(8)); }
        else if (a == "-idirafter" && has_next()) { opt.idirafter_dirs.push_back(args[++i]); }
        else if (a.rfind("-idirafter", 0) == 0 && a.size() > 10) { opt.idirafter_dirs.push_back(a.substr(10)); }
        else if (a == "-D" && has_next()) {
            std::string d = args[++i];
            opt.defines.push_back(d);
            opt.macro_ops.push_back({false, std::move(d)});
        }
        else if (a.rfind("-D", 0) == 0 && a.size() > 2) {
            std::string d = a.substr(2);
            opt.defines.push_back(d);
            opt.macro_ops.push_back({false, std::move(d)});
        }
        else if (a == "-U" && has_next()) {
            opt.macro_ops.push_back({true, args[++i]});
        }
        else if (a.rfind("-U", 0) == 0 && a.size() > 2) {
            opt.macro_ops.push_back({true, a.substr(2)});
        }
        else if ((a == "-include" || a == "-imacros") && has_next()) { opt.force_includes.push_back(args[++i]); }
        else if (a == "-mcmodel=kernel") { opt.compile_flags |= CF_KERNEL_MODEL; }
        else if (a == "-fPIC" || a == "-fpic") {
            opt.compile_flags = (opt.compile_flags & ~(CF_PIE | CF_KERNEL_MODEL)) | CF_PIC;
        }
        else if (a == "-fPIE" || a == "-fpie") {
            opt.compile_flags = (opt.compile_flags & ~(CF_PIC | CF_KERNEL_MODEL)) | CF_PIE;
        }
        else if (a == "-fno-PIC" || a == "-fno-pic") {
            opt.compile_flags &= ~CF_PIC;
        }
        else if (a == "-fno-PIE" || a == "-fno-pie") {
            opt.compile_flags = (opt.compile_flags & ~(CF_PIE | CF_PIC)) | CF_KERNEL_MODEL;
        }
        else if (a == "-fvisibility=hidden" || a == "-fvisibility=internal") {
            opt.compile_flags = (opt.compile_flags & ~CF_VISIBILITY_MASK) | CF_VISIBILITY_HIDDEN;
        }
        else if (a == "-fvisibility=protected") {
            opt.compile_flags = (opt.compile_flags & ~CF_VISIBILITY_MASK) | CF_VISIBILITY_PROTECTED;
        }
        else if (a == "-fvisibility=default") {
            opt.compile_flags &= ~CF_VISIBILITY_MASK;
        }
        else if (a == "-mno-sse" || a == "-mno-sse2") { opt.compile_flags |= CF_NO_SSE; }
        else if (a == "-funsigned-char") { opt.compile_flags |= CF_UNSIGNED_CHAR; }
        else if (a == "-fsigned-char") { opt.compile_flags &= ~CF_UNSIGNED_CHAR; }
        else if (a == "-fsyntax-only") { opt.compile_flags |= CF_SYNTAX_ONLY; }
        else if (a == "-pedantic-errors") { opt.compile_flags |= CF_PEDANTIC_ERRORS; }
        else if (a == "-Werror") { opt.compile_flags |= CF_WERROR; }
        else if (a == "-Wno-error") { opt.compile_flags &= ~CF_WERROR; }
        // Optimization level flags (standard GCC/Clang last-flag-wins semantics)
        else if (a == "-O0") { set_opt_level(CF_OPT_L0, false, false); }
        else if (a == "-O" || a == "-O1" || a == "-Og") { set_opt_level(CF_OPT_L1, false, false); }
        else if (a == "-O2") { set_opt_level(CF_OPT_L2, false, false); }
        else if (a == "-Os" || a == "-Oz") { set_opt_level(CF_OPT_L2, true, false); }
        else if (a == "-O3" || a == "-O4" ||
                 (a.size() == 3 && a[0] == '-' && a[1] == 'O' && a[2] >= '5' && a[2] <= '9')) {
            set_opt_level(CF_OPT_L3, false, false);
        }
        else if (a == "-Ofast") { set_opt_level(CF_OPT_L3, false, true); }
        // Codegen & optimization control -f* / -fno-* flags
        else if (a == "-ffast-math") { explicit_fast_math = true; opt.compile_flags |= CF_FAST_MATH; }
        else if (a == "-fno-fast-math") { explicit_fast_math = false; opt.compile_flags &= ~CF_FAST_MATH; }
        else if (a == "-fwrapv") { opt.compile_flags |= CF_WRAPV; }
        else if (a == "-fno-wrapv") { opt.compile_flags &= ~CF_WRAPV; }
        else if (a == "-fno-strict-aliasing") { opt.compile_flags |= CF_NO_STRICT_ALIASING; }
        else if (a == "-fstrict-aliasing") { opt.compile_flags &= ~CF_NO_STRICT_ALIASING; }
        else if (a == "-fno-inline") { opt.compile_flags |= CF_NO_INLINE; }
        else if (a == "-finline-functions" || a == "-finline") { opt.compile_flags &= ~CF_NO_INLINE; }
        else if (a == "-fno-unroll-loops") { opt.compile_flags |= CF_NO_UNROLL_LOOPS; }
        else if (a == "-funroll-loops") { opt.compile_flags &= ~CF_NO_UNROLL_LOOPS; }
        else if (a == "-fno-tree-vectorize" || a == "-fno-vectorize") { opt.compile_flags |= CF_NO_VECTORIZE; }
        else if (a == "-ftree-vectorize" || a == "-fvectorize") { opt.compile_flags &= ~CF_NO_VECTORIZE; }
        else if (a == "-fomit-frame-pointer") { opt.compile_flags |= CF_OMIT_FRAME_PTR; }
        else if (a == "-fno-omit-frame-pointer") { opt.compile_flags &= ~CF_OMIT_FRAME_PTR; }
        else if (a == "-fcommon") { opt.compile_flags |= CF_COMMON; }
        else if (a == "-fno-common") { opt.compile_flags &= ~CF_COMMON; }
        // Debug info flags (standard GCC/Clang last-flag-wins semantics)
        else if (a == "-g0" || a == "-ggdb0") {
            opt.compile_flags &= ~(CF_DEBUG_INFO | CF_DEBUG_LINE_ONLY);
        }
        else if (a == "-gno-record-gcc-switches") {
            // Accepted GCC switch (no-op)
        }
        else if (a == "-g1" || a == "-ggdb1" || a == "-gline-tables-only") {
            opt.compile_flags |= (CF_DEBUG_INFO | CF_DEBUG_LINE_ONLY);
        }
        else if (a == "-g" || a == "-g2" || a == "-g3" ||
                 a == "-ggdb" || a == "-ggdb2" || a == "-ggdb3" ||
                 a == "-gdwarf" || a == "-gdwarf-2" || a == "-gdwarf-3" ||
                 a == "-gdwarf-4" || a == "-gdwarf-5") {
            opt.compile_flags = (opt.compile_flags & ~CF_DEBUG_LINE_ONLY) | CF_DEBUG_INFO;
        }
        else if (a == "-ansi" ||
                 a == "-std=c89" || a == "-std=c90" ||
                 a == "-std=iso9899:1990" || a == "-std=iso9899:199409") {
            opt.compile_flags = (opt.compile_flags & ~CF_STD_MASK) | CF_STRICT_C99 | CF_STD_C89;
            opt.is_c11 = false;
        }
        else if (a == "-std=gnu89" || a == "-std=gnu90") {
            opt.compile_flags = (opt.compile_flags & ~(CF_STD_MASK | CF_STRICT_C99)) | CF_STD_C89;
            opt.is_c11 = false;
        }
        else if (a == "-std=c99" || a == "-std=iso9899:1999") {
            opt.compile_flags = (opt.compile_flags & ~CF_STD_MASK) | CF_STRICT_C99;
            opt.is_c11 = false;
        }
        else if (a == "-std=gnu99") {
            opt.compile_flags &= ~(CF_STD_MASK | CF_STRICT_C99);
            opt.is_c11 = false;
        }
        else if (a == "-std=c11" || a == "-std=iso9899:2011") {
            opt.compile_flags = (opt.compile_flags & ~CF_STD_MASK) | CF_STRICT_C99 | CF_STD_C11;
            opt.is_c11 = true;
        }
        else if (a == "-std=gnu11") {
            opt.compile_flags = (opt.compile_flags & ~(CF_STD_MASK | CF_STRICT_C99)) | CF_STD_C11;
            opt.is_c11 = true;
        }
        else if (a == "-std=c17" || a == "-std=c18" ||
                 a == "-std=iso9899:2017" || a == "-std=iso9899:2018") {
            opt.compile_flags = (opt.compile_flags & ~CF_STD_MASK) | CF_STRICT_C99 | CF_STD_C17;
            opt.is_c11 = true;
        }
        else if (a == "-std=gnu17" || a == "-std=gnu18") {
            opt.compile_flags = (opt.compile_flags & ~(CF_STD_MASK | CF_STRICT_C99)) | CF_STD_C17;
            opt.is_c11 = true;
        }
        else if (a == "-std=c23" || a == "-std=c2x" || a == "-std=iso9899:2024") {
            opt.compile_flags = (opt.compile_flags & ~CF_STD_MASK) | CF_STRICT_C99 | CF_STD_C23;
            opt.is_c11 = true;
        }
        else if (a == "-std=gnu23" || a == "-std=gnu2x") {
            opt.compile_flags = (opt.compile_flags & ~(CF_STD_MASK | CF_STRICT_C99)) | CF_STD_C23;
            opt.is_c11 = true;
        }
        else if (a.rfind("-std=gnu", 0) == 0) {
            opt.compile_flags = (opt.compile_flags & ~(CF_STD_MASK | CF_STRICT_C99)) | CF_STD_C17;
            opt.is_c11 = true;
        }
        else if (a == "-pthread") {
            opt.is_pthread = true;
            opt.link_flags.push_back(a);
            opt.defines.push_back("_REENTRANT=1");
            opt.macro_ops.push_back({false, "_REENTRANT=1"});
        }
        else if (a.rfind("-Wl,", 0) == 0) {
            parse_wl_group(a.substr(4), opt, lstate);
        }
        else if (parse_linker_token(a, args, i, false, opt, lstate)) {
            // Handled as a direct linker flag / modifier
        }
        else if (a.size() > 1 && a[0] == '@') {
            std::ifstream ifs(a.substr(1));
            std::string line;
            while (std::getline(ifs, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) record_input_file(line, opt, lstate, cur_x_lang);
            }
        } else if (a[0] == '-') {
            // Accept standard GCC/Clang compiler flags cleanly
        } else {
            record_input_file(a, opt, lstate, cur_x_lang);
        }
    }
    return opt.has_immediate_query() || !opt.inputs.empty() || !opt.link_inputs.empty() || opt.has_link_payload_items();
}
