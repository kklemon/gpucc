#include "linker/gpu_linker.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void print_usage() {
    fprintf(stderr,
        "Usage: gpucc-ld [options] <obj|archive|dso>...\n"
        "Options:\n"
        "  -o <file>              Output ELF64 executable path (default: a.out)\n"
        "  -L <dir> / -L<dir>     Add library search directory\n"
        "  -l <lib> / -l<lib>     Link library (lib<lib>.so or lib<lib>.a)\n"
        "  -e <sym>               Entry symbol (default: _start)\n"
        "  -shared                Produce shared library (ET_DYN .so)\n"
        "  -pie / -no-pie         Produce position-independent executable (ET_DYN) or ET_EXEC\n"
        "  -r / --relocatable     Produce relocatable partial-link object (ET_REL)\n"
        "  -rdynamic / -E         Export all defined dynamic symbols (--export-dynamic)\n"
        "  -soname <name>         Set DT_SONAME\n"
        "  -rpath <dir>           Set DT_RUNPATH (or DT_RPATH with --disable-new-dtags)\n"
        "  -rpath-link <dir>      Add transitive shared-library search directory\n"
        "  -Bsymbolic             Bind references to global symbols locally within -shared\n"
        "  --no-undefined / -z defs  Disallow undefined symbols in -shared\n"
        "  -static                Produce static executable\n"
        "  -nostdlib              Do not link standard CRT startup files or default libs\n"
        "  -nostartfiles          Do not link standard CRT startup files\n"
        "  -nodefaultlibs         Do not link default libraries (libc, libgcc)\n"
        "  -pthread               Link pthread support\n"
        "  --whole-archive        Include all members of subsequent archives\n"
        "  --no-whole-archive     Restore lazy archive extraction\n"
        "  --start-group / -(     Start cyclic archive resolution group\n"
        "  --end-group / -)       End cyclic archive resolution group\n"
        "  --as-needed            Only record DT_NEEDED if referenced\n"
        "  --no-as-needed         Always record DT_NEEDED\n"
        "  -rpath <dir>           Set DT_RUNPATH\n"
        "  -dynamic-linker <path> Set PT_INTERP dynamic linker path\n"
        "  -u <sym>               Force undefined reference to symbol\n"
        "  -s / --strip-all       Strip all symbol table and debug sections\n"
        "  -S / --strip-debug     Strip .debug_* sections while keeping .symtab\n"
        "  --no-relax             Disable R_X86_64_GOTPCRELX mov->lea relaxation\n"
        "  --stats                Print GPU linker timing & statistics\n"
        "  -v / --verbose         Verbose output\n");
}

void split_wl(const std::string& wl, std::vector<std::string>& out) {
    size_t start = 0;
    while (start < wl.size()) {
        size_t comma = wl.find(',', start);
        if (comma == std::string::npos) {
            out.push_back(wl.substr(start));
            break;
        }
        out.push_back(wl.substr(start, comma - start));
        start = comma + 1;
    }
}

} // namespace

int main(int argc, char** argv) {
    using namespace gpu_linker;

    if (argc <= 1) {
        print_usage();
        return 1;
    }

    // Expand -Wl,... flags into flat token list first
    std::vector<std::string> tokens;
    tokens.reserve((size_t)argc);
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.size() > 4 && a.compare(0, 4, "-Wl,") == 0) {
            split_wl(a.substr(4), tokens);
        } else {
            tokens.push_back(std::move(a));
        }
    }

    GpuLinkRequest req;
    req.output_path = "a.out";
    bool show_stats = false;

    for (size_t i = 0; i < tokens.size(); i++) {
        const std::string& a = tokens[i];
        if (a == "--help" || (a == "-h" && tokens.size() == 1)) {
            print_usage();
            return 0;
        } else if (a == "-o" && i + 1 < tokens.size()) {
            req.output_path = tokens[++i];
        } else if (a.size() > 2 && a[0] == '-' && a[1] == 'o') {
            req.output_path = a.substr(2);
        } else if (a == "-L" && i + 1 < tokens.size()) {
            req.library_paths.push_back(tokens[++i]);
        } else if (a.size() > 2 && a[0] == '-' && a[1] == 'L') {
            req.library_paths.push_back(a.substr(2));
        } else if (a == "-l" && i + 1 < tokens.size()) {
            req.args.push_back({GpuLinkArg::LIB_NAME, tokens[++i], 0});
        } else if (a.size() > 2 && a[0] == '-' && a[1] == 'l') {
            req.args.push_back({GpuLinkArg::LIB_NAME, a.substr(2), 0});
        } else if ((a == "-e" || a == "--entry") && i + 1 < tokens.size()) {
            req.entry_symbol   = tokens[++i];
            req.entry_explicit = true;
        } else if (a.size() > 8 && a.compare(0, 8, "--entry=") == 0) {
            req.entry_symbol   = a.substr(8);
            req.entry_explicit = true;
        } else if (a == "-shared" || a == "-Bshareable") {
            req.is_shared = true;
        } else if (a == "-pie") {
            req.is_pie = true;
        } else if (a == "-no-pie" || a == "-nopie") {
            req.is_pie = false;
        } else if (a == "-r" || a == "--relocatable") {
            req.relocatable = true;
        } else if (a == "-rdynamic" || a == "-E" || a == "--export-dynamic" || a == "-export-dynamic") {
            req.export_dynamic = true;
        } else if (a == "-Bsymbolic") {
            req.bsymbolic = true;
        } else if (a == "-Bsymbolic-functions") {
            req.bsymbolic_functions = true;
        } else if (a == "--enable-new-dtags") {
            req.use_dt_rpath = false;
        } else if (a == "--disable-new-dtags") {
            req.use_dt_rpath = true;
        } else if (a == "--no-undefined") {
            req.no_undefined = true;
        } else if (a == "--allow-shlib-undefined") {
            req.no_undefined = false;
        } else if ((a == "-soname" || a == "--soname" || a == "-h") && i + 1 < tokens.size()) {
            req.soname = tokens[++i];
        } else if (a.compare(0, 8, "-soname=") == 0) {
            req.soname = a.substr(8);
        } else if (a.compare(0, 9, "--soname=") == 0) {
            req.soname = a.substr(9);
        } else if (a.size() > 2 && a[0] == '-' && a[1] == 'h') {
            req.soname = a.substr(2);
        } else if ((a == "-rpath-link" || a == "--rpath-link") && i + 1 < tokens.size()) {
            req.rpath_links.push_back(tokens[++i]);
        } else if (a.compare(0, 12, "-rpath-link=") == 0) {
            req.rpath_links.push_back(a.substr(12));
        } else if (a.compare(0, 13, "--rpath-link=") == 0) {
            req.rpath_links.push_back(a.substr(13));
        } else if (a == "-static" || a == "-Bstatic" || a == "-dn" || a == "-non_shared") {
            req.is_static = true;
        } else if (a == "-nostdlib") {
            req.nostdlib = true;
        } else if (a == "-nostartfiles") {
            req.nostartfiles = true;
        } else if (a == "-nodefaultlibs") {
            req.nodefaultlibs = true;
        } else if (a == "-pthread" || a == "-lpthread") {
            req.args.push_back({GpuLinkArg::LIB_NAME, "pthread", 0});
        } else if (a == "--whole-archive") {
            req.args.push_back({GpuLinkArg::WHOLE_ARCHIVE_ON, "", 0});
        } else if (a == "--no-whole-archive") {
            req.args.push_back({GpuLinkArg::WHOLE_ARCHIVE_OFF, "", 0});
        } else if (a == "--start-group" || a == "-(") {
            req.args.push_back({GpuLinkArg::START_GROUP, "", 0});
        } else if (a == "--end-group" || a == "-)") {
            req.args.push_back({GpuLinkArg::END_GROUP, "", 0});
        } else if (a == "--as-needed") {
            req.args.push_back({GpuLinkArg::AS_NEEDED_ON, "", 0});
        } else if (a == "--no-as-needed") {
            req.args.push_back({GpuLinkArg::AS_NEEDED_OFF, "", 0});
        } else if ((a == "-rpath" || a == "--rpath" || a == "-R") && i + 1 < tokens.size()) {
            req.rpaths.push_back(tokens[++i]);
        } else if (a.compare(0, 7, "-rpath=") == 0) {
            req.rpaths.push_back(a.substr(7));
        } else if (a.compare(0, 8, "--rpath=") == 0) {
            req.rpaths.push_back(a.substr(8));
        } else if (a.size() > 2 && a[0] == '-' && a[1] == 'R') {
            req.rpaths.push_back(a.substr(2));
        } else if ((a == "-dynamic-linker" || a == "--dynamic-linker") && i + 1 < tokens.size()) {
            req.dynamic_linker = tokens[++i];
        } else if (a.size() > 17 && a.compare(0, 17, "--dynamic-linker=") == 0) {
            req.dynamic_linker = a.substr(17);
        } else if ((a == "-u" || a == "--undefined") && i + 1 < tokens.size()) {
            req.undef_syms.push_back(tokens[++i]);
        } else if (a.compare(0, 12, "--undefined=") == 0) {
            req.undef_syms.push_back(a.substr(12));
        } else if (a == "-s" || a == "--strip-all") {
            req.strip_all   = true;
            req.emit_symtab = false;
        } else if (a == "-S" || a == "--strip-debug") {
            req.strip_debug = true;
        } else if (a == "--no-relax") {
            req.relax_got = false;
        } else if (a == "--stats") {
            show_stats = true;
        } else if (a == "-v" || a == "--verbose") {
            req.verbose = true;
            show_stats  = true;
        } else if (a == "-z" && i + 1 < tokens.size()) {
            const std::string& zopt = tokens[++i];
            if (zopt == "defs") req.no_undefined = true;
            else if (zopt == "undefs") req.no_undefined = false;
        } else if (a.compare(0, 2, "-z") == 0 && a.size() > 2) {
            std::string zopt = a.substr(2);
            if (zopt == "defs") req.no_undefined = true;
            else if (zopt == "undefs") req.no_undefined = false;
        } else if (a == "--gc-sections" || a == "--no-gc-sections" ||
                   a == "--eh-frame-hdr" ||
                   a == "-O0" || a == "-O1" || a == "-O2" || a == "-O3" ||
                   a == "-g" || a == "-Wall" || a == "-Wextra") {
            // Accepted / ignored compatibility flags
        } else if (a == "-m" || a == "--hash-style" || a == "--build-id") {
            if (i + 1 < tokens.size()) i++;
        } else if (a.compare(0, 13, "--hash-style=") == 0 ||
                   a.compare(0, 11, "--build-id=") == 0) {
            // Accepted compatibility flags
        } else if (!a.empty() && a[0] == '-') {
            fprintf(stderr, "gpucc-ld: warning: ignoring unrecognized option '%s'\n", a.c_str());
        } else {
            req.args.push_back({GpuLinkArg::FILE_PATH, a, 0});
        }
    }

    if (req.relocatable) {
        req.is_shared = false;
        req.is_pie    = false;
    } else if (req.is_shared || req.is_static) {
        req.is_pie = false;
    }

    GpuLinkResult res;
    bool ok = gpu_link_elf64(req, res);

    for (const auto& d : res.diagnostics) {
        const char* lvl = (d.level == GpuLinkDiag::ERROR) ? "error" :
                          (d.level == GpuLinkDiag::WARNING) ? "warning" : "note";
        fprintf(stderr, "gpucc-ld: %s: %s\n", lvl, d.message.c_str());
    }

    if (ok && show_stats) {
        const auto& s = res.stats;
        fprintf(stderr,
            "[gpucc-ld] linked '%s' (%llu bytes, entry=0x%llx)\n"
            "  objs=%u (archive_pulled=%u), dsos=%u, in_secs=%u -> merged=%u\n"
            "  gsyms=%u, dynsyms=%u, plt=%u, got=%u, copy=%u, relocs=%u (got_relaxed=%u)\n"
            "  timing(ms): load=%.2f upload=%.2f gpu_index=%.2f gpu_sym=%.2f layout=%.2f gpu_patch=%.2f write=%.2f | total=%.2f ms\n",
            req.output_path.c_str(), (unsigned long long)s.output_bytes, (unsigned long long)res.entry_vaddr,
            s.num_input_objs, s.num_archive_members_pulled, s.num_shared_libs_needed,
            s.num_input_sections, s.num_merged_sections,
            s.num_global_syms, s.num_dynamic_syms, s.num_plt_entries, s.num_got_entries,
            s.num_copy_relocs, s.num_relocs_patched, s.num_got_relaxations,
            s.ms_load_inputs, s.ms_gpu_upload, s.ms_gpu_index, s.ms_gpu_sym_resolve,
            s.ms_layout, s.ms_gpu_scatter_reloc, s.ms_write_file, s.ms_total);
    }

    return ok ? 0 : 1;
}
