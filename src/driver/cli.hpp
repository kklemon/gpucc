#pragma once
#include "core/types.hpp"
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// Exact positional item in the linker command line (preserves GNU ld archive/group semantics!)
enum class LinkInputKind : uint8_t {
    CompiledTu,      // Refers to CliOpts::inputs[tu_index]
    ObjectFile,      // .o / .lo
    ArchiveFile,     // .a (normal or thin)
    SharedLib,       // .so / .so.*
    LibraryFlag,     // -l<name> (value = <name>)
    WholeArchive,    // --whole-archive
    NoWholeArchive,  // --no-whole-archive
    StartGroup,      // --start-group / -(
    EndGroup,        // --end-group / -)
};

struct LinkInputItem {
    LinkInputKind kind          = LinkInputKind::ObjectFile;
    std::string   value;                     // Path or library name (empty for modifiers)
    uint32_t      tu_index      = UINT32_MAX;// Valid when kind == CompiledTu
    bool          whole_archive = false;     // Active --whole-archive state when encountered
    bool          in_group      = false;     // Active --start-group state when encountered
};

struct DepTargetSpec {
    std::string target;
    bool        quote = false; // true for -MQ (Make-escape $, space, tab, #, :), false for -MT (verbatim)
    bool operator==(const DepTargetSpec& o) const { return quote == o.quote && target == o.target; }
};

struct MacroCliOp {
    bool        is_undef = false; // false = -D, true = -U
    std::string spec;             // NAME or NAME=VAL for -D; NAME for -U
    bool operator==(const MacroCliOp& o) const { return is_undef == o.is_undef && spec == o.spec; }
};

struct CliOpts {
    std::vector<std::string> inputs;
    std::vector<std::string> link_inputs;
    std::vector<std::string> link_flags;
    std::vector<LinkInputItem> link_items;
    std::vector<std::string> inc_dirs;
    std::vector<std::string> iquote_dirs;
    std::vector<std::string> isystem_dirs;
    std::vector<std::string> idirafter_dirs;
    std::vector<std::string> defines;
    std::vector<MacroCliOp>  macro_ops;
    std::vector<std::string> force_includes;
    std::string out_file;
    std::string out_dir;
    std::string emit_archive;
    std::string builtin_inc;
    std::vector<std::string> batch_out_files; // Internal: per-TU explicit -o paths for daemon micro-batching
    std::vector<std::string> batch_dep_files; // Internal: per-TU explicit .d paths for daemon micro-batching
    std::vector<std::vector<DepTargetSpec>> batch_dep_targets; // Internal: per-TU targets for daemon micro-batching
    uint32_t batch_size = 96;
    bool profile = false;
    bool compile_only = false;
    bool nostdinc = false;
    bool is_c11 = true;
    bool show_help = false;
    bool dump_pp = false;
    bool dump_macros_dM = false; // -E -dM
    bool dump_tokens = false;
    bool dump_ir = false;
    bool verify_ir = false;
    bool verify_elf = false;
    bool verify_braces = false;
    uint32_t compile_flags = CF_STD_C17;

    // Depfile (.d) Generation Options (-M, -MM, -MD, -MMD, -MG, -MP, -MF, -MT, -MQ)
    bool                       dep_gen         = false;
    bool                       dep_only        = false;
    bool                       dep_exclude_sys = false;
    bool                       dep_phony       = false;
    bool                       dep_missing_gen = false;
    std::string                dep_file;
    std::vector<DepTargetSpec> dep_targets;

    // GCC Driver Compatibility Query Options
    bool        query_version           = false;
    bool        query_verbose           = false;
    bool        query_dumpversion       = false;
    bool        query_dumpmachine       = false;
    bool        query_print_multiarch   = false;
    bool        query_print_search_dirs = false;
    bool        query_print_libgcc      = false;
    std::string query_print_file_name;
    std::string query_print_prog_name;

    // Full Linker & Kernel Linker CLI Options
    std::string              linker_script;        // -T <script> / --script=<script>
    std::string              entry_symbol;         // -e <entry> / --entry=<entry>
    std::string              soname;               // -Wl,-soname,<name> / -Wl,-h,<name>
    std::vector<std::string> rpaths;               // -Wl,-rpath,<dir> / -Wl,-R,<dir>
    std::vector<std::string> rpath_links;          // -Wl,-rpath-link,<dir>
    std::vector<std::string> lib_dirs;             // -L<dir> / -L <dir>
    std::vector<std::string> z_options;            // -z <opt>
    std::string              build_id;             // --build-id[=<style>]
    std::string              orphan_handling;      // --orphan-handling=<mode>
    std::string              ld_emulation;         // -m elf_x86_64 / -m elf_i386
    std::vector<std::string> extra_wl_flags;       // Unrecognized -Wl,<arg> flags forwarded to host ld
    bool nostdlib             = false;
    bool nolibc               = false;
    bool nodefaultlibs        = false;
    bool is_static            = false;
    bool no_pie               = false;
    bool is_pie               = false;
    bool is_shared            = false;
    bool is_relocatable       = false;
    bool is_rdynamic          = false;
    bool is_pthread           = false;
    bool bsymbolic            = false;
    bool bsymbolic_functions  = false;
    bool no_undefined         = false;
    bool disable_new_dtags    = false;
    bool no_dynamic_linker    = false;
    bool no_warn_rwx_segments = false;
    bool strip_all            = false;
    bool strip_debug          = false;

    // GPU Linker & Linux Kernel Packaging Options
    bool use_gpu_ld              = true;  // --gpu-ld (default ON)
    bool force_host_ld           = false; // --host-ld (explicit cc fallback)
    bool gpu_kallsyms            = false; // --gpu-kallsyms
    bool gpu_sorttable           = false; // --gpu-sorttable
    std::string emit_bzimage;             // --emit-bzimage <path>
    std::string linux_tree;               // --linux-tree <dir>
    std::vector<std::string> exclude_archive_objs; // --exclude-archive-objs <spec>
    bool auto_dedup_archive_objs = true;  // Auto-skip archive members superseded by compiled .c inputs

    CliOpts();

    uint32_t opt_level() const { return cf_opt_level(compile_flags); }
    bool is_opt_o0() const { return cf_is_opt_o0(compile_flags); }
    bool is_opt_size() const { return cf_is_opt_size(compile_flags); }

    bool has_link_payload_items() const {
        for (const auto& it : link_items) {
            if (it.kind == LinkInputKind::ObjectFile ||
                it.kind == LinkInputKind::ArchiveFile ||
                it.kind == LinkInputKind::SharedLib ||
                it.kind == LinkInputKind::LibraryFlag) {
                return true;
            }
        }
        return false;
    }

    bool has_immediate_query() const {
        return query_version || query_dumpversion || query_dumpmachine ||
               query_print_multiarch || query_print_search_dirs || query_print_libgcc ||
               !query_print_file_name.empty() || !query_print_prog_name.empty() ||
               (query_verbose && inputs.empty() && !has_link_payload_items());
    }
};

std::string resolve_builtin_inc();
std::string fast_stem(const std::string& p);
std::string replace_ext_with_d(const std::string& p);
void make_obj_names(
    const std::string& src, const std::string& out_dir,
    uint32_t idx, bool has_dup_stem,
    std::string& out_full, std::string& out_rel);
bool has_suffix(const std::string& s, const char* suf);
bool is_shared_lib_path(const std::string& s);
void print_usage(FILE* fp);
void print_driver_verbose_banner(FILE* fp);
int handle_driver_query(const CliOpts& opt);
bool parse_cli_opts(int argc, char** argv, CliOpts& opt);
