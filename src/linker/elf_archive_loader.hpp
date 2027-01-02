#pragma once
#include "linker/gpu_linker_types.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gpu_linker {

struct MappedFile {
    std::string    path;
    const uint8_t* data = nullptr;
    size_t         size = 0;
    int            fd   = -1;

    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept;
    MappedFile& operator=(MappedFile&& o) noexcept;

    bool open_readonly(const std::string& p, std::string& err);
};

struct CachedObjSyms {
    std::vector<std::string> defined;
    std::vector<std::string> undef_strong;
    std::vector<std::string> undef_weak;
};

struct LoadedObj {
    std::string    name;
    const uint8_t* d_bytes = nullptr; // Non-null if already in GPU VRAM
    const uint8_t* h_bytes = nullptr; // Non-null if in host memory (mmap or owned)
    size_t         size    = 0;
    bool           is_crt  = false;
    std::shared_ptr<const CachedObjSyms> cached_syms;
};

struct ArchiveMember {
    std::string name;       // e.g. "libfoo.a(bar.o)"
    std::string raw_name;   // e.g. "bar.o"
    uint64_t    data_off = 0;
    uint64_t    data_size = 0;
    bool        is_thin = false;
};

struct ParsedArchiveData {
    std::string                        path;
    std::string                        dir;
    bool                               is_thin = false;
    std::shared_ptr<MappedFile>        file;
    std::vector<ArchiveMember>         members;
    std::unordered_map<std::string, uint32_t> sym_to_member; // O(1) symbol -> member idx
};

struct LoadedArchive {
    std::shared_ptr<const ParsedArchiveData>  data;
    std::vector<uint8_t>                      extracted;
    std::vector<std::shared_ptr<MappedFile>>  thin_files;    // lifetime holder for thin members
};

struct DsoExportSym {
    std::string name;
    uint64_t    st_value = 0;
    uint64_t    st_size  = 0;
    uint16_t    st_shndx = 0;
    uint8_t     st_type  = 0;
    uint8_t     st_bind  = 0;
    bool        is_default_ver = true;
};

struct ParsedDsoData {
    std::string                                   path;
    std::string                                   soname;
    std::vector<std::string>                      needed;
    std::vector<std::string>                      rpaths;
    std::unordered_map<std::string, DsoExportSym> exports;
    std::unordered_set<std::string>               undefs;
    // Key: ((uint64_t)st_shndx << 48) ^ st_value -> alias names (for R_X86_64_COPY)
    std::unordered_map<uint64_t, std::vector<std::string>> obj_addr_aliases;
};

struct LoadedDso {
    std::shared_ptr<const ParsedDsoData> data;
    bool                                 as_needed = false;
    bool                                 is_needed = false; // marked true if any sym bound
    bool                                 is_transitive = false;
};

struct SystemToolchainPaths {
    std::string crt1;
    std::string Scrt1;
    std::string crti;
    std::string crtbegin;
    std::string crtbeginS;
    std::string crtbeginT;
    std::string crtend;
    std::string crtendS;
    std::string crtn;
    std::string dynamic_linker;
    std::vector<std::string> sys_lib_dirs;
};

// Discover Ubuntu/Debian/standard Linux x86_64 CRT & GCC library paths
SystemToolchainPaths discover_system_toolchain();

// Quick host-side scan of an ET_REL object to extract defined global/weak/common
// symbol names and live-relocation-referenced undefined symbol names.
bool scan_et_rel_symbols_host(
    const uint8_t*                  buf,
    size_t                          size,
    std::vector<std::string>&       out_defined,
    std::vector<std::string>&       out_undef_strong,
    std::vector<std::string>&       out_undef_weak);

// Full input ingestion & archive/DSO manager
class InputLoader {
public:
    explicit InputLoader(const GpuLinkRequest& req);

    // Phase A: Expand command line, CRT files, GNU ld scripts, mmap .o/.a/.so
    bool ingest_inputs(
        std::vector<LoadedObj>&              out_objs,
        std::vector<LoadedDso>&              out_dsos,
        std::string&                         out_interp_path,
        std::vector<GpuLinkDiag>&            diags,
        uint32_t&                            out_archive_pulled);

    // Phase B: Given additional unresolved symbol names (e.g., discovered on GPU
    // from in-VRAM ET_REL objects), pull any matching archive members lazily!
    bool pull_archive_members_for_undefs(
        const std::vector<std::string>&      undef_names,
        std::unordered_set<std::string>&     defined_set,
        std::vector<LoadedObj>&              out_new_objs,
        std::vector<GpuLinkDiag>&            diags,
        uint32_t&                            out_archive_pulled);

private:
    struct InputItem {
        enum Kind : uint8_t { OBJ_DIRECT, ARCHIVE, DSO };
        Kind     kind = OBJ_DIRECT;
        uint32_t idx  = 0;
        bool     whole_archive = false;
        int32_t  group_id = -1;
    };

    const GpuLinkRequest&                    req_;
    SystemToolchainPaths                     sys_;
    std::vector<std::string>                 search_dirs_;
    std::vector<std::shared_ptr<MappedFile>> owned_files_;
    std::vector<LoadedArchive>               archives_;
    std::vector<LoadedDso>                   dsos_;
    std::unordered_map<std::string, uint32_t> dso_path_to_idx_;
    std::unordered_set<std::string>           loaded_dso_sonames_;
    std::vector<InputItem>                   items_;
    int32_t                                  next_group_id_ = 1;

    std::string find_library_file(const std::string& lib_name) const;
    std::string find_transitive_dso_file(const std::string& soname, const ParsedDsoData& parent) const;
    void load_transitive_dsos(uint32_t root_dso_idx);
    bool process_file_path(
        const std::string&        path,
        bool                      whole_archive,
        bool                      as_needed,
        int32_t                   group_id,
        bool                      is_crt,
        std::vector<LoadedObj>&   direct_objs,
        std::vector<GpuLinkDiag>& diags);
    bool parse_archive_data(
        std::shared_ptr<MappedFile> mf,
        bool                        is_thin,
        ParsedArchiveData&          ar,
        std::string&                err);
    bool parse_dso_data(
        const MappedFile& mf,
        ParsedDsoData&    dso,
        std::string&      err);
    bool parse_ld_script_tokens(
        const std::string&              script_path,
        const std::vector<std::string>& toks,
        bool                            whole_archive,
        bool                            as_needed,
        int32_t                         parent_group_id,
        std::vector<LoadedObj>&         direct_objs,
        std::vector<GpuLinkDiag>&       diags);
    bool extract_archive_member(
        LoadedArchive&            ar,
        uint32_t                  mem_idx,
        LoadedObj&                out_obj,
        std::string&              err);
};

} // namespace gpu_linker
