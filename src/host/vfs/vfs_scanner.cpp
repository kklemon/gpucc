#include "host/vfs/vfs_builder.hpp"
#include "core/dev_utils.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace fs = std::filesystem;

namespace {

inline size_t find_interesting_in_line(const char* s, size_t pos, size_t len) {
#if defined(__AVX2__)
    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i v_dq = _mm256_set1_epi8('"');
    const __m256i v_sq = _mm256_set1_epi8('\'');
    const __m256i v_sl = _mm256_set1_epi8('/');
    while (pos + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(s + pos));
        __m256i m = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_nl), _mm256_cmpeq_epi8(v, v_sl)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_dq), _mm256_cmpeq_epi8(v, v_sq)));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
        if (mask) return pos + (size_t)__builtin_ctz(mask);
        pos += 32;
    }
#endif
    while (pos < len) {
        char c = s[pos];
        if (c == '\n' || c == '"' || c == '\'' || c == '/') return pos;
        pos++;
    }
    return len;
}

} // namespace

HostVfsBuilder::~HostVfsBuilder() {
    close_inc_dir_fds();
}

void HostVfsBuilder::close_inc_dir_fds() {
    for (int fd : inc_dir_fds) {
        if (fd >= 0) ::close(fd);
    }
    inc_dir_fds.clear();
    for (int fd : iquote_dir_fds) {
        if (fd >= 0) ::close(fd);
    }
    iquote_dir_fds.clear();
}

HostVfsBuilder::DirStatInfo HostVfsBuilder::get_dir_stat(const std::string& dir) {
    size_t s = (size_t)(fnv1a_hash(dir.data(), (uint32_t)dir.size()) & (DIR_SHARDS - 1));
    auto& sh = dir_stat_shards[s];
    {
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(dir);
        if (it != sh.map.end()) return it->second;
    }
    DirStatInfo info{};
    struct stat st{};
    if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        info.exists = true;
        info.st_dev = st.st_dev;
        info.st_ino = st.st_ino;
        info.mtime_sec = st.st_mtim.tv_sec;
        info.mtime_nsec = st.st_mtim.tv_nsec;
    }
    {
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map[dir] = info;
    }
    return info;
}

std::string HostVfsBuilder::norm_path(const std::string& p) {
    if (p.find("/.") == std::string::npos && p.find("//") == std::string::npos &&
        (p.size() < 2 || p[0] != '.' || p[1] != '/')) {
        return p;
    }
    std::vector<std::string_view> parts;
    parts.reserve(16);
    bool abs = (!p.empty() && p[0] == '/');
    size_t i = 0, n = p.size();
    while (i < n) {
        while (i < n && p[i] == '/') i++;
        size_t j = i;
        while (j < n && p[j] != '/') j++;
        if (j > i) {
            std::string_view seg(p.data() + i, j - i);
            if (seg == ".") {
            } else if (seg == "..") {
                if (!parts.empty() && parts.back() != "..") parts.pop_back();
                else if (!abs) parts.push_back("..");
            } else {
                parts.push_back(seg);
            }
        }
        i = j;
    }
    std::string res;
    res.reserve(p.size());
    if (abs) res.push_back('/');
    for (size_t k = 0; k < parts.size(); k++) {
        if (k > 0) res.push_back('/');
        res.append(parts[k].data(), parts[k].size());
    }
    if (res.empty()) res = abs ? "/" : ".";
    return res;
}

std::string HostVfsBuilder::dirname_of(const std::string& p) {
    auto pos = p.find_last_of('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return p.substr(0, pos);
}

std::string HostVfsBuilder::make_abs(const std::string& p) const {
    if (!p.empty() && p[0] == '/') return p;
    if (cached_cwd.empty()) return fs::absolute(p).string();
    std::string r;
    r.reserve(cached_cwd.size() + 1 + p.size());
    r.append(cached_cwd);
    if (r.back() != '/') r.push_back('/');
    r.append(p);
    return r;
}

// Fast 64-bit word-wise content hash for sound same-size/same-tick edit detection
static inline uint64_t fast_content_hash64(const char* data, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        memcpy(&w, data + i, 8);
        h ^= w;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 31);
    }
    for (; i < len; i++) {
        h ^= (uint8_t)data[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline bool detect_volatile_builtins(const char* data, size_t len) {
    if (len < 8) return false;
    if (::memmem(data, len, "__DATE__", 8) != nullptr) return true;
    const char* p = static_cast<const char*>(::memmem(data, len, "__TIME", 6));
    while (p != nullptr) {
        size_t rem = (size_t)((data + len) - p);
        if (rem >= 8 && memcmp(p, "__TIME__", 8) == 0) return true;
        if (rem >= 13 && memcmp(p, "__TIMESTAMP__", 13) == 0) return true;
        p += 6;
        rem = (size_t)((data + len) - p);
        p = (rem >= 6) ? static_cast<const char*>(::memmem(p, rem, "__TIME", 6)) : nullptr;
    }
    return false;
}

// Fast Single-Pass AVX2 Scanner: '\r' -> ' ' AND extract #include/#define
void HostVfsBuilder::scan_cr_and_includes_avx2(
    char* buf, size_t rd, std::vector<VfsIncReq>& reqs,
    bool* out_has_dynamic_include)
{
    reqs.clear();
    if (out_has_dynamic_include) *out_has_dynamic_include = false;
    char* const base = buf;
    char* const end = buf + rd;
    bool seen_def = false;
    int  if_depth = 0;

    auto handle_hash = [&](const char* hp) {
        const char* b = hp;
        while (b > base && b[-1] != '\n') {
            char ch = b[-1];
            if (ch != ' ' && ch != '\t' && ch != '\r') return;
            b--;
        }
        const char* le = (const char*)memchr(hp, '\n', (size_t)(end - hp));
        if (!le) le = end;

        const char* p = hp + 1;
        while (p < le && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
        bool is_next = false;
        if (p + 12 <= le && memcmp(p, "include_next", 12) == 0 &&
            (p + 12 == le || p[12] == ' ' || p[12] == '\t' || p[12] == '\r' || p[12] == '<' || p[12] == '"')) {
            is_next = true; p += 12;
        } else if (p + 7 <= le && memcmp(p, "include", 7) == 0 &&
                   (p + 7 == le || p[7] == ' ' || p[7] == '\t' || p[7] == '\r' || p[7] == '<' || p[7] == '"')) {
            p += 7;
        } else {
            if (p + 6 <= le && memcmp(p, "define", 6) == 0 && (p + 6 == le || p[6] == ' ' || p[6] == '\t' || p[6] == '\r')) {
                const char* m = p + 6;
                while (m < le && (*m == ' ' || *m == '\t' || *m == '\r')) m++;
                bool is_pr_fmt = (m + 6 <= le && memcmp(m, "pr_fmt", 6) == 0 &&
                                  (m + 6 == le || m[6] == '(' || m[6] == ' ' || m[6] == '\t' || m[6] == '\r'));
                if (!is_pr_fmt) seen_def = true;
            } else if (p + 5 <= le && memcmp(p, "undef", 5) == 0 && (p + 5 == le || p[5] == ' ' || p[5] == '\t' || p[5] == '\r')) {
                seen_def = true;
            } else if ((p + 2 <= le && memcmp(p, "if", 2) == 0 && (p + 2 == le || p[2] == ' ' || p[2] == '\t' || p[2] == '\r' || p[2] == '(')) ||
                       (p + 5 <= le && memcmp(p, "ifdef", 5) == 0 && (p + 5 == le || p[5] == ' ' || p[5] == '\t' || p[5] == '\r')) ||
                       (p + 6 <= le && memcmp(p, "ifndef", 6) == 0 && (p + 6 == le || p[6] == ' ' || p[6] == '\t' || p[6] == '\r'))) {
                if_depth++;
            } else if (p + 5 <= le && memcmp(p, "endif", 5) == 0 &&
                       (p + 5 == le || p[5] == ' ' || p[5] == '\t' || p[5] == '\r' || p[5] == '/')) {
                if (if_depth > 0) if_depth--;
            }
            return;
        }
        while (p < le && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
        if (p >= le) return;
        char open_ch = *p;
        char close_ch = (open_ch == '"') ? '"' : (open_ch == '<' ? '>' : 0);
        if (!close_ch) {
            if (out_has_dynamic_include) *out_has_dynamic_include = true;
            if (is_ident_start_ch((unsigned char)open_ch)) {
                reqs.push_back({true, is_next, false, std::string(1, '\x01')});
            }
            return;
        }
        p++;
        const char* ns = p;
        const char* ne = (const char*)memchr(p, close_ch, (size_t)(le - p));
        if (!ne || ne == ns) return;
        reqs.push_back({open_ch == '"', is_next, (!seen_def && if_depth == 0), std::string(ns, (size_t)(ne - ns))});
    };

    size_t i = 0;
#if defined(__AVX2__)
    const __m256i v_cr   = _mm256_set1_epi8('\r');
    const __m256i v_hash = _mm256_set1_epi8('#');
    for (; i + 32 <= rd; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(base + i));
        uint32_t m_cr = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_cr));
        while (__builtin_expect(m_cr != 0, 0)) {
            uint32_t bit = (uint32_t)__builtin_ctz(m_cr);
            size_t pos = i + bit;
            if (!(pos > 0 && base[pos - 1] == '\\' && pos + 1 < rd && base[pos + 1] == '\n')) {
                base[pos] = ' ';
            }
            m_cr &= m_cr - 1;
        }
        uint32_t m_h = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_hash));
        while (__builtin_expect(m_h != 0, 0)) {
            uint32_t bit = (uint32_t)__builtin_ctz(m_h);
            handle_hash(base + i + bit);
            m_h &= m_h - 1;
        }
    }
#elif defined(__SSE2__)
    const __m128i v_cr   = _mm_set1_epi8('\r');
    const __m128i v_hash = _mm_set1_epi8('#');
    for (; i + 16 <= rd; i += 16) {
        __m128i v = _mm_loadu_si128((const __m128i*)(base + i));
        uint32_t m_cr = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_cr));
        while (__builtin_expect(m_cr != 0, 0)) {
            uint32_t bit = (uint32_t)__builtin_ctz(m_cr);
            size_t pos = i + bit;
            if (!(pos > 0 && base[pos - 1] == '\\' && pos + 1 < rd && base[pos + 1] == '\n')) {
                base[pos] = ' ';
            }
            m_cr &= m_cr - 1;
        }
        uint32_t m_h = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_hash));
        while (__builtin_expect(m_h != 0, 0)) {
            uint32_t bit = (uint32_t)__builtin_ctz(m_h);
            handle_hash(base + i + bit);
            m_h &= m_h - 1;
        }
    }
#endif
    for (; i < rd; i++) {
        if (base[i] == '\r') {
            if (!(i > 0 && base[i - 1] == '\\' && i + 1 < rd && base[i + 1] == '\n')) {
                base[i] = ' ';
            }
        }
        else if (base[i] == '#') handle_hash(base + i);
    }
}

void HostVfsBuilder::detect_include_guard(const char* s, size_t len, uint64_t& out_hash, std::string& out_name) {
    out_hash = 0;
    out_name.clear();
    size_t pos = 0;
    auto skip_ws_com = [&]() {
        while (pos < len) {
            if (is_space_ch((unsigned char)s[pos])) { pos++; continue; }
            if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                pos = nl ? (size_t)(nl - s) : len;
                continue;
            }
            if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                pos += 2;
                while (pos + 1 < len) {
                    const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                    if (!st) { pos = len; break; }
                    pos = (size_t)(st - s);
                    if (s[pos + 1] == '/') { pos += 2; break; }
                    pos++;
                }
                continue;
            }
            break;
        }
    };
    skip_ws_com();
    if (pos >= len || s[pos] != '#') return;
    pos++;
    while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
    if (pos + 6 >= len || memcmp(s + pos, "ifndef", 6) != 0 || (s[pos+6] != ' ' && s[pos+6] != '\t')) return;
    pos += 6;
    while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
    size_t gs = pos;
    while (pos < len && is_ident_cont_ch((unsigned char)s[pos])) pos++;
    size_t ge = pos;
    if (ge <= gs) return;
    std::string gname(s + gs, ge - gs);
    const char* nl0 = (const char*)memchr(s + pos, '\n', len - pos);
    pos = nl0 ? (size_t)(nl0 - s) : len;

    int depth = 1;
    size_t endif_end = 0;
    bool ok = true;
    while (pos < len && depth > 0) {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n')) pos++;
        if (pos >= len) break;
        if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
            pos += 2;
            while (pos + 1 < len) {
                const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                if (!st) { pos = len; break; }
                pos = (size_t)(st - s);
                if (s[pos + 1] == '/') { pos += 2; break; }
                pos++;
            }
            continue;
        }
        if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
            const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
            pos = nl ? (size_t)(nl - s) : len;
            continue;
        }
        if (s[pos] == '#') {
            pos++;
            while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
            size_t ks = pos;
            while (pos < len && is_ident_cont_ch((unsigned char)s[pos])) pos++;
            size_t kl = pos - ks;
            if ((kl == 2 && memcmp(s + ks, "if", 2) == 0) ||
                (kl == 5 && memcmp(s + ks, "ifdef", 5) == 0) ||
                (kl == 6 && memcmp(s + ks, "ifndef", 6) == 0)) {
                depth++;
            } else if (kl == 5 && memcmp(s + ks, "endif", 5) == 0) {
                depth--;
                if (depth == 0) {
                    const char* nl = (const char*)memchr(s + pos, '\n', len - pos);
                    pos = nl ? (size_t)(nl - s) : len;
                    endif_end = pos;
                    break;
                }
            } else if (depth == 1 &&
                       ((kl == 4 && memcmp(s + ks, "else", 4) == 0) ||
                        (kl == 4 && memcmp(s + ks, "elif", 4) == 0))) {
                ok = false;
                break;
            }
        }
        while (pos < len && s[pos] != '\n') {
            pos = find_interesting_in_line(s, pos, len);
            if (pos >= len || s[pos] == '\n') break;
            if (s[pos] == '"' || s[pos] == '\'') {
                char q = s[pos++];
                while (pos < len && s[pos] != q && s[pos] != '\n') {
                    if (s[pos] == '\\' && pos + 1 < len) pos += 2;
                    else pos++;
                }
                if (pos < len && s[pos] == q) pos++;
            } else if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                pos += 2;
                while (pos + 1 < len) {
                    const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                    if (!st) { pos = len; break; }
                    pos = (size_t)(st - s);
                    if (s[pos + 1] == '/') { pos += 2; break; }
                    pos++;
                }
            } else if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                pos = nl ? (size_t)(nl - s) : len;
                break;
            } else {
                pos++;
            }
        }
    }
    if (ok && depth == 0 && endif_end > 0) {
        pos = endif_end;
        skip_ws_com();
        if (pos >= len) {
            out_name = std::move(gname);
            out_hash = fnv1a_hash(out_name.c_str(), (uint32_t)out_name.size());
        }
    }
}

HostVfsBuilder::RawFileBuf HostVfsBuilder::read_and_guard_file(
    const std::string& np, int32_t inc_dir_id, bool detect_guard,
    int dir_fd, const char* rel_name)
{
    RawFileBuf rf;
    rf.np = np;
    rf.inc_dir_id = inc_dir_id;

    if (daemon_cache) {
        auto cf = daemon_cache->find_file(np);
        if (cf) {
            if (is_immutable_sys_path(np, cached_builtin_inc_dir) &&
                (!detect_guard || cf->guard_checked)) {
                rf.cached = std::move(cf);
                rf.ok = true;
                return rf;
            }
            struct stat st{};
            int sr = (dir_fd >= 0 && rel_name) ? ::fstatat(dir_fd, rel_name, &st, 0) : ::stat(np.c_str(), &st);
            if (sr == 0 && S_ISREG(st.st_mode) &&
                st.st_dev == cf->st_dev && st.st_ino == cf->st_ino &&
                st.st_size == cf->st_size &&
                st.st_mtim.tv_sec == cf->mtime_sec && st.st_mtim.tv_nsec == cf->mtime_nsec)
            {
                if (!detect_guard || cf->guard_checked) {
                    rf.cached = std::move(cf);
                    rf.ok = true;
                    return rf;
                }
            }
        } else {
            DaemonMissingEntry me{};
            if (daemon_cache->find_missing(np, me)) {
                std::string pdir = dirname_of(np);
                if (is_immutable_sys_path(pdir, cached_builtin_inc_dir)) {
                    return rf;
                }
                DirStatInfo dsi = get_dir_stat(pdir);
                if (me.dir_absent && !dsi.exists) return rf;
                if (!me.dir_absent && dsi.exists &&
                    dsi.mtime_sec == me.dir_mtime_sec && dsi.mtime_nsec == me.dir_mtime_nsec) {
                    return rf;
                }
                daemon_cache->erase_missing(np);
            }
        }
    }

    int fd = (dir_fd >= 0 && rel_name) ? ::openat(dir_fd, rel_name, O_RDONLY) : ::open(np.c_str(), O_RDONLY);
    if (fd < 0) {
        if (daemon_cache) {
            DirStatInfo dsi = get_dir_stat(dirname_of(np));
            DaemonMissingEntry me{dsi.mtime_sec, dsi.mtime_nsec, !dsi.exists};
            daemon_cache->put_missing(np, me);
        }
        return rf;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { ::close(fd); return rf; }
    size_t sz = (size_t)st.st_size;

    RawByteVec buf;
    buf.alloc_uninit(sz + 2);
    size_t rd = 0;
    while (rd < sz) {
        ssize_t n = ::read(fd, buf.data() + rd, sz - rd);
        if (n <= 0) break;
        rd += (size_t)n;
    }
    ::close(fd);
    buf.sz = rd + 2;
    buf.data()[rd] = '\n';
    buf.data()[rd + 1] = '\0';

    std::vector<VfsIncReq> incs;
    bool has_dyn_inc = false;
    scan_cr_and_includes_avx2(buf.data(), rd, incs, &has_dyn_inc);
    uint64_t chash = fast_content_hash64(buf.data(), rd);
    bool has_vol = detect_volatile_builtins(buf.data(), rd);

    uint64_t g_hash = 0;
    std::string g_name;
    if (detect_guard) {
        detect_include_guard(buf.data(), rd, g_hash, g_name);
    }

    if (daemon_cache) {
        auto cf = std::make_shared<DaemonCachedFile>();
        cf->st_dev = st.st_dev;
        cf->st_ino = st.st_ino;
        cf->st_size = st.st_size;
        cf->mtime_sec = st.st_mtim.tv_sec;
        cf->mtime_nsec = st.st_mtim.tv_nsec;
        cf->content_hash = chash;
        cf->has_volatile_builtin = has_vol;
        cf->has_dynamic_include = has_dyn_inc;
        cf->data = std::move(buf);
        cf->rd_len = (uint32_t)rd;
        cf->g_hash = g_hash;
        cf->g_name = std::move(g_name);
        cf->guard_checked = detect_guard;
        cf->incs = std::move(incs);
        daemon_cache->put_file(np, cf);
        rf.cached = std::move(cf);
    } else {
        rf.data = std::move(buf);
        rf.rd_len = (uint32_t)rd;
        rf.g_hash = g_hash;
        rf.g_name = std::move(g_name);
        rf.incs = std::move(incs);
        rf.st_dev = st.st_dev;
        rf.st_ino = st.st_ino;
        rf.st_size = st.st_size;
        rf.mtime_sec = st.st_mtim.tv_sec;
        rf.mtime_nsec = st.st_mtim.tv_nsec;
        rf.content_hash = chash;
        rf.has_volatile_builtin = has_vol;
        rf.has_dynamic_include = has_dyn_inc;
        rf.has_stat = true;
    }
    rf.ok = true;
    return rf;
}

int32_t HostVfsBuilder::commit_raw_file(RawFileBuf& rf, std::queue<int32_t>& bfs) {
    auto it = path_to_id.find(rf.np);
    if (it != path_to_id.end()) return it->second;
    if (!rf.ok) { missing_paths.insert(rf.np); return -1; }

    uint32_t data_off = cur_data_off;
    size_t blen = rf.bytes_len();
    cur_data_off += (uint32_t)blen;
    uint32_t rd = rf.raw_rd();

    std::string dir = dirname_of(rf.np);
    uint32_t p_off = (uint32_t)paths_buf.size();
    paths_buf.append(rf.np);
    paths_buf.push_back('\0');
    uint32_t d_off = (uint32_t)paths_buf.size();
    paths_buf.append(dir);
    paths_buf.push_back('\0');

    uint64_t gh = rf.guard_hash();
    const std::string& gn = rf.guard_name();
    uint32_t g_off = 0, g_len = 0;
    if (gh != 0 && !gn.empty()) {
        g_off = (uint32_t)paths_buf.size();
        g_len = (uint32_t)gn.size();
        paths_buf.append(gn);
        paths_buf.push_back('\0');
    }

    VfsFileEntry e{};
    e.path_off = p_off;
    e.path_len = (uint32_t)rf.np.size();
    e.dir_off  = d_off;
    e.dir_len  = (uint32_t)dir.size();
    e.data_off = data_off;
    e.data_len = rd + 1;
    e.path_hash = fnv1a_hash(rf.np.c_str(), (uint32_t)rf.np.size());
    e.include_dir_id = rf.inc_dir_id;
    e.guard_hash = gh;
    e.guard_off  = g_off;
    e.guard_len  = g_len;

    int32_t id = (int32_t)files.size();
    files.push_back(e);

    FilePayload pl;
    if (rf.cached) {
        pl.cached = std::move(rf.cached);
        pl.ptr = pl.cached->data.data();
        pl.len = pl.cached->data.size();
        pl.incs_ptr = &pl.cached->incs;
        pl.st_dev = pl.cached->st_dev;
        pl.st_ino = pl.cached->st_ino;
        pl.st_size = pl.cached->st_size;
        pl.mtime_sec = pl.cached->mtime_sec;
        pl.mtime_nsec = pl.cached->mtime_nsec;
        pl.content_hash = pl.cached->content_hash;
        pl.has_volatile_builtin = pl.cached->has_volatile_builtin;
        pl.has_dynamic_include = pl.cached->has_dynamic_include;
        pl.has_stat = true;
    } else {
        pl.owned_bytes = std::move(rf.data);
        pl.owned_incs  = std::move(rf.incs);
        pl.ptr = pl.owned_bytes.data();
        pl.len = pl.owned_bytes.size();
        pl.incs_ptr = nullptr;
        pl.st_dev = rf.st_dev;
        pl.st_ino = rf.st_ino;
        pl.st_size = rf.st_size;
        pl.mtime_sec = rf.mtime_sec;
        pl.mtime_nsec = rf.mtime_nsec;
        pl.content_hash = rf.content_hash;
        pl.has_volatile_builtin = rf.has_volatile_builtin;
        pl.has_dynamic_include = rf.has_dynamic_include;
        pl.has_stat = rf.has_stat;
    }
    payloads.push_back(std::move(pl));

    file_direct_incs.emplace_back();
    file_pre_def_incs.emplace_back();
    path_to_id[rf.np] = id;
    bfs.push(id);
    return id;
}

const std::vector<VfsIncReq>& HostVfsBuilder::get_file_incs(int32_t fid) const {
    const auto& pl = payloads[fid];
    return pl.incs_ptr ? *pl.incs_ptr : pl.owned_incs;
}

int32_t HostVfsBuilder::load_file(const std::string& raw_path, int32_t inc_dir_id, std::queue<int32_t>& bfs, bool is_root_tu) {
    std::string np = norm_path(raw_path);
    auto it = path_to_id.find(np);
    if (it != path_to_id.end()) return it->second;
    if (missing_paths.count(np)) return -1;
    RawFileBuf rf = read_and_guard_file(np, inc_dir_id, !is_root_tu);
    return commit_raw_file(rf, bfs);
}

std::vector<int32_t> HostVfsBuilder::load_files_parallel(
    const std::vector<std::pair<std::string, int32_t>>& raw_items,
    bool is_root_tu,
    std::queue<int32_t>& bfs)
{
    size_t n = raw_items.size();
    std::vector<int32_t> out_ids(n, -1);
    std::vector<std::string> nps(n);
    std::vector<size_t> to_load_idx;
    std::unordered_map<std::string, size_t> seen_batch;
    seen_batch.reserve(n);
    for (size_t i = 0; i < n; i++) {
        nps[i] = norm_path(raw_items[i].first);
        auto it = path_to_id.find(nps[i]);
        if (it != path_to_id.end()) { out_ids[i] = it->second; continue; }
        if (missing_paths.count(nps[i])) continue;
        if (seen_batch.emplace(nps[i], to_load_idx.size()).second) {
            to_load_idx.push_back(i);
        }
    }
    size_t m = to_load_idx.size();
    if (m == 0) return out_ids;
    std::vector<RawFileBuf> bufs(m);
    if (m <= 4 || (daemon_cache && m <= 32)) {
        for (size_t k = 0; k < m; k++) {
            size_t idx = to_load_idx[k];
            bufs[k] = read_and_guard_file(nps[idx], raw_items[idx].second, !is_root_tu);
        }
    } else {
        global_vfs_pool().parallel_for(m, [&](size_t k) {
            size_t idx = to_load_idx[k];
            bufs[k] = read_and_guard_file(nps[idx], raw_items[idx].second, !is_root_tu);
        }, 4);
    }
    for (size_t k = 0; k < m; k++) commit_raw_file(bufs[k], bfs);
    for (size_t i = 0; i < n; i++) {
        if (out_ids[i] < 0) {
            auto it = path_to_id.find(nps[i]);
            if (it != path_to_id.end()) out_ids[i] = it->second;
        }
    }
    return out_ids;
}

int32_t HostVfsBuilder::add_virtual_file(const std::string& vpath, const std::string& content) {
    std::string vbuf = content;
    if (vbuf.empty() || vbuf.back() != '\n') vbuf.push_back('\n');
    uint32_t data_len = (uint32_t)vbuf.size();
    vbuf.push_back('\0');
    uint32_t data_off = cur_data_off;
    cur_data_off += (uint32_t)vbuf.size();

    std::string dir = dirname_of(vpath);
    uint32_t p_off = (uint32_t)paths_buf.size();
    paths_buf.append(vpath); paths_buf.push_back('\0');
    uint32_t d_off = (uint32_t)paths_buf.size();
    paths_buf.append(dir); paths_buf.push_back('\0');
    VfsFileEntry e{};
    e.path_off = p_off; e.path_len = (uint32_t)vpath.size();
    e.dir_off = d_off;  e.dir_len = (uint32_t)dir.size();
    e.data_off = data_off; e.data_len = data_len;
    e.path_hash = fnv1a_hash(vpath.c_str(), (uint32_t)vpath.size());
    e.include_dir_id = -1;
    int32_t id = (int32_t)files.size();
    files.push_back(e);

    FilePayload pl;
    pl.virt_bytes = std::move(vbuf);
    pl.ptr = nullptr;
    pl.len = pl.virt_bytes.size();
    payloads.push_back(std::move(pl));

    file_direct_incs.emplace_back();
    file_pre_def_incs.emplace_back();
    path_to_id[vpath] = id;
    return id;
}

void HostVfsBuilder::process_bfs_level(const std::vector<int32_t>& level, std::queue<int32_t>& bfs) {
    size_t L = level.size();
    if (L == 0) return;

    struct LookupJob {
        bool is_quoted;
        bool is_next;
        int32_t inc_dir_id;
        std::string cur_dir;
        std::string rel;
    };
    std::vector<LookupJob> jobs;
    std::unordered_map<std::string, size_t> job_dedup;
    job_dedup.reserve(L * 4 + 64);
    std::vector<std::vector<int64_t>> req_ref(L);

    std::vector<std::string> computed_inc_dirs;
    std::unordered_set<std::string> computed_inc_dir_set;

    for (size_t i = 0; i < L; i++) {
        int32_t fid = level[i];
        const VfsFileEntry& f = files[fid];
        std::string cur_dir(paths_buf.c_str() + f.dir_off, f.dir_len);
        const auto& rq_vec = get_file_incs(fid);
        req_ref[i].resize(rq_vec.size(), -1);
        for (size_t r = 0; r < rq_vec.size(); r++) {
            const auto& rq = rq_vec[r];
            if (rq.rel.size() == 1 && rq.rel[0] == '\x01') {
                if (!cur_dir.empty() && computed_inc_dir_set.insert(cur_dir).second) {
                    computed_inc_dirs.push_back(cur_dir);
                }
                continue;
            }
            if (!rq.is_quoted && !rq.is_next) {
                auto ait = angle_inc_cache.find(rq.rel);
                if (ait != angle_inc_cache.end()) { req_ref[i][r] = ait->second; continue; }
            } else if (rq.is_quoted && !rq.is_next) {
                std::string qcand = norm_path(cur_dir + "/" + rq.rel);
                auto pit = path_to_id.find(qcand);
                if (pit != path_to_id.end()) { req_ref[i][r] = pit->second; continue; }
                if (iquote_dirs.empty() && missing_paths.count(qcand)) {
                    auto ait = angle_inc_cache.find(rq.rel);
                    if (ait != angle_inc_cache.end()) { req_ref[i][r] = ait->second; continue; }
                }
            }
            std::string key;
            if (!rq.is_quoted && !rq.is_next) {
                key.reserve(2 + rq.rel.size());
                key.append("A\1", 2); key.append(rq.rel);
            } else if (rq.is_quoted && !rq.is_next) {
                key.reserve(3 + cur_dir.size() + rq.rel.size());
                key.append("Q\1", 2); key.append(cur_dir); key.push_back('\1'); key.append(rq.rel);
            } else {
                key = "N\1" + std::to_string(f.include_dir_id) + "\1" + rq.rel;
            }
            auto [jit, ins] = job_dedup.emplace(std::move(key), jobs.size());
            if (ins) jobs.push_back({rq.is_quoted, rq.is_next, f.include_dir_id, rq.is_quoted ? cur_dir : std::string(), rq.rel});
            req_ref[i][r] = -2 - (int64_t)jit->second;
        }
    }

    size_t nj = jobs.size();
    struct LookupRes {
        int32_t existing_fid = -1;
        RawFileBuf rf;
        bool used_angle_fallback = false;
        bool matched_iquote = false;
        std::string iquote_alias_key;
        std::string missed_quoted;
    };
    std::vector<LookupRes> jres(nj);

    auto probe_inc_dir = [&](int k, const std::string& rel, LookupRes& out) -> bool {
        std::string np = norm_path(inc_dirs[k] + "/" + rel);
        auto pit = path_to_id.find(np);
        if (pit != path_to_id.end()) { out.existing_fid = pit->second; return true; }
        if (missing_paths.count(np)) return false;
        int dfd = (k < (int)inc_dir_fds.size()) ? inc_dir_fds[k] : -1;
        bool simple_rel = (dfd >= 0 && !rel.empty() && rel[0] != '/');
        RawFileBuf rf = read_and_guard_file(np, k, true,
                                            simple_rel ? dfd : -1,
                                            simple_rel ? rel.c_str() : nullptr);
        if (rf.ok) { out.rf = std::move(rf); return true; }
        return false;
    };

    auto run_job = [&](size_t j) {
        const auto& jb = jobs[j];
        auto& out = jres[j];
        if (jb.is_quoted && !jb.is_next) {
            std::string qnp = norm_path(jb.cur_dir + "/" + jb.rel);
            auto pit = path_to_id.find(qnp);
            if (pit != path_to_id.end()) { out.existing_fid = pit->second; return; }
            if (!missing_paths.count(qnp)) {
                RawFileBuf rf = read_and_guard_file(qnp, jb.inc_dir_id, true);
                if (rf.ok) { out.rf = std::move(rf); return; }
                out.missed_quoted = qnp;
            }
            for (size_t q = 0; q < iquote_dirs.size(); q++) {
                std::string iqnp = norm_path(iquote_dirs[q] + "/" + jb.rel);
                auto iqpit = path_to_id.find(iqnp);
                if (iqpit != path_to_id.end()) {
                    out.existing_fid = iqpit->second;
                    out.matched_iquote = true;
                    out.iquote_alias_key = std::move(qnp);
                    return;
                }
                if (missing_paths.count(iqnp)) continue;
                int dfd = (q < iquote_dir_fds.size()) ? iquote_dir_fds[q] : -1;
                bool simple_rel = (dfd >= 0 && !jb.rel.empty() && jb.rel[0] != '/');
                RawFileBuf rf = read_and_guard_file(iqnp, -1, true,
                                                    simple_rel ? dfd : -1,
                                                    simple_rel ? jb.rel.c_str() : nullptr);
                if (rf.ok) {
                    out.rf = std::move(rf);
                    out.matched_iquote = true;
                    out.iquote_alias_key = std::move(qnp);
                    return;
                }
            }
        }
        if (!jb.is_next) {
            out.used_angle_fallback = true;
            auto ait = angle_inc_cache.find(jb.rel);
            if (ait != angle_inc_cache.end()) { out.existing_fid = ait->second; return; }
            for (int k = 0; k < (int)inc_dirs.size(); k++) {
                if (probe_inc_dir(k, jb.rel, out)) return;
            }
        } else {
            int start_idx = jb.inc_dir_id + 1;
            for (int k = start_idx; k < (int)inc_dirs.size(); k++) {
                if (probe_inc_dir(k, jb.rel, out)) return;
            }
        }
    };

    if (nj <= 8 || (daemon_cache && nj <= 32)) {
        for (size_t j = 0; j < nj; j++) run_job(j);
    } else {
        global_vfs_pool().parallel_for(nj, run_job, 4);
    }

    // Deterministic single-threaded commit
    std::vector<int32_t> job_fid(nj, -1);
    for (size_t j = 0; j < nj; j++) {
        auto& res = jres[j];
        if (!res.missed_quoted.empty()) missing_paths.insert(res.missed_quoted);
        int32_t fid = res.existing_fid;
        if (fid < 0 && res.rf.ok) {
            fid = commit_raw_file(res.rf, bfs);
        }
        job_fid[j] = fid;
        if (res.matched_iquote && fid >= 0 && !res.iquote_alias_key.empty()) {
            if (iquote_alias_keys.insert(res.iquote_alias_key).second) {
                iquote_aliases.emplace_back(std::move(res.iquote_alias_key), fid);
            }
        }
        if (res.used_angle_fallback) {
            angle_inc_cache.emplace(jobs[j].rel, fid);
        }
    }

    for (size_t i = 0; i < L; i++) {
        int32_t fid = level[i];
        const auto& rq_vec = get_file_incs(fid);
        std::vector<int32_t> resolved_all, resolved_pre;
        resolved_all.reserve(rq_vec.size());
        resolved_pre.reserve(rq_vec.size());
        for (size_t r = 0; r < rq_vec.size(); r++) {
            int64_t ref = req_ref[i][r];
            int32_t target = (ref <= -2) ? job_fid[(size_t)(-2 - ref)] : (int32_t)ref;
            if (target >= 0) {
                resolved_all.push_back(target);
                if (rq_vec[r].pre_def) resolved_pre.push_back(target);
            }
        }
        file_direct_incs[fid] = std::move(resolved_all);
        file_pre_def_incs[fid] = std::move(resolved_pre);
    }

    if (!computed_inc_dirs.empty()) {
        preload_project_headers(computed_inc_dirs, -1, bfs);
    }
}

bool HostVfsBuilder::scan_dir_headers_posix(const std::string& root, std::vector<std::string>& found, size_t limit) {
    std::vector<std::string> stack;
    stack.push_back(root);
    while (!stack.empty()) {
        std::string cur = std::move(stack.back());
        stack.pop_back();
        DIR* d = ::opendir(cur.c_str());
        if (!d) continue;
        struct dirent* de;
        while ((de = ::readdir(d)) != nullptr) {
            const char* nm = de->d_name;
            if (nm[0] == '.' && (nm[1] == '\0' || (nm[1] == '.' && nm[2] == '\0'))) continue;
            unsigned char dt = de->d_type;
            if (dt == DT_DIR) {
                stack.push_back(cur + "/" + nm);
            } else if (dt == DT_REG || dt == DT_UNKNOWN || dt == DT_LNK) {
                size_t nl = strlen(nm);
                bool match = (nl >= 2 && nm[nl-2] == '.' && nm[nl-1] == 'h') ||
                             (nl >= 4 && memcmp(nm + nl - 4, ".inc", 4) == 0) ||
                             (nl >= 4 && memcmp(nm + nl - 4, ".def", 4) == 0);
                if (match || dt == DT_UNKNOWN) {
                    std::string full = cur + "/" + nm;
                    if (dt == DT_UNKNOWN) {
                        struct stat st{};
                        if (::stat(full.c_str(), &st) != 0) continue;
                        if (S_ISDIR(st.st_mode)) { stack.push_back(std::move(full)); continue; }
                        if (!S_ISREG(st.st_mode) || !match) continue;
                    }
                    found.push_back(std::move(full));
                    if (found.size() > limit) { ::closedir(d); return false; }
                }
            }
        }
        ::closedir(d);
    }
    return true;
}

void HostVfsBuilder::preload_project_headers(const std::vector<std::string>& dirs, int32_t base_inc_idx, std::queue<int32_t>& bfs) {
    size_t nd = dirs.size();
    if (nd == 0) return;
    std::vector<std::vector<std::string>> per_dir(nd);
    std::vector<bool> ok_dir(nd, false);

    auto scan_one_dir = [&](size_t idx) {
        const std::string& d = dirs[idx];
        if (daemon_cache) {
            if (is_immutable_sys_path(d, cached_builtin_inc_dir)) {
                std::lock_guard<std::mutex> lk(daemon_cache->dir_mtx);
                auto it = daemon_cache->preload_dirs.find(d);
                if (it != daemon_cache->preload_dirs.end()) {
                    ok_dir[idx] = !it->second.too_large;
                    if (ok_dir[idx]) per_dir[idx] = it->second.files;
                    return;
                }
            }
            struct stat st{};
            if (::stat(d.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return;
            {
                std::lock_guard<std::mutex> lk(daemon_cache->dir_mtx);
                auto it = daemon_cache->preload_dirs.find(d);
                if (it != daemon_cache->preload_dirs.end() &&
                    it->second.mtime_sec == st.st_mtim.tv_sec &&
                    it->second.mtime_nsec == st.st_mtim.tv_nsec) {
                    ok_dir[idx] = !it->second.too_large;
                    if (ok_dir[idx]) per_dir[idx] = it->second.files;
                    return;
                }
            }
            std::vector<std::string> found;
            found.reserve(64);
            bool under = scan_dir_headers_posix(d, found, 400);
            ok_dir[idx] = under;
            {
                std::lock_guard<std::mutex> lk(daemon_cache->dir_mtx);
                DaemonDirPreload dp;
                dp.mtime_sec = st.st_mtim.tv_sec;
                dp.mtime_nsec = st.st_mtim.tv_nsec;
                dp.too_large = !under;
                if (under) dp.files = found;
                daemon_cache->preload_dirs[d] = std::move(dp);
            }
            if (under) per_dir[idx] = std::move(found);
        } else {
            std::vector<std::string> found;
            found.reserve(64);
            if (scan_dir_headers_posix(d, found, 400)) {
                ok_dir[idx] = true;
                per_dir[idx] = std::move(found);
            }
        }
    };
    if (nd <= 2) {
        for (size_t idx = 0; idx < nd; idx++) scan_one_dir(idx);
    } else {
        global_vfs_pool().parallel_for(nd, scan_one_dir, 2);
    }

    std::vector<std::pair<std::string, int32_t>> batch;
    for (size_t idx = 0; idx < nd; idx++) {
        if (!ok_dir[idx]) continue;
        int32_t id = (base_inc_idx >= 0) ? (int32_t)(base_inc_idx + idx) : -1;
        for (auto& p : per_dir[idx]) batch.emplace_back(std::move(p), id);
    }
    if (!batch.empty()) {
        load_files_parallel(batch, false, bfs);
    }
}

std::string HostVfsBuilder::build_predefs_string(
    const std::vector<std::string>& cli_defines,
    uint32_t compile_flags,
    bool is_c11,
    const std::vector<std::pair<bool, std::string>>& macro_ops)
{
    bool is_kernel = (compile_flags & CF_KERNEL_MODEL) != 0;
    if (!macro_ops.empty()) {
        for (const auto& op : macro_ops) {
            if (!op.first) {
                if (op.second == "__KERNEL__" || op.second.rfind("__KERNEL__=", 0) == 0) is_kernel = true;
            } else {
                if (op.second == "__KERNEL__") is_kernel = false;
            }
        }
    } else {
        for (const auto& d : cli_defines) {
            if (d == "__KERNEL__" || d.rfind("__KERNEL__=", 0) == 0) is_kernel = true;
        }
    }

    std::string pd;
    pd.reserve(8192);
    pd += "#define __STDC__ 1\n";
    pd += is_kernel ? "#define __STDC_HOSTED__ 0\n" : "#define __STDC_HOSTED__ 1\n";
    uint32_t std_bits = compile_flags & CF_STD_MASK;
    if (std_bits == CF_STD_C89) {
        // C89/C90: omit __STDC_VERSION__
    } else if (std_bits == CF_STD_C23) {
        pd += "#define __STDC_VERSION__ 202311L\n";
    } else if (std_bits == CF_STD_C17) {
        pd += "#define __STDC_VERSION__ 201710L\n";
    } else if (std_bits == CF_STD_C11) {
        pd += "#define __STDC_VERSION__ 201112L\n";
    } else {
        // C99 / GNU99 (or legacy compile_flags == 0)
        if ((is_kernel && !(compile_flags & CF_STRICT_C99)) || is_c11) {
            pd += "#define __STDC_VERSION__ 201112L\n";
        } else {
            pd += "#define __STDC_VERSION__ 199901L\n";
        }
    }
    pd +=
        "#define __GPUCC__ 1\n"
        "#define __x86_64__ 1\n"
        "#define __x86_64 1\n"
        "#define __amd64__ 1\n"
        "#define __amd64 1\n"
        "#define __LP64__ 1\n"
        "#define _LP64 1\n"
        "#define __linux__ 1\n"
        "#define __linux 1\n"
        "#define __gnu_linux__ 1\n"
        "#define linux 1\n"
        "#define __unix__ 1\n"
        "#define __unix 1\n"
        "#define unix 1\n"
        "#define __ELF__ 1\n"
        "#define __USER_LABEL_PREFIX__\n"
        "#define __REGISTER_PREFIX__\n"
        "#define __ORDER_LITTLE_ENDIAN__ 1234\n"
        "#define __ORDER_BIG_ENDIAN__ 4321\n"
        "#define __ORDER_PDP_ENDIAN__ 3412\n"
        "#define __BYTE_ORDER__ 1234\n"
        "#define __FLOAT_WORD_ORDER__ 1234\n"
        "#define __SIZEOF_POINTER__ 8\n"
        "#define __SIZEOF_LONG__ 8\n"
        "#define __SIZEOF_LONG_LONG__ 8\n"
        "#define __SIZEOF_INT__ 4\n"
        "#define __SIZEOF_SHORT__ 2\n"
        "#define __SIZEOF_FLOAT__ 4\n"
        "#define __SIZEOF_DOUBLE__ 8\n"
        "#define __SIZEOF_LONG_DOUBLE__ 16\n"
        "#define __SIZEOF_INT128__ 16\n"
        "#define __FLT_EVAL_METHOD__ 0\n"
        "#define __FLT_RADIX__ 2\n"
        "#define __DECIMAL_DIG__ 21\n"
        "#define __FLT_MANT_DIG__ 24\n"
        "#define __FLT_DIG__ 6\n"
        "#define __FLT_MIN_EXP__ (-125)\n"
        "#define __FLT_MIN_10_EXP__ (-37)\n"
        "#define __FLT_MAX_EXP__ 128\n"
        "#define __FLT_MAX_10_EXP__ 38\n"
        "#define __FLT_MAX__ 3.40282346638528859811704183484516925e+38F\n"
        "#define __FLT_MIN__ 1.17549435082228750796873653722224568e-38F\n"
        "#define __FLT_EPSILON__ 1.19209289550781250000000000000000000e-7F\n"
        "#define __FLT_DENORM_MIN__ 1.40129846432481707092372958328991613e-45F\n"
        "#define __DBL_MANT_DIG__ 53\n"
        "#define __DBL_DIG__ 15\n"
        "#define __DBL_MIN_EXP__ (-1021)\n"
        "#define __DBL_MIN_10_EXP__ (-307)\n"
        "#define __DBL_MAX_EXP__ 1024\n"
        "#define __DBL_MAX_10_EXP__ 308\n"
        "#define __DBL_MAX__ ((double)1.79769313486231570814527423731704357e+308L)\n"
        "#define __DBL_MIN__ ((double)2.22507385850720138309023271733240406e-308L)\n"
        "#define __DBL_EPSILON__ ((double)2.22044604925031308084726333618164062e-16L)\n"
        "#define __DBL_DENORM_MIN__ ((double)4.94065645841246544176568792868221372e-324L)\n"
        "#define __LDBL_MANT_DIG__ 64\n"
        "#define __LDBL_DIG__ 18\n"
        "#define __LDBL_MIN_EXP__ (-16381)\n"
        "#define __LDBL_MIN_10_EXP__ (-4931)\n"
        "#define __LDBL_MAX_EXP__ 16384\n"
        "#define __LDBL_MAX_10_EXP__ 4932\n"
        "#define __LDBL_MAX__ 1.79769313486231570814527423731704357e+308L\n"
        "#define __LDBL_MIN__ 2.22507385850720138309023271733240406e-308L\n"
        "#define __LDBL_EPSILON__ 2.22044604925031308084726333618164062e-16L\n"
        "#define __SIZEOF_INT128__ 16\n"
        "#define __SIZEOF_SIZE_T__ 8\n"
        "#define __SIZEOF_PTRDIFF_T__ 8\n"
        "#define __SIZEOF_WCHAR_T__ 4\n"
        "#define __SIZEOF_WINT_T__ 4\n"
        "#define __CHAR_BIT__ 8\n"
        "#define __SCHAR_MAX__ 0x7f\n"
        "#define __SHRT_MAX__ 0x7fff\n"
        "#define __INT_MAX__ 0x7fffffff\n"
        "#define __LONG_MAX__ 0x7fffffffffffffffL\n"
        "#define __LONG_LONG_MAX__ 0x7fffffffffffffffLL\n"
        "#define __WCHAR_MAX__ 0x7fffffff\n"
        "#define __WCHAR_MIN__ (-__WCHAR_MAX__ - 1)\n"
        "#define __WINT_MAX__ 0xffffffffU\n"
        "#define __WINT_MIN__ 0U\n"
        "#define __SIG_ATOMIC_MAX__ 0x7fffffff\n"
        "#define __SIG_ATOMIC_MIN__ (-__SIG_ATOMIC_MAX__ - 1)\n"
        "#define __SIZE_MAX__ 0xffffffffffffffffUL\n"
        "#define __PTRDIFF_MAX__ 0x7fffffffffffffffL\n"
        "#define __INTMAX_MAX__ 0x7fffffffffffffffL\n"
        "#define __UINTMAX_MAX__ 0xffffffffffffffffUL\n"
        "#define __INTPTR_MAX__ 0x7fffffffffffffffL\n"
        "#define __UINTPTR_MAX__ 0xffffffffffffffffUL\n"
        "#define __INT8_MAX__ 0x7f\n"
        "#define __INT16_MAX__ 0x7fff\n"
        "#define __INT32_MAX__ 0x7fffffff\n"
        "#define __INT64_MAX__ 0x7fffffffffffffffL\n"
        "#define __UINT8_MAX__ 0xff\n"
        "#define __UINT16_MAX__ 0xffff\n"
        "#define __UINT32_MAX__ 0xffffffffU\n"
        "#define __UINT64_MAX__ 0xffffffffffffffffUL\n"
        "#define __INT_LEAST8_MAX__ 0x7f\n"
        "#define __INT_LEAST16_MAX__ 0x7fff\n"
        "#define __INT_LEAST32_MAX__ 0x7fffffff\n"
        "#define __INT_LEAST64_MAX__ 0x7fffffffffffffffL\n"
        "#define __UINT_LEAST8_MAX__ 0xff\n"
        "#define __UINT_LEAST16_MAX__ 0xffff\n"
        "#define __UINT_LEAST32_MAX__ 0xffffffffU\n"
        "#define __UINT_LEAST64_MAX__ 0xffffffffffffffffUL\n"
        "#define __INT_FAST8_MAX__ 0x7f\n"
        "#define __INT_FAST16_MAX__ 0x7fffffffffffffffL\n"
        "#define __INT_FAST32_MAX__ 0x7fffffffffffffffL\n"
        "#define __INT_FAST64_MAX__ 0x7fffffffffffffffL\n"
        "#define __UINT_FAST8_MAX__ 0xff\n"
        "#define __UINT_FAST16_MAX__ 0xffffffffffffffffUL\n"
        "#define __UINT_FAST32_MAX__ 0xffffffffffffffffUL\n"
        "#define __UINT_FAST64_MAX__ 0xffffffffffffffffUL\n"
        "#define __SIZE_TYPE__ long unsigned int\n"
        "#define __PTRDIFF_TYPE__ long int\n"
        "#define __WCHAR_TYPE__ int\n"
        "#define __WINT_TYPE__ unsigned int\n"
        "#define __SIG_ATOMIC_TYPE__ int\n"
        "#define __INTMAX_TYPE__ long int\n"
        "#define __UINTMAX_TYPE__ long unsigned int\n"
        "#define __INTPTR_TYPE__ long int\n"
        "#define __UINTPTR_TYPE__ long unsigned int\n"
        "#define __INT8_TYPE__ signed char\n"
        "#define __INT16_TYPE__ short int\n"
        "#define __INT32_TYPE__ int\n"
        "#define __INT64_TYPE__ long int\n"
        "#define __UINT8_TYPE__ unsigned char\n"
        "#define __UINT16_TYPE__ short unsigned int\n"
        "#define __UINT32_TYPE__ unsigned int\n"
        "#define __UINT64_TYPE__ long unsigned int\n"
        "#define __INT_LEAST8_TYPE__ signed char\n"
        "#define __INT_LEAST16_TYPE__ short int\n"
        "#define __INT_LEAST32_TYPE__ int\n"
        "#define __INT_LEAST64_TYPE__ long int\n"
        "#define __UINT_LEAST8_TYPE__ unsigned char\n"
        "#define __UINT_LEAST16_TYPE__ short unsigned int\n"
        "#define __UINT_LEAST32_TYPE__ unsigned int\n"
        "#define __UINT_LEAST64_TYPE__ long unsigned int\n"
        "#define __INT_FAST8_TYPE__ signed char\n"
        "#define __INT_FAST16_TYPE__ long int\n"
        "#define __INT_FAST32_TYPE__ long int\n"
        "#define __INT_FAST64_TYPE__ long int\n"
        "#define __UINT_FAST8_TYPE__ unsigned char\n"
        "#define __UINT_FAST16_TYPE__ long unsigned int\n"
        "#define __UINT_FAST32_TYPE__ long unsigned int\n"
        "#define __UINT_FAST64_TYPE__ long unsigned int\n"
        "#define __DATE__ \"Dec 26 2026\"\n"
        "#define __TIME__ \"00:00:00\"\n"
        "#define _Pragma(x)\n";
    if (cf_is_c11_plus(compile_flags) || is_c11) {
        pd +=
            "#define __STDC_UTF_16__ 1\n"
            "#define __STDC_UTF_32__ 1\n"
            "#define __STDC_NO_COMPLEX__ 1\n"
            "#define __CHAR16_TYPE__ short unsigned int\n"
            "#define __CHAR32_TYPE__ unsigned int\n"
            "#define __ATOMIC_RELAXED 0\n"
            "#define __ATOMIC_CONSUME 1\n"
            "#define __ATOMIC_ACQUIRE 2\n"
            "#define __ATOMIC_RELEASE 3\n"
            "#define __ATOMIC_ACQ_REL 4\n"
            "#define __ATOMIC_SEQ_CST 5\n"
            "#define __GCC_ATOMIC_BOOL_LOCK_FREE 2\n"
            "#define __GCC_ATOMIC_CHAR_LOCK_FREE 2\n"
            "#define __GCC_ATOMIC_CHAR16_T_LOCK_FREE 2\n"
            "#define __GCC_ATOMIC_CHAR32_T_LOCK_FREE 2\n"
            "#define __GCC_ATOMIC_WCHAR_T_LOCK_FREE 2\n"
            "#define __GCC_ATOMIC_SHORT_LOCK_FREE 2\n"
            "#define __GCC_ATOMIC_INT_LOCK_FREE 2\n"
            "#define __GCC_ATOMIC_LONG_LOCK_FREE 2\n"
            "#define __GCC_ATOMIC_LLONG_LOCK_FREE 2\n"
            "#define __GCC_ATOMIC_POINTER_LOCK_FREE 2\n";
    }
    if (cf_is_c23(compile_flags)) {
        pd += "#define __CHAR8_TYPE__ unsigned char\n";
    }
    if (compile_flags & CF_UNSIGNED_CHAR) {
        pd += "#define __CHAR_UNSIGNED__ 1\n";
    }
    if (is_kernel) {
        pd += "#define __GNUC__ 13\n"
              "#define __GNUC_MINOR__ 3\n"
              "#define __GNUC_PATCHLEVEL__ 0\n"
              "#define __GNUC_STDC_INLINE__ 1\n"
              "#define __GCC_ASM_FLAG_OUTPUTS__ 1\n"
              "#define __NO_INLINE__ 1\n";
    } else {
        // Userspace GNU C compatibility macros (matching Clang's Linux x86-64
        // default 4.2.1 so glibc <bits/floatn.h> keeps __HAVE_FLOAT128=0 and
        // <math.h> avoids unimplemented __builtin_fpclassify, while unlocking
        // 64-bit / __uint128_t / bit-scan / always_inline fast paths across
        // mbedTLS, zstd, LZ4, yyjson, FFmpeg, SQLite, Lua, xxHash, and zlib).
        pd += "#define __GNUC__ 4\n"
              "#define __GNUC_MINOR__ 2\n"
              "#define __GNUC_PATCHLEVEL__ 1\n"
              "#define __GNUC_STDC_INLINE__ 1\n"
              "#define __GCC_ASM_FLAG_OUTPUTS__ 1\n"
              "#define _GCC_LIMITS_H_ 1\n";
    }
    if ((compile_flags & CF_OPT_EXPLICIT) != 0u) {
        if (cf_opt_level(compile_flags) >= 1u) {
            pd += "#define __OPTIMIZE__ 1\n";
        }
        if (cf_is_opt_size(compile_flags)) {
            pd += "#define __OPTIMIZE_SIZE__ 1\n";
        }
    }
    if (!is_kernel && (cf_is_opt_o0(compile_flags) || (compile_flags & CF_NO_INLINE) != 0u)) {
        pd += "#define __NO_INLINE__ 1\n";
    }
    if ((compile_flags & CF_FAST_MATH) != 0u) {
        pd += "#define __FAST_MATH__ 1\n";
    }
    if ((compile_flags & CF_PIE) != 0u) {
        pd += "#define __PIC__ 2\n"
              "#define __pic__ 2\n"
              "#define __PIE__ 2\n"
              "#define __pie__ 2\n";
    } else if ((compile_flags & CF_PIC) != 0u) {
        pd += "#define __PIC__ 2\n"
              "#define __pic__ 2\n";
    }

    auto extract_macro_name = [](const std::string& spec) -> std::string {
        size_t s = 0;
        while (s < spec.size() && (spec[s] == ' ' || spec[s] == '\t')) s++;
        size_t e = s;
        while (e < spec.size() && spec[e] != '=' && spec[e] != '(' && spec[e] != ' ' && spec[e] != '\t') e++;
        return spec.substr(s, e - s);
    };

    bool has_undef = false;
    for (const auto& op : macro_ops) {
        if (op.first) { has_undef = true; break; }
    }

    if (!macro_ops.empty() && has_undef) {
        // Apply built-in predefs + ordered -D/-U operations on host so k_vfs_parse_predefs
        // receives the exact final active #define table with zero #undef drift!
        std::vector<std::string> lines;
        lines.reserve(256 + macro_ops.size());
        std::unordered_map<std::string, size_t> name_to_idx;
        name_to_idx.reserve(512);

        size_t pos = 0;
        while (pos < pd.size()) {
            size_t nl = pd.find('\n', pos);
            if (nl == std::string::npos) nl = pd.size();
            std::string line = pd.substr(pos, nl - pos);
            pos = (nl < pd.size()) ? (nl + 1) : pd.size();
            if (line.empty()) continue;
            if (line.rfind("#define ", 0) == 0) {
                std::string nm = extract_macro_name(line.substr(8));
                auto it = name_to_idx.find(nm);
                if (it != name_to_idx.end()) lines[it->second].clear();
                name_to_idx[nm] = lines.size();
            }
            lines.push_back(std::move(line));
        }

        for (const auto& op : macro_ops) {
            std::string nm = extract_macro_name(op.second);
            if (nm.empty()) continue;
            auto it = name_to_idx.find(nm);
            if (it != name_to_idx.end()) {
                lines[it->second].clear();
                name_to_idx.erase(it);
            }
            if (!op.first) {
                const std::string& def = op.second;
                auto eq = def.find('=');
                std::string line = "#define ";
                if (eq == std::string::npos) {
                    line += def; line += " 1";
                } else {
                    line.append(def.data(), eq); line.push_back(' ');
                    line.append(def.data() + eq + 1, def.size() - eq - 1);
                }
                name_to_idx[nm] = lines.size();
                lines.push_back(std::move(line));
            }
        }

        std::string rebuilt;
        rebuilt.reserve(pd.size() + macro_ops.size() * 32u);
        for (const auto& line : lines) {
            if (!line.empty()) {
                rebuilt.append(line);
                rebuilt.push_back('\n');
            }
        }
        return rebuilt;
    }

    auto append_def = [&](const std::string& def) {
        auto eq = def.find('=');
        pd += "#define ";
        if (eq == std::string::npos) {
            pd += def; pd += " 1\n";
        } else {
            pd.append(def.data(), eq); pd.push_back(' ');
            pd.append(def.data() + eq + 1, def.size() - eq - 1); pd.push_back('\n');
        }
    };
    if (!macro_ops.empty()) {
        for (const auto& op : macro_ops) {
            if (!op.first) append_def(op.second);
        }
    } else {
        for (const auto& def : cli_defines) append_def(def);
    }
    return pd;
}

void HostVfsBuilder::assemble_upload_slab() {
    // Filter iquote aliases so real files are never shadowed
    struct AliasSlot {
        uint64_t hash;
        uint32_t off;
        uint32_t len;
        int32_t  fid;
    };
    std::vector<AliasSlot> valid_aliases;
    if (!iquote_aliases.empty()) {
        valid_aliases.reserve(iquote_aliases.size());
        for (const auto& kv : iquote_aliases) {
            if (kv.second < 0 || (size_t)kv.second >= files.size()) continue;
            if (path_to_id.find(kv.first) != path_to_id.end()) continue;
            uint32_t aoff = (uint32_t)paths_buf.size();
            uint32_t alen = (uint32_t)kv.first.size();
            paths_buf.append(kv.first);
            paths_buf.push_back('\0');
            valid_aliases.push_back({fnv1a_hash(kv.first.c_str(), alen), aoff, alen, kv.second});
        }
    }

    // Build open-addressing hash table
    uint32_t cap = 64;
    size_t total_htab_entries = files.size() + valid_aliases.size();
    while (cap < total_htab_entries * 4) cap <<= 1;
    built_hash_cap = cap;
    built_htab.assign(cap, VfsLookupSlot{0, 0, 0, -1});
    for (uint32_t i = 0; i < files.size(); i++) {
        uint64_t h = files[i].path_hash;
        uint32_t slot = (uint32_t)(h & (cap - 1));
        while (built_htab[slot].file_id != -1) slot = (slot + 1) & (cap - 1);
        built_htab[slot].key_hash = h;
        built_htab[slot].key_off  = files[i].path_off;
        built_htab[slot].key_len  = files[i].path_len;
        built_htab[slot].file_id  = (int32_t)i;
    }
    for (const auto& al : valid_aliases) {
        uint32_t slot = (uint32_t)(al.hash & (cap - 1));
        while (built_htab[slot].file_id != -1) slot = (slot + 1) & (cap - 1);
        built_htab[slot].key_hash = al.hash;
        built_htab[slot].key_off  = al.off;
        built_htab[slot].key_len  = al.len;
        built_htab[slot].file_id  = al.fid;
    }

    built_inc_off.resize(inc_dirs.size());
    built_inc_len.resize(inc_dirs.size());
    for (size_t i = 0; i < inc_dirs.size(); i++) {
        built_inc_off[i] = (uint32_t)paths_buf.size();
        built_inc_len[i] = (uint32_t)inc_dirs[i].size();
        paths_buf.append(inc_dirs[i]);
        paths_buf.push_back('\0');
    }

    auto al64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    raw_data_size = cur_data_off;
    size_t pos = al64((size_t)raw_data_size + 16);
    off_paths   = pos; pos += al64(paths_buf.size() + 16);
    off_files   = pos; pos += al64(sizeof(VfsFileEntry) * files.size());
    off_hash    = pos; pos += al64(sizeof(VfsLookupSlot) * cap);
    off_inc_off = pos; pos += al64(sizeof(uint32_t) * inc_dirs.size());
    off_inc_len = pos; pos += al64(sizeof(uint32_t) * inc_dirs.size());
    off_predefs = pos; pos += al64(predefs.size() + 16);

    char* up = daemon_cache ? daemon_cache->ensure_pinned_upload(pos) : nullptr;
    if (up) {
        upload_ptr = up;
    } else {
        local_upload_buf.alloc_uninit(pos);
        upload_ptr = local_upload_buf.data();
    }
    upload_total_bytes = pos;

    // Copy all file bytes into contiguous upload slab (inline for small VFS to avoid pool wake latency)
    size_t nf = files.size();
    if (nf <= 256 && raw_data_size <= (4u << 20)) {
        for (size_t i = 0; i < nf; i++) {
            const auto& pl = payloads[i];
            const char* src = pl.ptr ? pl.ptr : pl.virt_bytes.data();
            if (src && pl.len > 0) {
                memcpy(upload_ptr + files[i].data_off, src, pl.len);
            }
        }
    } else {
        global_vfs_pool().parallel_for(nf, [&](size_t i) {
            const auto& pl = payloads[i];
            const char* src = pl.ptr ? pl.ptr : pl.virt_bytes.data();
            if (src && pl.len > 0) {
                memcpy(upload_ptr + files[i].data_off, src, pl.len);
            }
        }, 16);
    }
    memset(upload_ptr + raw_data_size, 0, off_paths - raw_data_size);
    memcpy(upload_ptr + off_paths,   paths_buf.data(),     paths_buf.size());
    memset(upload_ptr + off_paths + paths_buf.size(), 0, 16);
    memcpy(upload_ptr + off_files,   files.data(),         sizeof(VfsFileEntry) * files.size());
    memcpy(upload_ptr + off_hash,    built_htab.data(),    sizeof(VfsLookupSlot) * cap);
    memcpy(upload_ptr + off_inc_off, built_inc_off.data(), sizeof(uint32_t) * inc_dirs.size());
    memcpy(upload_ptr + off_inc_len, built_inc_len.data(), sizeof(uint32_t) * inc_dirs.size());
    memcpy(upload_ptr + off_predefs, predefs.data(),       predefs.size());
    memset(upload_ptr + off_predefs + predefs.size(), 0, 16);
}

std::vector<int32_t> HostVfsBuilder::build_host(
    const std::vector<std::string>& tu_paths,
    const std::vector<std::string>& user_inc_dirs,
    const std::string& builtin_inc_dir,
    const std::vector<std::string>& cli_defines,
    const std::vector<std::string>& force_includes,
    bool nostdinc,
    uint32_t compile_flags,
    bool is_c11,
    MultiPchPlan* out_pch_plan,
    uint32_t max_pchs,
    DaemonVfsCache* dcache,
    const std::vector<std::string>& iquote_dirs_in,
    const std::vector<std::string>& isystem_dirs_in,
    const std::vector<std::string>& idirafter_dirs_in,
    const std::vector<std::pair<bool, std::string>>& macro_ops_in)
{
    daemon_cache = dcache;
    close_inc_dir_fds();
    cur_data_off = 0;
    payloads.clear();
    iquote_dirs.clear();
    iquote_aliases.clear();
    iquote_alias_keys.clear();

    char cwdbuf[4096];
    if (::getcwd(cwdbuf, sizeof(cwdbuf))) cached_cwd = cwdbuf;
    else cached_cwd.clear();

    for (const auto& d : iquote_dirs_in) iquote_dirs.push_back(norm_path(make_abs(d)));
    iquote_dir_fds.resize(iquote_dirs.size(), -1);
    for (size_t q = 0; q < iquote_dirs.size(); q++) {
        iquote_dir_fds[q] = ::open(iquote_dirs[q].c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    }

    inc_dirs.clear();
    for (const auto& d : user_inc_dirs) inc_dirs.push_back(norm_path(make_abs(d)));
    for (const auto& d : isystem_dirs_in) inc_dirs.push_back(norm_path(make_abs(d)));
    cached_builtin_inc_dir = norm_path(builtin_inc_dir);
    inc_dirs.push_back(cached_builtin_inc_dir);
    if (!nostdinc) {
        inc_dirs.push_back("/usr/include/x86_64-linux-gnu");
        inc_dirs.push_back("/usr/include");
    }
    for (const auto& d : idirafter_dirs_in) inc_dirs.push_back(norm_path(make_abs(d)));

    inc_dir_fds.resize(inc_dirs.size(), -1);
    for (size_t k = 0; k < inc_dirs.size(); k++) {
        if (daemon_cache && is_immutable_sys_path(inc_dirs[k], cached_builtin_inc_dir)) continue;
        inc_dir_fds[k] = ::open(inc_dirs[k].c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    }

    predefs = build_predefs_string(cli_defines, compile_flags, is_c11, macro_ops_in);

    paths_buf.reserve(tu_paths.size() >= 256 ? (1024 * 1024) : (128 * 1024));
    files.reserve(tu_paths.size() + 512);
    payloads.reserve(tu_paths.size() + 512);
    path_to_id.reserve(tu_paths.size() * 2 + 1024);
    missing_paths.reserve(1024);
    angle_inc_cache.reserve(1024);

    std::queue<int32_t> bfs;
    std::vector<std::pair<std::string, int32_t>> tu_batch;
    tu_batch.reserve(tu_paths.size());
    for (const auto& p : tu_paths) tu_batch.emplace_back(make_abs(p), -1);
    std::vector<int32_t> tu_file_ids = load_files_parallel(tu_batch, true, bfs);
    for (size_t i = 0; i < tu_file_ids.size(); i++) {
        if (tu_file_ids[i] < 0) {
            fprintf(stderr, "gpucc: cannot open input file: %s\n", tu_paths[i].c_str());
            return {};
        }
    }

    built_force_fids.clear();
    for (const auto& fi : force_includes) {
        int32_t fid = load_file(make_abs(fi), -1, bfs);
        if (fid < 0) {
            for (const auto& qd : iquote_dirs) {
                fid = load_file(qd + "/" + fi, -1, bfs);
                if (fid >= 0) break;
            }
        }
        if (fid < 0) {
            for (int k = 0; k < (int)inc_dirs.size(); k++) {
                fid = load_file(inc_dirs[k] + "/" + fi, k, bfs);
                if (fid >= 0) break;
            }
        }
        if (fid >= 0) built_force_fids.push_back(fid);
    }

    // Preload -I, -isystem, and builtin_inc_dir (indices 0 .. user_inc + isystem)
    size_t preload_count = user_inc_dirs.size() + isystem_dirs_in.size() + 1;
    std::vector<std::string> preload_list;
    preload_list.reserve(preload_count);
    for (size_t k = 0; k < preload_count && k < inc_dirs.size(); k++) preload_list.push_back(inc_dirs[k]);
    preload_project_headers(preload_list, 0, bfs);
    if (!iquote_dirs.empty()) {
        preload_project_headers(iquote_dirs, -1, bfs);
    }

    while (!bfs.empty()) {
        std::vector<int32_t> level;
        level.reserve(bfs.size());
        while (!bfs.empty()) {
            level.push_back(bfs.front());
            bfs.pop();
        }
        process_bfs_level(level, bfs);
    }

    close_inc_dir_fds();

    // Ensure computed #include MACRO -> "..." also resolves against -iquote dirs for all TU dirs
    if (!iquote_dirs.empty()) {
        std::unordered_set<std::string> tu_dirs;
        for (int32_t tfid : tu_file_ids) {
            if (tfid >= 0 && (size_t)tfid < files.size()) {
                tu_dirs.emplace(paths_buf.data() + files[tfid].dir_off, files[tfid].dir_len);
            }
        }
        for (size_t fid = 0; fid < files.size(); fid++) {
            std::string fp(paths_buf.data() + files[fid].path_off, files[fid].path_len);
            for (const auto& qd : iquote_dirs) {
                if (fp.size() > qd.size() + 1 && fp.compare(0, qd.size(), qd) == 0 && fp[qd.size()] == '/') {
                    std::string rel = fp.substr(qd.size() + 1);
                    for (const auto& td : tu_dirs) {
                        std::string akey = norm_path(td + "/" + rel);
                        if (path_to_id.find(akey) == path_to_id.end() && iquote_alias_keys.insert(akey).second) {
                            iquote_aliases.emplace_back(std::move(akey), (int32_t)fid);
                        }
                    }
                    break;
                }
            }
        }
    }

    if (out_pch_plan && max_pchs > 0) {
        plan_multi_pch(tu_file_ids, built_force_fids, max_pchs, *out_pch_plan);
    }

    assemble_upload_slab();
    return tu_file_ids;
}
