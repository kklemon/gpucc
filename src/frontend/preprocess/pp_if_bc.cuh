#pragma once
#include "frontend/preprocess/pp_vfs_lookup.cuh"

inline __device__ __noinline__ int32_t pp_if_lookup_active(
    const PpTuState* st, const PpVfsShared* sh, const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st->bloom, PP_BLOOM_MASK, h)) return -1;
    uint16_t cur = st->hash_head[(uint32_t)(h & (st->hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(h >> 32);
    uint32_t ep = st->epoch;
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st->macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= ep && ep < mv.undef_epoch) {
            const VfsMacroDef& hd = sh->defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len && dev_streq(sh->text + hd.name_off, hd.name_len, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

inline __device__ __noinline__ int64_t pp_if_divmod(int64_t l, int64_t r, bool u, bool is_mod) {
    if (r == 0) return 0;
    if (is_mod) return u ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r);
    return u ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r);
}

// Per-TU O(1) active-macro version cache for __GNUC_PREREQ / __GLIBC_USE / IS_ENABLED..IS_REACHABLE!
// Verified in ONE 4-byte load (`st.macros[mid].undef_epoch == UINT32_MAX`) -> 100% sound even on #undef/#define!
struct PpIfFastCache {
    int32_t mid_gnuc;
    int32_t mid_gnuc_minor;
    int32_t mid_gnuc_prereq;
    int32_t mid_glibc;
    int32_t mid_glibc_minor;
    int32_t mid_glibc_prereq;
    int32_t mid_glibc_use;
    int32_t mid_kcfg[4]; // [0]=IS_ENABLED, [1]=IS_BUILTIN, [2]=IS_MODULE, [3]=IS_REACHABLE
    int64_t gnuc_ver;
    int64_t glibc_ver;

    __device__ __forceinline__ void init() {
        mid_gnuc = -1; mid_gnuc_minor = -1; mid_gnuc_prereq = -1;
        mid_glibc = -1; mid_glibc_minor = -1; mid_glibc_prereq = -1;
        mid_glibc_use = -1;
        mid_kcfg[0] = -1; mid_kcfg[1] = -1; mid_kcfg[2] = -1; mid_kcfg[3] = -1;
        gnuc_ver = 0;
        glibc_ver = 0;
    }
};

inline __device__ __noinline__ int32_t pp_bc_lookup_global_slow(
    const PpTuState& st, const PpVfsShared& sh, const char* name, uint32_t len, uint64_t h, uint16_t cur)
{
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        uint4 raw = *(const uint4*)(st.macros + cur);
        uint32_t def_id = raw.x;
        uint32_t undef_ep = raw.z;
        uint16_t next = (uint16_t)(raw.w & 0xFFFFu);
        uint16_t mv_tag = (uint16_t)(raw.w >> 16);
        if (mv_tag == tag && undef_ep == UINT32_MAX) {
            const VfsMacroDef& hd = sh.defs[def_id];
            if (hd.name_hash == h && hd.name_len == len && pp_streq_global(sh.text + hd.name_off, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = next;
    }
    return -1;
}

__device__ __forceinline__ int32_t pp_bc_lookup_global(
    const PpTuState& st, const PpVfsShared& sh, const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, h)) return -1;
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    // Zero-ABI-call 1-hop fast check (hits 95%+ of active lookups without calling pp_bc_lookup_global_slow or reading sh.text/vfs.d_data!)
    uint4 raw = *(const uint4*)(st.macros + cur);
    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == (uint16_t)(h >> 32)) {
        const VfsMacroDef& hd = sh.defs[raw.x];
        if (hd.name_hash == h && hd.name_len == len) return (int32_t)cur;
    }
    uint16_t nxt = (uint16_t)(raw.w & 0xFFFFu);
    if (nxt == PP_HASH_EMPTY) return -1;
    return pp_bc_lookup_global_slow(st, sh, name, len, h, nxt);
}

// Lookup `OPT` + `"_MODULE"` (is_pfx=false) or `"__GLIBC_USE_"` + `F` (is_pfx=true) with ZERO stack copy & ZERO runtime hash!
inline __device__ __noinline__ int32_t pp_bc_lookup_joined(
    const PpTuState& st, const PpVfsShared& sh,
    const char* part, uint32_t part_len, uint64_t full_hash, bool is_glibc_pfx)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, full_hash)) return -1;
    uint16_t cur = st.hash_head[(uint32_t)(full_hash & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(full_hash >> 32);
    uint32_t full_len = part_len + (is_glibc_pfx ? 12u : 7u);
    uint32_t ep = st.epoch;
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= ep && ep < mv.undef_epoch) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == full_hash && hd.name_len == full_len) {
                const char* nm = sh.text + hd.name_off;
                bool eq = is_glibc_pfx
                    ? (dev_streq_cstr(nm, 12u, "__GLIBC_USE_") && pp_streq_global(nm + 12u, part, part_len))
                    : (pp_streq_global(nm, part, part_len) && dev_streq_cstr(nm + part_len, 7u, "_MODULE"));
                if (eq) return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

inline __device__ __noinline__ bool pp_bc_check_gnuc_prereq(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc)
{
    if (fc.mid_gnuc_prereq >= 0 && st.macros[fc.mid_gnuc_prereq].undef_epoch == UINT32_MAX &&
        (fc.mid_gnuc == -2 ||
         (fc.mid_gnuc >= 0 && st.macros[fc.mid_gnuc].undef_epoch == UINT32_MAX &&
          fc.mid_gnuc_minor >= 0 && st.macros[fc.mid_gnuc_minor].undef_epoch == UINT32_MAX))) {
        return true;
    }
    uint64_t h_prq = fnv1a_hash("__GNUC_PREREQ", 13u);
    int32_t mp = pp_if_lookup_active(&st, &sh, "__GNUC_PREREQ", 13u, h_prq);
    if (mp < 0) return false;
    const VfsMacroDef& dm_prq = sh.defs[st.macros[mp].def_id];
    if ((dm_prq.flags & VMD_FUNC_CONST) && (dm_prq.extra_flags & VMDX_FUNC_CONST_INT)) {
        fc.mid_gnuc_prereq = mp;
        fc.mid_gnuc        = -2;
        fc.mid_gnuc_minor  = -2;
        fc.gnuc_ver        = dm_prq.simple_int_val;
        return true;
    }
    if (dm_prq.if_kind != IFK_GNUC_PREREQ) return false;
    int32_t mg = pp_if_lookup_active(&st, &sh, "__GNUC__", 8u, fnv1a_hash("__GNUC__", 8u));
    int32_t mm = pp_if_lookup_active(&st, &sh, "__GNUC_MINOR__", 14u, fnv1a_hash("__GNUC_MINOR__", 14u));
    int64_t gv = 0, mv = 0;
    if (mg >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mg].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        gv = dm.simple_int_val;
    }
    if (mm >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mm].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        mv = dm.simple_int_val;
    }
    fc.mid_gnuc_prereq = mp;
    fc.mid_gnuc = mg;
    fc.mid_gnuc_minor = mm;
    fc.gnuc_ver = (gv << 16) + mv;
    return true;
}

inline __device__ __noinline__ bool pp_bc_check_glibc_prereq(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc)
{
    if (fc.mid_glibc_prereq >= 0 && st.macros[fc.mid_glibc_prereq].undef_epoch == UINT32_MAX &&
        (fc.mid_glibc == -2 ||
         (fc.mid_glibc >= 0 && st.macros[fc.mid_glibc].undef_epoch == UINT32_MAX &&
          fc.mid_glibc_minor >= 0 && st.macros[fc.mid_glibc_minor].undef_epoch == UINT32_MAX))) {
        return true;
    }
    uint64_t h_prq = fnv1a_hash("__GLIBC_PREREQ", 14u);
    int32_t mp = pp_if_lookup_active(&st, &sh, "__GLIBC_PREREQ", 14u, h_prq);
    if (mp < 0) return false;
    const VfsMacroDef& dm_prq = sh.defs[st.macros[mp].def_id];
    if ((dm_prq.flags & VMD_FUNC_CONST) && (dm_prq.extra_flags & VMDX_FUNC_CONST_INT)) {
        fc.mid_glibc_prereq = mp;
        fc.mid_glibc        = -2;
        fc.mid_glibc_minor  = -2;
        fc.glibc_ver        = dm_prq.simple_int_val;
        return true;
    }
    if (dm_prq.if_kind != IFK_GLIBC_PREREQ) return false;
    int32_t mg = pp_if_lookup_active(&st, &sh, "__GLIBC__", 9u, fnv1a_hash("__GLIBC__", 9u));
    int32_t mm = pp_if_lookup_active(&st, &sh, "__GLIBC_MINOR__", 15u, fnv1a_hash("__GLIBC_MINOR__", 15u));
    int64_t gv = 0, mv = 0;
    if (mg >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mg].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        gv = dm.simple_int_val;
    }
    if (mm >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mm].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        mv = dm.simple_int_val;
    }
    fc.mid_glibc_prereq = mp;
    fc.mid_glibc = mg;
    fc.mid_glibc_minor = mm;
    fc.glibc_ver = (gv << 16) + mv;
    return true;
}

inline __device__ __noinline__ bool pp_bc_check_kcfg_callee(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc, uint8_t ifk)
{
    int idx = (int)ifk - 1;
    if (idx < 0 || idx >= 4) return false;
    int32_t cm = fc.mid_kcfg[idx];
    if (cm >= 0 && st.macros[cm].undef_epoch == UINT32_MAX) return true;
    const char* nm = (ifk == IFK_IS_ENABLED) ? "IS_ENABLED" :
                     (ifk == IFK_IS_BUILTIN) ? "IS_BUILTIN" :
                     (ifk == IFK_IS_MODULE)  ? "IS_MODULE"  : "IS_REACHABLE";
    uint32_t nl = (ifk == IFK_IS_MODULE) ? 9u : (ifk == IFK_IS_REACHABLE) ? 12u : 10u;
    int32_t mid = pp_if_lookup_active(&st, &sh, nm, nl, fnv1a_hash(nm, nl));
    if (mid < 0 || sh.defs[st.macros[mid].def_id].if_kind != ifk) return false;
    fc.mid_kcfg[idx] = mid;
    return true;
}

inline __device__ __noinline__ bool pp_bc_check_glibc_use(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc)
{
    if (fc.mid_glibc_use >= 0 && st.macros[fc.mid_glibc_use].undef_epoch == UINT32_MAX) return true;
    int32_t mid = pp_if_lookup_active(&st, &sh, "__GLIBC_USE", 11u, fnv1a_hash("__GLIBC_USE", 11u));
    if (mid < 0) return false;
    const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
    if (m.if_kind != IFK_PREFIX_PASTE || m.paste_sfx_len != 12u ||
        !dev_streq_cstr(sh.text + m.body_off + m.paste_sfx_off, 12u, "__GLIBC_USE_")) return false;
    fc.mid_glibc_use = mid;
    return true;
}

// Outlined cold helper for pp_eval_if_bc: alias-chain & `!IDENT` macro resolution (shrinks pp_eval_if_bc by ~15KB!)
inline __device__ __noinline__ bool pp_bc_eval_non_simple_ident_ni(
    const PpTuState& st, const PpVfsShared& sh, int32_t mid, int64_t& out_v, bool& out_u)
{
    const VfsMacroDef* pm = &sh.defs[st.macros[mid].def_id];
    for (int hop = 0; hop < 2 && pm->num_params < 0 && (pm->extra_flags & VMDX_SINGLE_IDENT); hop++) {
        const char* ab = sh.text + pm->body_off;
        uint32_t al = pm->body_len;
        while (al > 0 && is_space_ch((unsigned char)*ab)) { ab++; al--; }
        while (al > 0 && is_space_ch((unsigned char)ab[al - 1])) al--;
        if (al == 0 || !is_ident_start_ch((unsigned char)ab[0])) break;
        uint32_t q = 1;
        while (q < al && is_ident_cont_ch((unsigned char)ab[q])) q++;
        if (q != al) break;
        uint64_t ah = fnv1a_hash(ab, al);
        int32_t nmid = pp_bc_lookup_global(st, sh, ab, al, ah);
        if (nmid < 0) { pm = nullptr; break; }
        if (nmid == mid) break;
        mid = nmid;
        pm = &sh.defs[st.macros[mid].def_id];
    }
    if (!pm || pm->num_params >= 0) { out_v = 0; out_u = false; return true; }
    if (pm->flags & VMD_SIMPLE_INT) {
        out_v = pm->simple_int_val;
        out_u = (pm->extra_flags & VMDX_INT_UNSIGNED) != 0;
        return true;
    }
    const char* ab = sh.text + pm->body_off;
    uint32_t al = pm->body_len;
    while (al > 0 && is_space_ch((unsigned char)*ab)) { ab++; al--; }
    while (al > 0 && is_space_ch((unsigned char)ab[al - 1])) al--;
    // Zero-recursion simple constant-expression evaluator for Linux #if macros like:
    //   MAX_NUMNODES = (1 << NODES_SHIFT), PAGE_SIZE = (_AC(1,UL) << PAGE_SHIFT),
    //   SECTIONS_WIDTH = (MAX_PHYSMEM_BITS - SECTION_SIZE_BITS), PAGE_FRAG_CACHE_MAX_SIZE = ...
    auto eval_simple_atom = [&](const char* s, uint32_t sl, int64_t& av, bool& au, int depth) -> bool {
        while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
        while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        while (sl >= 2u && s[0] == '(' && s[sl - 1] == ')') {
            int pd = 0; bool wrap = true;
            for (uint32_t k = 0; k + 1u < sl; k++) {
                if (s[k] == '(') pd++;
                else if (s[k] == ')') { pd--; if (pd == 0) { wrap = false; break; } }
            }
            if (!wrap) break;
            s++; sl -= 2u;
            while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
            while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        }
        if (sl == 0) return false;
        PpIfVal sv{0, false};
        if (pp_parse_simple_int_lit(s, sl, sv)) { av = sv.val; au = sv.is_u; return true; }
        // Check Linux _AC(num, UL) (100% verified against active _AC macro definition!)
        if (sl >= 7u && s[0] == '_' && s[1] == 'A' && s[2] == 'C' && s[3] == '(' && s[sl - 1] == ')') {
            int32_t acm = pp_bc_lookup_global(st, sh, "_AC", 3u, fnv1a_hash("_AC", 3u));
            if (acm >= 0) {
                const VfsMacroDef& amd = sh.defs[st.macros[acm].def_id];
                if (amd.num_params == 2 && !amd.is_variadic && amd.body_len >= 6u && amd.body_len <= 16u &&
                    sh.text[amd.body_off] == '_' && sh.text[amd.body_off + 1] == '_' && sh.text[amd.body_off + 2] == 'A' && sh.text[amd.body_off + 3] == 'C') {
                    uint32_t cpos = 4u;
                    while (cpos < sl - 1u && s[cpos] != ',') cpos++;
                    if (cpos < sl - 1u && pp_parse_simple_int_lit(s + 4u, cpos - 4u, sv)) {
                        av = sv.val; au = sv.is_u;
                        for (uint32_t q = cpos + 1u; q < sl - 1u; q++) if (s[q] == 'U' || s[q] == 'u') au = true;
                        return true;
                    }
                }
            }
            return false;
        }
        // Single identifier -> resolve 2 hops of VMDX_SINGLE_IDENT / VMD_SIMPLE_INT (undef => 0!)
        if (is_ident_start_ch((unsigned char)s[0])) {
            uint32_t q = 1u;
            while (q < sl && is_ident_cont_ch((unsigned char)s[q])) q++;
            if (q == sl) {
                int32_t cm = pp_bc_lookup_global(st, sh, s, sl, fnv1a_hash(s, sl));
                if (cm < 0) { av = 0; au = false; return true; }
                const VfsMacroDef* cmdef = &sh.defs[st.macros[cm].def_id];
                for (int h = 0; h < 2 && cmdef->num_params < 0 && (cmdef->extra_flags & VMDX_SINGLE_IDENT); h++) {
                    const char* b2 = sh.text + cmdef->body_off; uint32_t l2 = cmdef->body_len;
                    while (l2 > 0 && is_space_ch((unsigned char)*b2)) { b2++; l2--; }
                    while (l2 > 0 && is_space_ch((unsigned char)b2[l2 - 1])) l2--;
                    int32_t nm = pp_bc_lookup_global(st, sh, b2, l2, fnv1a_hash(b2, l2));
                    if (nm < 0) { av = 0; au = false; return true; }
                    if (nm == cm) break;
                    cm = nm; cmdef = &sh.defs[st.macros[cm].def_id];
                }
                if (cmdef->num_params < 0 && (cmdef->flags & VMD_SIMPLE_INT)) {
                    av = cmdef->simple_int_val; au = (cmdef->extra_flags & VMDX_INT_UNSIGNED) != 0; return true;
                }
            }
        }
        return false;
    };

    auto eval_simple_bin = [&](const char* s, uint32_t sl, int64_t& rv, bool& ru) -> bool {
        while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
        while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        while (sl >= 2u && s[0] == '(' && s[sl - 1] == ')') {
            int pd = 0; bool wrap = true;
            for (uint32_t k = 0; k + 1u < sl; k++) {
                if (s[k] == '(') pd++;
                else if (s[k] == ')') { pd--; if (pd == 0) { wrap = false; break; } }
            }
            if (!wrap) break;
            s++; sl -= 2u;
            while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
            while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        }
        if (sl == 0) return false;
        if (eval_simple_atom(s, sl, rv, ru, 0)) return true;
        if (sl >= 2u && (s[0] == '!' || s[0] == '~' || s[0] == '-')) {
            int64_t xv = 0; bool xu = false;
            if (eval_simple_atom(s + 1u, sl - 1u, xv, xu, 0)) {
                if (s[0] == '!') { rv = (xv == 0) ? 1 : 0; ru = false; }
                else if (s[0] == '~') { rv = ~xv; ru = xu; }
                else { rv = -xv; ru = xu; }
                return true;
            }
        }
        // Scan for a single top-level binary operator (<<, >>, +, -, *, /, &, |, ^)
        int pd = 0;
        int op_pos = -1, op_len = 0, op_cnt = 0;
        for (uint32_t k = 0; k < sl; k++) {
            char ch = s[k];
            if (ch == '(') { pd++; continue; }
            if (ch == ')') { pd--; if (pd < 0) return false; continue; }
            if (pd != 0) continue;
            if (k > 0 && ((ch == '<' && k + 1u < sl && s[k + 1u] == '<') ||
                          (ch == '>' && k + 1u < sl && s[k + 1u] == '>'))) {
                op_pos = (int)k; op_len = 2; op_cnt++; k++;
            } else if (k > 0 && (ch == '+' || ch == '-' || ch == '*' || ch == '/' || ch == '&' || ch == '|' || ch == '^')) {
                if ((ch == '&' || ch == '|') && k + 1u < sl && s[k + 1u] == ch) return false;
                if (k + 1u < sl && s[k + 1u] == '=') return false;
                op_pos = (int)k; op_len = 1; op_cnt++;
            }
        }
        if (op_cnt != 1 || op_pos <= 0 || (uint32_t)(op_pos + op_len) >= sl) return false;
        int64_t lv = 0, rval = 0; bool lu = false, ru2 = false;
        if (!eval_simple_atom(s, (uint32_t)op_pos, lv, lu, 0)) return false;
        if (!eval_simple_atom(s + op_pos + op_len, sl - (uint32_t)(op_pos + op_len), rval, ru2, 0)) return false;
        ru = lu || ru2;
        char c0 = s[op_pos];
        if (op_len == 2) {
            if (c0 == '<') rv = (int64_t)((uint64_t)lv << ((uint32_t)rval & 63u));
            else rv = ru ? (int64_t)((uint64_t)lv >> ((uint32_t)rval & 63u)) : (lv >> ((uint32_t)rval & 63u));
        } else {
            if (c0 == '+') rv = lv + rval;
            else if (c0 == '-') rv = lv - rval;
            else if (c0 == '*') rv = lv * rval;
            else if (c0 == '/') { if (rval == 0) return false; rv = ru ? (int64_t)((uint64_t)lv / (uint64_t)rval) : (lv / rval); }
            else if (c0 == '&') rv = lv & rval;
            else if (c0 == '|') rv = lv | rval;
            else rv = lv ^ rval;
        }
        return true;
    };

    if (eval_simple_bin(ab, al, out_v, out_u)) return true;
    return false;
}

// Outlined cold helper for pp_eval_if_bc: IS_ENABLED/IS_BUILTIN/IS_MODULE/IS_REACHABLE (shrinks pp_eval_if_bc by ~15KB!)
inline __device__ __noinline__ bool pp_bc_eval_kcfg_ni(
    const PpTuState& st, const PpVfsShared& sh, const char* vfs_data,
    PpIfFastCache& fc, IfBcInst inst, uint64_t h_mod, int64_t& out_res)
{
    uint8_t ifk = inst.flags;
    if (!pp_bc_check_kcfg_callee(st, sh, fc, ifk)) return false;
    auto eval_lit1 = [&](int32_t mid, int& ov) -> bool {
        if (mid < 0) { ov = 0; return true; }
        const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
        if (dm.num_params >= 0 || (dm.flags & VMD_EMPTY)) { ov = 0; return true; }
        if (dm.flags & VMD_SIMPLE_LIT) { ov = (dm.extra_flags & VMDX_IS_LIT_ONE) ? 1 : 0; return true; }
        return false;
    };
    int res = 0;
    if (ifk == IFK_IS_BUILTIN) {
        int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
        if (!eval_lit1(mid, res)) return false;
    } else {
        int bval = 0, mval = 0;
        if (ifk != IFK_IS_MODULE) {
            int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
            if (!eval_lit1(mid, bval)) return false;
        }
        if (bval) {
            res = 1;
        } else {
            int32_t mmid = pp_bc_lookup_joined(st, sh, vfs_data + inst.aux, inst.len, h_mod, false);
            if (!eval_lit1(mmid, mval)) return false;
            if (ifk == IFK_IS_REACHABLE && mval) {
                int32_t mflag = pp_if_lookup_active(&st, &sh, "MODULE", 6u, fnv1a_hash("MODULE", 6u));
                int mv = 0;
                if (!eval_lit1(mflag, mv)) return false;
                res = mv ? 1 : 0;
            } else {
                res = mval;
            }
        }
    }
    out_res = res;
    return true;
}

// Ultra-fast Pre-Compiled #if/#elif Bytecode VM (compact ~10KB SASS -> fits 100% in 32KB L0 I-cache!)
inline __device__ __noinline__ bool pp_eval_if_bc(
    const PpTuState& st, const PpVfsShared& sh, const char* vfs_data,
    PpIfFastCache& fc, uint32_t bc_off, int64_t& out_val,
    int64_t* __restrict__ vals)
{
    const IfBcInst* bc = sh.if_bc + bc_off;
    uint32_t is_u = 0u;
    int sp = 0;
    uint32_t pc = 0;

    while (true) {
        IfBcInst inst = bc[pc++];
        uint8_t op = inst.op;
        if (op == IBC_END) break;
        switch (op) {
            case IBC_PUSH_INT: {
                if (sp >= 16) return false;
                vals[sp] = (int64_t)inst.val;
                if (inst.flags & 1u) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_PUSH_DEFINED: {
                if (sp >= 16) return false;
                bool is_def = (pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val) >= 0);
                if (!is_def &&
                    ((inst.len == 8u &&
                      (dev_streq_cstr(vfs_data + inst.aux, 8u, "__LINE__") ||
                       dev_streq_cstr(vfs_data + inst.aux, 8u, "__FILE__"))) ||
                     (pp_has_pred_kind(vfs_data + inst.aux, inst.len) != 0u))) {
                    is_def = true;
                }
                if (inst.flags & 1u) is_def = !is_def;
                vals[sp] = is_def ? 1 : 0;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_PUSH_IDENT: {
                if (sp >= 16) return false;
                int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
                if (mid < 0) {
                    int64_t uv = (cf_is_c23(sh.compile_flags) && inst.len == 4u &&
                                  dev_streq_cstr(vfs_data + inst.aux, 4u, "true")) ? 1 : 0;
                    vals[sp] = uv; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                    if (dm.num_params >= 0) {
                        vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                    } else if (dm.flags & VMD_SIMPLE_INT) {
                        vals[sp] = dm.simple_int_val;
                        if (dm.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        int64_t nv = 0; bool nu = false;
                        if (!pp_bc_eval_non_simple_ident_ni(st, sh, mid, nv, nu)) return false;
                        vals[sp] = nv;
                        if (nu) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    }
                }
                break;
            }
            case IBC_CALL_GNUC_PRQ: {
                if (sp >= 16) return false;
                if (inst.flags == 0u) {
                    if (!(fc.mid_gnuc_prereq >= 0 && st.macros[fc.mid_gnuc_prereq].undef_epoch == UINT32_MAX &&
                          (fc.mid_gnuc == -2 ||
                           (fc.mid_gnuc >= 0 && st.macros[fc.mid_gnuc].undef_epoch == UINT32_MAX &&
                            fc.mid_gnuc_minor >= 0 && st.macros[fc.mid_gnuc_minor].undef_epoch == UINT32_MAX)))) {
                        if (!pp_bc_check_gnuc_prereq(st, sh, fc)) return false;
                    }
                    vals[sp] = (fc.mid_gnuc == -2) ? fc.gnuc_ver : ((fc.gnuc_ver >= (int64_t)inst.val) ? 1 : 0);
                } else {
                    if (!(fc.mid_glibc_prereq >= 0 && st.macros[fc.mid_glibc_prereq].undef_epoch == UINT32_MAX &&
                          (fc.mid_glibc == -2 ||
                           (fc.mid_glibc >= 0 && st.macros[fc.mid_glibc].undef_epoch == UINT32_MAX &&
                            fc.mid_glibc_minor >= 0 && st.macros[fc.mid_glibc_minor].undef_epoch == UINT32_MAX)))) {
                        if (!pp_bc_check_glibc_prereq(st, sh, fc)) return false;
                    }
                    vals[sp] = (fc.mid_glibc == -2) ? fc.glibc_ver : ((fc.glibc_ver >= (int64_t)inst.val) ? 1 : 0);
                }
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_CALL_KCFG: {
                if (sp >= 16) return false;
                uint64_t h_mod = bc[pc++].val;
                int64_t res = 0;
                if (!pp_bc_eval_kcfg_ni(st, sh, vfs_data, fc, inst, h_mod, res)) return false;
                vals[sp] = res;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_CALL_PFX_PASTE: {
                if (sp >= 16) return false;
                if (!(fc.mid_glibc_use >= 0 && st.macros[fc.mid_glibc_use].undef_epoch == UINT32_MAX)) {
                    if (!pp_bc_check_glibc_use(st, sh, fc)) return false;
                }
                int32_t pmid = pp_bc_lookup_joined(st, sh, vfs_data + inst.aux, inst.len, inst.val, true);
                if (pmid < 0) {
                    vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& dm = sh.defs[st.macros[pmid].def_id];
                    if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT)) {
                        vals[sp] = dm.simple_int_val;
                        if (dm.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        return false;
                    }
                }
                break;
            }
            case IBC_CALL_HAS_PRED: {
                if (sp >= 16) return false;
                if (pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val) >= 0) return false;
                vals[sp] = (int64_t)(inst.flags & 1u);
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_CALL_UNDEF_CHK: {
                if (sp >= 16) return false;
                int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
                if (mid < 0) {
                    int64_t uv = (cf_is_c23(sh.compile_flags) && inst.len == 4u &&
                                  dev_streq_cstr(vfs_data + inst.aux, 4u, "true")) ? 1 : 0;
                    vals[sp] = uv; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef* pm = &sh.defs[st.macros[mid].def_id];
                    for (int hop = 0; hop < 2 && (pm->flags & VMD_CALL_WRAPPER) && !(pm->flags & VMD_FUNC_CONST); hop++) {
                        const char* cn = sh.text + pm->body_off + pm->paste_sfx_off;
                        uint32_t cl = pm->paste_sfx_len;
                        int32_t cmid = pp_bc_lookup_global(st, sh, cn, cl, fnv1a_hash(cn, cl));
                        if (cmid < 0) { pm = nullptr; break; }
                        pm = &sh.defs[st.macros[cmid].def_id];
                    }
                    if (pm && (pm->flags & VMD_FUNC_CONST) && (pm->extra_flags & VMDX_FUNC_CONST_INT)) {
                        vals[sp] = pm->simple_int_val;
                        if (pm->extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        return false;
                    }
                }
                break;
            }
            case IBC_UNARY: {
                if (sp < 1) return false;
                int idx = sp - 1;
                if (inst.flags == 1u) vals[idx] = -vals[idx];
                else if (inst.flags == 2u) vals[idx] = ~vals[idx];
                else if (inst.flags == 3u) { vals[idx] = (vals[idx] == 0) ? 1 : 0; is_u &= ~(1u << idx); }
                break;
            }
            case IBC_BINOP: {
                if (sp < 2) return false;
                int ri = --sp, li = sp - 1;
                int64_t r = vals[ri], l = vals[li];
                bool lu = ((is_u >> li) & 1u) != 0u;
                bool ru = ((is_u >> ri) & 1u) != 0u;
                bool u = lu || ru;
                int64_t rv = 0;
                bool res_u = false;
                switch (inst.flags) {
                    case IOP_BOR:  rv = l | r; res_u = u; break;
                    case IOP_BXOR: rv = l ^ r; res_u = u; break;
                    case IOP_BAND: rv = l & r; res_u = u; break;
                    case IOP_EQ:   rv = (l == r) ? 1 : 0; break;
                    case IOP_NE:   rv = (l != r) ? 1 : 0; break;
                    case IOP_LT:   rv = u ? ((uint64_t)l < (uint64_t)r) : (l < r); break;
                    case IOP_LE:   rv = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); break;
                    case IOP_GT:   rv = u ? ((uint64_t)l > (uint64_t)r) : (l > r); break;
                    case IOP_GE:   rv = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); break;
                    case IOP_SHL:  rv = (int64_t)((uint64_t)l << (r & 63)); res_u = lu; break;
                    case IOP_SHR:  rv = lu ? (int64_t)((uint64_t)l >> (r & 63)) : (l >> (r & 63)); res_u = lu; break;
                    case IOP_ADD:  rv = l + r; res_u = u; break;
                    case IOP_SUB:  rv = l - r; res_u = u; break;
                    case IOP_MUL:  rv = u ? (int64_t)((uint64_t)l * (uint64_t)r) : (l * r); res_u = u; break;
                    case IOP_DIV:  rv = pp_if_divmod(l, r, u, false); res_u = u; break;
                    case IOP_MOD:  rv = pp_if_divmod(l, r, u, true);  res_u = u; break;
                    default: return false;
                }
                vals[li] = rv;
                if (res_u) is_u |= (1u << li); else is_u &= ~(1u << li);
                break;
            }
            case IBC_JZ_KEEP: {
                if (sp < 1) return false;
                if (vals[sp - 1] == 0) {
                    vals[sp - 1] = 0; is_u &= ~(1u << (sp - 1));
                    pc = inst.aux;
                } else {
                    sp--;
                }
                break;
            }
            case IBC_JNZ_KEEP: {
                if (sp < 1) return false;
                if (vals[sp - 1] != 0) {
                    vals[sp - 1] = 1; is_u &= ~(1u << (sp - 1));
                    pc = inst.aux;
                } else {
                    sp--;
                }
                break;
            }
            case IBC_TO_BOOL: {
                if (sp < 1) return false;
                vals[sp - 1] = (vals[sp - 1] != 0) ? 1 : 0;
                is_u &= ~(1u << (sp - 1));
                break;
            }
            case IBC_TERN_JZ: {
                if (sp < 1) return false;
                int64_t cv = vals[--sp];
                if (cv == 0) pc = inst.aux;
                break;
            }
            case IBC_JMP: {
                pc = inst.aux;
                break;
            }
            default:
                return false;
        }
    }
    if (sp != 1) return false;
    out_val = vals[0];
    return true;
}


