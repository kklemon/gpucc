#include "backend/codegen/parse_lean.hpp"
#include "core/dev_utils.cuh"
#include "backend/shared/type_pool.cuh"
#include "backend/shared/ir_rec.cuh"
#include <mutex>

// ============================================================
// Ultra-Lean L1I-Resident Bulk Function Parser (32+ warps/SM!)
// ============================================================
// 32-lane warp-cooperative pre-filter instantly skips unsupported tokens in ~8 cycles,
// then compiles simple/medium C99 & Linux functions (<= 768 tokens, <= 12 params/args)
// at 32+ warps/SM with ZERO ABI call-spill overhead in the hot loop.
// On ANY unsupported construct it sets `bail = true` with ZERO side effects!

static constexpr uint32_t LEAN_MAX_IR_OPS  = 2048u;
static constexpr uint32_t LEAN_BASE_IR_OPS = 1536u;
static constexpr uint32_t LEAN_MAX_LOCALS  = 120u;
static constexpr uint32_t LEAN_BASE_LOCALS = 96u;
static constexpr uint32_t LEAN_MAX_SCOPES  = 32u;
static constexpr uint32_t LEAN_MAX_PATCHES = 128u;
static constexpr uint32_t LEAN_MAX_LOOPS   = 16u;
static constexpr uint32_t LEAN_MAX_LABELS  = 48u;
static constexpr uint32_t LEAN_MAX_GOTOS   = 96u;
static constexpr uint32_t LEAN_MAX_TOKS    = 2048u;
static constexpr uint32_t LEAN_MAX_ARGS    = 12u;
static constexpr uint32_t LEAN_MAX_CASES   = 128u;

struct LeanType {
    uint32_t tid;
    uint8_t  ptr;
};

struct LeanVal {
    LeanType ty;
    bool     is_lval;
    int32_t  local_slot;
    uint16_t local_idx_p1; // 0 = not a direct scalar local; >0 = wb->locs[local_idx_p1 - 1]
    uint8_t  vflags;       // bit0 = decayed array/string (sizeof/typeof must bail)
};

struct LeanLocal {
    uint64_t nh;
    LeanType ty;
    int32_t  rbp_off;
    uint32_t alloc_sz;
    uint8_t  is_arr;
    uint8_t  is_const_zero;
};

struct LeanLoop {
    uint32_t brk_s;
    uint32_t cnt_s;
    uint8_t  is_sw;
};

struct LeanCase {
    int64_t  val;
    uint32_t pos;
};

struct LeanSymCache {
    uint64_t nh;
    uint32_t epoch;
    int32_t  sid;
};

struct LeanFieldCache {
    uint64_t key;
    uint32_t epoch;
    uint32_t type_id;
    uint32_t off;
    uint32_t pad;
};

// Flat VRAM per-worker buffer: ZERO local-memory stack arrays -> 32x less L1D/L2 traffic!
struct LeanWarpBuf {
    IrOp           ops[LEAN_MAX_IR_OPS];
    LeanLocal      locs[LEAN_MAX_LOCALS];
    int8_t         local_hash[64];
    int8_t         loc_next[LEAN_MAX_LOCALS];
    LeanSymCache   sym_cache[32];
    LeanFieldCache field_cache[32];
    uint32_t       cache_epoch;
    uint32_t       sbase[LEAN_MAX_SCOPES];
    uint32_t       ret_p[LEAN_MAX_PATCHES];
    uint32_t       brk_p[LEAN_MAX_PATCHES];
    uint32_t       cnt_p[LEAN_MAX_PATCHES];
    LeanLoop       loops[LEAN_MAX_LOOPS];
    uint64_t       lbl_nh[LEAN_MAX_LABELS];
    uint32_t       lbl_pos[LEAN_MAX_LABELS];
    uint64_t       goto_nh[LEAN_MAX_GOTOS];
    uint32_t       goto_ir[LEAN_MAX_GOTOS];
    LeanCase       sw_cases[LEAN_MAX_CASES];
    // Optional debug sidecar (touched ONLY when d_ir_loc != nullptr / cf_has_full_debug!)
    uint32_t       loc_ops[LEAN_MAX_IR_OPS];
    DbgLocalVar    dbg_vars[LEAN_MAX_LOCALS];
    uint64_t       c_save_lo[26];
    uint64_t       c_save_hi[26];
    uint64_t       sw_c_pre_lo;
    uint64_t       sw_c_pre_hi;
    uint64_t       sw_c_and_lo;
    uint64_t       sw_c_and_hi;
};

struct LeanCompiler {
    const uint8_t*  kinds;
    const uint32_t* offs;
    const uint32_t* lens;
    const uint64_t* vals;
    const uint16_t* flags;
    const uint32_t* match;
    const char*     src;
    const char*     wave_src;
    uint32_t        pos;
    uint32_t        end;

    TuEnv*          env;
    LeanWarpBuf*    wb;
    uint32_t        func_sym_id;
    X64IrRec        a;
    LeanType        ret_ty;
    int32_t         frame_used;
    int32_t         max_frame_used;
    int32_t         escaped_frame_hwm;
    uint32_t        rt_ops;
    uint8_t         opt_lvl;
    bool            is_kern;
    bool            ext_mode;
    bool            no_emit;
    bool            saw_const_local;
    bool            in_switch;
    bool            stmt_term;
    bool            bail;
    uint8_t         bail_reason;
    bool            in_pch;
    bool            track_loc;
    uint32_t        dbg_decl_loc;
    uint32_t        n_dbg_vars;
    uint16_t        bail_site;
    uint64_t        const_lo;
    uint64_t        const_hi;

    __device__ __forceinline__ uint32_t tag_off(uint32_t off) const {
        if (in_pch && !(off & 0xC0000000u)) return off | DBG_LOC_PCH_BIT;
        return off;
    }

    uint32_t        nloc;
    uint32_t        sdep;
    uint32_t        nret;
    uint32_t        nbrk;
    uint32_t        ncnt;
    uint32_t        ldep;
    uint32_t        nlbl;
    uint32_t        ngoto;
    uint32_t        nsw_cases;
    int32_t         sw_def_pos;

    __device__ __forceinline__ void fail(uint8_t r = 1u, uint16_t site = 0u) {
        if (!bail) { bail_reason = r; bail_site = site; }
        bail = true;
    }

    __device__ __forceinline__ uint8_t kind(uint32_t off = 0u) const {
        uint32_t p = pos + off;
        return (p < end) ? __ldg(kinds + p) : TK_EOF;
    }

    __device__ __forceinline__ bool match_tk(uint8_t k) {
        if (kind() == k) { pos++; return true; }
        return false;
    }

    __device__ __forceinline__ void expect(uint8_t k) {
        if (kind() == k) pos++;
        else fail(2u);
    }

    __device__ __forceinline__ int32_t alloc_stack(uint32_t sz, uint32_t al = 8u) {
        if (al > 16u) { fail(3u); return -8; }
        if (al < 8u) al = 8u;
        if (sz == 0u) sz = 8u;
        frame_used = (int32_t)(((uint32_t)frame_used + sz + al - 1u) & ~(al - 1u));
        if (frame_used > max_frame_used) max_frame_used = frame_used;
        return -frame_used;
    }

    __device__ __forceinline__ int32_t alloc_stack_escaped(uint32_t sz, uint32_t al = 8u) {
        int32_t slot = alloc_stack(sz, al);
        if (frame_used > escaped_frame_hwm) escaped_frame_hwm = frame_used;
        return slot;
    }

    __device__ __forceinline__ LeanType norm_tid(uint32_t tid) {
        uint8_t p = 0u;
        while (tid < env->max_types && env->types[tid].kind == TY_PTR && p < 4u) {
            if (env->types[tid].addr_space != 0 || env->types[tid].is_atomic != 0) { fail(3u); return {TID_I32, 0}; }
            tid = env->types[tid].base;
            p++;
        }
        if (tid >= env->max_types || env->types[tid].addr_space != 0 ||
            env->types[tid].is_atomic != 0 || env->types[tid].kind == TY_NULLPTR) { fail(3u); return {TID_I32, 0}; }
        return {tid, p};
    }

    __device__ __forceinline__ bool is_scalar(LeanType t) const {
        if (t.ptr > 0u) return true;
        uint8_t k = env->types[t.tid].kind;
        return (k >= TY_BOOL && k <= TY_U64) || k == TY_ENUM;
    }

    __device__ __forceinline__ bool is_int(LeanType t) const {
        if (t.ptr > 0u) return false;
        uint8_t k = env->types[t.tid].kind;
        return (k >= TY_BOOL && k <= TY_U64) || k == TY_ENUM;
    }

    __device__ __forceinline__ uint32_t type_size(LeanType t) const {
        return (t.ptr > 0u) ? 8u : env->types[t.tid].size;
    }

    __device__ __forceinline__ bool is_unsigned(LeanType t) const {
        return (t.ptr > 0u) ? true : (env->types[t.tid].is_unsigned != 0);
    }

    __device__ __forceinline__ uint32_t elem_size(LeanType t) {
        if (t.ptr > 1u) return 8u;
        if (t.ptr == 1u) {
            if (ext_mode && env->types[t.tid].kind == TY_VOID) return 1u; // GNU void* arithmetic (container_of!)
            uint32_t sz = env->types[t.tid].size;
            if (sz == 0u) { fail(4u); return 1u; }
            return sz;
        }
        fail(4u);
        return 1u;
    }

    __device__ __forceinline__ LeanType int_promote(LeanType t) const {
        if (t.ptr > 0u) return t;
        const TypeRec& tr = env->types[t.tid];
        return (tr.kind == TY_ENUM || tr.size < 4u) ? LeanType{TID_I32, 0} : t;
    }

    __device__ __forceinline__ LeanType usual_arith(LeanType a_t, LeanType b_t) const {
        a_t = int_promote(a_t);
        b_t = int_promote(b_t);
        uint32_t sa = env->types[a_t.tid].size;
        uint32_t sb = env->types[b_t.tid].size;
        bool ua = env->types[a_t.tid].is_unsigned != 0;
        bool ub = env->types[b_t.tid].is_unsigned != 0;
        if (sa == 8u || sb == 8u) return ((sa == 8u && ua) || (sb == 8u && ub)) ? LeanType{TID_U64, 0} : LeanType{TID_I64, 0};
        return (ua || ub) ? LeanType{TID_U32, 0} : LeanType{TID_I32, 0};
    }

    __device__ __forceinline__ int32_t find_local_nh(uint64_t nh) const {
        int32_t idx = (int32_t)wb->local_hash[nh & 63u];
        while (idx >= 0) {
            if (wb->locs[idx].nh == nh) return idx;
            idx = (int32_t)wb->loc_next[idx];
        }
        return -1;
    }

    __device__ __forceinline__ bool is_local_const(uint32_t idx) const {
        return (idx < 64u) ? (((const_lo >> idx) & 1ULL) != 0ULL)
                           : (((const_hi >> (idx - 64u)) & 1ULL) != 0ULL);
    }

    __device__ __forceinline__ void set_local_const(uint32_t idx, bool is_zero) {
        if (idx < 64u) const_lo |= (1ULL << idx);
        else const_hi |= (1ULL << (idx - 64u));
        wb->locs[idx].is_const_zero = is_zero ? 1u : 0u;
    }

    __device__ __forceinline__ void clear_local_const(uint32_t idx) {
        if (idx < 64u) const_lo &= ~(1ULL << idx);
        else const_hi &= ~(1ULL << (idx - 64u));
        wb->locs[idx].is_const_zero = 0u;
    }

    __device__ __forceinline__ void add_local_lean(uint64_t nh, LeanType ty, int32_t slot, uint32_t alloc_sz, uint8_t is_arr) {
        uint32_t idx = nloc++;
        wb->locs[idx] = {nh, ty, slot, alloc_sz, is_arr, 0u};
        clear_local_const(idx);
        uint32_t b = (uint32_t)(nh & 63u);
        wb->loc_next[idx] = wb->local_hash[b];
        wb->local_hash[b] = (int8_t)idx;
    }

    __device__ __forceinline__ void pop_locals_lean(uint32_t target_nloc) {
        for (int32_t i = (int32_t)nloc - 1; i >= (int32_t)target_nloc; i--) {
            wb->local_hash[wb->locs[i].nh & 63u] = wb->loc_next[i];
            clear_local_const((uint32_t)i);
        }
        nloc = target_nloc;
    }

    __device__ __forceinline__ int32_t find_sym_cached(uint64_t nh, const char* nm, uint32_t nl) const {
        uint32_t ep = wb->cache_epoch;
        LeanSymCache& sc = wb->sym_cache[nh & 31u];
        if (sc.epoch == ep && sc.nh == nh) return sc.sid;
        int32_t sid = tu_find_sym_ro(*env, wave_src, env->sym_hash, nh, nm, nl);
        sc.nh = nh; sc.epoch = ep; sc.sid = sid;
        return sid;
    }

    __device__ __forceinline__ bool find_field_cached(
        uint32_t stid, uint64_t nh, const char* nm, uint32_t nl, uint32_t& out_tid, uint32_t& out_off) const
    {
        uint32_t ep = wb->cache_epoch;
        uint64_t key = nh ^ ((uint64_t)stid * 0x9E3779B97F4A7C15ULL);
        LeanFieldCache& fc = wb->field_cache[key & 31u];
        if (fc.epoch == ep && fc.key == key) {
            out_tid = fc.type_id;
            out_off = fc.off;
            return true;
        }
        FieldRec f{}; uint32_t ex = 0u;
        if (!tu_find_field(*env, wave_src, stid, nh, nm, nl, f, ex) ||
            f.bit_width != 0 || f.type_id >= env->max_types) return false;
        out_tid = f.type_id;
        out_off = f.offset + ex;
        fc.key = key; fc.epoch = ep; fc.type_id = out_tid; fc.off = out_off;
        return true;
    }

    __device__ __forceinline__ void skip_attrs() {
        while (kind() == TK_ATTRIBUTE) {
            pos++;
            if (kind() == TK_LPAREN) {
                int pd = 1; pos++;
                while (pos < end && pd > 0) {
                    uint8_t tk = kind();
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_IDENT) {
                        uint32_t nl = __ldg(lens + pos);
                        const char* nm = src + __ldg(offs + pos);
                        if ((nl == 11u && nm[0] == '_' && nm[1] == '_' && nm[2] == 'c' && nm[3] == 'l' && nm[4] == 'e' && nm[5] == 'a' && nm[6] == 'n' && nm[7] == 'u' && nm[8] == 'p') ||
                            (nl == 7u  && nm[0] == 'c' && nm[1] == 'l' && nm[2] == 'e' && nm[3] == 'a' && nm[4] == 'n' && nm[5] == 'u' && nm[6] == 'p')) {
                            fail(6u);
                            return;
                        }
                    }
                    pos++;
                }
            }
        }
    }

    __device__ __forceinline__ void emit_sym_addr(uint8_t reg, uint32_t sid) {
        const SymRec& s = env->syms[sid];
        if ((s.sym_flags & (SYMF_TLS | SYMF_ATOMIC | SYMF_CONSTEXPR)) != 0u) { fail(1u); return; }
        if (is_kern) {
            a.mov_sym_32s(reg, sid);
        } else if (!sym_is_pic_preemptible(s, env->compile_flags) &&
                   (s.linkage == LINK_STATIC || (s.is_defined && s.section != SEC_UNDEF))) {
            a.lea_rip_reloc(reg, sid, 0, REL_SYM);
        } else {
            a.mov_rip_got(reg, sid);
        }
    }

    __device__ __forceinline__ void emit_load(LeanType t, uint8_t base, int32_t disp) {
        if (t.ptr > 0u) { a.mov_rm64(RAX, base, disp); return; }
        const TypeRec& tr = env->types[t.tid];
        if (tr.size == 8u) a.mov_rm64(RAX, base, disp);
        else if (tr.size == 4u) { if (tr.is_unsigned) a.mov_rm32(RAX, base, disp); else a.movsxd_rm(RAX, base, disp); }
        else if (tr.size == 2u) { if (tr.is_unsigned) a.movzx_rm16(RAX, base, disp); else a.movsx_rm16(RAX, base, disp); }
        else if (tr.size == 1u) { if (tr.is_unsigned || tr.kind == TY_BOOL) a.movzx_rm8(RAX, base, disp); else a.movsx_rm8(RAX, base, disp); }
        else fail(5u);
    }

    __device__ __forceinline__ void emit_store(LeanType t, uint8_t base, int32_t disp) {
        if (t.ptr > 0u) { a.mov_mr64(base, disp, RAX); return; }
        const TypeRec& tr = env->types[t.tid];
        if (tr.size == 8u) a.mov_mr64(base, disp, RAX);
        else if (tr.size == 4u) a.mov_mr32(base, disp, RAX);
        else if (tr.size == 2u) a.mov_mr16(base, disp, RAX);
        else if (tr.size == 1u) a.mov_mr8(base, disp, RAX);
        else fail(5u);
    }

    __device__ __forceinline__ void emit_cast(LeanType from, LeanType to) {
        if (from.ptr == to.ptr && from.tid == to.tid) return;
        if (to.ptr > 0u) {
            if (from.ptr == 0u && env->types[from.tid].size == 4u) {
                if (env->types[from.tid].is_unsigned) a.mov_rr32(RAX, RAX);
                else a.movsxd_rr(RAX, RAX);
            }
            return;
        }
        const TypeRec& dt = env->types[to.tid];
        if (dt.kind == TY_VOID) return;
        if (dt.kind == TY_BOOL) {
            if (from.ptr == 0u && env->types[from.tid].size <= 4u) a.test_rr32(RAX, RAX);
            else a.test_rr64(RAX, RAX);
            a.setcc(CC_NE, RAX);
            return;
        }
        if (dt.size == 1u) { if (dt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
        else if (dt.size == 2u) { if (dt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
        else if (dt.size == 4u) { if (dt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
        else if (dt.size == 8u && from.ptr == 0u && env->types[from.tid].size == 4u) {
            if (env->types[from.tid].is_unsigned) a.mov_rr32(RAX, RAX);
            else a.movsxd_rr(RAX, RAX);
        }
    }

    __device__ __forceinline__ uint32_t emit_branch_cond(LeanType t, bool jump_if_zero) {
        if (t.ptr == 0u && env->types[t.tid].size <= 4u) a.test_rr32(RAX, RAX);
        else a.test_rr64(RAX, RAX);
        return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
    }

    __device__ __forceinline__ bool is_type_start() const {
        uint8_t k = kind();
        if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_REGISTER ||
            k == TK_VOID || k == TK_BOOL || k == TK_CHAR_KW || k == TK_SHORT ||
            k == TK_INT_KW || k == TK_LONG || k == TK_SIGNED || k == TK_UNSIGNED ||
            k == TK_STRUCT || k == TK_UNION || k == TK_ENUM || k == TK_ATTRIBUTE) return true;
        if (ext_mode && (k == TK_TYPEOF || k == TK_TYPEOF_UNQUAL || k == TK_AUTO_TYPE)) return true;
        if (k == TK_IDENT) {
            uint64_t h = __ldg(vals + pos);
            if (find_local_nh(h) >= 0) return false;
            int32_t sid = find_sym_cached(h, src + __ldg(offs + pos), __ldg(lens + pos));
            return (sid >= 0 && env->syms[sid].kind == SYM_TYPEDEF);
        }
        return false;
    }

    __device__ __forceinline__ bool lean_cond_maybe_const() const {
        uint8_t k0 = kind();
        if (k0 == TK_STAR || k0 == TK_AMP) return false;
        if (k0 == TK_IDENT) {
            uint8_t k1 = kind(1);
            if (k1 == TK_RPAREN || k1 == TK_ARROW || k1 == TK_DOT || k1 == TK_LBRACK || k1 == TK_LPAREN) return false;
            if (find_local_nh(__ldg(vals + pos)) >= 0) return false;
        } else if (k0 == TK_BANG) {
            uint8_t k1 = kind(1);
            if (k1 == TK_IDENT) {
                uint8_t k2 = kind(2);
                if (k2 == TK_RPAREN || k2 == TK_ARROW || k2 == TK_DOT || k2 == TK_LBRACK || k2 == TK_LPAREN) return false;
                if (find_local_nh(__ldg(vals + pos + 1u)) >= 0) return false;
            }
        }
        return true;
    }

    __device__ __noinline__ void skip_balanced_parens() {
        if (kind() != TK_LPAREN) { fail(2u); return; }
        pos++;
        int pd = 1;
        while (pos < end && pd > 0) {
            uint8_t tk = kind();
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) pd--;
            pos++;
        }
        if (pd != 0) fail(2u);
    }

    __device__ __noinline__ void skip_balanced_expr_to(uint8_t stop1, uint8_t stop2) {
        int pd = 0, bd = 0, sd = 0;
        while (pos < end) {
            uint8_t tk = kind();
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) { if (pd == 0 && (stop1 == TK_RPAREN || stop2 == TK_RPAREN)) break; if (pd > 0) pd--; else break; }
            else if (tk == TK_LBRACE) bd++;
            else if (tk == TK_RBRACE) { if (bd > 0) bd--; else break; }
            else if (tk == TK_LBRACK) sd++;
            else if (tk == TK_RBRACK) { if (sd > 0) sd--; else break; }
            else if (pd == 0 && bd == 0 && sd == 0 && (tk == stop1 || tk == stop2)) break;
            pos++;
        }
    }

    __device__ __noinline__ LeanType parse_typeof_type(int depth) {
        if (bail || depth > 20) { fail(6u); return {TID_I32, 0}; }
        expect(TK_LPAREN);
        if (bail) return {TID_I32, 0};
        if (kind() == TK_GENERIC && kind(1) == TK_LPAREN) {
            // O(1) Fast-path for Linux `__unqual_scalar_typeof(x)` (`typeof(_Generic((x), char:(char)0, ..., default:(x)))`)
            uint32_t gp = pos;
            uint32_t c1 = UINT32_MAX;
            int pd = 0, bd = 0, sd = 0;
            for (uint32_t q = gp + 2u; q < end; q++) {
                uint8_t qk = __ldg(kinds + q);
                if (qk == TK_LPAREN) pd++;
                else if (qk == TK_RPAREN) { if (pd > 0) pd--; else break; }
                else if (qk == TK_LBRACE) bd++;
                else if (qk == TK_RBRACE) { if (bd > 0) bd--; else break; }
                else if (qk == TK_LBRACK) sd++;
                else if (qk == TK_RBRACK) { if (sd > 0) sd--; else break; }
                else if (pd == 0 && bd == 0 && sd == 0 && qk == TK_COMMA) { c1 = q; break; }
            }
            if (c1 != UINT32_MAX && c1 > gp + 2u) {
                uint32_t elen = c1 - (gp + 2u);
                uint32_t def_s = c1 + 1u + 103u;
                if (def_s + elen + 1u < end &&
                    __ldg(kinds + def_s + elen) == TK_RPAREN &&
                    __ldg(kinds + def_s + elen + 1u) == TK_RPAREN) {
                    static constexpr uint8_t kUnqualPat[103] = {
                        TK_CHAR_KW, TK_COLON, TK_LPAREN, TK_CHAR_KW, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_CHAR_KW, TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_CHAR_KW, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_CHAR_KW, TK_COLON, TK_LPAREN, TK_SIGNED,   TK_CHAR_KW, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_SHORT,   TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_SHORT,   TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_SHORT,   TK_COLON, TK_LPAREN, TK_SIGNED,   TK_SHORT,   TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_INT_KW,  TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_INT_KW,  TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_INT_KW,  TK_COLON, TK_LPAREN, TK_SIGNED,   TK_INT_KW,  TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_LONG,    TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_LONG,    TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_LONG,    TK_COLON, TK_LPAREN, TK_SIGNED,   TK_LONG,    TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_LONG, TK_LONG, TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_LONG, TK_LONG, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_LONG, TK_LONG, TK_COLON, TK_LPAREN, TK_SIGNED,   TK_LONG, TK_LONG, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_DEFAULT, TK_COLON
                    };
                    bool match_ust = true;
                    for (uint32_t i = 0u; i < 103u; i++) {
                        if (__ldg(kinds + c1 + 1u + i) != kUnqualPat[i]) { match_ust = false; break; }
                    }
                    if (match_ust) {
                        for (uint32_t i = 0u; i < elen; i++) {
                            if (__ldg(kinds + gp + 2u + i) != __ldg(kinds + def_s + i) ||
                                __ldg(vals  + gp + 2u + i) != __ldg(vals  + def_s + i) ||
                                __ldg(lens  + gp + 2u + i) != __ldg(lens  + def_s + i)) {
                                match_ust = false; break;
                            }
                        }
                    }
                    if (match_ust) {
                        uint32_t sv_ir = a.pos, sv_rel = a.num_relocs, sv_rt = rt_ops, sv_end = end;
                        bool sv_ovf = a.overflow, sv_ne = no_emit;
                        int32_t sv_fr = frame_used;
                        uint64_t sv_clo = const_lo, sv_chi = const_hi;
                        no_emit = true;
                        pos = gp + 2u; end = c1;
                        LeanVal tv = gen_assign(depth + 1);
                        a.pos = sv_ir; a.num_relocs = sv_rel; a.overflow = sv_ovf;
                        rt_ops = sv_rt; frame_used = sv_fr;
                        const_lo = sv_clo; const_hi = sv_chi;
                        no_emit = sv_ne; end = sv_end;
                        pos = def_s + elen + 2u;
                        if (bail || (tv.vflags & 1u)) { fail(6u); return {TID_I32, 0}; }
                        if (tv.ty.ptr == 0u && tv.ty.tid < env->max_types && env->types[tv.ty.tid].kind == TY_ENUM) {
                            tv.ty.tid = env->types[tv.ty.tid].is_unsigned ? TID_U32 : TID_I32;
                        }
                        return tv.ty;
                    }
                }
            }
            LeanVal gv = gen_generic_expr(depth + 1, true);
            expect(TK_RPAREN);
            if (bail || (gv.vflags & 1u)) { fail(6u); return {TID_I32, 0}; }
            return gv.ty;
        }
        if (is_type_start()) {
            uint32_t sp = pos;
            LeanType t = parse_base_type(true);
            if (!bail && kind() == TK_RPAREN) {
                pos++;
                return t;
            }
            bail = false; bail_reason = 0u;
            pos = sp;
        }
        uint32_t sv_ir = a.pos, sv_rel = a.num_relocs, sv_rt = rt_ops;
        bool sv_ovf = a.overflow, sv_ne = no_emit;
        int32_t sv_fr = frame_used;
        uint64_t sv_clo = const_lo, sv_chi = const_hi;
        no_emit = true;
        LeanVal tv = gen_expr(depth + 1);
        expect(TK_RPAREN);
        a.pos = sv_ir; a.num_relocs = sv_rel; a.overflow = sv_ovf;
        rt_ops = sv_rt; frame_used = sv_fr;
        const_lo = sv_clo; const_hi = sv_chi;
        no_emit = sv_ne;
        if (bail || (tv.vflags & 1u)) { fail(6u); return {TID_I32, 0}; }
        return tv.ty;
    }

    __device__ __noinline__ LeanVal gen_generic_expr(int depth, bool type_only) {
        if (bail || depth > 20) { fail(9u); return {{TID_I32, 0}, false, 0}; }
        expect(TK_GENERIC);
        expect(TK_LPAREN);
        if (bail) return {{TID_I32, 0}, false, 0};
        uint32_t sv_ir = a.pos, sv_rel = a.num_relocs, sv_rt = rt_ops;
        bool sv_ovf = a.overflow, sv_ne = no_emit;
        int32_t sv_fr = frame_used;
        uint64_t sv_clo = const_lo, sv_chi = const_hi;
        no_emit = true;
        LeanVal cv = gen_assign(depth + 1);
        a.pos = sv_ir; a.num_relocs = sv_rel; a.overflow = sv_ovf;
        rt_ops = sv_rt; frame_used = sv_fr;
        const_lo = sv_clo; const_hi = sv_chi;
        no_emit = sv_ne;
        if (bail || (cv.vflags & 1u)) { fail(9u); return {{TID_I32, 0}, false, 0}; }
        expect(TK_COMMA);
        if (bail) return {{TID_I32, 0}, false, 0};
        // Non-type_only _Generic on char/i8/u8 can distinguish `char` vs `signed char` which LeanType conflates -> bail!
        if (!type_only && cv.ty.ptr == 0u && env->types[cv.ty.tid].size == 1u) { fail(9u); return {{TID_I32, 0}, false, 0}; }

        uint32_t pick_s = UINT32_MAX, pick_e = UINT32_MAX;
        uint32_t def_s  = UINT32_MAX, def_e  = UINT32_MAX;
        while (!bail && pos < end && kind() != TK_RPAREN) {
            if (match_tk(TK_DEFAULT)) {
                expect(TK_COLON);
                def_s = pos;
                skip_balanced_expr_to(TK_COMMA, TK_RPAREN);
                def_e = pos;
            } else {
                // Bail if any association type has const/volatile qualifiers (LeanType doesn't track const_mask!)
                uint32_t qp = pos;
                int pd = 0, bd = 0, sd = 0;
                while (qp < end) {
                    uint8_t qk = __ldg(kinds + qp);
                    if (qk == TK_LPAREN) pd++;
                    else if (qk == TK_RPAREN) { if (pd > 0) pd--; else break; }
                    else if (qk == TK_LBRACE) bd++;
                    else if (qk == TK_RBRACE) { if (bd > 0) bd--; else break; }
                    else if (qk == TK_LBRACK) sd++;
                    else if (qk == TK_RBRACK) { if (sd > 0) sd--; else break; }
                    else if (pd == 0 && bd == 0 && sd == 0) {
                        if (qk == TK_COLON) break;
                        if (qk == TK_CONST || qk == TK_VOLATILE) { fail(9u); return {{TID_I32, 0}, false, 0}; }
                    }
                    qp++;
                }
                LeanType aty = parse_base_type(true);
                expect(TK_COLON);
                uint32_t es = pos;
                skip_balanced_expr_to(TK_COMMA, TK_RPAREN);
                uint32_t ee = pos;
                if (!bail && pick_s == UINT32_MAX && aty.ptr == cv.ty.ptr && aty.tid == cv.ty.tid) {
                    pick_s = es; pick_e = ee;
                }
            }
            if (!match_tk(TK_COMMA)) break;
        }
        expect(TK_RPAREN);
        if (bail) return {{TID_I32, 0}, false, 0};
        if (pick_s == UINT32_MAX) { pick_s = def_s; pick_e = def_e; }
        if (pick_s == UINT32_MAX || pick_s >= pick_e) { fail(9u); return {{TID_I32, 0}, false, 0}; }

        uint32_t after_p = pos, sv_end = end;
        pos = pick_s; end = pick_e;
        LeanVal res;
        if (type_only) {
            sv_ir = a.pos; sv_rel = a.num_relocs; sv_rt = rt_ops;
            sv_ovf = a.overflow; sv_ne = no_emit; sv_fr = frame_used;
            sv_clo = const_lo; sv_chi = const_hi;
            no_emit = true;
            res = gen_assign(depth + 1);
            a.pos = sv_ir; a.num_relocs = sv_rel; a.overflow = sv_ovf;
            rt_ops = sv_rt; frame_used = sv_fr;
            const_lo = sv_clo; const_hi = sv_chi;
            no_emit = sv_ne;
        } else {
            res = gen_assign(depth + 1);
        }
        pos = after_p; end = sv_end;
        return res;
    }

    __device__ __noinline__ uint32_t eval_sizeof_lean(int depth) {
        if (kind() == TK_LPAREN) {
            uint32_t sp = pos;
            pos++;
            if (is_type_start()) {
                LeanType st = parse_base_type(true);
                if (!bail && kind() == TK_RPAREN) {
                    pos++;
                    uint32_t sz = type_size(st);
                    if (sz > 0u) return sz;
                }
                bail = false; bail_reason = 0u;
            }
            pos = sp + 1u;
            bool is_deref = match_tk(TK_STAR);
            if (kind() == TK_IDENT && kind(1) == TK_RPAREN) {
                uint64_t nh = __ldg(vals + pos);
                uint32_t sz = 0u;
                int32_t li = find_local_nh(nh);
                if (li >= 0) {
                    if (is_deref) {
                        if (wb->locs[li].is_arr) sz = type_size(wb->locs[li].ty);
                        else if (wb->locs[li].ty.ptr > 0u) sz = elem_size(wb->locs[li].ty);
                    } else {
                        sz = wb->locs[li].is_arr ? wb->locs[li].alloc_sz : type_size(wb->locs[li].ty);
                    }
                } else {
                    int32_t sid = find_sym_cached(nh, src + __ldg(offs + pos), __ldg(lens + pos));
                    if (sid >= 0 && env->syms[sid].kind == SYM_VAR && env->syms[sid].type_id < env->max_types) {
                        const TypeRec& vt = env->types[env->syms[sid].type_id];
                        if (!is_deref) sz = vt.size;
                        else if (vt.kind == TY_PTR && vt.base < env->max_types) sz = env->types[vt.base].size;
                    }
                }
                if (!bail && sz > 0u) {
                    pos += 2u;
                    return sz;
                }
                bail = false; bail_reason = 0u;
            }
            if (ext_mode && depth < 18) {
                pos = sp + 1u;
                uint32_t sv_ir = a.pos, sv_rel = a.num_relocs, sv_rt = rt_ops;
                bool sv_ovf = a.overflow, sv_ne = no_emit;
                int32_t sv_fr = frame_used;
                uint64_t sv_clo = const_lo, sv_chi = const_hi;
                no_emit = true;
                LeanVal ev = gen_expr(depth + 1);
                bool ok_rp = (!bail && match_tk(TK_RPAREN) && !(ev.vflags & 1u));
                a.pos = sv_ir; a.num_relocs = sv_rel; a.overflow = sv_ovf;
                rt_ops = sv_rt; frame_used = sv_fr;
                const_lo = sv_clo; const_hi = sv_chi;
                no_emit = sv_ne;
                if (ok_rp) {
                    uint32_t sz = type_size(ev.ty);
                    if (sz > 0u) return sz;
                }
            }
        } else if (ext_mode && depth < 18) {
            // `sizeof expr` without parens (e.g. `sizeof *p`)
            uint32_t sv_ir = a.pos, sv_rel = a.num_relocs, sv_rt = rt_ops;
            bool sv_ovf = a.overflow, sv_ne = no_emit;
            int32_t sv_fr = frame_used;
            uint64_t sv_clo = const_lo, sv_chi = const_hi;
            no_emit = true;
            LeanVal ev = gen_unary(depth + 1);
            bool ok_u = (!bail && !(ev.vflags & 1u));
            a.pos = sv_ir; a.num_relocs = sv_rel; a.overflow = sv_ovf;
            rt_ops = sv_rt; frame_used = sv_fr;
            const_lo = sv_clo; const_hi = sv_chi;
            no_emit = sv_ne;
            if (ok_u) {
                uint32_t sz = type_size(ev.ty);
                if (sz > 0u) return sz;
            }
        }
        fail(9u);
        return 0u;
    }

    __device__ __noinline__ bool eval_builtin_const_p_lean(int depth, int64_t& out) {
        expect(TK_LPAREN);
        if (bail || depth > 16) return false;
        uint32_t es = pos;
        int64_t dummy = 0;
        if (eval_const_cond_lean(dummy, depth + 1) && match_tk(TK_RPAREN)) {
            out = 1;
            return true;
        }
        bail = false; bail_reason = 0u;
        pos = es;
        // Sound fast-path for `__builtin_constant_p(local_var)`: only return 0 if it's a known non-const local variable!
        if (kind() == TK_IDENT && kind(1) == TK_RPAREN) {
            int32_t li = find_local_nh(__ldg(vals + pos));
            if (li >= 0 && !is_local_const((uint32_t)li)) {
                pos += 2u;
                out = 0;
                return true;
            }
        }
        return false;
    }

    __device__ __noinline__ bool eval_const_unary_lean(int64_t& out, int depth) {
        if (bail || depth > 18 || pos >= end) return false;
        while (kind() == TK_EXTENSION) pos++;
        uint8_t k = kind();
        if (k == TK_INT || k == TK_CHAR) { out = (int64_t)__ldg(vals + pos); pos++; return true; }
        if (k == TK_TRUE || k == TK_FALSE) { out = (k == TK_TRUE) ? 1LL : 0LL; pos++; return true; }
        if (k == TK_PLUS)  { pos++; return eval_const_unary_lean(out, depth + 1); }
        if (k == TK_MINUS) { pos++; if (!eval_const_unary_lean(out, depth + 1)) return false; out = -out; return true; }
        if (k == TK_BANG)  { pos++; if (!eval_const_unary_lean(out, depth + 1)) return false; out = (out == 0) ? 1LL : 0LL; return true; }
        if (k == TK_TILDE) { pos++; if (!eval_const_unary_lean(out, depth + 1)) return false; out = ~out; return true; }
        if (k == TK_SIZEOF) {
            pos++;
            uint32_t sz = eval_sizeof_lean(depth + 1);
            if (bail || sz == 0u) return false;
            out = (int64_t)sz;
            return true;
        }
        if (k == TK_ALIGNOF) {
            pos++;
            expect(TK_LPAREN);
            if (!bail && is_type_start()) {
                LeanType st = parse_base_type(true);
                if (!bail && match_tk(TK_RPAREN)) {
                    uint32_t al = (st.ptr > 0u) ? 8u : env->types[st.tid].align;
                    if (al > 0u) { out = (int64_t)al; return true; }
                }
            }
            return false;
        }
        if (k == TK_BUILTIN_EXPECT) {
            pos++;
            expect(TK_LPAREN);
            if (!eval_const_cond_lean(out, depth + 1) || !match_tk(TK_COMMA)) return false;
            skip_balanced_expr_to(TK_RPAREN, TK_EOF);
            return match_tk(TK_RPAREN);
        }
        if (k == TK_BUILTIN_TYPES_COMPAT) {
            pos++;
            expect(TK_LPAREN);
            uint32_t a1s = pos;
            LeanType t1 = parse_base_type(true);
            uint32_t a1e = pos;
            if (bail || !match_tk(TK_COMMA)) return false;
            uint32_t a2s = pos;
            LeanType t2 = parse_base_type(true);
            uint32_t a2e = pos;
            if (bail || !match_tk(TK_RPAREN)) return false;
            if (t1.ptr > 0u || t2.ptr > 0u) {
                for (uint32_t q = a1s; q < a1e; q++) { uint8_t qk = __ldg(kinds + q); if (qk == TK_CONST || qk == TK_VOLATILE) return false; }
                for (uint32_t q = a2s; q < a2e; q++) { uint8_t qk = __ldg(kinds + q); if (qk == TK_CONST || qk == TK_VOLATILE) return false; }
            }
            out = (t1.ptr == t2.ptr && ty_c99_types_compatible(*env, t1.tid, t2.tid)) ? 1LL : 0LL;
            return true;
        }
        if (k == TK_BUILTIN_CONSTANT_P) {
            pos++;
            return eval_builtin_const_p_lean(depth + 1, out);
        }
        if (k == TK_BUILTIN_CHOOSE_EXPR) {
            pos++;
            expect(TK_LPAREN);
            int64_t cc = 0;
            if (!eval_const_cond_lean(cc, depth + 1) || !match_tk(TK_COMMA)) return false;
            if (cc != 0) {
                if (!eval_const_cond_lean(out, depth + 1) || !match_tk(TK_COMMA)) return false;
                skip_balanced_expr_to(TK_RPAREN, TK_EOF);
                return match_tk(TK_RPAREN);
            } else {
                skip_balanced_expr_to(TK_COMMA, TK_RPAREN);
                if (!match_tk(TK_COMMA)) return false;
                if (!eval_const_cond_lean(out, depth + 1)) return false;
                return match_tk(TK_RPAREN);
            }
        }
        if (k == TK_BUILTIN_OFFSETOF) {
            pos++;
            expect(TK_LPAREN);
            if (!bail && is_type_start()) {
                LeanType st = parse_base_type(true);
                if (!bail && st.ptr == 0u && st.tid < env->max_types && ty_is_agg(env->types[st.tid]) &&
                    match_tk(TK_COMMA) && kind() == TK_IDENT) {
                    uint32_t cur_tid = st.tid, tot_off = 0u;
                    while (true) {
                        if (kind() != TK_IDENT || cur_tid >= env->max_types || !ty_is_agg(env->types[cur_tid])) return false;
                        uint32_t ftid = 0u, foff = 0u;
                        if (!find_field_cached(cur_tid, __ldg(vals + pos), src + __ldg(offs + pos), __ldg(lens + pos), ftid, foff)) return false;
                        pos++; tot_off += foff; cur_tid = ftid;
                        if (match_tk(TK_DOT)) continue;
                        break;
                    }
                    if (match_tk(TK_RPAREN)) { out = (int64_t)tot_off; return true; }
                }
            }
            return false;
        }
        if (k == TK_LPAREN) {
            uint32_t sp = pos;
            pos++;
            if (is_type_start()) {
                LeanType ct = parse_base_type(true);
                if (!bail && kind() == TK_RPAREN && is_scalar(ct)) {
                    pos++;
                    if (!eval_const_unary_lean(out, depth + 1)) return false;
                    if (ct.ptr == 0u) {
                        const TypeRec& dt = env->types[ct.tid];
                        if (dt.kind == TY_BOOL) out = (out != 0) ? 1LL : 0LL;
                        else if (dt.size == 1u) out = dt.is_unsigned ? (int64_t)(uint8_t)out : (int64_t)(int8_t)out;
                        else if (dt.size == 2u) out = dt.is_unsigned ? (int64_t)(uint16_t)out : (int64_t)(int16_t)out;
                        else if (dt.size == 4u) out = dt.is_unsigned ? (int64_t)(uint32_t)out : (int64_t)(int32_t)out;
                    }
                    return true;
                }
                bail = false; bail_reason = 0u;
            }
            pos = sp + 1u;
            if (!eval_const_cond_lean(out, depth + 1)) return false;
            return match_tk(TK_RPAREN);
        }
        if (k == TK_IDENT) {
            uint64_t nh = __ldg(vals + pos);
            if (find_local_nh(nh) >= 0) return false;
            int32_t sid = find_sym_cached(nh, src + __ldg(offs + pos), __ldg(lens + pos));
            if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) {
                out = env->syms[sid].val;
                pos++;
                return true;
            }
            return false;
        }
        return false;
    }

    __device__ __noinline__ bool eval_const_binop_lean(int64_t& out, int min_prec, int depth) {
        if (!eval_const_unary_lean(out, depth + 1)) return false;
        while (pos < end) {
            uint8_t op = kind();
            int prec = binop_prec(op);
            if (prec == 0 || prec < min_prec) break;
            pos++;
            if (op == TK_LAND && out == 0) {
                // Short-circuit: `0 && runtime_expr` (critical for Linux `statically_true`!)
                int pd = 0, bd = 0, sd = 0;
                while (pos < end) {
                    uint8_t tk = kind();
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                    else if (tk == TK_LBRACE) bd++;
                    else if (tk == TK_RBRACE) { if (bd == 0) break; bd--; }
                    else if (tk == TK_LBRACK) sd++;
                    else if (tk == TK_RBRACK) { if (sd == 0) break; sd--; }
                    else if (pd == 0 && bd == 0 && sd == 0) {
                        if (tk == TK_COMMA || tk == TK_SEMI || tk == TK_QUEST || tk == TK_COLON || tk == TK_LOR) break;
                    }
                    pos++;
                }
                out = 0;
                continue;
            }
            if (op == TK_LOR && out != 0) {
                int pd = 0, bd = 0, sd = 0;
                while (pos < end) {
                    uint8_t tk = kind();
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                    else if (tk == TK_LBRACE) bd++;
                    else if (tk == TK_RBRACE) { if (bd == 0) break; bd--; }
                    else if (tk == TK_LBRACK) sd++;
                    else if (tk == TK_RBRACK) { if (sd == 0) break; sd--; }
                    else if (pd == 0 && bd == 0 && sd == 0) {
                        if (tk == TK_COMMA || tk == TK_SEMI || tk == TK_QUEST || tk == TK_COLON) break;
                    }
                    pos++;
                }
                out = 1;
                continue;
            }
            int64_t rhs = 0;
            if (!eval_const_binop_lean(rhs, prec + 1, depth + 1)) return false;
            if (op == TK_LAND) out = (out != 0 && rhs != 0) ? 1LL : 0LL;
            else if (op == TK_LOR) out = (out != 0 || rhs != 0) ? 1LL : 0LL;
            else if (op == TK_PIPE) out |= rhs;
            else if (op == TK_CARET) out ^= rhs;
            else if (op == TK_AMP) out &= rhs;
            else if (op == TK_EQ) out = (out == rhs) ? 1LL : 0LL;
            else if (op == TK_NE) out = (out != rhs) ? 1LL : 0LL;
            else if (op == TK_LT) { if (out < 0 || rhs < 0) return false; out = (out < rhs) ? 1LL : 0LL; }
            else if (op == TK_LE) { if (out < 0 || rhs < 0) return false; out = (out <= rhs) ? 1LL : 0LL; }
            else if (op == TK_GT) { if (out < 0 || rhs < 0) return false; out = (out > rhs) ? 1LL : 0LL; }
            else if (op == TK_GE) { if (out < 0 || rhs < 0) return false; out = (out >= rhs) ? 1LL : 0LL; }
            else if (op == TK_SHL) out = (int64_t)((uint64_t)out << (rhs & 63));
            else if (op == TK_SHR) { if (out < 0) return false; out = (out >> (rhs & 63)); }
            else if (op == TK_PLUS) out += rhs;
            else if (op == TK_MINUS) out -= rhs;
            else if (op == TK_STAR) out *= rhs;
            else if (op == TK_SLASH) { if (rhs == 0 || out < 0 || rhs < 0) return false; out /= rhs; }
            else if (op == TK_PERCENT) { if (rhs == 0 || out < 0 || rhs < 0) return false; out %= rhs; }
            else return false;
        }
        return true;
    }

    __device__ __noinline__ bool eval_const_cond_lean(int64_t& out, int depth) {
        if (depth > 18) return false;
        if (!eval_const_binop_lean(out, 1, depth + 1)) return false;
        if (!match_tk(TK_QUEST)) return true;
        if (kind() == TK_COLON) return false;
        if (out != 0) {
            if (!eval_const_cond_lean(out, depth + 1) || !match_tk(TK_COLON)) return false;
            int pd = 0, bd = 0, sd = 0, qd = 0;
            while (pos < end) {
                uint8_t tk = kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                else if (tk == TK_LBRACE) bd++;
                else if (tk == TK_RBRACE) { if (bd == 0) break; bd--; }
                else if (tk == TK_LBRACK) sd++;
                else if (tk == TK_RBRACK) { if (sd == 0) break; sd--; }
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) qd++;
                    else if (tk == TK_COLON) { if (qd == 0) break; qd--; }
                    else if (tk == TK_COMMA || tk == TK_SEMI) break;
                }
                pos++;
            }
            return true;
        } else {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            while (pos < end) {
                uint8_t tk = kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) return false; pd--; }
                else if (tk == TK_LBRACE) bd++;
                else if (tk == TK_RBRACE) { if (bd == 0) return false; bd--; }
                else if (tk == TK_LBRACK) sd++;
                else if (tk == TK_RBRACK) { if (sd == 0) return false; sd--; }
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) qd++;
                    else if (tk == TK_COLON) { if (qd == 0) break; qd--; }
                }
                pos++;
            }
            if (!match_tk(TK_COLON)) return false;
            return eval_const_cond_lean(out, depth + 1);
        }
    }

    __device__ __noinline__ bool skip_dead_stmt_lean(int depth) {
        if (depth > 20 || pos >= end) return false;
        while (kind() == TK_EXTENSION) pos++;
        uint8_t k = kind();
        if (k == TK_SEMI) { pos++; return true; }
        if (k == TK_CASE || k == TK_DEFAULT || (k == TK_IDENT && kind(1) == TK_COLON)) return false;
        if (k == TK_LBRACE) {
            uint32_t s0 = pos;
            pos++;
            int bd = 1;
            while (pos < end && bd > 0) {
                uint8_t tk = kind();
                if (tk == TK_LBRACE) bd++;
                else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_CASE || tk == TK_DEFAULT) return false;
                else if (tk == TK_IDENT && pos + 1u < end && __ldg(kinds + pos + 1u) == TK_COLON) {
                    // Conservative: any `ident:` inside dead block bails (could be a goto label or ternary!)
                    // Wait: ternary `? a : b` has `:` after `a`, NOT a statement label!
                    // Only bail if preceded by `;`, `{`, `}`, `)`, or `:`!
                    uint8_t pk = (pos > s0) ? __ldg(kinds + pos - 1u) : TK_LBRACE;
                    if (pk == TK_SEMI || pk == TK_LBRACE || pk == TK_RBRACE || pk == TK_COLON || pk == TK_ELSE || pk == TK_RPAREN) return false;
                }
                pos++;
            }
            return (bd == 0);
        }
        if (k == TK_IF) {
            pos++;
            if (kind() != TK_LPAREN) return false;
            skip_balanced_parens();
            if (bail || !skip_dead_stmt_lean(depth + 1)) return false;
            if (match_tk(TK_ELSE)) return skip_dead_stmt_lean(depth + 1);
            return true;
        }
        if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
            pos++;
            if (kind() != TK_LPAREN) return false;
            skip_balanced_parens();
            if (bail) return false;
            return skip_dead_stmt_lean(depth + 1);
        }
        if (k == TK_DO) {
            pos++;
            if (!skip_dead_stmt_lean(depth + 1)) return false;
            if (!match_tk(TK_WHILE) || kind() != TK_LPAREN) return false;
            skip_balanced_parens();
            return !bail && match_tk(TK_SEMI);
        }
        int pd = 0, bd = 0, sd = 0;
        while (pos < end) {
            uint8_t tk = kind();
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) { if (pd > 0) pd--; else return false; }
            else if (tk == TK_LBRACE) bd++;
            else if (tk == TK_RBRACE) { if (bd > 0) bd--; else return false; }
            else if (tk == TK_LBRACK) sd++;
            else if (tk == TK_RBRACK) { if (sd > 0) sd--; else return false; }
            else if (pd == 0 && bd == 0 && sd == 0 && tk == TK_SEMI) { pos++; return true; }
            pos++;
        }
        return false;
    }

    __device__ __noinline__ void gen_static_assert() {
        pos++; // consume TK_STATIC_ASSERT
        expect(TK_LPAREN);
        int64_t cv = 0;
        if (bail || !eval_const_cond_lean(cv, 0) || cv == 0) { fail(9u); return; }
        if (match_tk(TK_COMMA)) {
            skip_balanced_expr_to(TK_RPAREN, TK_EOF);
        }
        expect(TK_RPAREN);
        expect(TK_SEMI);
    }

    __device__ __noinline__ void skip_extern_proto() {
        // Accept ONLY pure function prototypes inside blocks (e.g. Linux `compiletime_assert`!)
        bool saw_lp = false;
        int pd = 0;
        while (pos < end) {
            uint8_t tk = kind();
            if (tk == TK_LBRACE || tk == TK_ASSIGN) { fail(6u); return; }
            if (tk == TK_LPAREN) { pd++; saw_lp = true; }
            else if (tk == TK_RPAREN) { if (pd > 0) pd--; else { fail(6u); return; } }
            else if (tk == TK_SEMI && pd == 0) { pos++; if (!saw_lp) fail(6u); return; }
            pos++;
        }
        fail(6u);
    }

    __device__ __noinline__ void skip_empty_asm() {
        pos++; // consume TK_ASM
        while (kind() == TK_VOLATILE || kind() == TK_INLINE) pos++;
        if (kind() == TK_GOTO || kind() != TK_LPAREN) { fail(9u); return; }
        pos++;
        if (kind() != TK_STR || __ldg(lens + pos) != 2u) { fail(9u); return; }
        pos++;
        // Allow optional `: : : "memory" / "cc"` with ZERO outputs and ZERO inputs!
        if (match_tk(TK_COLON)) {
            if (kind() != TK_COLON && kind() != TK_RPAREN) { fail(9u); return; } // has output operand -> bail!
            if (match_tk(TK_COLON)) {
                if (kind() != TK_COLON && kind() != TK_RPAREN) { fail(9u); return; } // has input operand -> bail!
                if (match_tk(TK_COLON)) {
                    while (kind() == TK_STR) {
                        pos++;
                        if (!match_tk(TK_COMMA)) break;
                    }
                }
            }
        }
        expect(TK_RPAREN);
        expect(TK_SEMI);
        if (!bail) {
            a.asm_barrier();
            rt_ops++;
        }
    }

    __device__ __noinline__ LeanVal gen_stmt_expr(int depth) {
        if (bail || depth > 20 || sdep >= LEAN_MAX_SCOPES) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        pos++; // consume '{'
        wb->sbase[sdep++] = nloc;
        LeanVal last_v{{TID_VOID, 0}, false, 0};
        bool block_dead = false;
        while (!bail && pos < end && kind() != TK_RBRACE) {
            while (kind() == TK_EXTENSION) pos++;
            if (kind() == TK_RBRACE) break;
            if (block_dead) {
                uint8_t dk = kind();
                if ((dk == TK_IDENT && kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                    block_dead = false;
                } else {
                    fail(15u);
                    return last_v;
                }
            }
            uint8_t k = kind();
            if (k == TK_SEMI) { pos++; continue; }
            if (k == TK_STATIC_ASSERT) { gen_static_assert(); continue; }
            if (k == TK_EXTERN || (k == TK_ATTRIBUTE && kind(1) == TK_LPAREN)) {
                uint32_t sp = pos;
                if (k == TK_ATTRIBUTE) skip_attrs();
                if (kind() == TK_SEMI) { pos++; continue; }
                if (kind() == TK_EXTERN) { skip_extern_proto(); continue; }
                pos = sp;
            }
            if (is_type_start()) {
                gen_local_decl(depth + 1);
                last_v = {{TID_VOID, 0}, false, 0};
                stmt_term = false;
            } else if (k == TK_IF || k == TK_WHILE || k == TK_DO || k == TK_FOR || k == TK_SWITCH ||
                       k == TK_RETURN || k == TK_GOTO || k == TK_BREAK || k == TK_CONTINUE ||
                       k == TK_LBRACE || k == TK_ASM || k == TK_CASE || k == TK_DEFAULT ||
                       (k == TK_IDENT && kind(1) == TK_COLON)) {
                gen_stmt(depth + 1);
                last_v = {{TID_VOID, 0}, false, 0};
                if (stmt_term) block_dead = true;
            } else {
                last_v = gen_expr(depth + 1);
                expect(TK_SEMI);
                stmt_term = false;
            }
        }
        expect(TK_RBRACE);
        expect(TK_RPAREN);
        pop_locals_lean(wb->sbase[--sdep]);
        last_v.is_lval = false;
        last_v.local_slot = 0;
        last_v.local_idx_p1 = 0;
        return last_v;
    }

    // Parse base type specifiers (WITHOUT consuming trailing `*` when consume_stars == false!)
    __device__ __noinline__ LeanType parse_base_type(bool consume_stars) {
        bool has_s = false, has_u = false, has_c = false, has_sh = false, has_i = false, has_v = false, has_b = false;
        int nlong = 0;
        LeanType ty{TID_I32, 0};
        bool got_explicit = false;
        while (pos < end) {
            uint8_t k = kind();
            if (k == TK_VOLATILE && opt_lvl >= 2u) { fail(6u); return ty; }
            if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_REGISTER || k == TK_INLINE) { pos++; continue; }
            if (k == TK_ATTRIBUTE) { skip_attrs(); continue; }
            if (k == TK_ENUM && !got_explicit) {
                pos++;
                if (kind() != TK_IDENT) { fail(6u); return ty; }
                uint64_t th = __ldg(vals + pos);
                int32_t tsid = tu_find_sym_ro(*env, wave_src, env->tag_hash, th, src + __ldg(offs + pos), __ldg(lens + pos));
                pos++;
                if (kind() == TK_LBRACE) { fail(6u); return ty; }
                ty = (tsid >= 0 && env->syms[tsid].type_id < env->max_types) ? norm_tid(env->syms[tsid].type_id) : LeanType{TID_I32, 0};
                got_explicit = true;
                continue;
            }
            if (k == TK_SIGNED)   { has_s = true; pos++; continue; }
            if (k == TK_UNSIGNED) { has_u = true; pos++; continue; }
            if (k == TK_CHAR_KW)  { has_c = true; pos++; continue; }
            if (k == TK_SHORT)    { has_sh = true; pos++; continue; }
            if (k == TK_INT_KW)   { has_i = true; pos++; continue; }
            if (k == TK_LONG)     { nlong++; pos++; continue; }
            if (k == TK_VOID)     { has_v = true; pos++; continue; }
            if (k == TK_BOOL)     { has_b = true; pos++; continue; }
            if (ext_mode && (k == TK_TYPEOF || k == TK_TYPEOF_UNQUAL) && !got_explicit) {
                pos++;
                ty = parse_typeof_type(0);
                if (bail) return ty;
                got_explicit = true;
                continue;
            }
            if ((k == TK_STRUCT || k == TK_UNION) && !got_explicit) {
                pos++;
                if (kind() != TK_IDENT) { fail(6u); return ty; }
                uint64_t th = __ldg(vals + pos);
                int32_t tsid = tu_find_sym_ro(*env, wave_src, env->tag_hash, th, src + __ldg(offs + pos), __ldg(lens + pos));
                if (tsid < 0 || env->syms[tsid].type_id >= env->max_types) { fail(6u); return ty; }
                uint32_t tid = env->syms[tsid].type_id;
                pos++;
                if (kind() == TK_LBRACE) { fail(6u); return ty; }
                ty = {tid, 0};
                got_explicit = true;
                continue;
            }
            if (k == TK_IDENT && !got_explicit && !has_s && !has_u && !has_c && !has_sh && !has_i && !has_v && !has_b && nlong == 0) {
                uint64_t h = __ldg(vals + pos);
                if (find_local_nh(h) >= 0) break;
                int32_t sid = find_sym_cached(h, src + __ldg(offs + pos), __ldg(lens + pos));
                if (sid >= 0 && env->syms[sid].kind == SYM_TYPEDEF) {
                    ty = norm_tid(env->syms[sid].type_id);
                    got_explicit = true;
                    pos++;
                    continue;
                }
            }
            break;
        }
        if (!got_explicit) {
            if (has_v) ty = {TID_VOID, 0};
            else if (has_b) ty = {TID_BOOL, 0};
            else if (has_c) {
                bool uc = has_u || (!has_s && (env->compile_flags & CF_UNSIGNED_CHAR));
                ty = {uc ? TID_U8 : TID_I8, 0};
            } else if (has_sh) ty = {has_u ? TID_U16 : TID_I16, 0};
            else if (nlong >= 1) ty = {has_u ? TID_U64 : TID_I64, 0};
            else if (has_u || has_s || has_i) ty = {has_u ? TID_U32 : TID_I32, 0};
            else { fail(6u); return ty; }
        }
        if (consume_stars) {
            while (pos < end && kind() == TK_STAR) {
                pos++;
                ty.ptr++;
                while (kind() == TK_CONST || kind() == TK_VOLATILE || kind() == TK_RESTRICT) {
                    if (kind() == TK_VOLATILE && opt_lvl >= 2u) { fail(6u); return ty; }
                    pos++;
                }
            }
            if (ty.ptr > 4u) fail(6u);
        }
        return ty;
    }

    __device__ __forceinline__ int binop_prec(uint8_t op) const {
        switch (op) {
            case TK_LOR:  return 1;
            case TK_LAND: return 2;
            case TK_PIPE: return 3;
            case TK_CARET: return 4;
            case TK_AMP:  return 5;
            case TK_EQ: case TK_NE: return 6;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_SHL: case TK_SHR: return 8;
            case TK_PLUS: case TK_MINUS: return 9;
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            default: return 0;
        }
    }

    __device__ __forceinline__ uint32_t lit_tid(uint64_t val, uint16_t fl) const {
        bool is_u = (fl & TF_UNSIGNED) != 0;
        bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
        if (is_l) return (is_u || val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64;
        if (is_u) return (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
        if (val <= 0x7FFFFFFFULL) return TID_I32;
        if (val <= 0xFFFFFFFFULL && (fl & TF_HEX)) return TID_U32;
        return (val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64;
    }

    __device__ __forceinline__ void lval_to_addr(const LeanVal& v, uint32_t ir_before) {
        if (!is_scalar(v.ty)) return;
        if (v.local_slot != 0) {
            a.pos = ir_before;
            a.lea(RAX, RBP, v.local_slot, type_size(v.ty));
        } else {
            if (!a.try_pop_rax_load(ir_before)) {
                if (!a.overflow && a.pos > ir_before && a.pos <= a.cap) {
                    const IrOp& lo = a.ops[a.pos - 1u];
                    bool is_rax_ld =
                        ((lo.op == IR_MOV_RM64 || lo.op == IR_MOV_RM32 || lo.op == IR_MOVSXD_RM ||
                          lo.op == IR_MOVSX_RM8 || lo.op == IR_MOVZX_RM8 || lo.op == IR_MOVSX_RM16 || lo.op == IR_MOVZX_RM16) &&
                         lo.r1 == RAX && lo.r2 == RAX) ||
                        ((lo.op == IR_MOVSD_XM || lo.op == IR_MOVSS_XM) && lo.r1 == XMM0 && lo.r2 == RAX);
                    if (is_rax_ld && lo.imm != 0ULL && (lo.flags & 0x30u) == 0u) {
                        a.ops[a.pos - 1u] = {IR_ADD_RI64, RAX, 0, 0, 0, lo.imm};
                    } else {
                        fail(7u);
                    }
                } else {
                    fail(7u);
                }
            }
        }
    }

    __device__ LeanVal gen_addr(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        uint32_t ir0 = a.pos;
        LeanVal v = gen_unary(depth + 1);
        if (bail || !v.is_lval) { fail(7u); return v; }
        if (v.local_idx_p1 != 0u) {
            clear_local_const((uint32_t)(v.local_idx_p1 - 1u));
            int32_t slot_end = -wb->locs[v.local_idx_p1 - 1u].rbp_off;
            if (slot_end > escaped_frame_hwm) escaped_frame_hwm = slot_end;
        }
        rt_ops++;
        lval_to_addr(v, ir0);
        return v;
    }

    __device__ __noinline__ LeanVal gen_call_common(uint32_t fn_tid, uint32_t direct_sid, int depth) {
        if (fn_tid >= env->max_types) { fail(11u); return {{TID_I32, 0}, false, 0}; }
        const TypeRec& ft = env->types[fn_tid];
        if (ft.kind != TY_FUNC || ft.members_count > LEAN_MAX_ARGS) { fail(11u); return {{TID_I32, 0}, false, 0}; }
        LeanType rty = norm_tid(ft.base);
        if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID && !is_scalar(rty)) { fail(11u); return {{TID_I32, 0}, false, 0}; }

        int32_t f_before_args = frame_used;
        uint32_t nloc_before_args = nloc;
        int32_t fn_slot = 0;
        if (direct_sid == UINT32_MAX) {
            fn_slot = alloc_stack(8u, 8u);
            a.mov_mr64(RBP, fn_slot, RAX);
        }

        expect(TK_LPAREN);
        int32_t arg_slots[LEAN_MAX_ARGS];
        int nargs = 0;
        while (pos < end && kind() != TK_RPAREN && !bail) {
            if (nargs >= (int)LEAN_MAX_ARGS) { fail(11u); return {{TID_I32, 0}, false, 0}; }
            LeanVal av = gen_assign(depth + 1);
            if (bail || !is_scalar(av.ty)) { fail(11u); return {{TID_I32, 0}, false, 0}; }
            if ((uint32_t)nargs < ft.members_count && ft.members_start + (uint32_t)nargs < env->max_params) {
                LeanType pty = norm_tid(env->params[ft.members_start + (uint32_t)nargs].type_id);
                if (!is_scalar(pty)) { fail(11u); return {{TID_I32, 0}, false, 0}; }
                emit_cast(av.ty, pty);
            } else if (ft.is_variadic && av.ty.ptr == 0u && env->types[av.ty.tid].size < 4u) {
                emit_cast(av.ty, {TID_I32, 0});
            }
            arg_slots[nargs] = alloc_stack(8u, 8u);
            a.mov_mr64(RBP, arg_slots[nargs], RAX);
            nargs++;
            if (!match_tk(TK_COMMA)) break;
        }
        expect(TK_RPAREN);
        if (bail || (!ft.is_variadic && (uint32_t)nargs != ft.members_count) ||
            (ft.is_variadic && (uint32_t)nargs < ft.members_count)) {
            fail(11u);
            return {rty, false, 0};
        }

        static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
        int nstk = (nargs > 6) ? (nargs - 6) : 0;
        int stk_bytes = ((nstk * 8) + 15) & ~15;
        a.mov_rr64(R11, RSP);
        a.sub_ri64(RSP, 16);
        a.and_ri64(RSP, -16);
        a.mov_mr64(RSP, 0, R11);
        if (stk_bytes > 0) {
            a.sub_ri64(RSP, stk_bytes);
            for (int i = 0; i < nstk; i++) {
                a.mov_rm64(RAX, RBP, arg_slots[6 + i]);
                a.mov_mr64(RSP, i * 8, RAX);
            }
        }
        int ngp = (nargs < 6) ? nargs : 6;
        for (int i = 0; i < ngp; i++) a.mov_rm64(GP_REGS[i], RBP, arg_slots[i]);
        if (ft.is_variadic) a.xor_rr32(RAX, RAX);
        if (direct_sid != UINT32_MAX) {
            a.call_sym(direct_sid);
        } else {
            a.mov_rm64(R11, RBP, fn_slot);
            a.call_r64(R11);
        }
        if (stk_bytes > 0) a.add_ri64(RSP, stk_bytes);
        a.mov_rm64(RSP, RSP, 0);
        if (nloc == nloc_before_args) {
            int32_t rewind_to = f_before_args;
            if (opt_lvl >= 2u && !is_kern && escaped_frame_hwm > rewind_to) rewind_to = escaped_frame_hwm;
            if (frame_used > rewind_to) frame_used = rewind_to;
        }
        if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID) {
            const TypeRec& rt = env->types[rty.tid];
            if (rt.size == 1u) { if (rt.is_unsigned || rt.kind == TY_BOOL) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
            else if (rt.size == 2u) { if (rt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
            else if (rt.size == 4u) { if (rt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
        }
        return {rty, false, 0};
    }

    __device__ __noinline__ uint32_t emit_str_rodata() {
        uint32_t p0 = pos;
        uint32_t total = 0u;
        while (pos < end && kind() == TK_STR) {
            if (__ldg(flags + pos) & TF_WIDE) { fail(9u); return 0u; }
            const char* s = src + __ldg(offs + pos);
            uint32_t l = __ldg(lens + pos);
            uint32_t i = 1u, e = (l > 0u) ? (l - 1u) : 0u;
            while (i < e) {
                if (s[i] == '\\') { i++; (void)decode_escape_char(s, i, e); }
                else i++;
                total++;
            }
            pos++;
        }
        uint32_t roff = tu_alloc_rodata(*env, total + 1u, 1u);
        if (roff + total + 1u > env->rodata_cap) { fail(8u); return 0u; }
        uint32_t w = 0u;
        uint32_t p = p0;
        while (p < pos) {
            const char* s = src + __ldg(offs + p);
            uint32_t l = __ldg(lens + p);
            uint32_t i = 1u, e = (l > 0u) ? (l - 1u) : 0u;
            while (i < e) {
                int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                env->rodata[roff + w++] = (uint8_t)ch;
            }
            p++;
        }
        env->rodata[roff + w] = 0u;
        return roff;
    }

    __device__ __forceinline__ bool try_skip_pure_call_args() {
        if (kind() != TK_LPAREN) return false;
        uint32_t q = pos + 1u;
        int pd = 1;
        while (q < end && pd > 0) {
            uint8_t tk = __ldg(kinds + q);
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) { pd--; if (pd == 0) { pos = q + 1u; return true; } }
            else if (tk == TK_INC || tk == TK_DEC || tk == TK_LBRACE ||
                     (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) return false;
            else if (tk == TK_IDENT && q + 1u < end && __ldg(kinds + q + 1u) == TK_LPAREN) return false;
            q++;
        }
        return false;
    }

    __device__ LeanVal gen_primary(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        while (kind() == TK_EXTENSION) pos++;
        uint8_t k = kind();
        if (k == TK_INT) {
            uint64_t v = __ldg(vals + pos);
            uint32_t tid = lit_tid(v, __ldg(flags + pos));
            pos++;
            a.mov_ri64(RAX, v);
            return {{tid, 0}, false, 0};
        }
        if (k == TK_CHAR) {
            uint64_t v = __ldg(vals + pos);
            pos++;
            a.mov_ri64(RAX, v);
            return {{TID_I32, 0}, false, 0};
        }
        if (k == TK_TRUE || k == TK_FALSE) {
            pos++;
            a.mov_ri64(RAX, (k == TK_TRUE) ? 1ULL : 0ULL);
            return {{TID_BOOL, 0}, false, 0};
        }
        if (k == TK_STR) {
            if (no_emit) {
                while (pos < end && kind() == TK_STR) pos++;
                return {{TID_I8, 1}, false, 0, 0, 1u};
            }
            uint32_t roff = emit_str_rodata();
            if (bail) return {{TID_I8, 1}, false, 0};
            rt_ops++;
            a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
            return {{TID_I8, 1}, false, 0, 0, 1u};
        }
        if (k == TK_SIZEOF) {
            pos++;
            uint32_t sz = eval_sizeof_lean(depth + 1);
            if (!bail && sz > 0u) {
                a.mov_ri64(RAX, sz);
                return {{TID_U64, 0}, false, 0};
            }
            fail(9u);
            return {{TID_U64, 0}, false, 0};
        }
        if (ext_mode && k == TK_ALIGNOF) {
            pos++;
            expect(TK_LPAREN);
            if (!bail && is_type_start()) {
                LeanType st = parse_base_type(true);
                if (!bail && match_tk(TK_RPAREN)) {
                    uint32_t al = (st.ptr > 0u) ? 8u : env->types[st.tid].align;
                    if (al > 0u) { a.mov_ri64(RAX, al); return {{TID_U64, 0}, false, 0}; }
                }
            }
            fail(9u);
            return {{TID_U64, 0}, false, 0};
        }
        if (ext_mode && k == TK_BUILTIN_TYPES_COMPAT) {
            pos++;
            expect(TK_LPAREN);
            uint32_t a1s = pos;
            LeanType t1 = parse_base_type(true);
            uint32_t a1e = pos;
            expect(TK_COMMA);
            uint32_t a2s = pos;
            LeanType t2 = parse_base_type(true);
            uint32_t a2e = pos;
            expect(TK_RPAREN);
            if (bail) return {{TID_I32, 0}, false, 0};
            if (t1.ptr > 0u || t2.ptr > 0u) {
                for (uint32_t q = a1s; q < a1e; q++) { uint8_t qk = __ldg(kinds + q); if (qk == TK_CONST || qk == TK_VOLATILE) { fail(9u); return {{TID_I32, 0}, false, 0}; } }
                for (uint32_t q = a2s; q < a2e; q++) { uint8_t qk = __ldg(kinds + q); if (qk == TK_CONST || qk == TK_VOLATILE) { fail(9u); return {{TID_I32, 0}, false, 0}; } }
            }
            uint64_t eq = (t1.ptr == t2.ptr && ty_c99_types_compatible(*env, t1.tid, t2.tid)) ? 1ULL : 0ULL;
            a.mov_ri64(RAX, eq);
            return {{TID_I32, 0}, false, 0};
        }
        if (ext_mode && k == TK_BUILTIN_CONSTANT_P) {
            pos++;
            int64_t cp = 0;
            if (!eval_builtin_const_p_lean(depth + 1, cp)) { fail(9u); return {{TID_I32, 0}, false, 0}; }
            a.mov_ri64(RAX, (uint64_t)cp);
            return {{TID_I32, 0}, false, 0};
        }
        if (ext_mode && k == TK_BUILTIN_CHOOSE_EXPR) {
            pos++;
            expect(TK_LPAREN);
            int64_t cc = 0;
            if (bail || !eval_const_cond_lean(cc, depth + 1) || !match_tk(TK_COMMA)) { fail(9u); return {{TID_I32, 0}, false, 0}; }
            if (cc != 0) {
                LeanVal v = gen_assign(depth + 1);
                expect(TK_COMMA);
                skip_balanced_expr_to(TK_RPAREN, TK_EOF);
                expect(TK_RPAREN);
                return v;
            } else {
                skip_balanced_expr_to(TK_COMMA, TK_RPAREN);
                expect(TK_COMMA);
                LeanVal v = gen_assign(depth + 1);
                expect(TK_RPAREN);
                return v;
            }
        }
        if (ext_mode && k == TK_BUILTIN_PREFETCH) {
            pos++;
            expect(TK_LPAREN);
            if (!bail && kind() != TK_RPAREN) {
                gen_assign(depth + 1);
                while (!bail && match_tk(TK_COMMA)) {
                    skip_balanced_expr_to(TK_COMMA, TK_RPAREN);
                }
            }
            expect(TK_RPAREN);
            return {{TID_VOID, 0}, false, 0};
        }
        if (ext_mode && k == TK_GENERIC) {
            return gen_generic_expr(depth + 1, false);
        }
        if (k == TK_BUILTIN_OFFSETOF) {
            pos++;
            expect(TK_LPAREN);
            if (!bail && is_type_start()) {
                LeanType st = parse_base_type(true);
                if (!bail && st.ptr == 0u && st.tid < env->max_types && ty_is_agg(env->types[st.tid]) &&
                    match_tk(TK_COMMA) && kind() == TK_IDENT) {
                    uint32_t cur_tid = st.tid;
                    uint32_t tot_off = 0u;
                    bool ok_off = true;
                    while (true) {
                        if (kind() != TK_IDENT || cur_tid >= env->max_types || !ty_is_agg(env->types[cur_tid])) {
                            ok_off = false; break;
                        }
                        uint32_t ftid = 0u, foff = 0u;
                        if (!find_field_cached(cur_tid, __ldg(vals + pos), src + __ldg(offs + pos), __ldg(lens + pos), ftid, foff)) {
                            ok_off = false; break;
                        }
                        pos++;
                        tot_off += foff;
                        cur_tid = ftid;
                        if (match_tk(TK_DOT)) continue;
                        break;
                    }
                    if (ok_off && match_tk(TK_RPAREN)) {
                        a.mov_ri64(RAX, tot_off);
                        return {{TID_U64, 0}, false, 0};
                    }
                }
            }
            fail(9u);
            return {{TID_U64, 0}, false, 0};
        }
        if (k == TK_BUILTIN_EXPECT) {
            pos++;
            expect(TK_LPAREN);
            if (bail) return {{TID_I64, 0}, false, 0};
            LeanVal v = gen_assign(depth + 1);
            if (bail) return v;
            expect(TK_COMMA);
            int pd = 0;
            while (pos < end) {
                uint8_t tk = kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                pos++;
            }
            expect(TK_RPAREN);
            if (v.ty.ptr == 0u && !is_scalar(v.ty)) { fail(9u); return v; }
            emit_cast(v.ty, {TID_I64, 0});
            return {{TID_I64, 0}, false, 0};
        }
        if (k == TK_BUILTIN_UNREACHABLE || k == TK_BUILTIN_TRAP) {
            pos++;
            expect(TK_LPAREN);
            expect(TK_RPAREN);
            a.ud2();
            return {{TID_VOID, 0}, false, 0};
        }
        if (k == TK_LPAREN) {
            pos++;
            if (kind() == TK_LBRACE) {
                if (ext_mode) return gen_stmt_expr(depth + 1);
                fail(17u); return {{TID_I32, 0}, false, 0};
            }
            LeanVal v = gen_expr(depth + 1);
            expect(TK_RPAREN);
            return v;
        }
        if (k == TK_IDENT) {
            uint64_t nh = __ldg(vals + pos);
            uint32_t no = __ldg(offs + pos);
            uint32_t nl = __ldg(lens + pos);
            pos++;
            constexpr uint64_t H_FUNC = fnv1a_cstr("__func__");
            constexpr uint64_t H_FN   = fnv1a_cstr("__FUNCTION__");
            constexpr uint64_t H_PFN  = fnv1a_cstr("__PRETTY_FUNCTION__");
            if ((nh == H_FUNC && nl == 8u) || (nh == H_FN && nl == 12u) || (nh == H_PFN && nl == 19u)) {
                if (no_emit) return {{TID_I8, 1}, false, 0, 0, 1u};
                const SymRec& fs = env->syms[func_sym_id];
                const char* fnm_p = tu_str_ptr(*env, wave_src, fs.name_off);
                uint32_t roff = tu_alloc_rodata(*env, fs.name_len + 1u, 1u);
                if (roff + fs.name_len + 1u > env->rodata_cap) { fail(8u); return {{TID_I8, 1}, false, 0}; }
                for (uint32_t i = 0; i < fs.name_len; i++) env->rodata[roff + i] = (uint8_t)fnm_p[i];
                env->rodata[roff + fs.name_len] = 0u;
                rt_ops++;
                a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                return {{TID_I8, 1}, false, 0, 0, 1u};
            }
            if (kind() == TK_LPAREN &&
                ((nl == 6u && nh == fnv1a_cstr("alloca")) ||
                 (nl > 10u && src[no] == '_' && src[no + 1] == '_' && src[no + 2] == 'b' && src[no + 3] == 'u'))) {
                fail(10u);
                return {{TID_I32, 0}, false, 0};
            }
            int32_t li = find_local_nh(nh);
            if (li >= 0) {
                const LeanLocal& lv = wb->locs[li];
                if (lv.is_arr) {
                    rt_ops++;
                    a.lea(RAX, RBP, lv.rbp_off, lv.alloc_sz);
                    LeanType dt = lv.ty;
                    dt.ptr++;
                    return {dt, false, 0, 0, 1u};
                }
                if (!is_scalar(lv.ty)) {
                    rt_ops++;
                    a.lea(RAX, RBP, lv.rbp_off, lv.alloc_sz);
                    return {lv.ty, true, 0};
                }
                if (!is_local_const((uint32_t)li)) rt_ops++;
                else saw_const_local = true;
                emit_load(lv.ty, RBP, lv.rbp_off);
                return {lv.ty, true, lv.rbp_off, (uint16_t)(li + 1)};
            }
            int32_t sid = find_sym_cached(nh, src + no, nl);
            if (sid < 0) { fail(10u); return {{TID_I32, 0}, false, 0}; }
            const SymRec& sr = env->syms[sid];
            if (sr.kind == SYM_ENUMVAL) {
                a.mov_ri64(RAX, (uint64_t)sr.val);
                return {{TID_I32, 0}, false, 0};
            }
            if (sr.kind == SYM_VAR) {
                rt_ops++;
                if (sr.type_id >= env->max_types) { fail(10u); return {{TID_I32, 0}, false, 0}; }
                const TypeRec& vt = env->types[sr.type_id];
                if (vt.addr_space != 0) { fail(10u); return {{TID_I32, 0}, false, 0}; }
                emit_sym_addr(RAX, (uint32_t)sid);
                if (vt.kind == TY_ARRAY) {
                    LeanType et = norm_tid(vt.base);
                    et.ptr++;
                    return {et, false, 0, 0, 1u};
                }
                LeanType lt = norm_tid(sr.type_id);
                if (!is_scalar(lt)) return {lt, true, 0};
                emit_load(lt, RAX, 0);
                return {lt, true, 0};
            }
            if (sr.kind == SYM_FUNC) {
                if (sr.is_inline_asm == 3 && kind() == TK_LPAREN) {
                    if (try_skip_pure_call_args()) return {{TID_VOID, 0}, false, 0};
                    fail(10u); return {{TID_VOID, 0}, false, 0};
                }
                if (sr.is_inline_asm == 2 && kind() == TK_LPAREN) {
                    if (try_skip_pure_call_args()) {
                        uint64_t cv = ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start;
                        a.mov_ri64(RAX, cv);
                        uint32_t rtid = (sr.type_id < env->max_types) ? env->types[sr.type_id].base : TID_I32;
                        return {norm_tid(rtid), false, 0};
                    }
                    fail(10u); return {{TID_I32, 0}, false, 0};
                }
                if (sr.is_inline_asm != 0) { fail(18u); return {{TID_I32, 0}, false, 0}; }
                if (kind() == TK_LPAREN) {
                    rt_ops++;
                    return gen_call_common(sr.type_id, (uint32_t)sid, depth + 1);
                }
                rt_ops++;
                emit_sym_addr(RAX, (uint32_t)sid);
                return {{sr.type_id < env->max_types ? sr.type_id : TID_VOID, 1}, false, 0};
            }
            fail(10u);
            return {{TID_I32, 0}, false, 0};
        }
        fail(9u);
        return {{TID_I32, 0}, false, 0};
    }

    __device__ LeanVal gen_postfix(int depth) {
        uint32_t ir0 = a.pos;
        LeanVal v = gen_primary(depth);
        while (!bail && pos < end) {
            uint8_t k = kind();
            if (k == TK_LBRACK) {
                if (v.ty.ptr == 0u) { fail(12u); return v; }
                uint32_t esz = elem_size(v.ty);
                if (bail) return v;
                pos++;
                a.push(RAX);
                LeanVal iv = gen_expr(depth + 1);
                expect(TK_RBRACK);
                if (bail || !is_int(iv.ty)) { fail(12u); return v; }
                if (!is_unsigned(iv.ty) && type_size(iv.ty) < 8u) a.movsxd_rr(RAX, RAX);
                if (esz == 8u) a.shl_i64(RAX, 3);
                else if (esz == 4u) a.shl_i64(RAX, 2);
                else if (esz == 2u) a.shl_i64(RAX, 1);
                else if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.pop(RCX);
                a.add_rr64(RAX, RCX);
                LeanType et = {v.ty.tid, (uint8_t)(v.ty.ptr - 1u)};
                if (et.ptr == 0u && env->types[et.tid].kind == TY_ARRAY) {
                    et = norm_tid(env->types[et.tid].base);
                    et.ptr++;
                    v = {et, false, 0};
                } else if (is_scalar(et)) {
                    ir0 = a.pos;
                    emit_load(et, RAX, 0);
                    v = {et, true, 0};
                } else {
                    v = {et, true, 0};
                }
                continue;
            }
            if (k == TK_ARROW || k == TK_DOT) {
                bool is_arr = (k == TK_ARROW);
                pos++;
                if (kind() != TK_IDENT) { fail(12u); return v; }
                uint32_t stid = UINT32_MAX;
                if (is_arr) {
                    if (v.ty.ptr != 1u) { fail(12u); return v; }
                    stid = v.ty.tid;
                } else {
                    if (v.ty.ptr != 0u || !v.is_lval) { fail(12u); return v; }
                    stid = v.ty.tid;
                }
                if (stid >= env->max_types || !ty_is_agg(env->types[stid])) { fail(12u); return v; }
                uint32_t ftid = 0u, off = 0u;
                if (!find_field_cached(stid, __ldg(vals + pos), src + __ldg(offs + pos), __ldg(lens + pos), ftid, off)) {
                    fail(12u); return v;
                }
                pos++;
                const TypeRec& ft = env->types[ftid];
                if (ft.addr_space != 0) { fail(12u); return v; }
                if (ft.kind == TY_ARRAY) {
                    if (off != 0u) a.add_ri64(RAX, (int32_t)off);
                    LeanType et = norm_tid(ft.base);
                    et.ptr++;
                    v = {et, false, 0, 0, 1u};
                } else {
                    LeanType flt = norm_tid(ftid);
                    if (is_scalar(flt)) {
                        ir0 = a.pos;
                        if (off <= 0x7FFFFFFFu) {
                            emit_load(flt, RAX, (int32_t)off);
                            const TypeRec& st_tr = env->types[stid];
                            uint32_t fl_sz = type_size(flt);
                            if (is_arr && st_tr.kind == TY_STRUCT && st_tr.size > 0u && st_tr.size <= 64u &&
                                fl_sz > 0u && off + fl_sz <= st_tr.size &&
                                !a.overflow && a.pos > 0u && a.pos <= a.cap) {
                                a.ops[a.pos - 1u].aux = st_tr.size;
                            }
                        } else {
                            if (off != 0u) a.add_ri64(RAX, (int32_t)off);
                            emit_load(flt, RAX, 0);
                        }
                        v = {flt, true, 0};
                    } else {
                        if (off != 0u) a.add_ri64(RAX, (int32_t)off);
                        v = {flt, true, 0};
                    }
                }
                continue;
            }
            if (k == TK_INC || k == TK_DEC) {
                if (!v.is_lval || !is_scalar(v.ty)) { fail(12u); return v; }
                pos++;
                if (v.local_idx_p1 != 0u) clear_local_const((uint32_t)(v.local_idx_p1 - 1u));
                rt_ops++;
                int32_t step = (v.ty.ptr > 0u) ? (int32_t)elem_size(v.ty) : 1;
                if (v.local_slot != 0) {
                    a.mov_rr64(RDX, RAX);
                    if (k == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
                    emit_store(v.ty, RBP, v.local_slot);
                    a.mov_rr64(RAX, RDX);
                } else {
                    lval_to_addr(v, ir0);
                    if (bail) return v;
                    a.mov_rr64(RCX, RAX);
                    emit_load(v.ty, RCX, 0);
                    a.mov_rr64(RDX, RAX);
                    if (k == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
                    emit_store(v.ty, RCX, 0);
                    a.mov_rr64(RAX, RDX);
                }
                v = {v.ty, false, 0};
                continue;
            }
            if (k == TK_LPAREN) {
                if (v.ty.ptr == 1u && v.ty.tid < env->max_types && env->types[v.ty.tid].kind == TY_FUNC) {
                    rt_ops++;
                    v = gen_call_common(v.ty.tid, UINT32_MAX, depth + 1);
                    ir0 = a.pos;
                    continue;
                }
                fail(11u);
                return v;
            }
            break;
        }
        return v;
    }

    __device__ LeanVal gen_unary(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        while (kind() == TK_EXTENSION) pos++;
        uint8_t k = kind();
        if (k == TK_LPAREN) {
            uint32_t save_p = pos;
            pos++;
            if (is_type_start()) {
                LeanType ct = parse_base_type(true);
                if (!bail && kind() == TK_RPAREN && (is_scalar(ct) || (ct.ptr == 0u && env->types[ct.tid].kind == TY_VOID))) {
                    pos++;
                    if (kind() == TK_LBRACE) { fail(9u); return {{TID_I32, 0}, false, 0}; }
                    LeanVal v = gen_unary(depth + 1);
                    if (bail) return v;
                    if (!is_scalar(v.ty) && !(ct.ptr == 0u && env->types[ct.tid].kind == TY_VOID)) { fail(9u); return v; }
                    emit_cast(v.ty, ct);
                    return {ct, false, 0};
                }
                bail = false;
                bail_reason = 0u;
            }
            pos = save_p;
        }
        if (k == TK_MINUS || k == TK_PLUS || k == TK_TILDE || k == TK_BANG) {
            pos++;
            uint32_t u_rt0 = rt_ops, u_ir0 = a.pos;
            LeanVal v = gen_unary(depth + 1);
            if (bail || !is_scalar(v.ty)) { fail(13u); return v; }
            if (ext_mode && rt_ops == u_rt0) {
                int64_t uv = 0;
                if (a.try_get_single_imm(u_ir0, uv)) {
                    a.pos = u_ir0;
                    if (k == TK_BANG) {
                        a.mov_ri64(RAX, (uv == 0) ? 1ULL : 0ULL);
                        return {{TID_I32, 0}, false, 0};
                    }
                    if (v.ty.ptr == 0u) {
                        LeanType pt = int_promote(v.ty);
                        int64_t res = (k == TK_MINUS) ? -uv : (k == TK_TILDE) ? ~uv : uv;
                        if (type_size(pt) == 4u) res = is_unsigned(pt) ? (int64_t)(uint32_t)res : (int64_t)(int32_t)res;
                        a.mov_ri64(RAX, (uint64_t)res);
                        return {pt, false, 0};
                    }
                }
            }
            if (k == TK_BANG) {
                if (v.ty.ptr == 0u && type_size(v.ty) <= 4u) a.test_rr32(RAX, RAX);
                else a.test_rr64(RAX, RAX);
                a.setcc(CC_E, RAX);
                return {{TID_I32, 0}, false, 0};
            }
            if (v.ty.ptr > 0u) { fail(13u); return v; }
            LeanType pt = int_promote(v.ty);
            emit_cast(v.ty, pt);
            bool is64 = (type_size(pt) == 8u);
            bool isu  = is_unsigned(pt);
            if (k == TK_MINUS) {
                if (is64) a.neg64(RAX);
                else { a.neg32(RAX); if (!isu) a.movsxd_rr(RAX, RAX); }
            } else if (k == TK_TILDE) {
                if (is64) a.not64(RAX);
                else { a.not32(RAX); if (!isu) a.movsxd_rr(RAX, RAX); }
            }
            return {pt, false, 0};
        }
        if (k == TK_STAR) {
            pos++;
            LeanVal v = gen_unary(depth + 1);
            if (bail || v.ty.ptr == 0u) { fail(13u); return v; }
            LeanType dt = {v.ty.tid, (uint8_t)(v.ty.ptr - 1u)};
            if (dt.ptr == 0u && env->types[dt.tid].kind == TY_ARRAY) {
                dt = norm_tid(env->types[dt.tid].base);
                dt.ptr++;
                return {dt, false, 0};
            }
            if (is_scalar(dt)) emit_load(dt, RAX, 0);
            return {dt, true, 0};
        }
        if (k == TK_AMP) {
            pos++;
            LeanVal v = gen_addr(depth + 1);
            if (bail) return v;
            LeanType pt = {v.ty.tid, (uint8_t)(v.ty.ptr + 1u)};
            return {pt, false, 0};
        }
        if (k == TK_INC || k == TK_DEC) {
            pos++;
            LeanVal v = gen_addr(depth + 1);
            if (bail || !is_scalar(v.ty)) { fail(13u); return v; }
            a.mov_rr64(RCX, RAX);
            emit_load(v.ty, RCX, 0);
            int32_t step = (v.ty.ptr > 0u) ? (int32_t)elem_size(v.ty) : 1;
            if (k == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
            if (v.ty.ptr == 0u) {
                const TypeRec& dt = env->types[v.ty.tid];
                if (dt.kind == TY_BOOL) { a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); }
                else if (dt.size == 1u) { if (dt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                else if (dt.size == 2u) { if (dt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                else if (dt.size == 4u) { if (dt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
            }
            emit_store(v.ty, RCX, 0);
            return {v.ty, false, 0};
        }
        return gen_postfix(depth);
    }

    __device__ __noinline__ LeanType emit_binop(uint8_t op, LeanType lt, LeanType rt) {
        if (lt.ptr > 0u || rt.ptr > 0u) {
            if (op >= TK_LT && op <= TK_NE) {
                a.cmp_rr64(RCX, RAX);
                uint8_t cc = (op == TK_EQ) ? CC_E : (op == TK_NE) ? CC_NE :
                             (op == TK_LT) ? CC_B : (op == TK_LE) ? CC_BE :
                             (op == TK_GT) ? CC_A : CC_AE;
                a.setcc(cc, RAX);
                return {TID_I32, 0};
            }
            if (lt.ptr > 0u && rt.ptr == 0u && (op == TK_PLUS || op == TK_MINUS)) {
                if (!is_int(rt)) { fail(14u); return {TID_I32, 0}; }
                uint32_t esz = elem_size(lt);
                if (!is_unsigned(rt) && type_size(rt) < 8u) a.movsxd_rr(RAX, RAX);
                if (esz == 8u) a.shl_i64(RAX, 3);
                else if (esz == 4u) a.shl_i64(RAX, 2);
                else if (esz == 2u) a.shl_i64(RAX, 1);
                else if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                if (op == TK_PLUS) a.add_rr64(RAX, RCX);
                else { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                return lt;
            }
            if (lt.ptr == 0u && rt.ptr > 0u && op == TK_PLUS) {
                if (!is_int(lt)) { fail(14u); return {TID_I32, 0}; }
                uint32_t esz = elem_size(rt);
                if (!is_unsigned(lt) && type_size(lt) < 8u) a.movsxd_rr(RCX, RCX);
                if (esz == 8u) a.shl_i64(RCX, 3);
                else if (esz == 4u) a.shl_i64(RCX, 2);
                else if (esz == 2u) a.shl_i64(RCX, 1);
                else if (esz > 1u) a.imul_rri64(RCX, RCX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return rt;
            }
            if (lt.ptr > 0u && rt.ptr > 0u && op == TK_MINUS) {
                if (lt.ptr != rt.ptr || !ty_c99_types_compatible(*env, lt.tid, rt.tid)) { fail(14u); return {TID_I64, 0}; }
                uint32_t esz = elem_size(lt);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                if (esz > 1u) { a.mov_ri64(RCX, esz); a.cqo(); a.idiv64(RCX); }
                return {TID_I64, 0};
            }
            fail(14u);
            return {TID_I32, 0};
        }
        if (!is_int(lt) || !is_int(rt)) { fail(14u); return {TID_I32, 0}; }
        if (op == TK_SHL || op == TK_SHR) {
            LeanType pt = int_promote(lt);
            a.mov_rr64(RDX, RAX);
            a.mov_rr64(RAX, RCX);
            emit_cast(lt, pt);
            a.mov_rr64(RCX, RDX);
            bool is64 = (type_size(pt) == 8u);
            bool isu  = is_unsigned(pt);
            if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
            else {
                if (is64) { if (isu) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                else { if (isu) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
            }
            if (!is64 && !isu) a.movsxd_rr(RAX, RAX);
            return pt;
        }
        LeanType ct = usual_arith(lt, rt);
        bool is64 = (type_size(ct) == 8u);
        bool isu  = is_unsigned(ct);
        if (is64) {
            if (type_size(lt) < 8u) { if (is_unsigned(lt)) a.mov_rr32(RCX, RCX); else a.movsxd_rr(RCX, RCX); }
            if (type_size(rt) < 8u) { if (is_unsigned(rt)) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
        }
        if (op == TK_PLUS) {
            if (is64) a.add_rr64(RAX, RCX); else { a.add_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_MINUS) {
            if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
            else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_STAR) {
            if (is64) a.imul_rr64(RAX, RCX); else { a.imul_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_SLASH || op == TK_PERCENT) {
            a.mov_rr64(R8, RAX);
            a.mov_rr64(RAX, RCX);
            if (is64) {
                if (isu) { a.xor_rr32(RDX, RDX); a.div64(R8); }
                else { a.cqo(); a.idiv64(R8); }
            } else {
                if (isu) { a.xor_rr32(RDX, RDX); a.div32(R8); }
                else { a.cdq(); a.idiv32(R8); }
            }
            if (op == TK_PERCENT) a.mov_rr64(RAX, RDX);
            if (!is64 && !isu) a.movsxd_rr(RAX, RAX);
            return ct;
        }
        if (op == TK_AMP) {
            if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_CARET) {
            if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_PIPE) {
            if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
        uint8_t cc = (op == TK_EQ) ? CC_E : (op == TK_NE) ? CC_NE :
                     (op == TK_LT) ? (isu ? CC_B : CC_L) :
                     (op == TK_LE) ? (isu ? CC_BE : CC_LE) :
                     (op == TK_GT) ? (isu ? CC_A : CC_G) : (isu ? CC_AE : CC_GE);
        a.setcc(cc, RAX);
        return {TID_I32, 0};
    }

    __device__ __noinline__ void skip_cond_rhs(int stop_prec) {
        int pd = 0, bd = 0, sd = 0;
        while (pos < end) {
            uint8_t tk = kind();
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
            else if (tk == TK_LBRACE) bd++;
            else if (tk == TK_RBRACE) { if (bd == 0) break; bd--; }
            else if (tk == TK_LBRACK) sd++;
            else if (tk == TK_RBRACK) { if (sd == 0) break; sd--; }
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_COMMA || tk == TK_SEMI || tk == TK_COLON || tk == TK_QUEST ||
                    (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) break;
                int p = binop_prec(tk);
                if (p > 0 && p < stop_prec) break;
            }
            pos++;
        }
    }

    __device__ LeanVal gen_binop(int min_prec, int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        uint32_t rt0 = rt_ops;
        uint32_t ir_l0 = a.pos;
        LeanVal lhs = gen_unary(depth);
        bool lhs_is_const_zero = false;
        if (is_kern && rt_ops == rt0) {
            int64_t lv = 1;
            if ((a.try_get_single_imm(ir_l0, lv) && lv == 0) ||
                (lhs.local_idx_p1 != 0u && wb->locs[lhs.local_idx_p1 - 1u].is_const_zero)) {
                lhs_is_const_zero = true;
            }
        }
        while (!bail && pos < end) {
            uint8_t op = kind();
            int prec = binop_prec(op);
            if (prec == 0 || prec < min_prec) break;
            if (op == TK_LAND || op == TK_LOR) {
                bool is_and = (op == TK_LAND);
                if (!is_scalar(lhs.ty)) { fail(15u); return lhs; }
                if (rt_ops == rt0) {
                    int64_t lv = 0;
                    if (ext_mode && a.try_get_single_imm(ir_l0, lv)) {
                        pos++;
                        a.pos = ir_l0;
                        if ((is_and && lv == 0) || (!is_and && lv != 0)) {
                            skip_cond_rhs(prec + 1);
                            a.mov_ri32(RAX, is_and ? 0u : 1u);
                        } else {
                            uint32_t rt_r0 = rt_ops;
                            uint32_t ir_r0 = a.pos;
                            LeanVal rhs = gen_binop(prec + 1, depth + 1);
                            if (bail || !is_scalar(rhs.ty)) { fail(15u); return lhs; }
                            int64_t rv = 0;
                            if (rt_ops == rt_r0 && a.try_get_single_imm(ir_r0, rv)) {
                                a.pos = ir_r0;
                                a.mov_ri32(RAX, (rv != 0) ? 1u : 0u);
                            } else {
                                if (rhs.ty.ptr == 0u && type_size(rhs.ty) <= 4u) a.test_rr32(RAX, RAX);
                                else a.test_rr64(RAX, RAX);
                                a.setcc(CC_NE, RAX);
                            }
                        }
                        lhs = {{TID_I32, 0}, false, 0};
                        lhs_is_const_zero = false;
                        continue;
                    }
                    fail(15u); return lhs;
                }
                pos++;
                uint32_t j_sc = emit_branch_cond(lhs.ty, is_and);
                uint32_t rt_r0 = rt_ops;
                uint32_t ir_r0 = a.pos;
                LeanVal rhs = gen_binop(prec + 1, depth + 1);
                if (bail || !is_scalar(rhs.ty)) { fail(15u); return lhs; }
                if (rt_ops == rt_r0) {
                    int64_t rv = 0;
                    if (ext_mode && a.try_get_single_imm(ir_r0, rv) &&
                        ((is_and && rv != 0) || (!is_and && rv == 0))) {
                        a.pos = ir_r0;
                        a.mov_ri32(RAX, is_and ? 1u : 0u);
                        uint32_t j_end = a.jmp_rel32();
                        a.patch_branch(j_sc, a.pos);
                        a.mov_ri32(RAX, is_and ? 0u : 1u);
                        a.patch_branch(j_end, a.pos);
                        lhs = {{TID_I32, 0}, false, 0};
                        lhs_is_const_zero = false;
                        continue;
                    }
                    fail(15u); return lhs;
                }
                uint32_t j_sc2 = emit_branch_cond(rhs.ty, is_and);
                a.mov_ri32(RAX, is_and ? 1u : 0u);
                uint32_t j_end = a.jmp_rel32();
                a.patch_branch(j_sc, a.pos);
                a.patch_branch(j_sc2, a.pos);
                a.mov_ri32(RAX, is_and ? 0u : 1u);
                a.patch_branch(j_end, a.pos);
                lhs = {{TID_I32, 0}, false, 0};
                lhs_is_const_zero = false;
                continue;
            }
            if (is_kern && op == TK_AMP && lhs_is_const_zero) { fail(15u); return lhs; }
            pos++;
            a.push(RAX);
            uint32_t rt_r0 = rt_ops;
            uint32_t ir_r0 = a.pos;
            LeanVal rhs = gen_binop(prec + 1, depth + 1);
            if (bail) return lhs;
            if (opt_lvl >= 2u && (op == TK_SLASH || op == TK_PERCENT) && rt_ops == rt_r0) {
                int64_t rv_div = 0;
                if (a.try_get_single_imm(ir_r0, rv_div) && rv_div != 0) {
                    fail(14u); return lhs;
                }
            }
            if (is_kern && op == TK_AMP && rt_ops == rt_r0) {
                int64_t rv = 1;
                if ((a.try_get_single_imm(ir_r0, rv) && rv == 0) ||
                    (rhs.local_idx_p1 != 0u && wb->locs[rhs.local_idx_p1 - 1u].is_const_zero)) {
                    fail(15u); return lhs;
                }
            }
            a.pop(RCX);
            LeanType rty = emit_binop(op, lhs.ty, rhs.ty);
            lhs = {rty, false, 0};
            lhs_is_const_zero = false;
        }
        return lhs;
    }

    __device__ LeanVal gen_cond(int depth) {
        uint32_t rt0 = rt_ops;
        LeanVal c = gen_binop(1, depth);
        if (bail || kind() != TK_QUEST) return c;
        if (!is_scalar(c.ty)) { fail(15u); return c; }
        if (rt_ops == rt0) {
            fail(15u); return c;
        }
        pos++;
        if (kind() == TK_COLON) { fail(15u); return c; }
        uint32_t jf = emit_branch_cond(c.ty, true);
        uint64_t pre_c_lo = const_lo;
        uint64_t pre_c_hi = const_hi;
        LeanVal tv = gen_expr(depth + 1);
        expect(TK_COLON);
        uint32_t je = a.jmp_rel32();
        a.patch_branch(jf, a.pos);
        uint64_t t_c_lo = const_lo;
        uint64_t t_c_hi = const_hi;
        const_lo = pre_c_lo;
        const_hi = pre_c_hi;
        LeanVal fv = gen_cond(depth + 1);
        const_lo &= t_c_lo;
        const_hi &= t_c_hi;
        if (bail) return tv;
        LeanType rty = (tv.ty.ptr > 0u) ? tv.ty : (fv.ty.ptr > 0u) ? fv.ty :
                       (env->types[tv.ty.tid].kind == TY_VOID || env->types[fv.ty.tid].kind == TY_VOID) ? LeanType{TID_VOID, 0} :
                       usual_arith(tv.ty, fv.ty);
        if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID) emit_cast(fv.ty, rty);
        if (tv.ty.ptr != rty.ptr || tv.ty.tid != rty.tid) {
            uint32_t jskip = a.jmp_rel32();
            a.patch_branch(je, a.pos);
            if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID) emit_cast(tv.ty, rty);
            a.patch_branch(jskip, a.pos);
        } else {
            a.patch_branch(je, a.pos);
        }
        return {rty, false, 0};
    }

    __device__ LeanVal gen_assign(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        uint32_t ir0 = a.pos;
        LeanVal lhs = gen_cond(depth);
        if (bail) return lhs;
        uint8_t op = kind();
        if (op < TK_ASSIGN || op > TK_OR_ASSIGN) return lhs;
        if (!lhs.is_lval || !is_scalar(lhs.ty)) { fail(7u); return lhs; }
        pos++;
        if (lhs.local_slot != 0 && op == TK_ASSIGN) {
            a.pos = ir0;
            uint32_t rhs_rt0 = rt_ops;
            uint32_t rhs_ir0 = a.pos;
            LeanVal rhs = gen_assign(depth + 1);
            if (bail || !is_scalar(rhs.ty)) { fail(7u); return lhs; }
            if (lhs.local_idx_p1 != 0u) {
                uint32_t lidx = (uint32_t)(lhs.local_idx_p1 - 1u);
                if (rt_ops == rhs_rt0) {
                    int64_t cv = 1;
                    bool is_z = (a.try_get_single_imm(rhs_ir0, cv) && cv == 0) ||
                                (rhs.local_idx_p1 != 0u && wb->locs[rhs.local_idx_p1 - 1u].is_const_zero);
                    set_local_const(lidx, is_z);
                } else {
                    clear_local_const(lidx);
                }
            }
            emit_cast(rhs.ty, lhs.ty);
            emit_store(lhs.ty, RBP, lhs.local_slot);
            return {lhs.ty, false, 0};
        }
        if (lhs.local_idx_p1 != 0u) clear_local_const((uint32_t)(lhs.local_idx_p1 - 1u));
        rt_ops++;
        lval_to_addr(lhs, ir0);
        if (bail) return lhs;
        a.push(RAX);
        uint32_t rhs_rt0 = rt_ops, rhs_ir0 = a.pos;
        LeanVal rhs = gen_assign(depth + 1);
        if (bail || !is_scalar(rhs.ty)) { fail(7u); return lhs; }
        if (opt_lvl >= 2u && (op == TK_DIV_ASSIGN || op == TK_MOD_ASSIGN) && rt_ops == rhs_rt0) {
            int64_t rv_div = 0;
            if (a.try_get_single_imm(rhs_ir0, rv_div) && rv_div != 0) { fail(14u); return lhs; }
        }
        if (op == TK_ASSIGN) {
            emit_cast(rhs.ty, lhs.ty);
            a.pop(RCX);
            emit_store(lhs.ty, RCX, 0);
        } else {
            uint8_t bop = (op == TK_ADD_ASSIGN) ? TK_PLUS : (op == TK_SUB_ASSIGN) ? TK_MINUS :
                          (op == TK_MUL_ASSIGN) ? TK_STAR : (op == TK_DIV_ASSIGN) ? TK_SLASH :
                          (op == TK_MOD_ASSIGN) ? TK_PERCENT : (op == TK_SHL_ASSIGN) ? TK_SHL :
                          (op == TK_SHR_ASSIGN) ? TK_SHR : (op == TK_AND_ASSIGN) ? TK_AMP :
                          (op == TK_XOR_ASSIGN) ? TK_CARET : TK_PIPE;
            a.mov_rr64(R9, RAX);
            a.mov_rm64(R10, RSP, 0);
            emit_load(lhs.ty, R10, 0);
            a.mov_rr64(RCX, RAX);
            a.mov_rr64(RAX, R9);
            LeanType rt = emit_binop(bop, lhs.ty, rhs.ty);
            emit_cast(rt, lhs.ty);
            a.pop(RCX);
            emit_store(lhs.ty, RCX, 0);
        }
        return {lhs.ty, false, 0};
    }

    __device__ __forceinline__ LeanVal gen_expr(int depth) {
        LeanVal v = gen_assign(depth);
        while (!bail && match_tk(TK_COMMA)) v = gen_assign(depth);
        return v;
    }

    __device__ __noinline__ void gen_local_decl(int depth) {
        if (bail || depth > 24) { fail(8u); return; }
        if (pos < end) a.set_loc(tag_off(__ldg(offs + pos)));
        uint32_t loc_lim = ext_mode ? LEAN_MAX_LOCALS : LEAN_BASE_LOCALS;
        if (ext_mode && kind() == TK_AUTO_TYPE) {
            pos++;
            bool auto_const = false;
            while (kind() == TK_CONST || kind() == TK_VOLATILE || kind() == TK_RESTRICT || kind() == TK_REGISTER) {
                if (kind() == TK_CONST) auto_const = true;
                if (kind() == TK_VOLATILE && opt_lvl >= 2u) { fail(6u); return; }
                pos++;
            }
            if (kind() != TK_IDENT) { fail(6u); return; }
            uint64_t nh = __ldg(vals + pos);
            uint32_t no = __ldg(offs + pos);
            uint32_t nl = __ldg(lens + pos);
            pos++;
            skip_attrs();
            if (!match_tk(TK_ASSIGN) || kind() == TK_LBRACE) { fail(6u); return; }
            uint32_t init_rt0 = rt_ops, init_ir0 = a.pos;
            LeanVal iv = gen_assign(depth + 1);
            if (bail || !is_scalar(iv.ty)) { fail(6u); return; }
            uint32_t dup_base = (sdep > 1u) ? wb->sbase[sdep - 1u] : 0u;
            if (find_local_nh(nh) >= (int32_t)dup_base || nloc >= loc_lim) { fail(6u); return; }
            uint32_t asz = type_size(iv.ty);
            int32_t slot = alloc_stack(asz, 8u);
            add_local_lean(nh, iv.ty, slot, asz, 0u);
            if (cf_has_full_debug(env->compile_flags) && nl > 0u && n_dbg_vars < LEAN_MAX_LOCALS) {
                const char* nm_p = src + no;
                bool is_synth = (nl >= 2u && nm_p[0] == '_' && nm_p[1] == '_');
                if (!is_synth) {
                    uint32_t full_tid = iv.ty.tid;
                    for (uint8_t pp = 0u; pp < iv.ty.ptr; pp++) full_tid = tu_make_ptr(*env, full_tid);
                    uint32_t tno = tag_off(no);
                    DbgLocalVar& dv = wb->dbg_vars[n_dbg_vars++];
                    dv.name_off    = tno;
                    dv.name_len    = nl;
                    dv.type_id     = full_tid;
                    dv.rbp_off     = slot;
                    dv.decl_loc    = tno;
                    dv.kind        = (uint8_t)DBG_VAR_STACK_LOCAL;
                    dv.reg_dwarf   = 0xFFu;
                    dv.const_mask  = auto_const ? 1u : 0u;
                    dv.scope_depth = (uint8_t)(sdep > 255u ? 255u : (sdep > 0u ? sdep : 1u));
                    dv.const_val   = 0LL;
                }
            }
            if (rt_ops == init_rt0) {
                int64_t cv = 1;
                bool is_z = (a.try_get_single_imm(init_ir0, cv) && cv == 0) ||
                            (iv.local_idx_p1 != 0u && wb->locs[iv.local_idx_p1 - 1u].is_const_zero);
                set_local_const(nloc - 1u, is_z);
            }
            emit_store(iv.ty, RBP, slot);
            expect(TK_SEMI);
            return;
        }
        uint32_t spec_pos = pos;
        LeanType base_ty = parse_base_type(false);
        uint32_t spec_end = pos;
        if (bail) return;
        while (!bail && pos < end) {
            uint32_t star_pos = pos;
            LeanType dty = base_ty;
            while (kind() == TK_STAR) {
                pos++; dty.ptr++;
                while (kind() == TK_CONST || kind() == TK_VOLATILE || kind() == TK_RESTRICT) {
                    if (kind() == TK_VOLATILE && opt_lvl >= 2u) { fail(6u); return; }
                    pos++;
                }
            }
            if (dty.ptr > 4u || kind() != TK_IDENT) { fail(6u); return; }
            uint32_t name_pos = pos;
            uint64_t nh = __ldg(vals + pos);
            uint32_t no = __ldg(offs + pos);
            uint32_t nl = __ldg(lens + pos);
            pos++;
            skip_attrs();
            uint8_t is_arr = 0u;
            uint32_t arr_len_val = 0u;
            uint32_t alloc_sz = 8u, alloc_al = 8u;
            if (kind() == TK_LBRACK) {
                pos++;
                uint64_t arr_n = 0ULL;
                if (kind() == TK_INT && kind(1) == TK_RBRACK) {
                    arr_n = __ldg(vals + pos);
                    pos += 2u;
                } else if (ext_mode) {
                    int64_t an = 0;
                    if (!eval_const_cond_lean(an, 0) || !match_tk(TK_RBRACK) || an <= 0) { fail(6u); return; }
                    arr_n = (uint64_t)an;
                } else {
                    fail(6u); return;
                }
                if (arr_n == 0ULL || arr_n > 256ULL || kind() == TK_LBRACK) { fail(6u); return; }
                uint32_t esz = type_size(dty);
                if (esz == 0u || esz > 64u) { fail(6u); return; }
                alloc_sz = (uint32_t)arr_n * esz;
                alloc_al = (alloc_sz >= 16u) ? 16u : 8u;
                arr_len_val = (uint32_t)arr_n;
                is_arr = 1u;
            } else if (!is_scalar(dty)) {
                const TypeRec& st = env->types[dty.tid];
                if (st.size == 0u || st.size > 512u) { fail(6u); return; }
                alloc_sz = st.size;
                alloc_al = st.align ? st.align : 8u;
            } else {
                alloc_sz = type_size(dty);
            }
            skip_attrs();
            uint32_t dup_base = (sdep > 1u) ? wb->sbase[sdep - 1u] : 0u;
            if (find_local_nh(nh) >= (int32_t)dup_base) { fail(6u); return; }
            if (nloc >= loc_lim) { fail(6u); return; }
            int32_t slot = (is_arr || !is_scalar(dty)) ? alloc_stack_escaped(alloc_sz, alloc_al)
                                                       : alloc_stack(alloc_sz, alloc_al);
            add_local_lean(nh, dty, slot, alloc_sz, is_arr);
            if (cf_has_full_debug(env->compile_flags) && nl > 0u && n_dbg_vars < LEAN_MAX_LOCALS) {
                const char* nm_p = src + no;
                bool is_synth = (nl >= 2u && nm_p[0] == '_' && nm_p[1] == '_');
                if (!is_synth) {
                    uint32_t full_tid = dty.tid;
                    for (uint8_t pp = 0u; pp < dty.ptr; pp++) full_tid = tu_make_ptr(*env, full_tid);
                    if (is_arr) {
                        TypeRec at{};
                        at.kind = TY_ARRAY; at.is_complete = 1; at.size = alloc_sz;
                        at.align = (uint16_t)alloc_al; at.base = full_tid; at.array_len = arr_len_val;
                        full_tid = tu_alloc_type(*env, at);
                    }
                    uint8_t l_cm = 0u;
                    bool base_c = false;
                    uint8_t td_cm = 0u;
                    for (uint32_t qp = spec_pos; qp < spec_end; qp++) {
                        uint8_t qk = __ldg(kinds + qp);
                        if (qk == TK_CONST) base_c = true;
                        else if (qk == TK_IDENT) {
                            int32_t tsid = find_sym_cached(__ldg(vals + qp), src + __ldg(offs + qp), __ldg(lens + qp));
                            if (tsid >= 0 && env->syms[tsid].kind == SYM_TYPEDEF) td_cm = env->syms[tsid].const_mask & 0x3Fu;
                        }
                    }
                    uint8_t p_const[6] = {0, 0, 0, 0, 0, 0};
                    int nstars = 0;
                    for (uint32_t qp = star_pos; qp < name_pos; qp++) {
                        uint8_t qk = __ldg(kinds + qp);
                        if (qk == TK_STAR) { if (nstars < 6) nstars++; }
                        else if (qk == TK_CONST && nstars > 0 && nstars <= 6) p_const[nstars - 1] = 1u;
                    }
                    l_cm = (nstars < 6) ? (uint8_t)((td_cm << nstars) & 0x3Fu) : 0u;
                    if (base_c && nstars < 6) l_cm |= (uint8_t)(1u << nstars);
                    for (int si = 0; si < nstars && si < 6; si++) {
                        int dft = nstars - 1 - si;
                        if (p_const[si] && dft >= 0 && dft < 6) l_cm |= (uint8_t)(1u << dft);
                    }
                    uint32_t tno = tag_off(no);
                    DbgLocalVar& dv = wb->dbg_vars[n_dbg_vars++];
                    dv.name_off    = tno;
                    dv.name_len    = nl;
                    dv.type_id     = full_tid;
                    dv.rbp_off     = slot;
                    dv.decl_loc    = tno;
                    dv.kind        = (uint8_t)DBG_VAR_STACK_LOCAL;
                    dv.reg_dwarf   = 0xFFu;
                    dv.const_mask  = (uint8_t)(l_cm & 0x3Fu);
                    dv.scope_depth = (uint8_t)(sdep > 255u ? 255u : (sdep > 0u ? sdep : 1u));
                    dv.const_val   = 0LL;
                }
            }
            if (match_tk(TK_ASSIGN)) {
                if (kind() == TK_LBRACE) {
                    // Support `{ 0 }` or `{}` zero-initialization up to 256 bytes!
                    if (alloc_sz <= 256u &&
                        ((kind(1) == TK_RBRACE) ||
                         (kind(1) == TK_INT && __ldg(vals + pos + 1u) == 0ULL &&
                          (kind(2) == TK_RBRACE || (kind(2) == TK_COMMA && kind(3) == TK_RBRACE))))) {
                        pos++;
                        if (kind() == TK_INT) pos++;
                        match_tk(TK_COMMA);
                        expect(TK_RBRACE);
                        uint32_t zsz = (alloc_sz + 7u) & ~7u;
                        a.xor_rr32(RAX, RAX);
                        for (uint32_t zo = 0u; zo < zsz; zo += 8u) a.mov_mr64(RBP, slot + (int32_t)zo, RAX);
                    } else {
                        fail(6u); return;
                    }
                } else {
                    if (is_arr || !is_scalar(dty)) { fail(6u); return; }
                    uint32_t init_rt0 = rt_ops;
                    uint32_t init_ir0 = a.pos;
                    LeanVal iv = gen_assign(depth + 1);
                    if (bail || !is_scalar(iv.ty)) { fail(6u); return; }
                    if (rt_ops == init_rt0) {
                        int64_t cv = 1;
                        bool is_z = (a.try_get_single_imm(init_ir0, cv) && cv == 0) ||
                                    (iv.local_idx_p1 != 0u && wb->locs[iv.local_idx_p1 - 1u].is_const_zero);
                        set_local_const(nloc - 1u, is_z);
                    }
                    emit_cast(iv.ty, dty);
                    emit_store(dty, RBP, slot);
                }
            }
            if (!match_tk(TK_COMMA)) break;
        }
        expect(TK_SEMI);
    }

    __device__ void gen_stmt(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return; }
        stmt_term = false;
        while (kind() == TK_EXTENSION) pos++;
        uint8_t k = kind();
        if (k == TK_SEMI) { pos++; return; }
        if (k != TK_LBRACE && pos < end) a.set_loc(tag_off(__ldg(offs + pos)));
        if (k == TK_LBRACE) {
            pos++;
            if (sdep >= LEAN_MAX_SCOPES) { fail(8u); return; }
            wb->sbase[sdep++] = nloc;
            bool block_dead = false;
            while (!bail && pos < end && kind() != TK_RBRACE) {
                while (kind() == TK_EXTENSION) pos++;
                if (kind() == TK_RBRACE) break;
                if (block_dead) {
                    uint8_t dk = kind();
                    if ((dk == TK_IDENT && kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                        block_dead = false;
                    } else if (ext_mode && skip_dead_stmt_lean(0)) {
                        continue;
                    } else {
                        fail(15u);
                        return;
                    }
                }
                if (ext_mode) {
                    if (kind() == TK_STATIC_ASSERT) { gen_static_assert(); stmt_term = false; continue; }
                    if (kind() == TK_EXTERN || (kind() == TK_ATTRIBUTE && kind(1) == TK_LPAREN)) {
                        uint32_t sp = pos;
                        if (kind() == TK_ATTRIBUTE) skip_attrs();
                        if (kind() == TK_SEMI) { pos++; stmt_term = false; continue; }
                        if (kind() == TK_EXTERN) { skip_extern_proto(); stmt_term = false; continue; }
                        pos = sp;
                    }
                }
                if (is_type_start()) { gen_local_decl(depth + 1); stmt_term = false; }
                else { gen_stmt(depth + 1); if (stmt_term) block_dead = true; }
            }
            expect(TK_RBRACE);
            pop_locals_lean(wb->sbase[--sdep]);
            stmt_term = block_dead;
            return;
        }
        if (k == TK_IDENT && kind(1) == TK_COLON) {
            if (nlbl >= LEAN_MAX_LABELS) { fail(8u); return; }
            uint64_t lnh = __ldg(vals + pos);
            for (uint32_t li = 0u; li < nlbl; li++) {
                if (wb->lbl_nh[li] == lnh) { fail(8u); return; }
            }
            wb->lbl_nh[nlbl]  = lnh;
            wb->lbl_pos[nlbl] = a.pos;
            nlbl++;
            pos += 2u;
            if (kind() != TK_RBRACE) gen_stmt(depth + 1);
            return;
        }
        if (k == TK_GOTO) {
            pos++;
            if (kind() != TK_IDENT) { fail(9u); return; }
            if (ngoto >= LEAN_MAX_GOTOS) { fail(8u); return; }
            wb->goto_nh[ngoto] = __ldg(vals + pos);
            pos++;
            expect(TK_SEMI);
            wb->goto_ir[ngoto++] = a.jmp_rel32();
            stmt_term = true;
            return;
        }
        if (k == TK_RETURN) {
            pos++;
            bool ret_void = (ret_ty.ptr == 0u && env->types[ret_ty.tid].kind == TY_VOID);
            if (kind() != TK_SEMI) {
                if (ret_void) { fail(5u); return; }
                LeanVal v = gen_expr(depth + 1);
                if (bail) return;
                if (!is_scalar(v.ty)) { fail(5u); return; }
                emit_cast(v.ty, ret_ty);
            } else if (!ret_void) {
                fail(5u); return;
            }
            expect(TK_SEMI);
            if (nret >= LEAN_MAX_PATCHES) { fail(8u); return; }
            wb->ret_p[nret++] = a.jmp_rel32();
            stmt_term = true;
            return;
        }
        if (k == TK_IF) {
            pos++;
            expect(TK_LPAREN);
            if (bail) return;
            if (ext_mode && lean_cond_maybe_const()) {
                uint32_t c_sp = pos;
                int64_t cv_const = 0;
                if (eval_const_cond_lean(cv_const, 0) && match_tk(TK_RPAREN)) {
                    if (cv_const != 0) {
                        gen_stmt(depth + 1);
                        bool live_term = stmt_term;
                        if (match_tk(TK_ELSE)) {
                            if (!skip_dead_stmt_lean(0)) { fail(15u); return; }
                        }
                        stmt_term = live_term;
                    } else {
                        if (!skip_dead_stmt_lean(0)) { fail(15u); return; }
                        if (match_tk(TK_ELSE)) gen_stmt(depth + 1);
                        else stmt_term = false;
                    }
                    return;
                }
                bail = false; bail_reason = 0u;
                pos = c_sp;
            }
            uint32_t rt0 = rt_ops;
            LeanVal cv = gen_expr(depth + 1);
            expect(TK_RPAREN);
            if (bail || !is_scalar(cv.ty)) { fail(9u); return; }
            if (rt_ops == rt0) { fail(15u); return; }
            uint32_t jf = emit_branch_cond(cv.ty, true);
            wb->c_save_lo[depth] = const_lo;
            wb->c_save_hi[depth] = const_hi;
            gen_stmt(depth + 1);
            bool then_term = stmt_term;
            if (match_tk(TK_ELSE)) {
                uint32_t je = a.jmp_rel32();
                a.patch_branch(jf, a.pos);
                uint64_t t_lo = const_lo;
                uint64_t t_hi = const_hi;
                const_lo = wb->c_save_lo[depth];
                const_hi = wb->c_save_hi[depth];
                gen_stmt(depth + 1);
                bool else_term = stmt_term;
                a.patch_branch(je, a.pos);
                stmt_term = then_term && else_term;
                if (!then_term && else_term) {
                    const_lo = t_lo;
                    const_hi = t_hi;
                } else if (!then_term && !else_term) {
                    const_lo &= t_lo;
                    const_hi &= t_hi;
                }
            } else {
                a.patch_branch(jf, a.pos);
                stmt_term = false;
                if (then_term) {
                    const_lo = wb->c_save_lo[depth];
                    const_hi = wb->c_save_hi[depth];
                } else {
                    const_lo &= wb->c_save_lo[depth];
                    const_hi &= wb->c_save_hi[depth];
                }
            }
            return;
        }
        if (k == TK_DO) {
            pos++;
            if (bail || ldep >= LEAN_MAX_LOOPS) { fail(8u); return; }
            uint32_t top = a.pos;
            uint32_t bs = nbrk, cs = ncnt;
            wb->loops[ldep++] = {bs, cs, 0u};
            gen_stmt(depth + 1);
            ldep--;
            uint32_t cpos = a.pos;
            for (uint32_t i = cs; i < ncnt; i++) a.patch_branch(wb->cnt_p[i], cpos);
            ncnt = cs;
            expect(TK_WHILE);
            if (pos < end) a.set_loc(tag_off(__ldg(offs + pos)));
            expect(TK_LPAREN);
            uint32_t c_ir = a.pos;
            LeanVal cv = gen_expr(depth + 1);
            expect(TK_RPAREN);
            expect(TK_SEMI);
            if (bail || !is_scalar(cv.ty)) { fail(9u); return; }
            int64_t imm_c = 0;
            if (a.try_get_single_imm(c_ir, imm_c) && imm_c == 0) {
                a.pos = c_ir;
            } else {
                uint32_t jt = emit_branch_cond(cv.ty, false);
                a.patch_branch(jt, top);
            }
            uint32_t ex = a.pos;
            bool had_brk = (nbrk != bs);
            for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
            nbrk = bs;
            if (had_brk) stmt_term = false;
            return;
        }
        if (k == TK_WHILE) {
            pos++;
            expect(TK_LPAREN);
            uint32_t top = a.pos;
            uint32_t rt0 = rt_ops;
            uint32_t c_ir = a.pos;
            LeanVal cv = gen_expr(depth + 1);
            expect(TK_RPAREN);
            if (bail || !is_scalar(cv.ty) || ldep >= LEAN_MAX_LOOPS) { fail(8u); return; }
            if (rt_ops == rt0) {
                int64_t imm_w = 0;
                if (is_kern || !(a.try_get_single_imm(c_ir, imm_w) && imm_w != 0)) { fail(15u); return; }
            }
            uint32_t jf = emit_branch_cond(cv.ty, true);
            uint32_t bs = nbrk, cs = ncnt;
            wb->loops[ldep++] = {bs, cs, 0u};
            gen_stmt(depth + 1);
            ldep--;
            for (uint32_t i = cs; i < ncnt; i++) a.patch_branch(wb->cnt_p[i], top);
            ncnt = cs;
            uint32_t jb = a.jmp_rel32();
            a.patch_branch(jb, top);
            uint32_t ex = a.pos;
            a.patch_branch(jf, ex);
            for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
            nbrk = bs;
            stmt_term = false;
            return;
        }
        if (k == TK_FOR) {
            pos++;
            expect(TK_LPAREN);
            if (bail || sdep >= LEAN_MAX_SCOPES || ldep >= LEAN_MAX_LOOPS) { fail(8u); return; }
            wb->sbase[sdep++] = nloc;
            if (kind() != TK_SEMI) {
                a.set_loc(tag_off(__ldg(offs + pos)));
                if (is_type_start()) gen_local_decl(depth + 1);
                else { gen_expr(depth + 1); expect(TK_SEMI); }
            } else pos++;
            uint32_t cond_pos = a.pos;
            uint32_t jf = UINT32_MAX;
            if (kind() != TK_SEMI) {
                a.set_loc(tag_off(__ldg(offs + pos)));
                uint32_t rt0 = rt_ops;
                uint32_t c_ir = a.pos;
                LeanVal cv = gen_expr(depth + 1);
                if (bail || !is_scalar(cv.ty)) { fail(9u); return; }
                if (rt_ops == rt0) {
                    int64_t imm_f = 0;
                    if (is_kern || !(a.try_get_single_imm(c_ir, imm_f) && imm_f != 0)) { fail(15u); return; }
                }
                jf = emit_branch_cond(cv.ty, true);
            }
            expect(TK_SEMI);
            uint32_t inc_tok = pos;
            if (kind() != TK_RPAREN) {
                int pd = 0;
                while (pos < end) {
                    uint8_t tk = kind();
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                    pos++;
                }
            }
            uint32_t inc_end = pos;
            expect(TK_RPAREN);
            uint32_t bs = nbrk, cs = ncnt;
            wb->loops[ldep++] = {bs, cs, 0u};
            gen_stmt(depth + 1);
            ldep--;
            uint32_t cont_pos = a.pos;
            for (uint32_t i = cs; i < ncnt; i++) a.patch_branch(wb->cnt_p[i], cont_pos);
            ncnt = cs;
            if (!bail && inc_tok < inc_end) {
                uint32_t save_p = pos, save_e = end;
                pos = inc_tok; end = inc_end;
                a.set_loc(tag_off(__ldg(offs + pos)));
                gen_expr(depth + 1);
                pos = save_p; end = save_e;
            }
            uint32_t jb = a.jmp_rel32();
            a.patch_branch(jb, cond_pos);
            uint32_t ex = a.pos;
            if (jf != UINT32_MAX) a.patch_branch(jf, ex);
            for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
            nbrk = bs;
            pop_locals_lean(wb->sbase[--sdep]);
            stmt_term = false;
            return;
        }
        if (k == TK_SWITCH) {
            if (in_switch || ldep >= LEAN_MAX_LOOPS) { fail(9u); return; }
            pos++;
            expect(TK_LPAREN);
            uint32_t rt0 = rt_ops;
            LeanVal sv = gen_expr(depth + 1);
            expect(TK_RPAREN);
            if (bail || !is_int(sv.ty) || rt_ops == rt0) { fail(9u); return; }
            int32_t sw_slot = alloc_stack(8u, 8u);
            emit_cast(sv.ty, {TID_I64, 0});
            a.mov_mr64(RBP, sw_slot, RAX);
            uint32_t j_disp = a.jmp_rel32();
            uint32_t bs = nbrk;
            wb->loops[ldep++] = {bs, ncnt, 1u};
            in_switch = true;
            nsw_cases = 0u;
            sw_def_pos = -1;
            wb->sw_c_pre_lo = const_lo;
            wb->sw_c_pre_hi = const_hi;
            wb->sw_c_and_lo = const_lo;
            wb->sw_c_and_hi = const_hi;
            gen_stmt(depth + 1);
            const_lo &= wb->sw_c_and_lo;
            const_hi &= wb->sw_c_and_hi;
            in_switch = false;
            ldep--;
            stmt_term = false;
            if (bail) return;
            if (opt_lvl >= 2u && nsw_cases >= 6u) { fail(9u); return; }
            uint32_t j_end = a.jmp_rel32();
            a.patch_branch(j_disp, a.pos);
            a.mov_rm64(RAX, RBP, sw_slot);
            for (uint32_t c = 0u; c < nsw_cases; c++) {
                int64_t cv = wb->sw_cases[c].val;
                if (cv >= -2147483648LL && cv <= 2147483647LL) {
                    a.cmp_ri64(RAX, (int32_t)cv);
                } else {
                    a.mov_ri64(RCX, (uint64_t)cv);
                    a.cmp_rr64(RAX, RCX);
                }
                uint32_t jm = a.jcc_rel32(CC_E);
                a.patch_branch(jm, wb->sw_cases[c].pos);
            }
            if (sw_def_pos >= 0) {
                uint32_t jd = a.jmp_rel32();
                a.patch_branch(jd, (uint32_t)sw_def_pos);
            }
            uint32_t ex = a.pos;
            a.patch_branch(j_end, ex);
            for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
            nbrk = bs;
            return;
        }
        if (k == TK_CASE) {
            if (!in_switch || nsw_cases >= LEAN_MAX_CASES) { fail(9u); return; }
            pos++;
            int64_t cv = 0;
            if (ext_mode) {
                if (!eval_const_cond_lean(cv, 0) || kind() != TK_COLON) { fail(9u); return; }
            } else {
                bool neg = match_tk(TK_MINUS);
                if (kind() == TK_INT || kind() == TK_CHAR) {
                    cv = (int64_t)__ldg(vals + pos);
                    pos++;
                } else if (kind() == TK_IDENT) {
                    int32_t sid = tu_find_sym_ro(*env, wave_src, env->sym_hash, __ldg(vals + pos), src + __ldg(offs + pos), __ldg(lens + pos));
                    if (sid < 0 || env->syms[sid].kind != SYM_ENUMVAL) { fail(9u); return; }
                    cv = env->syms[sid].val;
                    pos++;
                } else {
                    fail(9u); return;
                }
                if (neg) cv = -cv;
                if (kind() != TK_COLON) { fail(9u); return; } // bail on GNU case range `a ... b:` or complex expr!
            }
            pos++;
            for (uint32_t ci = 0u; ci < nsw_cases; ci++) {
                if (wb->sw_cases[ci].val == cv) { fail(9u); return; }
            }
            wb->sw_cases[nsw_cases++] = {cv, a.pos};
            wb->sw_c_and_lo &= const_lo;
            wb->sw_c_and_hi &= const_hi;
            const_lo = wb->sw_c_pre_lo;
            const_hi = wb->sw_c_pre_hi;
            if (kind() != TK_RBRACE) gen_stmt(depth + 1);
            return;
        }
        if (k == TK_DEFAULT) {
            if (!in_switch || sw_def_pos >= 0) { fail(9u); return; }
            pos++;
            expect(TK_COLON);
            sw_def_pos = (int32_t)a.pos;
            wb->sw_c_and_lo &= const_lo;
            wb->sw_c_and_hi &= const_hi;
            const_lo = wb->sw_c_pre_lo;
            const_hi = wb->sw_c_pre_hi;
            if (kind() != TK_RBRACE) gen_stmt(depth + 1);
            return;
        }
        if (k == TK_BREAK) {
            pos++; expect(TK_SEMI);
            if (ldep == 0 || nbrk >= LEAN_MAX_PATCHES) { fail(8u); return; }
            wb->brk_p[nbrk++] = a.jmp_rel32();
            stmt_term = true;
            return;
        }
        if (k == TK_CONTINUE) {
            pos++; expect(TK_SEMI);
            bool found_loop = false;
            for (int32_t li = (int32_t)ldep - 1; li >= 0; li--) {
                if (!wb->loops[li].is_sw) { found_loop = true; break; }
            }
            if (!found_loop || ncnt >= LEAN_MAX_PATCHES) { fail(8u); return; }
            wb->cnt_p[ncnt++] = a.jmp_rel32();
            stmt_term = true;
            return;
        }
        if (k == TK_ASM) {
            if (ext_mode) { skip_empty_asm(); return; }
            fail(9u); return;
        }
        if (ext_mode && k == TK_STATIC_ASSERT) {
            gen_static_assert();
            return;
        }
        if (ext_mode && k == TK_EXTERN) {
            skip_extern_proto();
            return;
        }
        bool is_unreach_stmt = (k == TK_BUILTIN_UNREACHABLE || k == TK_BUILTIN_TRAP);
        gen_expr(depth + 1);
        expect(TK_SEMI);
        if (is_unreach_stmt) stmt_term = true;
    }

    __device__ bool compile(const FuncJob& fj, bool reuse_tu_cache = false) {
        const TypeRec& ft = env->types[fj.type_id];
        if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > LEAN_MAX_ARGS) { fail(1u); return false; }
        if (ft.members_start + ft.members_count > env->max_params) { fail(1u); return false; }
        // Bail to full compiler if parameter list has VLA array bounds with side effects (e.g. `int a[i++]`)!
        if (ft.members_count > 0 && pos > 2u && __ldg(kinds + pos - 1u) == TK_RPAREN) {
            uint32_t rp = pos - 1u, lp = rp;
            int pd = 1;
            uint32_t slim = (rp > 256u) ? (rp - 256u) : 0u;
            while (lp > slim && pd > 0) {
                lp--;
                uint8_t pk = __ldg(kinds + lp);
                if (pk == TK_RPAREN) pd++;
                else if (pk == TK_LPAREN) pd--;
            }
            if (pd == 0) {
                int bd = 0;
                for (uint32_t q = lp + 1u; q < rp; q++) {
                    uint8_t qk = __ldg(kinds + q);
                    if (opt_lvl >= 2u && qk == TK_VOLATILE) { fail(16u); return false; }
                    if (qk == TK_LBRACK) bd++;
                    else if (qk == TK_RBRACK && bd > 0) bd--;
                    else if (bd > 0 && (qk == TK_INC || qk == TK_DEC || (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN))) {
                        fail(16u);
                        return false;
                    }
                }
            }
        }

        ret_ty = norm_tid(ft.base);
        if (bail) return false;
        if (ret_ty.ptr == 0u && env->types[ret_ty.tid].kind != TY_VOID && !is_scalar(ret_ty)) { fail(1u); return false; }

        func_sym_id = fj.sym_id;
        uint32_t ir_lim = ext_mode ? LEAN_MAX_IR_OPS : LEAN_BASE_IR_OPS;
        a = {wb->ops, 0u, ir_lim, 0u, false, 0u, track_loc ? wb->loc_ops : nullptr, 0u, 0u};
        dbg_decl_loc = (pos < end) ? tag_off(__ldg(offs + pos)) : 0u;
        n_dbg_vars = 0u;
        a.set_loc(dbg_decl_loc);
        frame_used = 0;
        max_frame_used = 0;
        escaped_frame_hwm = 0;
        rt_ops = 0;
        no_emit = false;
        saw_const_local = false;
        in_switch = false;
        stmt_term = false;
        const_lo = 0ULL;
        const_hi = 0ULL;
        nloc = 0; sdep = 0; nret = 0; nbrk = 0; ncnt = 0; ldep = 0;
        nlbl = 0; ngoto = 0; nsw_cases = 0; sw_def_pos = -1;
        {
            uint32_t* lh32 = reinterpret_cast<uint32_t*>(wb->local_hash);
            for (int b = 0; b < 16; b++) lh32[b] = 0xFFFFFFFFu;
        }
        if (!reuse_tu_cache) {
            wb->cache_epoch++;
            if (wb->cache_epoch == 0u) {
                for (int c = 0; c < 32; c++) { wb->sym_cache[c].epoch = 0u; wb->field_cache[c].epoch = 0u; }
                wb->cache_epoch = 1u;
            }
        }

        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        uint32_t sub_idx = a.pos;
        a.emit_ir(IR_PROLOGUE_SUB_RSP, RSP, (ft.members_count > 6u) ? 1u : 0u, 0ULL);

        static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
        for (uint32_t i = 0; i < ft.members_count; i++) {
            const FuncParamRec& pr = env->params[ft.members_start + i];
            LeanType pty = norm_tid(pr.type_id);
            if (bail || !is_scalar(pty)) { fail(1u); return false; }
            uint32_t psz = type_size(pty);
            int32_t slot = alloc_stack(psz ? psz : 8u, 8u);
            if (i < 6u) {
                uint8_t gr = GP_REGS[i];
                if (psz == 1u) a.mov_mr8(RBP, slot, gr);
                else if (psz == 2u) a.mov_mr16(RBP, slot, gr);
                else if (psz == 4u) a.mov_mr32(RBP, slot, gr);
                else a.mov_mr64(RBP, slot, gr);
            } else {
                a.mov_rm64(R10, R11, 16 + (int32_t)(i - 6u) * 8);
                if (psz == 1u) a.mov_mr8(RBP, slot, R10);
                else if (psz == 2u) a.mov_mr16(RBP, slot, R10);
                else if (psz == 4u) a.mov_mr32(RBP, slot, R10);
                else a.mov_mr64(RBP, slot, R10);
            }
            if (pr.name_len > 0u) {
                add_local_lean(pr.name_hash, pty, slot, psz, 0u);
                if (cf_has_full_debug(env->compile_flags) && n_dbg_vars < LEAN_MAX_LOCALS) {
                    uint32_t tno = tag_off(pr.name_off);
                    const char* nm_p = tu_str_ptr(*env, wave_src, tno);
                    bool is_synth = (pr.name_len >= 2u && nm_p && nm_p[0] == '_' && nm_p[1] == '_');
                    if (!is_synth) {
                        DbgLocalVar& dv = wb->dbg_vars[n_dbg_vars++];
                        dv.name_off    = tno;
                        dv.name_len    = pr.name_len;
                        dv.type_id     = pr.type_id;
                        dv.rbp_off     = slot;
                        dv.decl_loc    = (tno & 0x80000000u) ? dbg_decl_loc : tno;
                        dv.kind        = (uint8_t)DBG_VAR_PARAM;
                        dv.reg_dwarf   = 0xFFu;
                        dv.const_mask  = pr.const_mask & 0x3Fu;
                        dv.scope_depth = 1u;
                        dv.const_val   = 0LL;
                    }
                }
            }
        }

        if (kind() != TK_LBRACE) { fail(2u); return false; }
        a.mark_prologue_end();
        gen_stmt(0);
        if (bail || a.overflow || pos != end) return false;

        for (uint32_t g = 0; g < ngoto; g++) {
            uint32_t tgt = UINT32_MAX;
            for (uint32_t l = 0; l < nlbl; l++) {
                if (wb->lbl_nh[l] == wb->goto_nh[g]) { tgt = wb->lbl_pos[l]; break; }
            }
            if (tgt == UINT32_MAX) { fail(9u); return false; }
            a.patch_branch(wb->goto_ir[g], tgt);
        }

        // C99 §5.1.2.2.3: implicit `return 0;` on fallthrough off `main()`
        if (func_sym_id < env->num_syms && ret_ty.ptr == 0u && is_int(ret_ty)) {
            const SymRec& fs = env->syms[func_sym_id];
            if (fs.name_len == 4u && fs.name_hash == fnv1a_cstr("main") &&
                dev_streq_cstr(tu_str_ptr(*env, wave_src, fs.name_off), fs.name_len, "main")) {
                a.mov_ri32(RAX, 0u);
            }
        }
        if (end > 0u) a.set_loc(tag_off(__ldg(offs + end - 1u)));
        uint32_t epil = a.pos;
        for (uint32_t i = 0; i < nret; i++) a.patch_branch(wb->ret_p[i], epil);
        a.leave();
        a.ret();

        int32_t fsz = (max_frame_used + 15) & ~15;
        a.patch32(sub_idx, (uint32_t)fsz);
        return !a.overflow && a.pos > 0u && a.pos <= ir_lim;
    }
};

__device__ __forceinline__ bool lean_asm_is_empty_barrier(
    const TokenStreamSoA& cts, uint32_t p, uint32_t be)
{
    uint32_t q = p + 1u;
    while (q <= be) {
        uint8_t qk = __ldg(cts.d_kind + q);
        if (qk == TK_VOLATILE || qk == TK_INLINE) q++;
        else break;
    }
    if (q + 2u > be || __ldg(cts.d_kind + q) != TK_LPAREN) return false;
    q++;
    if (__ldg(cts.d_kind + q) != TK_STR || __ldg(cts.d_len + q) != 2u) return false;
    q++;
    if (q > be) return false;
    uint8_t nk = __ldg(cts.d_kind + q);
    if (nk == TK_RPAREN) return true;
    if (nk != TK_COLON) return false; // rejects `"" "real_asm"`!
    q++;
    if (q > be) return false;
    nk = __ldg(cts.d_kind + q);
    if (nk == TK_RPAREN) return true;
    if (nk != TK_COLON) return false; // rejects output operands!
    q++;
    if (q > be) return false;
    nk = __ldg(cts.d_kind + q);
    return (nk == TK_RPAREN || nk == TK_COLON); // rejects input operands!
}

__device__ __forceinline__ bool lean_tok_unsupported(uint8_t k, bool ext_mode = false, bool opt_o2_plus = false) {
    if (opt_o2_plus && (k == TK_FOR || k == TK_WHILE || k == TK_DO ||
                        k == TK_VOLATILE || k == TK_SHL || k == TK_SHR)) {
        // Under -O2/-O3/-Os, route loop-bearing, volatile, and shift/rotate bit-twiddling functions
        // to full ParseIR so front-end SIB/rotate/div-magic folding, AVX2 vectorization, unrolling,
        // and volatile sentinels preserve 100% runtime parity and compact .text size!
        return true;
    }
    if (ext_mode && (k == TK_TYPEOF || k == TK_TYPEOF_UNQUAL || k == TK_AUTO_TYPE ||
                     k == TK_GENERIC || k == TK_STATIC_ASSERT || k == TK_EXTERN ||
                     k == TK_REGISTER || k == TK_ALIGNOF || k == TK_BUILTIN_TYPES_COMPAT ||
                     k == TK_BUILTIN_CONSTANT_P || k == TK_BUILTIN_CHOOSE_EXPR)) {
        return false;
    }
    return (k == TK_ASM || k == TK_FLOAT || k == TK_STATIC ||
            k == TK_REGISTER || k == TK_INVALID ||
            k == TK_GENERIC || k == TK_TYPEOF || k == TK_AUTO_TYPE ||
            k == TK_TYPEDEF || k == TK_EXTERN || k == TK_INT128 ||
            k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_BUILTIN_CONSTANT_P ||
            k == TK_BUILTIN_CHOOSE_EXPR || k == TK_BUILTIN_VA_START ||
            k == TK_BUILTIN_VA_ARG || k == TK_BUILTIN_VA_LIST || k == TK_BUILTIN_TYPES_COMPAT ||
            k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMSET || k == TK_BUILTIN_ALLOCA ||
            k == TK_ATOMIC || k == TK_TYPEOF_UNQUAL || k == TK_NULLPTR ||
            k == TK_CONSTEXPR ||
            k == TK_THREAD || k == TK_STATIC_ASSERT || k == TK_AUTO ||
            k == TK_ALIGNAS || k == TK_ALIGNOF);
}

__device__ __forceinline__ bool lean_tok_extra_unsupported(
    const TokenStreamSoA& cts, uint32_t p, uint32_t be, uint8_t pk, bool ext_mode = false)
{
    if ((pk == TK_STR || pk == TK_CHAR) &&
        (__ldg(cts.d_flags + p) & (TF_WIDE | TF_UTF8 | TF_CHAR16 | TF_CHAR32))) {
        return true;
    }
    if (pk == TK_IDENT && p + 1u <= be && __ldg(cts.d_kind + p + 1u) == TK_LPAREN) {
        uint32_t nl = __ldg(cts.d_len + p);
        const char* nm = cts.d_src + __ldg(cts.d_off + p);
        if (nl == 7u && nm[0] == 'c' && nm[1] == 'l' && nm[2] == 'e' && nm[3] == 'a' && nm[4] == 'n' && nm[5] == 'u' && nm[6] == 'p') {
            return true; // __attribute__((cleanup(fn)))!
        }
        if (nl > 7u) {
            if (nm[0] == '_' && nm[1] == '_') {
                if (!ext_mode) {
                    if (nm[2] == 'a' || nm[2] == 's' || nm[2] == 'c') return true;
                } else {
                    // Reject GCC atomic/sync builtins (`__atomic_*`, `__sync_*`, `__c11_*`) AND `__cleanup__` (Linux `guard()`!),
                    // while allowing `__compiletime_assert_*`, `__skb_*`, `__sock_*`, `__cpu_*`, etc.
                    if ((nl >= 9u && nm[2] == 'a' && nm[3] == 't' && nm[4] == 'o' && nm[5] == 'm' && nm[6] == 'i' && nm[7] == 'c' && nm[8] == '_') ||
                        (nl >= 7u && nm[2] == 's' && nm[3] == 'y' && nm[4] == 'n' && nm[5] == 'c' && nm[6] == '_') ||
                        (nl >= 6u && nm[2] == 'c' && nm[3] == '1' && nm[4] == '1' && nm[5] == '_') ||
                        (nl == 11u && nm[2] == 'c' && nm[3] == 'l' && nm[4] == 'e' && nm[5] == 'a' && nm[6] == 'n' && nm[7] == 'u' && nm[8] == 'p')) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

__device__ __forceinline__ uint8_t lean_classify_pre_tok(uint8_t k) {
    if (k == TK_ASM) return 4u;
    if (k == TK_TYPEOF || k == TK_TYPEOF_UNQUAL || k == TK_AUTO_TYPE) return 5u;
    if (k == TK_STATIC) return 6u;
    if (k == TK_BUILTIN_CONSTANT_P || k == TK_BUILTIN_CHOOSE_EXPR ||
        k == TK_BUILTIN_VA_START || k == TK_BUILTIN_VA_ARG || k == TK_BUILTIN_VA_LIST ||
        k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMSET ||
        k == TK_BUILTIN_ALLOCA) return 7u;
    if (k == TK_FLOAT || k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_INT128) return 8u;
    return 9u;
}

__device__ __forceinline__ uint8_t lean_map_bail_rej(uint8_t br) {
    if (br <= 5u) return 11u;       // sig/ty
    if (br == 6u) return 12u;       // decl
    if (br == 7u || br == 8u) return 13u; // lval/ovf
    if (br == 17u) return 14u;      // stmt_expr ({...})
    if (br == 9u) return 15u;       // prim_other
    if (br == 18u) return 16u;      // inl_helper (is_inline_asm != 0)
    if (br == 10u) return 17u;      // sym_other
    if (br == 11u) return 18u;      // call
    if (br == 12u) return 19u;      // post
    if (br == 15u) return 20u;      // cnst
    return 21u;                     // un/bin/vla/other
}

// 32+ warps/SM Zero-Stack Ultra-Lean L1I-Resident Bulk ParseIR Kernel!
// Supports BOTH serial pre-pass (`dual_mode == 0`) AND concurrent dual-stream bottom-up work-stealing
// (`dual_mode == 1`, lock-free atomicCAS on `d_job_par_id` + bail queue `d_lean_bail`)!
__global__ __launch_bounds__(64, 16) void k_arch_d_parse_lean(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_lean,
    uint32_t* __restrict__ d_job_par_id,
    LeanWarpBuf* __restrict__ d_lean_bufs,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t lpw,
    uint32_t* __restrict__ d_lean_stats,
    uint32_t max_toks = LEAN_MAX_TOKS,
    uint32_t dual_mode = 0u,
    const uint32_t* __restrict__ d_front_cursor = nullptr,
    uint32_t* __restrict__ d_lean_bail = nullptr,
    uint32_t* __restrict__ d_lean_bail_cnt = nullptr,
    uint32_t* __restrict__ d_ir_loc = nullptr,
    DbgFuncMetaGPU* __restrict__ d_dbg_func_meta = nullptr,
    DbgLocalVar* __restrict__ d_dbg_vars = nullptr,
    uint32_t* __restrict__ d_dbg_var_bump = nullptr,
    uint32_t dbg_var_cap = 0u,
    uint8_t* __restrict__ d_lean_rej = nullptr,
    uint32_t ext_flags = 0u)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t eff_lpw = (lpw > 1u) ? lpw : 1u;
    bool ext_mode = (ext_flags != 0u);

    // Warp-parallel ONCE-per-worker cache init (~2 cycles!)
    for (uint32_t ln = 0u; ln < eff_lpw; ln++) {
        LeanWarpBuf* wb_i = &d_lean_bufs[wid * eff_lpw + ln];
        wb_i->sym_cache[lane].epoch = 0u;
        wb_i->field_cache[lane].epoch = 0u;
        if (lane == 0u) wb_i->cache_epoch = 1u;
    }
    __syncwarp();

    // dual_mode: 0 = serial pre-pass (arbitrary order), 1 = concurrent dual-stream, 2 = serial pre-pass on compacted d_tu_order!
    bool is_dual = (dual_mode == 1u);
    bool has_icf_tail = (dual_mode == 2u);
    if (lpw <= 1u) {
        LeanWarpBuf* my_wb = &d_lean_bufs[wid];
        uint32_t prev_tu = UINT32_MAX;
        while (true) {
            uint32_t slot = UINT32_MAX;
            if (lane == 0u) {
                uint32_t r = atomicAdd(d_next_lean, 1u);
                if (is_dual) {
                    uint32_t fnow = d_front_cursor ? *((volatile uint32_t*)d_front_cursor) : 0u;
                    if (r < num_jobs && fnow + r < num_jobs + 64u) slot = num_jobs - 1u - r;
                } else {
                    if (r < num_jobs) slot = r;
                }
            }
            slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
            if (slot >= num_jobs) break;

            uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
            uint32_t par_st = __shfl_sync(0xFFFFFFFFu, (lane == 0u) ? *((volatile uint32_t*)&d_job_par_id[jid]) : 0u, 0);
            if (par_st != UINT32_MAX) {
                if (has_icf_tail && par_st == 0xFFFFFFFDu) {
                    if (lane == 0u) atomicMax(d_next_lean, num_jobs);
                    break;
                }
                continue;
            }

            const FuncJob fj_ro = d_jobs[jid];
            if (fj_ro.tok_len > max_toks) {
                if (lane == 0u && d_lean_rej) d_lean_rej[jid] = 1u;
                if (is_dual) break; // sorted descending: all earlier slots are even larger!
                continue;
            }
            if (fj_ro.tok_len < 4u) {
                if (lane == 0u && d_lean_rej) d_lean_rej[jid] = 2u;
                continue;
            }
            // O(1) signature pre-filter before touching LeanCompiler or claiming CAS!
            uint32_t is_o2p = 0u;
            {
                uint32_t sig_ok = 1u;
                if (lane == 0u) {
                    const TuEnv& e = d_envs[fj_ro.tu_id];
                    is_o2p = (cf_opt_level(e.compile_flags) >= 2u) ? 1u : 0u;
                    if (tu_is_strict_c99(e) || fj_ro.type_id >= e.max_types) sig_ok = 0u;
                    else {
                        const TypeRec& ft = e.types[fj_ro.type_id];
                        if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > LEAN_MAX_ARGS) sig_ok = 0u;
                    }
                    if (!sig_ok && d_lean_rej) d_lean_rej[jid] = 3u;
                }
                if (!__shfl_sync(0xFFFFFFFFu, sig_ok, 0)) continue;
                is_o2p = __shfl_sync(0xFFFFFFFFu, is_o2p, 0);
            }

            bool in_pch = ((fj_ro.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
            const TokenStreamSoA& cts = in_pch ? pch_ts : ts;
            uint32_t bs = fj_ro.body_start;
            uint32_t be = fj_ro.body_end;
            uint32_t my_bad = 0u;
            for (uint32_t p = bs + lane; p <= be; p += 32u) {
                uint8_t pk = __ldg(cts.d_kind + p);
                if (pk == TK_ASM && ext_mode && lean_asm_is_empty_barrier(cts, p, be)) continue;
                if (lean_tok_unsupported(pk, ext_mode, is_o2p != 0u)) { my_bad = lean_classify_pre_tok(pk); break; }
                if (lean_tok_extra_unsupported(cts, p, be, pk, ext_mode)) { my_bad = 10u; break; }
            }
            uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, my_bad != 0u);
            if (bad_mask != 0u) {
                if (d_lean_rej) {
                    uint32_t first_bad = (uint32_t)(__ffs((int)bad_mask) - 1);
                    uint32_t rc = __shfl_sync(0xFFFFFFFFu, my_bad, first_bad);
                    if (lane == 0u) d_lean_rej[jid] = (uint8_t)rc;
                }
                continue;
            }

            if (is_dual) {
                uint32_t won = 0u;
                if (lane == 0u) won = (atomicCAS(&d_job_par_id[jid], UINT32_MAX, 0xFFFFFFFCu) == UINT32_MAX) ? 1u : 0u;
                if (!__shfl_sync(0xFFFFFFFFu, won, 0)) continue;
            }

            uint32_t ok_len = 0u;
            uint32_t ir_off = 0u;

            if (lane == 0u) {
                if (d_lean_stats) atomicAdd(&d_lean_stats[1], 1u);
                LeanCompiler lc;
                lc.kinds    = cts.d_kind;
                lc.offs     = cts.d_off;
                lc.lens     = cts.d_len;
                lc.vals     = cts.d_val;
                lc.flags    = cts.d_flags;
                lc.match    = cts.d_match;
                lc.src      = cts.d_src;
                lc.wave_src = ts.d_src;
                lc.pos      = bs;
                lc.end      = be + 1u;
                lc.env      = &d_envs[fj_ro.tu_id];
                lc.wb       = my_wb;
                lc.opt_lvl  = (uint8_t)cf_opt_level(lc.env->compile_flags);
                lc.is_kern  = (lc.env->compile_flags & CF_KERNEL_MODEL) != 0;
                lc.ext_mode = ext_mode;
                lc.bail     = false;
                lc.bail_reason = 0u;
                lc.in_pch    = in_pch;
                lc.track_loc = (d_ir_loc != nullptr);

                bool reuse_c = (fj_ro.tu_id == prev_tu);
                prev_tu = fj_ro.tu_id;
                if (lc.compile(fj_ro, reuse_c)) {
                    uint32_t n = lc.a.pos;
                    uint32_t off = atomicAdd(d_ir_bump, n);
                    if (off + n <= ir_arena_cap) {
                        ok_len = n;
                        ir_off = off;
                        d_meta[jid] = {off, n, 0, 0};
                        d_jobs[jid].error_code = 0;
                        if (d_dbg_func_meta) {
                            uint32_t v_off = 0u, v_cnt = 0u;
                            if (d_dbg_vars && d_dbg_var_bump && lc.n_dbg_vars > 0u) {
                                uint32_t want = lc.n_dbg_vars;
                                uint32_t vo = atomicAdd(d_dbg_var_bump, want);
                                if (vo <= dbg_var_cap && want <= dbg_var_cap - vo) {
                                    for (uint32_t vi = 0u; vi < want; vi++) d_dbg_vars[vo + vi] = my_wb->dbg_vars[vi];
                                    v_off = vo;
                                    v_cnt = want;
                                }
                            }
                            d_dbg_func_meta[jid] = {lc.dbg_decl_loc, v_off, v_cnt, 0u, 0u, 0u, {0, 0, 0}};
                        }
                        if (!is_dual) d_job_par_id[jid] = 0xFFFFFFFCu;
                        if (d_lean_stats) atomicAdd(&d_lean_stats[0], 1u);
                    } else if (is_dual && d_lean_bail && d_lean_bail_cnt) {
                        uint32_t bi = atomicAdd(d_lean_bail_cnt, 1u);
                        d_lean_bail[bi] = jid;
                    }
                } else {
                    if (is_dual && d_lean_bail && d_lean_bail_cnt) {
                        uint32_t bi = atomicAdd(d_lean_bail_cnt, 1u);
                        d_lean_bail[bi] = jid;
                    }
                    if (d_lean_rej) d_lean_rej[jid] = lean_map_bail_rej(lc.bail_reason);
                    uint8_t sr_idx = (lc.bail_reason == 17u) ? 9u : (lc.bail_reason == 18u) ? 10u : (lc.bail_reason & 15u);
                    if (d_lean_stats) atomicAdd(&d_lean_stats[2u + sr_idx], 1u);
                }
            }
            ok_len = __shfl_sync(0xFFFFFFFFu, ok_len, 0);
            if (ok_len > 0u) {
                ir_off = __shfl_sync(0xFFFFFFFFu, ir_off, 0);
                IrOp* dst = d_ir_arena + ir_off;
                IrOp* src_ops = my_wb->ops;
                for (uint32_t i = lane; i < ok_len; i += 32u) dst[i] = src_ops[i];
                if (d_ir_loc) {
                    uint32_t* dst_loc = d_ir_loc + ir_off;
                    const uint32_t* src_loc = my_wb->loc_ops;
                    for (uint32_t i = lane; i < ok_len; i += 32u) dst_loc[i] = src_loc[i];
                }
            }
        }
        return;
    }

    // Multi-lane-per-warp (Ampere ITS): `lpw` active lanes per warp!
    // In `ext_mode`, each lane claims independently (ZERO `__shfl_sync` warp barrier stall on ICF dups / pre-filter rejects / long jobs!).
    if (lane >= lpw) return;
    LeanWarpBuf* my_wb = &d_lean_bufs[wid * lpw + lane];
    uint32_t prev_tu = UINT32_MAX;
    uint32_t active_mask = (lpw >= 32u) ? 0xFFFFFFFFu : ((1u << lpw) - 1u);
    while (true) {
        uint32_t slot = 0u;
        bool valid = true;
        if (ext_mode && !is_dual) {
            uint32_t r = atomicAdd(d_next_lean, 1u);
            if (r >= num_jobs) break;
            slot = r;
        } else {
            uint32_t base_r = 0u;
            if (lane == 0u) base_r = atomicAdd(d_next_lean, lpw);
            base_r = __shfl_sync(active_mask, base_r, 0);
            uint32_t r = base_r + lane;
            slot = r;
            if (is_dual) {
                uint32_t fnow = d_front_cursor ? *((volatile uint32_t*)d_front_cursor) : 0u;
                if (base_r >= num_jobs || fnow + base_r >= num_jobs + 64u) break;
                if (r >= num_jobs) valid = false;
                else slot = num_jobs - 1u - r;
            } else {
                if (base_r >= num_jobs) break;
                if (r >= num_jobs) valid = false;
            }
        }
        if (!valid) continue;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        uint32_t pst = *((volatile uint32_t*)&d_job_par_id[jid]);
        if (pst != UINT32_MAX) {
            if (has_icf_tail && pst == 0xFFFFFFFDu && lane == 0u) {
                atomicMax(d_next_lean, num_jobs);
            }
            continue;
        }
        const FuncJob fj_ro = d_jobs[jid];
        if (fj_ro.tok_len > max_toks) {
            if (d_lean_rej) d_lean_rej[jid] = 1u;
            continue;
        }
        if (fj_ro.tok_len < 4u) {
            if (d_lean_rej) d_lean_rej[jid] = 2u;
            continue;
        }
        bool is_o2p = false;
        {
            const TuEnv& e = d_envs[fj_ro.tu_id];
            is_o2p = (cf_opt_level(e.compile_flags) >= 2u);
            if (tu_is_strict_c99(e) || fj_ro.type_id >= e.max_types) {
                if (d_lean_rej) d_lean_rej[jid] = 3u;
                continue;
            }
            const TypeRec& ft = e.types[fj_ro.type_id];
            if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > LEAN_MAX_ARGS) {
                if (d_lean_rej) d_lean_rej[jid] = 3u;
                continue;
            }
        }

        bool in_pch = ((fj_ro.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        const TokenStreamSoA& cts = in_pch ? pch_ts : ts;
        uint32_t bs = fj_ro.body_start;
        uint32_t be = fj_ro.body_end;
        uint8_t bad_rc = 0u;
        for (uint32_t p = bs; p <= be; p++) {
            uint8_t pk = __ldg(cts.d_kind + p);
            if (pk == TK_ASM && ext_mode && lean_asm_is_empty_barrier(cts, p, be)) continue;
            if (lean_tok_unsupported(pk, ext_mode, is_o2p)) { bad_rc = lean_classify_pre_tok(pk); break; }
            if (lean_tok_extra_unsupported(cts, p, be, pk, ext_mode)) { bad_rc = 10u; break; }
        }
        if (bad_rc != 0u) {
            if (d_lean_rej) d_lean_rej[jid] = bad_rc;
            continue;
        }

        if (is_dual) {
            if (atomicCAS(&d_job_par_id[jid], UINT32_MAX, 0xFFFFFFFCu) != UINT32_MAX) continue;
        }

        if (d_lean_stats) atomicAdd(&d_lean_stats[1], 1u);
        LeanCompiler lc;
        lc.kinds    = cts.d_kind;
        lc.offs     = cts.d_off;
        lc.lens     = cts.d_len;
        lc.vals     = cts.d_val;
        lc.flags    = cts.d_flags;
        lc.match    = cts.d_match;
        lc.src      = cts.d_src;
        lc.wave_src = ts.d_src;
        lc.pos      = bs;
        lc.end      = be + 1u;
        lc.env      = &d_envs[fj_ro.tu_id];
        lc.wb       = my_wb;
        lc.opt_lvl  = (uint8_t)cf_opt_level(lc.env->compile_flags);
        lc.is_kern  = (lc.env->compile_flags & CF_KERNEL_MODEL) != 0;
        lc.ext_mode = ext_mode;
        lc.bail     = false;
        lc.bail_reason = 0u;
        lc.in_pch    = in_pch;
        lc.track_loc = (d_ir_loc != nullptr);

        bool reuse_c = (fj_ro.tu_id == prev_tu);
        prev_tu = fj_ro.tu_id;
        if (lc.compile(fj_ro, reuse_c)) {
            uint32_t n = lc.a.pos;
            uint32_t off = atomicAdd(d_ir_bump, n);
            if (off + n <= ir_arena_cap) {
                IrOp* dst = d_ir_arena + off;
                IrOp* src_ops = my_wb->ops;
                for (uint32_t i = 0; i < n; i++) dst[i] = src_ops[i];
                if (d_ir_loc) {
                    uint32_t* dst_loc = d_ir_loc + off;
                    const uint32_t* src_loc = my_wb->loc_ops;
                    for (uint32_t i = 0; i < n; i++) dst_loc[i] = src_loc[i];
                }
                d_meta[jid] = {off, n, 0, 0};
                d_jobs[jid].error_code = 0;
                if (d_dbg_func_meta) {
                    uint32_t v_off = 0u, v_cnt = 0u;
                    if (d_dbg_vars && d_dbg_var_bump && lc.n_dbg_vars > 0u) {
                        uint32_t want = lc.n_dbg_vars;
                        uint32_t vo = atomicAdd(d_dbg_var_bump, want);
                        if (vo <= dbg_var_cap && want <= dbg_var_cap - vo) {
                            for (uint32_t vi = 0u; vi < want; vi++) d_dbg_vars[vo + vi] = my_wb->dbg_vars[vi];
                            v_off = vo;
                            v_cnt = want;
                        }
                    }
                    d_dbg_func_meta[jid] = {lc.dbg_decl_loc, v_off, v_cnt, 0u, 0u, 0u, {0, 0, 0}};
                }
                if (!is_dual) d_job_par_id[jid] = 0xFFFFFFFCu;
                if (d_lean_stats) atomicAdd(&d_lean_stats[0], 1u);
            } else if (is_dual && d_lean_bail && d_lean_bail_cnt) {
                uint32_t bi = atomicAdd(d_lean_bail_cnt, 1u);
                d_lean_bail[bi] = jid;
            }
        } else {
            if (is_dual && d_lean_bail && d_lean_bail_cnt) {
                uint32_t bi = atomicAdd(d_lean_bail_cnt, 1u);
                d_lean_bail[bi] = jid;
            }
            if (d_lean_rej) d_lean_rej[jid] = lean_map_bail_rej(lc.bail_reason);
            uint8_t sr_idx = (lc.bail_reason == 17u) ? 9u : (lc.bail_reason == 18u) ? 10u : (lc.bail_reason & 15u);
            if (d_lean_stats) atomicAdd(&d_lean_stats[2u + sr_idx], 1u);
        }
    }
}

namespace arch_d {

size_t lean_warp_buf_size() {
    return sizeof(LeanWarpBuf);
}

void launch_parse_lean(
    uint32_t lean_blocks,
    cudaStream_t stream,
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* d_envs,
    FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* d_next_lean,
    uint32_t* d_job_par_id,
    void* d_lean_bufs,
    IrOp* d_ir_arena,
    uint32_t* d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* d_meta,
    uint32_t lpw,
    uint32_t* d_lean_stats,
    uint32_t max_toks,
    uint32_t dual_mode,
    const uint32_t* d_front_cursor,
    uint32_t* d_lean_bail,
    uint32_t* d_lean_bail_cnt,
    uint32_t* d_ir_loc,
    DbgFuncMetaGPU* d_dbg_func_meta,
    DbgLocalVar* d_dbg_vars,
    uint32_t* d_dbg_var_bump,
    uint32_t dbg_var_cap,
    uint8_t* d_lean_rej,
    uint32_t ext_flags)
{
    static std::once_flag s_attr_once;
    std::call_once(s_attr_once, []() { gpu_prefer_max_l1(k_arch_d_parse_lean); });
    k_arch_d_parse_lean<<<lean_blocks, 64, 0, stream>>>(
        ts, pch_ts, d_envs, d_jobs, d_sorted_job_idx, num_jobs,
        d_next_lean, d_job_par_id, static_cast<LeanWarpBuf*>(d_lean_bufs),
        d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, lpw, d_lean_stats,
        max_toks, dual_mode, d_front_cursor, d_lean_bail, d_lean_bail_cnt,
        d_ir_loc, d_dbg_func_meta, d_dbg_vars, d_dbg_var_bump, dbg_var_cap,
        d_lean_rej, ext_flags);
}

} // namespace arch_d
