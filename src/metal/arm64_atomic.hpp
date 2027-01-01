// Inside ArmFlowParser. Apple Silicon implements the AArch64 Large System
// Extensions. Operate on naturally aligned integer and pointer objects.
// Memory orders 0..5 are relaxed, consume, acquire, release, acq_rel, seq_cst.
bool atomic_fence(uint32_t code) {
    uint32_t order = 5;
    if (!(code & ARM_SYNC) && !constant_argument(order)) return false;
    if (!p.take(TK_RPAREN)) return false;
    // No instruction scheduling across builtin calls. A signal fence
    // only orders compiler operations, a thread fence also orders the CPU.
    if (order && (code & ARM_ATOMIC_KIND) == ARM_FENCE &&
        !p.emit(order <= 2 ? 0xd50339bfu : 0xd5033bbfu)) return false;
    p.values[p.depth] = {8+p.depth,ARM_VOID};
    ++p.depth;
    return true;
}

// CAS returns the old value in the expected register. Preserve the
// original bits to determine success and write back *expected only on
// failure. Use strong CAS even when a spurious failure would be allowed.
__attribute__((noinline)) bool atomic_compare(uint32_t code, uint32_t i, uint32_t t,
                                              uint32_t access, bool acquire, bool release) {
    bool sync = code & ARM_SYNC;
    uint32_t r = 8+i, expected = r+1, desired = r+2, bytes = arm_size(t);
    uint32_t sf = bytes == 8 ? 0x80000000u : 0;
    if (!p.convert(i+2,t)) return false;
    if (sync) {
        if (!p.convert(i+1,t)) return false;
        if (bytes < 4) {
            if (!p.emit(0x53000010u | ((bytes*8-1) << 10) | (expected << 5))) return false;
        } else if (!p.emit(sf | 0x2a0003f0u | (expected << 16))) return false;
    } else {
        if (p.values[i+1].type != arm_pointer_to(t) ||
            !memory(false,bytes < 4 ? t|1u : t,16,expected)) return false;
    }
    if (!p.emit(sf | 0x2a1003f1u) ||
        !p.emit(0x08b07c00u | access | (acquire ? 0x00400000u : 0u) |
                (release ? 0x8000u : 0u) | desired)) return false;
    if ((code & ARM_ATOMIC_KIND) == ARM_CAS_VALUE)
        return p.emit(sf | 0x2a1003e0u | r);
    if (!p.emit(sf | 0x6b11021fu)) return false; // cmp w16,w17
    if (!sync && (!p.emit(0x54000040u) || !memory(true,t,16,expected))) return false;
    return p.emit(0x1a9f17e0u | r); // cset wN,eq
}

__attribute__((noinline)) bool atomic_rmw(uint32_t code, uint32_t i, uint32_t t,
                                          uint32_t access, bool acquire, bool release) {
    uint32_t kind = code & ARM_ATOMIC_KIND, r = 8+i, src = r+1;
    uint32_t sf = arm_wide(t) ? 0x80000000u : 0;
    if (kind == ARM_TEST_SET) {
        if (!p.emit(0x52800030u)) return false; // mov w16,#1
        src = 16;
    } else if (t >= ARM_PTR && kind != ARM_SWAP) {
        // C11 fetch and ordinary pointer expressions count elements.
        // GNU __atomic and __sync use byte offsets even on typed pointers.
        if ((kind != ARM_ADD && kind != ARM_SUB) || p.values[i+1].type >= ARM_VOID ||
            !p.convert(i+1,ARM_LONG)) return false;
        if (code & ARM_C11) {
            uint32_t stride = size_of(arm_pointee(t));
            if (!stride) return false;
            if (stride != 1 &&
                (!p.emit(0xd2800010u | ((stride & 65535) << 5)) ||
                 (stride > 65535 && !p.emit(0xf2a00010u | ((stride >> 16) << 5))) ||
                 !p.emit(0x9b107c00u | (src << 5) | src))) return false;
        }
    } else if (!p.convert(i+1,t)) return false;
    if (kind == ARM_NAND) {
        // NAND has no LSE opcode. Retry the exclusive sequence until
        // STXR succeeds. Argument registers are free after the prologue.
        return p.emit(0x085f7c10u | access | (acquire ? 0x8000u : 0u)) &&
               p.emit(sf | 0x0a000211u | (src << 16)) && p.emit(sf | 0x2a3103f1u) &&
               p.emit(0x08077c11u | access | (release ? 0x8000u : 0u)) &&
               p.emit(0x35ffff87u) && // cbnz w7,.-16
               p.emit(sf | 0x2a0003e0u | ((code & ARM_AFTER ? 17u : 16u) << 16) | r);
    }
    uint32_t op = 0, combine = 0x0b000000u;
    if (kind == ARM_SUB || kind == ARM_AND) {
        // LDADD with a negated value, or LDCLR with a complemented mask.
        if (!p.emit(sf | (kind == ARM_SUB ? 0x4b0003f0u : 0x2a2003f0u) | (src << 16))) return false;
        src = 16;
    }
    if (kind == ARM_AND) { op = 1; combine = 0x0a200000u; }
    else if (kind == ARM_XOR) { op = 2; combine = 0x4a000000u; }
    else if (kind == ARM_OR) { op = 3; combine = 0x2a000000u; }
    else if (kind == ARM_SWAP || kind == ARM_TEST_SET) op = 8;
    else if (kind != ARM_ADD && kind != ARM_SUB) return false;
    if (!p.emit(0x38200000u | access | (acquire ? 0x00800000u : 0u) |
                (release ? 0x00400000u : 0u) | (src << 16) | (op << 12) | r)) return false;
    if (kind == ARM_TEST_SET)
        return p.emit(0x7100001fu | (r << 5)) && p.emit(0x1a9f07e0u | r);
    return !(code & ARM_AFTER) || p.emit(sf | combine | (src << 16) | (r << 5) | r);
}

// Apple Silicon uses aligned LDP/STP for 16-byte atomic transfers (LSE2).
// CASP takes even/odd register pairs. Keep the expected value in x0:x1,
// the operand in x2:x3, the original bits in x4:x5 and the update in x6:x7.
__attribute__((noinline)) bool pair_atomic(uint32_t code, uint32_t i, uint32_t t,
                                          uint32_t order, bool implicit) {
    uint32_t kind = code & ARM_ATOMIC_KIND, r = 8+i, addr = r << 5;
    bool sync = code & ARM_SYNC;
    if (kind == ARM_LOAD) {
        if ((order > 2 && order != 5) || !p.emit(0xa9400400u | addr) ||
            (order && !p.emit(order == 5 ? 0xd5033bbfu : 0xd50339bfu))) return false;
    } else if (kind == ARM_STORE || kind == ARM_CLEAR) {
        if ((kind == ARM_CLEAR && !sync) || (order && order != 3 && order != 5)) return false;
        if (kind == ARM_STORE && !pair_load(i+1,0)) return false;
        if ((order && !p.emit(0xd5033bbfu)) ||
            !p.emit((kind == ARM_CLEAR ? 0xa9007c1fu : 0xa9000400u) | addr) ||
            (order == 5 && !p.emit(0xd5033bbfu))) return false;
        if (!implicit) {
            p.depth = i+1;
            p.values[i] = {r,ARM_VOID};
            return true;
        }
    } else {
        uint32_t casp = 0x48207c00u | addr | ((order && order != 3) ? 0x00400000u : 0) |
                        (order >= 3 ? 0x8000u : 0);
        bool compare = kind == ARM_CAS || kind == ARM_CAS_VALUE;
        if (compare) {
            if (sync) {
                if (!pair_load(i+1,0)) return false;
            } else if (p.values[i+1].type != arm_pointer_to(t) ||
                       !p.emit(0xa9400400u | ((r+1) << 5))) return false;
            if (!pair_load(i+2,2)) return false;
        } else if (kind == ARM_TEST_SET || !pair_load(i+1,2) || !p.emit(0xa9400400u | addr)) return false;
        uint32_t loop = p.used;
        if (!p.emit(0xaa0003e4u) || !p.emit(0xaa0103e5u)) return false;
        if (kind == ARM_ADD || kind == ARM_SUB) {
            uint32_t sub = kind == ARM_SUB ? 0x40000000u : 0;
            if (!p.emit(sub | 0xab020006u) || !p.emit(sub | 0x9a030027u)) return false;
        } else if (kind >= ARM_AND && kind <= ARM_NAND) {
            uint32_t op = kind == ARM_OR ? 0xaa000000u : kind == ARM_XOR ? 0xca000000u : 0x8a000000u;
            if (!p.emit(op | 0x20006u) || !p.emit(op | 0x30027u)) return false;
            if (kind == ARM_NAND && (!p.emit(0xaa2603e6u) || !p.emit(0xaa2703e7u))) return false;
        } else if (!compare && kind != ARM_SWAP) return false;
        if (!p.emit(casp | (compare || kind == ARM_SWAP ? 2u : 6u)) ||
            !p.emit(0xeb04001fu) || !p.emit(0xfa450020u)) return false;
        if (kind == ARM_CAS) {
            if (!sync && (!p.emit(0x54000040u) || !p.emit(0xa9000400u | ((r+1) << 5)))) return false;
            p.depth = i+1;
            p.values[i] = {r,ARM_BOOL};
            return p.emit(0x1a9f17e0u | r);
        }
        // A failed CASP supplies the newly observed bits for the next
        // attempt. Explicit compare-exchange performs only one attempt.
        if (!compare && !p.emit(0x54000001u | (((loop-p.used) & 0x7ffffu) << 5))) return false;
        if ((code & ARM_AFTER) && (!p.emit(0xaa0603e0u) || !p.emit(0xaa0703e1u))) return false;
    }
    // read(i) may be loading the left operand after the right operand
    // has already been evaluated. Preserve the higher expression slots.
    if (kind != ARM_LOAD) p.depth = i+1;
    return pair_result(i,t);
}

__attribute__((noinline)) bool atomic_access(uint32_t code, uint32_t i) {
    uint32_t ptr = p.values[i].type, kind = code & ARM_ATOMIC_KIND;
    if (ptr < ARM_PTR || arm_callback(ptr) || arm_record(ptr)) return false;
    uint32_t t = arm_pointee(ptr), r = 8+i;
    bool sync = code & ARM_SYNC;
    if (code & ARM_C11) {
        if (!atomic_object(t)) return false;
        t = value_type(t);
    } else if (atomic_object(t)) return false;
    bool wide = integer128(t);
    if (arm_fp(t) || t == ARM_VOID || (arm_record(t) && !wide)) return false;
    if ((kind == ARM_TEST_SET || (kind == ARM_CLEAR && !sync)) && arm_size(t) != 1) return false;
    if (kind >= ARM_ADD && (t == ARM_BOOL || (t >= ARM_PTR && !wide && kind != ARM_ADD && kind != ARM_SUB))) return false;
    uint32_t order = kind == ARM_CLEAR ? 3u : 5u;
    if (code & ARM_INIT) order = 0;
    else if (!sync) {
        uint32_t weak, failure;
        if (kind == ARM_CAS && !(code & ARM_C11) && (!p.take(TK_COMMA) || !constant_argument(weak,1))) return false;
        if (!p.take(TK_COMMA) || !constant_argument(order)) return false;
        if (kind == ARM_CAS) {
            if (!p.take(TK_COMMA) || !constant_argument(failure) || failure == 3 || failure == 4 ||
                failure > order || (order == 3 && failure)) return false;
        }
    }
    if (!p.take(TK_RPAREN)) return false;
    if (wide) return pair_atomic(code,i,t,order,false);
    bool acquire = order && order != 3, release = order >= 3;
    uint32_t bytes = arm_size(t), width = bytes == 8 ? 3u : bytes == 4 ? 2u : bytes == 2 ? 1u : 0u;
    uint32_t access = (width << 30) | (r << 5), result = t;
    bool store = kind == ARM_STORE || kind == ARM_CLEAR;
    if (store || kind == ARM_LOAD) {
        if (order && order != 5 && (store ? order != 3 : order > 2)) return false;
        if (kind == ARM_STORE && !p.convert(i+1,t)) return false;
        uint32_t reg = kind == ARM_CLEAR ? 31u : store ? r+1 : r;
        if (order) {
            if (!p.emit((store ? 0x089ffc00u : 0x08dffc00u) | access | reg)) return false;
        } else if (!memory(store,t,reg,r)) return false;
        if (store) result = ARM_VOID;
    } else if (kind == ARM_CAS || kind == ARM_CAS_VALUE) {
        if (!atomic_compare(code,i,t,access,acquire,release)) return false;
        if (kind == ARM_CAS) result = ARM_BOOL;
    } else {
        if (!atomic_rmw(code,i,t,access,acquire,release)) return false;
        if (kind == ARM_TEST_SET) result = ARM_BOOL;
    }
    p.depth = i+1;
    p.values[i] = {r,bytes < 4 && result != ARM_VOID && result != ARM_BOOL ? uint32_t(ARM_INT) : result};
    return result == ARM_VOID || p.convert(i,result);
}


// Implicit accesses to C11 atomic lvalues are sequentially
// consistent. Read-modify-write expressions must issue one LSE operation.
__attribute__((noinline)) bool implicit_atomic(uint32_t i, uint32_t t, uint32_t op, bool postfix = false) {
    t = value_type(t);
    if (integer128(t)) {
        uint32_t code = op | ((postfix || op == ARM_STORE || op == ARM_LOAD) ? 0u : uint32_t(ARM_AFTER));
        return pair_atomic(code,i,t,5,true);
    }
    uint32_t bytes = arm_size(t), width = bytes == 8 ? 3u : bytes == 4 ? 2u : bytes == 2 ? 1u : 0u;
    uint32_t r = i+8, access = (width << 30) | (r << 5);
    if (op == ARM_LOAD) {
        if (!p.emit(0x08dffc00u | access | r)) return false;
    } else if (op == ARM_STORE) {
        if (!p.convert(i+1,t) || !p.emit(0x089ffc00u | access | (r+1)) ||
            !p.emit(0xaa0003e0u | ((r+1) << 16) | r)) return false;
    } else {
        if (t == ARM_BOOL || !atomic_rmw(op | ARM_C11 | (postfix ? 0u : uint32_t(ARM_AFTER)),i,t,access,true,true))
            return false;
    }
    if (op != ARM_LOAD) p.depth = i+1;
    p.values[i] = {r, bytes < 4 ? uint32_t(ARM_INT) : t};
    return p.convert(i,t);
}
