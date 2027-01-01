#pragma once
#include "ir.hpp"

namespace k64 {
// Slots contain zero-extended i1..i64 values, including narrow ABI
// arguments. Only signed consumers sign-extend. x9-x13 are private to
// one operation. x0-x7 stay live across argument staging.
struct Encoder {
    Packet p;
    void emit(U w) { if (p.count < 28) p.word[p.count] = w; ++p.count; }
    void ref(U id) {
        p.at[p.fixups] = p.count;
        p.symbol[p.fixups++] = id;
    }
    void imm(U r, Wide v) {
        emit(0xd2800000 | (U(v & 65535)<<5) | r);
        for (U n=1; n<=3; ++n) {
            U part = U(v>>(n*16)) & 65535;
            if (part) emit(0xf2800000 | (n<<21) | (part<<5) | r);
        }
    }
    void get(Arg a, U r) {
        switch (a.type) {
        case Reg: emit(0xaa0003e0|(a.id<<16)|r); break;
        case Zero: emit(0xaa1f03e0|r); break;
        case Slot: emit(0xf94003e0 | (a.id<<7) | r); break; // ldr xN,[sp,#id]
        case Frame: emit(0x910003e0 | (a.id<<10) | r); break;
        case Symbol:
            ref(a.id);
            emit(0x90000000|r);
            emit(0x91000000|(r<<5)|r);
            if (a.value) {
                imm(13,a.value);
                emit(0x8b0d0000|(r<<5)|r);
            }
            break;
        case Immediate: imm(r,a.value); break;
        }
    }
    void extend(U r, U n, bool sign) {
        if (n && n < 64) emit((sign ? 0x93400000 : 0xd3400000) | ((n-1)<<10) | (r<<5) | r);
    }
    void save(U offset, U r, U n) {
        if (offset>=reg_base) {
            U dst=offset-reg_base;
            if (n && n<64) emit(0xd3400000|((n-1)<<10)|(r<<5)|dst);
            else if (r==12 || (r==9 && p.count==1)) p.word[p.count-1]=(p.word[p.count-1]&~31u)|dst;
            else emit(0xaa0003e0|(r<<16)|dst);
            return;
        }
        extend(r,n,false);
        emit(0xf90003e0|(offset<<7)|r);
    }
    void binary(U base) { emit(base | (10<<16) | (9<<5) | 12); }
    void lower(Op op) {
        p.count = p.branch = p.fixups = 0;
        U w = op.bits, k = op.kind, aux = op.aux;
        switch (k) {
        case Enter:
            if (aux==0xffffffffu) return;
            emit(0xa9bf7bfd); emit(0x910003fd);
            if (aux) emit(0xd10003ff|(aux<<10));
            return;
        case Incoming:
            if (aux<8) emit(0xaa0003e9|(aux<<16));
            else emit(0xf94003a9 | ((aux-6)<<10)); // [fp,16+stack offset]
            save(op.dst,9,w); return;
        case Pass:
            get(op.a,aux<8 ? aux : 9);
            if (aux>=8) save((aux-8)*8,9,64);
            return;
        case Call:
            if (op.a.type==Symbol && !op.a.value) {
                ref(op.a.id); emit(0x94000000);
            } else { get(op.a,9); emit(0xd63f0120); }
            if (w) save(op.dst,0,w);
            return;
        case Return:
            if (w) get(op.a,0);
            if (!aux) { emit(0x910003bf); emit(0xa8c17bfd); }
            emit(0xd65f03c0); return;
        case JumpZero: get(op.a,9); emit(0xb5000049); // cbnz x9, +8
            // fall through
        case Jump: p.branch = p.count+1; emit(0x14000000); return;
        case Trap: emit(0xd4210000); return;
        case Barrier: {
            const U code[]={0xd5033bbf,0xd50339bf,0xd5033a9f,0xd5033b9f,0xd5033fdf,0xd50343df,0xd50343ff};
            emit(code[aux]); return;
        }
        case ReadSys: emit(aux ? 0xd53b422c : 0xd538410c); save(op.dst,12,w); return;
        case WriteSys: get(op.a,9); emit(0xd51b4229); return;
        }
        // Use assigned registers directly when no destructive extension
        // is needed. Fuse small pointer displacements with their addition.
        bool small = op.b.type==Immediate && op.b.value<=4095;
        if (k==Add || k==Sub || k==Mul || k==And || k==Or || k==Xor ||
            k==Shl || k==LShr || k==BitClear) {
            U rn=op.a.type==Reg ? op.a.id : 9;
            if (rn==9) get(op.a,rn);
            if ((k==Add || k==Sub) && small) {
                emit((k==Add ? 0x91000000u : 0xd1000000u)|(U(op.b.value)<<10)|(rn<<5)|12);
            } else {
                U rm=op.b.type==Reg ? op.b.id : 10;
                if (rm==10) get(op.b,rm);
                U base=k==Add ? 0x8b000000u : k==Sub ? 0xcb000000u : k==Mul ? 0x9b007c00u :
                    k==And ? 0x8a000000u : k==Or ? 0xaa000000u : k==Xor ? 0xca000000u :
                    k==Shl ? 0x9ac02000u : k==LShr ? 0x9ac02400u : 0x8a200000u;
                emit(base|(rm<<16)|(rn<<5)|12);
            }
            save(op.dst,12,w); return;
        }
        get(op.a,9);
        if (k==Move || k==Extend) {
            if (k==Extend) extend(9,aux,true);
            save(op.dst,9,w); return;
        }
        if (k==Load || k==Store || k==Release || k==Acquire) {
            U sz = w>32 ? 3 : w>16 ? 2 : w>8 ? 1 : 0;
            if (k==Load || k==Acquire) {
                emit((sz<<30)|(k==Load ? 0x3940012c : 0x08dffd2c));
                save(op.dst,12,w==1 ? 1 : 64);
            } else {
                get(op.b,10);
                emit((sz<<30)|(k==Store ? 0x3900012a : 0x089ffd2a));
            }
            return;
        }
        bool signedOp = k==SDiv || k==SRem || k==AShr || k==Max || k==Min ||
                        (k==Compare && aux>=38);
        if (signedOp) extend(9,w,true);
        if (k!=Clz && k!=Ctz && k!=Pop && k!=Bswap) get(op.b,10);
        if (signedOp && k!=AShr) extend(10,w,true);
        switch (k) {
        case UDiv: case SDiv: case URem: case SRem:
            binary(signedOp ? 0x9ac00c00 : 0x9ac00800);
            if (k==URem || k==SRem) emit(0x9b0aa58c); // msub x12,x12,x10,x9
            break;
        case AShr: binary(0x9ac02800); break;
        case Index:
            imm(11,aux);
            emit(0x9b0b254c); // madd x12,x10,x11,x9
            break;
        case Select:
            get(op.c,11); emit(0xf100013f); emit(0x9a8b114c); break;
        case Compare: {
            // LLVM icmp predicates EQ,NE,UGT,UGE,ULT,ULE,SGT,SGE,SLT,SLE.
            const U cond[] = {0,1,8,2,3,9,12,10,11,13};
            emit(0xeb0a013f);
            emit(0x9a9f07ec | ((cond[aux-32]^1)<<12));
            w = 64; // CSET already produced a zero-extended boolean.
            break;
        }
        case Max: case Min: case UMax: case UMin: {
            U cond = k==Max ? 12 : k==Min ? 11 : k==UMax ? 8 : 3;
            emit(0xeb0a013f); emit(0x9a8a012c|(cond<<12)); break;
        }
        case USubSat: emit(0xeb0a012c); emit(0x9a9f218c); break;
        case Pop:
            // SWAR count, without touching the kernel's SIMD state.
            emit(0xd341fd2a); emit(0x9200f14a); emit(0xcb0a0129);
            emit(0xd342fd2a); emit(0x9200e529); emit(0x9200e54a);
            emit(0x8b0a0129); emit(0x8b491129); emit(0x9200cd29);
            emit(0xb200c3ea); emit(0x9b0a7d2c); emit(0xd378fd8c); break;
        case Bswap: emit(w==64 ? 0xdac00d2c : w==32 ? 0x5ac0092c : 0x5ac0052c); break;
        case Ctz:
            if (w<64) { imm(10,Wide(1)<<w); emit(0xaa0a0129); }
            emit(0xdac00129); emit(0xdac0112c); break;
        case Clz: emit(0xdac0112c);
            if (w<64) emit(0xd100018c|((64-w)<<10));
            break;
        case Rotate:
            if (aux) emit(0xcb0a03ea);
            binary(w==32 ? 0x1ac02c00 : 0x9ac02c00); break;
        default: p.count = 100; return;
        }
        save(op.dst,12,w);
    }
};
} // namespace k64

#ifdef __METAL_VERSION__
kernel void kernel_a64(device const k64::Op* ops [[buffer(0)]],
                       device k64::Packet* packets [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    k64::Encoder encoder;
    encoder.lower(ops[i]);
    packets[i] = encoder.p;
}
#endif
