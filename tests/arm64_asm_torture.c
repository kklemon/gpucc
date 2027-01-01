// AArch64 GNU assembly. The same functions are compiled separately with
// gpucc and Clang and called from a single native comparison program.
unsigned arm_flags(unsigned long a, unsigned long b) {
    int eq, ne, cs, cc, mi, pl, vs, vc, hi, ls, ge, lt, gt, le;
    asm("cmp %x[left],%x[right]"
        : "=@cceq"(eq), "=@ccne"(ne), "=@cccs"(cs), "=@cccc"(cc),
          "=@ccmi"(mi), "=@ccpl"(pl), "=@ccvs"(vs), "=@ccvc"(vc),
          "=@cchi"(hi), "=@ccls"(ls), "=@ccge"(ge), "=@cclt"(lt),
          "=@ccgt"(gt), "=@ccle"(le)
        : [left] "r"(a), [right] "r"(b));
    return eq | ne<<1 | cs<<2 | cc<<3 | mi<<4 | pl<<5 | vs<<6 |
           vc<<7 | hi<<8 | ls<<9 | ge<<10 | lt<<11 | gt<<12 | le<<13;
}

unsigned long arm_sum(unsigned long a, unsigned long b) {
    unsigned carry, negative;
    asm("adds %x0,%x0,%x3" : "+r"(a), "=@cccs"(carry), "=@ccmi"(negative) : "r"(b));
    return a ^ carry ^ (negative<<1);
}

unsigned arm_bits(unsigned x, unsigned y) {
    unsigned masked, carry, sign;
    int zero, both;
    asm("ands %w0,%w2,#0xff0" : "=r"(masked), "=@cceq"(zero) : "r"(x));
    asm("cmn %w1,%w2" : "=@cccs"(carry) : "r"(x), "r"(y));
    asm("tst %w1,%w2" : "=@ccne"(both) : "r"(x), "r"(y));
    asm("tst %w1,#0x8000\n\tcset %w0,ne" : "=r"(sign) : "r"(x) : "cc");
    return masked | zero | carry<<1 | both<<2 | sign<<3;
}

unsigned arm_choose(unsigned x) {
    // The read/write output also counts as an implicit input for %l3.
    asm goto("adds %w0,%w0,#1\n\tb.eq %l[zero]\n\ttbnz %w0,#8,%l3"
             : "+r"(x) : : "cc" : zero, high);
    return x;
zero:
    return x+200;
high:
    return x+300;
}

unsigned long arm_edges(unsigned long x) {
    int zero;
    asm volatile goto("adds %x0,%x0,#1\n\tb.eq %l[last]\n\t"
                      "tbz %x0,#63,%l[low]\n\tcbnz %x0,%l[other]"
                      : "+r"(x), "=@cceq"(zero) : : : last, low, other);
    return 0;
last:
    return x+zero+1;
low:
    return x+zero+2;
other:
    return x+zero+3;
}

int arm_gate(unsigned x) {
    asm goto("cbz %w0,%l1\n\tb 1f\n\tb %l[other]\n1:\n\ttbz %w0,#1,%l[other]"
             : : "r"(x) : : other);
    return 3;
other:
    return 9;
}

unsigned arm_repeat(unsigned count) {
    unsigned result = 0;
again:
    asm goto("add %w0,%w0,#3\n\tsubs %w1,%w1,#1\n\tb.ne %l[again]"
             : "+r"(result), "+r"(count) : : "cc" : again);
    return result;
}

unsigned arm_vla(unsigned count, unsigned n) {
    unsigned total = 0;
again:
    {
        volatile unsigned storage[n];
        storage[n-1] = count;
        total += storage[n-1];
        asm goto("subs %w0,%w0,#1\n\tb.eq %l[done]\n\tb %l[again]"
                 : "+r"(count) : : "cc" : done, again);
    }
done:
    return total;
}
