#include <stdint.h>
#include <stdio.h>

/*
 * Mega-function register allocator torture test:
 * Exercises >4K IR ops (bshift >= 6), bucket-CSR jump closure, O(1) interior
 * bucket theorem, coalesced CSR dead-gap live-interval splitting, must-def
 * diamond closure, 16x sub-bucket busy masks, sorted SMEM overlap checks,
 * Batcher Odd-Even Mergesort, and 27-lane 512-bit occupancy-mask packing
 * across GP caller/callee-saved, XMM, narrow u8/u16/s32, and call-crossing intervals.
 */

static uint64_t __attribute__((noinline)) ext_mix(uint64_t a, uint64_t b, double d) {
    uint64_t x = a * 0x9E3779B97F4A7C15ULL ^ (b + 0xBF58476D1CE4E5B9ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (uint64_t)(int64_t)(d * 13.0);
    return x ^ (x >> 27);
}

#define VM_ARM(K) \
    case (K): { \
        int32_t s32_a = (int32_t)(v0 ^ ((K) * 17)); \
        int32_t s32_b = (int32_t)(v1 + ((K) * 31)); \
        uint8_t u8_t  = (uint8_t)((s32_a ^ s32_b) & 0xFF); \
        uint16_t u16_t = (uint16_t)((s32_a + s32_b + u8_t) & 0xFFFF); \
        uint64_t t0, t1, t2, t3; \
        if ((s32_a & 3) == 0) { \
            t0 = (uint64_t)(uint32_t)(s32_a + 11) * 3ULL + u16_t; \
            t1 = (uint64_t)(uint32_t)(s32_b - 7) ^ (uint64_t)u8_t; \
        } else if ((s32_a & 3) == 1) { \
            t0 = (uint64_t)(uint32_t)(s32_b * 5 + (K)) + u8_t; \
            t1 = (uint64_t)(uint32_t)(s32_a ^ 0x55AA) + u16_t; \
        } else { \
            t0 = (uint64_t)(uint32_t)(s32_a - s32_b + (K)); \
            t1 = (uint64_t)(uint32_t)(s32_a + s32_b + 19); \
        } \
        t2 = t0 ^ (t1 << 7) ^ (t1 >> 3); \
        t3 = (t2 + (uint64_t)u16_t) * ((K) | 1ULL); \
        double fd0 = f_acc + (double)(s32_a & 63) * 0.25; \
        double fd1 = fd0 * 1.125 - (double)u8_t * 0.0625; \
        if (((K) & 7) == 3) { \
            t3 = ext_mix(t3, t2, fd1); \
        } \
        int k_inner = 0; \
        while (k_inner < 4) { \
            t0 += (t3 ^ (uint64_t)k_inner) + (uint64_t)u8_t; \
            t1 ^= (t0 >> 5) + (uint64_t)u16_t; \
            fd0 += fd1 * 0.03125; \
            k_inner++; \
        } \
        acc ^= t0 + t1 + t2 + t3 + (uint64_t)(int64_t)(fd0 * 4.0); \
        f_acc = fd0 * 0.5 + fd1 * 0.25; \
        v0 = (v0 * 1103515245ULL + 12345ULL) ^ t1; \
        v1 = (v1 * 6364136223846793005ULL + 1ULL) ^ t0; \
        break; \
    }

#define VM_ARM8(B) \
    VM_ARM((B)+0) VM_ARM((B)+1) VM_ARM((B)+2) VM_ARM((B)+3) \
    VM_ARM((B)+4) VM_ARM((B)+5) VM_ARM((B)+6) VM_ARM((B)+7)

static uint64_t __attribute__((noinline)) mega_vm_exec(const uint8_t *prog, int len, uint64_t seed) {
    uint64_t acc = seed ^ 0x123456789ABCDEF0ULL;
    uint64_t v0 = seed + 17ULL, v1 = seed * 31ULL + 7ULL;
    uint64_t v2 = seed ^ 0xCAFEBABEULL, v3 = seed + 99ULL;
    uint64_t v4 = seed * 13ULL, v5 = seed ^ 0xDEADBEEFULL;
    double f_acc = 1.5;
    uint32_t lea_buf[4] = {1u, 2u, 3u, 4u};
    uint32_t *volatile p_lea = &lea_buf[0];

    for (int pc = 0; pc < len; pc++) {
        uint8_t op = prog[pc] & 63u;
        p_lea[pc & 3] ^= (uint32_t)acc;
        switch (op) {
            VM_ARM8(0)
            VM_ARM8(8)
            VM_ARM8(16)
            VM_ARM8(24)
            VM_ARM8(32)
            VM_ARM8(40)
            VM_ARM8(48)
            VM_ARM8(56)
            default:
                acc ^= v2 + v3;
                break;
        }
        v2 ^= v0 + (uint64_t)p_lea[pc & 3];
        v3 += v1 ^ v4;
        v4 = (v4 << 3) ^ (v5 >> 2) ^ acc;
        v5 += v2 ^ v3;
    }
    return acc ^ v0 ^ v1 ^ v2 ^ v3 ^ v4 ^ v5 ^ (uint64_t)(int64_t)(f_acc * 1024.0);
}

int main(void) {
    uint8_t prog[256];
    for (int i = 0; i < 256; i++) {
        prog[i] = (uint8_t)((i * 37 + 13) & 63);
    }
    uint64_t h1 = mega_vm_exec(prog, 256, 0x0123456789ABCDEFULL);
    uint64_t h2 = mega_vm_exec(prog, 192, h1);
    printf("%016llx %016llx\n", (unsigned long long)h1, (unsigned long long)h2);
    return 0;
}
