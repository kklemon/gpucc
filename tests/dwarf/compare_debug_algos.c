#include <stdint.h>
#include <stddef.h>

/*
 * Non-trivial C algorithms (dense switch jump tables, struct transforms,
 * IEEE-754 FP math, SIMD-vectorizable array loops, bit manipulation)
 * used to verify -fcompare-debug bit-identical .text codegen.
 */

struct Particle {
    float x, y, z;
    float vx, vy, vz;
    int kind;
    unsigned flags;
};

__attribute__((noinline))
int dense_switch_dispatch(int op, int a, int b) {
    int r = 0;
    switch (op) {
        case 0:  r = a + b; break;
        case 1:  r = a - b; break;
        case 2:  r = a * b; break;
        case 3:  r = (a ^ b) + 7; break;
        case 4:  r = (a & b) | (a << 2); break;
        case 5:  r = (a >> 1) + (b * 3); break;
        case 6:  r = (a * 5) - (b * 2); break;
        case 7:  r = (a + 13) ^ (b - 5); break;
        case 8:  r = a + (b << 3); break;
        case 9:  r = (a - b) * (a + 1); break;
        case 10: r = (a | 0x3f) - b; break;
        case 11: r = ((a + b) >> 2) + 19; break;
        default: r = a * 7 + b * 11; break;
    }
    return r;
}

__attribute__((noinline))
void saxpy_vectorizable(float * __restrict dst,
                        const float * __restrict x,
                        const float * __restrict y,
                        float alpha,
                        int n) {
    for (int i = 0; i < n; i++) {
        dst[i] = alpha * x[i] + y[i];
    }
}

__attribute__((noinline))
uint32_t int_dot_vectorizable(const uint32_t * __restrict a,
                              const uint32_t * __restrict b,
                              int n) {
    uint32_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

__attribute__((noinline))
double integrate_particles(struct Particle *pts, int n, float dt) {
    double energy = 0.0;
    for (int i = 0; i < n; i++) {
        pts[i].x += pts[i].vx * dt;
        pts[i].y += pts[i].vy * dt;
        pts[i].z += pts[i].vz * dt;
        if (pts[i].flags & 1u) {
            pts[i].vy -= 9.81f * dt;
        }
        int adj = dense_switch_dispatch(pts[i].kind & 15, i, (int)pts[i].flags);
        double v2 = (double)pts[i].vx * pts[i].vx
                  + (double)pts[i].vy * pts[i].vy
                  + (double)pts[i].vz * pts[i].vz;
        energy += 0.5 * v2 + (double)(adj & 255) * 0.01;
    }
    return energy;
}

__attribute__((noinline))
uint64_t crc_mix_loop(const uint8_t *buf, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)buf[i];
        h *= 0x100000001b3ULL;
        if ((i & 7u) == 0u) {
            h ^= (h >> 33);
        }
    }
    return h;
}
