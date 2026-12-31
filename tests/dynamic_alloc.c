/* Check the lifetime and alignment of function-local dynamic storage. */
#include <stdint.h>

struct Buffers { unsigned char *first, *second; };

int plain_leaf(void) { return 8; }

int unevaluated_leaf(void) {
    return _Generic(__builtin_alloca(17), void *: 8, default: 0);
}

static int fixed_buffer(int n) {
    volatile unsigned char buf[32];
    buf[n & 31] = 42;
    return buf[n & 31];
}

static int vla_only(int n) {
    volatile unsigned char buf[n];
    buf[n - 1] = 42;
    return buf[n - 1];
}

static int check(int n) {
    struct Buffers b;
    b.first = __builtin_alloca(n);
    b.first[n - 1] = 41;
    unsigned char vla[n];
    vla[1] = 7;
    b.second = 3 + (unsigned char *)__builtin_alloca(n + 3);
    b.second[0] = 11;
    if (((uintptr_t)b.first & 15) || ((uintptr_t)(b.second - 3) & 15))
        return 1;
    for (int i = 1; i < n; ++i) {
        unsigned char *p = __builtin_alloca(i);
        p[i - 1] = 9;
        if (p[i - 1] + b.first[n - 1] + b.second[0] + vla[1] + plain_leaf() != 76)
            return 2;
    }
    return 0;
}

int main(int argc, char **argv) {
    (void)argv;
    if (unevaluated_leaf() != plain_leaf() || fixed_buffer(argc) != vla_only(32 + argc))
        return 3;
    return check(32 + argc);
}
