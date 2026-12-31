/* Check the lifetime and alignment of function-local dynamic storage. */
#include <stdint.h>

struct Buffers { unsigned char *first, *second; };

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
        if (p[i - 1] + b.first[n - 1] + b.second[0] + vla[1] != 68)
            return 2;
    }
    return 0;
}

int main(int argc, char **argv) {
    (void)argv;
    return check(32 + argc);
}
