#include "abi.h"
#include <stdarg.h>

struct Vec3 vec3_scale_add(struct Vec3 a, struct Vec3 b, float scale) {
    struct Vec3 out;
    out.x = a.x + b.x * (double)scale;
    out.y = a.y + b.y * (double)scale;
    out.z = a.z + b.z * (double)scale;
    return out;
}

int sum_varargs(int count, ...) {
    va_list ap;
    va_start(ap, count);
    int total = 0;
    for (int i = 0; i < count; i++) {
        total += va_arg(ap, int);
    }
    va_end(ap);
    return total;
}

int apply_cb(int n, int (*cb)(int, int), int seed) {
    int acc = seed;
    for (int i = 1; i <= n; i++) {
        acc = cb(acc, i);
    }
    return acc;
}
