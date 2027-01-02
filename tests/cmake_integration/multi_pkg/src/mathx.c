#include "core.h"
#include "mathx.h"
#include <math.h>

static int g_mathx_inited = 0;

static __attribute__((constructor)) void mathx_init(void) {
    g_mathx_inited = 1;
}

int mathx_internal_secret(int x) {
    return x + 5;
}

MATHX_API int mathx_ctor_ready(void) {
    return g_mathx_inited;
}

MATHX_API int mathx_eval(int x) {
    return core_magic_add(x) + core_mix(x, mathx_internal_secret(x));
}

MATHX_API double mathx_hypot_scaled(double a, double b) {
    return sqrt(a * a + b * b);
}
