#include "calc.h"

const char *g_calc_tag = "libcalc-v1";

int calc_mul_offset(int a, int b) {
    return a * b + g_calc_bias;
}
