#include "calc.h"

int g_calc_bias = 17;

int calc_add(int a, int b) {
    return a + b + g_calc_bias;
}
