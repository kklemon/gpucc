#include "calc.h"
#include <stdio.h>

int main(void) {
    int a = calc_add(10, 20);
    g_calc_bias = 5;
    int m = calc_mul_offset(6, 7);
    printf("tag=%s add=%d mul=%d\n", g_calc_tag, a, m);
    return (a == 47 && m == 47) ? 0 : 1;
}
