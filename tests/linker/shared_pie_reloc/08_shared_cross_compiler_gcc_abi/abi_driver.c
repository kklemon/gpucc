#include "abi.h"
#include <stdio.h>

static int mul_cb(int acc, int i) {
    return acc * i;
}

int main(void) {
    struct Vec3 a = { 1.5, 2.0, 2.5 };
    struct Vec3 b = { 3.0, 4.5, 6.0 };
    struct Vec3 r = vec3_scale_add(a, b, 2.0f);
    int s = sum_varargs(5, 10, 11, 12, 13, 9);
    int c = apply_cb(5, mul_cb, 1);
    printf("vec=%.1f,%.1f,%.1f var=%d cb=%d\n", r.x, r.y, r.z, s, c);
    int ok = (r.x == 7.5 && r.y == 11.0 && r.z == 14.5 && s == 55 && c == 120);
    return ok ? 0 : 1;
}
