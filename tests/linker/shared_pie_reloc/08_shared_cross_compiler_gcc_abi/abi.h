#ifndef ABI_H
#define ABI_H

struct Vec3 {
    double x;
    double y;
    double z;
};

struct Vec3 vec3_scale_add(struct Vec3 a, struct Vec3 b, float scale);
int sum_varargs(int count, ...);
int apply_cb(int n, int (*cb)(int, int), int seed);

#endif
