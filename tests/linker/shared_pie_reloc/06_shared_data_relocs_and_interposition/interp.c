#include "interp.h"

static int fn_inc(int x) { return x + 1; }
static int fn_dbl(int x) { return x * 2; }

static struct Ops g_ops = { "ops-vtable", fn_inc, fn_dbl };
static const char *g_tags[2] = { "alpha", "beta" };

__attribute__((visibility("default"))) int hookable(void) {
    return 10;
}

__attribute__((visibility("hidden"))) int internal_only(void) {
    return 20;
}

__attribute__((visibility("default"))) int call_both(void) {
    return hookable() + internal_only();
}

__attribute__((visibility("default"))) const struct Ops *get_ops(void) {
    return &g_ops;
}

__attribute__((visibility("default"))) const char *get_tag(int idx) {
    return g_tags[idx & 1];
}
