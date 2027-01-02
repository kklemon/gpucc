#include "plug.h"
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

int host_service_fn(int x) {
    return x * 3 + 5;
}

typedef int (*fn_t)(int);

int main(void) {
    void *h = dlopen("./libplug.so", RTLD_NOW);
    if (!h) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }
    fn_t f_alpha = (fn_t)dlsym(h, "plug_alpha");
    fn_t f_beta  = (fn_t)dlsym(h, "plug_beta");
    fn_t f_gamma = (fn_t)dlsym(h, "plug_gamma");
    fn_t f_delta = (fn_t)dlsym(h, "plug_delta");
    struct PlugInfo *meta = (struct PlugInfo *)dlsym(h, "plug_meta");
    if (!f_alpha || !f_beta || !f_gamma || !f_delta || !meta) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        dlclose(h);
        return 3;
    }
    int a = f_alpha(10);
    int b = f_beta(10);
    int g = f_gamma(10);
    int d = f_delta(10);
    printf("meta=%d:%s:%d res=%d,%d,%d,%d\n", meta->id, meta->name, meta->version, a, b, g, d);
    int ok = (meta->id == 42 && strcmp(meta->name, "gpucc-plug") == 0 && meta->version == 7 &&
              a == 20 && b == 20 && g == 7 && d == 42);
    dlclose(h);
    return ok ? 0 : 1;
}
