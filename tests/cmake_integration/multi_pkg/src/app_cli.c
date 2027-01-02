#include "mathx.h"
#include <dlfcn.h>
#include <stdio.h>

int host_plugin_hook(int x) {
    return x * 4 + 2;
}

typedef int (*plug_fn_t)(int);

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <path/to/libplug.so>\n", argv[0]);
        return 2;
    }
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 3;
    }
    plug_fn_t plug_run = (plug_fn_t)dlsym(h, "plug_run");
    if (!plug_run) {
        fprintf(stderr, "dlsym(plug_run) failed: %s\n", dlerror());
        dlclose(h);
        return 4;
    }

    int ready = mathx_ctor_ready();
    int ev = mathx_eval(5);
    double hy = mathx_hypot_scaled(3.0, 4.0);
    int pl = plug_run(5);
    dlclose(h);

    printf("magic_eval=%d ctor=%d hypot=%.1f plug=%d\n", ev, ready, hy, pl);
    int ok = (ready == 1 && hy == 5.0 && pl == 41 && ev > 0);
    return ok ? 0 : 1;
}
