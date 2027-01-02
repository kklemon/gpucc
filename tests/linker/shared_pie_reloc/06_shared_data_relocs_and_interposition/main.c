#include "interp.h"
#include <stdio.h>
#include <string.h>

int hookable(void) {
    return 100;
}

int main(void) {
    const struct Ops *ops = get_ops();
    int r1 = ops->op1(10);
    int r2 = ops->op2(10);
    const char *t0 = get_tag(0);
    const char *t1 = get_tag(1);
    int both = call_both();
    printf("ops=%s:%d:%d tags=%s:%s both=%d\n", ops->name, r1, r2, t0, t1, both);
    int ok = (strcmp(ops->name, "ops-vtable") == 0 && r1 == 11 && r2 == 20 &&
              strcmp(t0, "alpha") == 0 && strcmp(t1, "beta") == 0 && both == 120);
    return ok ? 0 : 1;
}
