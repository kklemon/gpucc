#include <stdio.h>

extern int vis_default_fn(int x);
extern int vis_protected_fn(int x);
extern int vis_b_exported_fn(int x);

int main(void) {
    int d = vis_default_fn(5);
    int p = vis_protected_fn(5);
    int e = vis_b_exported_fn(5);
    printf("def=%d prot=%d exp=%d\n", d, p, e);
    return (d == 84 && p == 11 && e == 20) ? 0 : 1;
}
