#include <stdio.h>

extern int get_ctor_trace(void);

int main(void) {
    int t = get_ctor_trace();
    printf("MAIN:%d\n", t);
    fflush(stdout);
    return (t == 123) ? 0 : 1;
}
