#include <stdint.h>

_Thread_local int tls_init = 42;
_Thread_local int tls_zero;

int pie_ctor_ran = 0;

static __attribute__((constructor)) void pie_init(void) {
    pie_ctor_ran = 77;
}

void *tls_thread_fn(void *arg) {
    int id = *(int *)arg;
    if (tls_init != 42 || tls_zero != 0) {
        return (void *)(intptr_t)(-1);
    }
    tls_init += id * 10;
    tls_zero = id * 100;
    return (void *)(intptr_t)(tls_init + tls_zero);
}
