#include <stdio.h>

static int g_trace = 0;

static __attribute__((constructor(105))) void c1(void) {
    g_trace = g_trace * 10 + 1;
    printf("CTOR105\n");
    fflush(stdout);
}

static __attribute__((constructor(205))) void c2(void) {
    g_trace = g_trace * 10 + 2;
    printf("CTOR205\n");
    fflush(stdout);
}

static __attribute__((constructor)) void c3(void) {
    g_trace = g_trace * 10 + 3;
    printf("CTOR_DEF\n");
    fflush(stdout);
}

static __attribute__((destructor)) void d1(void) {
    printf("DTOR_DEF:%d\n", g_trace);
    fflush(stdout);
}

int get_ctor_trace(void) {
    return g_trace;
}
