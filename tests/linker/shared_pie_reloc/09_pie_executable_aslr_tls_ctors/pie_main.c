#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern _Thread_local int tls_init;
extern _Thread_local int tls_zero;
extern int pie_ctor_ran;
extern void *tls_thread_fn(void *arg);

static const char *g_items[4] = { "delta", "alpha", "charlie", "bravo" };

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

int main(void) {
    int aslr_ok = ((uintptr_t)&main > 0x100000000ULL) ? 1 : 0;

    pthread_t t1, t2;
    int id1 = 1, id2 = 2;
    void *res1 = NULL, *res2 = NULL;
    if (pthread_create(&t1, NULL, tls_thread_fn, &id1) != 0) return 2;
    if (pthread_create(&t2, NULL, tls_thread_fn, &id2) != 0) return 3;
    pthread_join(t1, &res1);
    pthread_join(t2, &res2);

    int r1 = (int)(intptr_t)res1;
    int r2 = (int)(intptr_t)res2;

    qsort(g_items, 4, sizeof(g_items[0]), cmp_str_ptr);

    printf("aslr=%d ctor=%d tls=%d,%d,%d,%d sorted=%s,%s,%s,%s\n",
           aslr_ok, pie_ctor_ran, r1, r2, tls_init, tls_zero,
           g_items[0], g_items[1], g_items[2], g_items[3]);

    int ok = (aslr_ok == 1 && pie_ctor_ran == 77 &&
              r1 == 152 && r2 == 262 && tls_init == 42 && tls_zero == 0 &&
              strcmp(g_items[0], "alpha") == 0 && strcmp(g_items[3], "delta") == 0);
    return ok ? 0 : 1;
}
