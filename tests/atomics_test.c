// C11 <stdatomic.h>: return values at every width, and atomicity across threads.
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>

#define THREADS 4
#define ITERS 200000

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); failures++; } } while (0)

#define CHECK_WIDTH(T, name) \
static void name(void) { \
    struct { T before; T v; T after; } s; \
    T e; \
    s.before = (T)0x55; s.after = (T)0x66; \
    atomic_init(&s.v, 5); \
    CHECK(atomic_load(&s.v) == 5); \
    atomic_store(&s.v, 7);            CHECK(s.v == 7); \
    CHECK(atomic_exchange(&s.v, 9) == 7);   CHECK(s.v == 9); \
    CHECK(atomic_fetch_add(&s.v, 3) == 9);  CHECK(s.v == 12); \
    CHECK(atomic_fetch_sub(&s.v, 2) == 12); CHECK(s.v == 10); \
    CHECK(atomic_fetch_or(&s.v, 5) == 10);  CHECK(s.v == 15); \
    CHECK(atomic_fetch_and(&s.v, 6) == 15); CHECK(s.v == 6); \
    CHECK(atomic_fetch_xor(&s.v, 3) == 6);  CHECK(s.v == 5); \
    e = 4; CHECK(!atomic_compare_exchange_strong(&s.v, &e, 8)); CHECK(e == 5); CHECK(s.v == 5); \
    e = 5; CHECK(atomic_compare_exchange_strong(&s.v, &e, 8));  CHECK(s.v == 8); \
    atomic_store(&s.v, (T)-1); CHECK(s.v == (T)-1); \
    CHECK(atomic_fetch_add(&s.v, 1) == (T)-1); CHECK(s.v == 0); \
    CHECK(s.before == (T)0x55); CHECK(s.after == (T)0x66); \
}
CHECK_WIDTH(unsigned char, width8)
CHECK_WIDTH(unsigned short, width16)
CHECK_WIDTH(int, width32)
CHECK_WIDTH(unsigned long, width64)

static atomic_uchar  n8;
static atomic_ushort n16;
static atomic_int    n32;
static atomic_long   n64, down, cas;
static atomic_uint   bits;
static atomic_flag   lock = ATOMIC_FLAG_INIT;
static long          guarded;

static void *worker(void *arg) {
    unsigned bit = 1u << (long)arg;
    for (int i = 0; i < ITERS; i++) {
        long e;
        atomic_fetch_add(&n8, 1);
        atomic_fetch_add(&n16, 1);
        atomic_fetch_add(&n32, 1);
        atomic_fetch_add(&n64, 1);
        atomic_fetch_sub(&down, 1);
        atomic_fetch_xor(&bits, bit);
        e = atomic_load(&cas);
        while (!atomic_compare_exchange_weak(&cas, &e, e + 1)) { }
        while (atomic_flag_test_and_set(&lock)) { }
        guarded++;
        atomic_flag_clear(&lock);
    }
    atomic_fetch_or(&bits, bit);
    return 0;
}

int main(void) {
    pthread_t t[THREADS];
    long total = (long)THREADS * ITERS;

    width8(); width16(); width32(); width64();

    for (long i = 0; i < THREADS; i++) pthread_create(&t[i], 0, worker, (void *)i);
    for (int i = 0; i < THREADS; i++) pthread_join(t[i], 0);
    CHECK(n8 == (unsigned char)total);
    CHECK(n16 == (unsigned short)total);
    CHECK(n32 == total);
    CHECK(n64 == total);
    CHECK(down == -total);
    CHECK(cas == total);
    CHECK(guarded == total);
    CHECK(bits == (1u << THREADS) - 1);

    printf("ATOMICS TEST: %s\n", failures ? "FAILED" : "ALL PASSED");
    return failures != 0;
}
