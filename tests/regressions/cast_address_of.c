// `(T *)&x` with a local `x` that is known to be 0 was read as `(T *) & x`, i.e. as 0, when
// it is the argument of an inlined function. ext4_chksum() of Linux then got a null pointer.
int printf(const char *, ...);

static __attribute__((noinline)) int is_null(const void *p) { return p == 0; }

static inline int checked(const void *p, unsigned int n) {
    if (__builtin_constant_p(n) && n > 64) return -1;
    __asm__ volatile("" : : "r"(n) : "memory");
    return is_null(p);
}

int main(void) {
    unsigned short zero = 0;
    int seven = 7;
    int a = checked((unsigned char *)&zero, sizeof(zero));
    int b = checked((const void *)&zero, 2);
    int c = checked(&zero, 2);
    int d = (seven) & zero;
    printf("%d %d %d %d\n", a, b, c, d);
    return a || b || c || d;
}
