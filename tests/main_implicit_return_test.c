/*
 * Regression test for C99 §5.1.2.2.3:
 * Reaching the closing `}` of `int main(...)` returns 0,
 * while explicit `return expr;` preserves the returned status.
 */

static int nonzero_work(int n) {
    int acc = 0;
    for (int i = 1; i <= n; i++) acc += i;
    return acc;
}

int main(int argc, char **argv) {
#ifdef USE_FULL_CODEGEN
    double d = 1.5;
    if (d < 1.0) return 98;
#endif
    if (argc > 1 && argv[1][0] != '\0') return 42;
    int r = nonzero_work(7);
    if (r != 28) return 99;
}
