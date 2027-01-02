#if !defined(FOO) || (FOO != 42)
#error FOO must equal 42
#endif
#ifdef BAR
#error BAR must be undefined by -UBAR
#endif
#if !defined(SPACED_DEF) || (SPACED_DEF != 7)
#error SPACED_DEF must equal 7
#endif
int main(void) {
    return (FOO == 42 && SPACED_DEF == 7) ? 0 : 1;
}
