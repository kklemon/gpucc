#ifdef REQUIRE_PIC
#if !defined(__PIC__) || !defined(__pic__)
#error __PIC__ and __pic__ must be defined under -fPIC
#endif
#endif
#ifdef REQUIRE_PIE
#if !defined(__PIE__) || !defined(__pie__) || !defined(__PIC__) || !defined(__pic__)
#error __PIE__, __pie__, __PIC__, __pic__ must be defined under -fPIE
#endif
#endif
int main(void) {
    int v = __PIC__ + __pic__;
#ifdef REQUIRE_PIE
    v += __PIE__ + __pie__;
#endif
    return (v > 0) ? 0 : 1;
}
