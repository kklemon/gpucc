#ifndef TESTS_DWARF_INLINE_HDR_H
#define TESTS_DWARF_INLINE_HDR_H

extern volatile long g_probe_sink;
extern void *capture_callsite_pc(void);

static __attribute__((noinline)) int hdr_noinline_compute(int x, void **out_pc) { /* LINE_MARK: HDR_NOINLINE_ENTRY */
    int acc = x * 3 + 7;
    *out_pc = capture_callsite_pc(); /* LINE_MARK: HDR_NOINLINE_PC */
    g_probe_sink += acc;
    return acc + (int)(g_probe_sink & 1);
}

static inline int hdr_inline_compute(int x, void **out_pc) {
    int acc = (x ^ 0x55) + 11;
    *out_pc = capture_callsite_pc(); /* LINE_MARK: HDR_INLINE_PC */
    g_probe_sink += acc;
    return acc;
}

#endif
