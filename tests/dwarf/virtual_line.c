extern volatile long g_probe_sink;
extern void *capture_callsite_pc(void);

#line 700 "virtual_gen.c"
__attribute__((noinline))
int virtual_compute(int x, void **out_pc) { /* LINE_MARK: VIRTUAL_ENTRY */
    int r = x * 7 + 13;
    *out_pc = capture_callsite_pc(); /* LINE_MARK: VIRTUAL_PC */
    g_probe_sink += r;
    return r + (int)(g_probe_sink & 1);
}
