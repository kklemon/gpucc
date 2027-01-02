#include <stdint.h>

extern volatile long g_probe_sink;
extern void *capture_callsite_pc(void);

/* Static helper sharing the EXACT same name as in main_tu.c */
static __attribute__((noinline)) int local_helper(int x, void **out_pc) { /* LINE_MARK: MATH_LOCAL_ENTRY */
    int v = x * 5 - 3;
    *out_pc = capture_callsite_pc(); /* LINE_MARK: MATH_LOCAL_PC */
    g_probe_sink += v;
    return v + (int)(g_probe_sink & 1);
}

__attribute__((noinline))
int math_compute(int a, int b, void **out_pc, void **out_local_pc, void **out_ret_addr) { /* LINE_MARK: MATH_COMPUTE_ENTRY */
    *out_ret_addr = __builtin_return_address(0);
    int sum = a * 2 + b * 3;
    *out_pc = capture_callsite_pc(); /* LINE_MARK: MATH_COMPUTE_PC */
    g_probe_sink += sum;
    int loc = local_helper(sum, out_local_pc);
    return sum + loc;
}
