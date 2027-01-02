#define _GNU_SOURCE
#include <link.h>
#include <stdint.h>
#include <stdio.h>
#include "include/inline_hdr.h"

volatile long g_probe_sink = 0;
volatile int g_never_jump = 0;

extern int math_compute(int a, int b, void **out_pc, void **out_local_pc, void **out_ret_addr);
extern int virtual_compute(int x, void **out_pc);

__attribute__((noinline))
void *capture_callsite_pc(void) {
    /* Return an address strictly inside the caller's `call` instruction */
    return (void *)((uintptr_t)__builtin_return_address(0) - 1u);
}

static int find_load_bias_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    if (info->dlpi_name && info->dlpi_name[0] == '\0') {
        *(uintptr_t *)data = (uintptr_t)info->dlpi_addr;
        return 1;
    }
    return 0;
}

static __attribute__((noinline)) uintptr_t get_load_bias(void) {
    uintptr_t bias = 0;
    dl_iterate_phdr(find_load_bias_cb, &bias);
    return bias;
}

/* Static helper sharing the EXACT same name as in math_tu.c */
static __attribute__((noinline)) int local_helper(int x, void **out_pc) { /* LINE_MARK: MAIN_LOCAL_ENTRY */
    int v = x * 11 + 2;
    *out_pc = capture_callsite_pc(); /* LINE_MARK: MAIN_LOCAL_PC */
    g_probe_sink += v;
    return v + (int)(g_probe_sink & 1);
}

int main(void) { /* LINE_MARK: MAIN_ENTRY */
    uintptr_t bias = get_load_bias();

    void *pc_math = 0;
    void *pc_math_local = 0;
    void *ret_from_math = 0;
    void *pc_main_local = 0;
    void *pc_hdr_noinline = 0;
    void *pc_hdr_inline = 0;
    void *pc_virtual = 0;
    void *lbl_main = 0;

    lbl_main = &&main_probe_lbl; main_probe_lbl: g_probe_sink += 1; /* LINE_MARK: MAIN_LABEL_PC */
    if (g_never_jump == 1) goto *lbl_main;
    if (g_never_jump == 2) goto main_alt_lbl;

    int r1 = math_compute(4, 9, &pc_math, &pc_math_local, &ret_from_math); /* LINE_MARK: MAIN_CALL_MATH */
    int r2 = local_helper(r1, &pc_main_local);
    int r3 = hdr_noinline_compute(r2, &pc_hdr_noinline);
    int r4 = hdr_inline_compute(r3, &pc_hdr_inline);
    int r5 = virtual_compute(r4, &pc_virtual);

    /* Keep function pointers alive */
    void *fn_math = (void *)(uintptr_t)&math_compute;
    void *fn_virt = (void *)(uintptr_t)&virtual_compute;
    void *fn_main = (void *)(uintptr_t)&main;

    printf("LOAD_BIAS 0x%lx\n", (unsigned long)bias);
    printf("PROBE fn_math 0x%lx\n", (unsigned long)((uintptr_t)fn_math - bias));
    printf("PROBE pc_math 0x%lx\n", (unsigned long)((uintptr_t)pc_math - bias));
    printf("PROBE pc_math_local 0x%lx\n", (unsigned long)((uintptr_t)pc_math_local - bias));
    printf("PROBE ret_from_math 0x%lx\n", (unsigned long)((uintptr_t)ret_from_math - 1u - bias));
    printf("PROBE pc_main_local 0x%lx\n", (unsigned long)((uintptr_t)pc_main_local - bias));
    printf("PROBE lbl_main 0x%lx\n", (unsigned long)((uintptr_t)lbl_main - bias));
    printf("PROBE pc_hdr_noinline 0x%lx\n", (unsigned long)((uintptr_t)pc_hdr_noinline - bias));
    printf("PROBE pc_hdr_inline 0x%lx\n", (unsigned long)((uintptr_t)pc_hdr_inline - bias));
    printf("PROBE fn_virtual 0x%lx\n", (unsigned long)((uintptr_t)fn_virt - bias));
    printf("PROBE pc_virtual 0x%lx\n", (unsigned long)((uintptr_t)pc_virtual - bias));
    printf("PROBE fn_main 0x%lx\n", (unsigned long)((uintptr_t)fn_main - bias));
    printf("RESULT %d\n", r5);

    return (r5 == 0 && g_probe_sink == 0) ? 1 : 0;

main_alt_lbl:
    g_probe_sink -= 99;
    return 2;
}
