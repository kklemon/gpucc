#include <stdio.h>
#include "include/gdb_types.h"

static volatile int s_rec_barrier = 0;

__attribute__((noinline))
int recurse_fn(int depth, int val) {
    if (depth <= 1) {
        int r = mid_fn(depth, val + 1); /* LINE_MARK: GDB_RECURSE_BASE */
        s_rec_barrier += r;
        return r + 1;
    }
    int r = recurse_fn(depth - 1, val + depth); /* LINE_MARK: GDB_RECURSE_STEP */
    s_rec_barrier += r;
    return r + 1;
}

__attribute__((noinline))
int step_target(void) {
    int counter = 10;
    counter += 5; /* LINE_MARK: GDB_STEP_START */
    int result = helper_add(counter, 7); /* LINE_MARK: GDB_STEP_CALL */
    int final_val = result * 2; /* LINE_MARK: GDB_STEP_AFTER_CALL */
    return final_val;
}

int main(void) {
    int r1 = compute_struct(42, 1000000000007LL, 3.25, "hello-dwarf"); /* LINE_MARK: GDB_MAIN_CALL_COMPUTE */
    int r2 = recurse_fn(3, 10); /* LINE_MARK: GDB_MAIN_CALL_RECURSE */
    int r3 = step_target();
    printf("gdb_debug_ok r1=%d r2=%d r3=%d g_accum=%d\n", r1, r2, r3, g_accum);
    return (r1 == 0 && r2 == 0 && r3 == 0) ? 1 : 0;
}
