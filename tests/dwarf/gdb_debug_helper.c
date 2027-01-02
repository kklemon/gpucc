#include <string.h>
#include "include/gdb_types.h"

int g_accum = 100;
static int s_tu_counter = 77;
static volatile int s_prevent_tco = 0;

__attribute__((noinline))
int helper_add(int x, int y) { /* LINE_MARK: GDB_HELPER_ADD_ENTRY */
    int sum = x + y;
    s_tu_counter += 1;
    return sum;
}

__attribute__((noinline))
int leaf_fn(int val) {
    int doubled = val * 2 + s_tu_counter; /* LINE_MARK: GDB_LEAF_BODY */
    g_accum += doubled & 7;
    s_prevent_tco += doubled;
    return doubled;
}

__attribute__((noinline))
int mid_fn(int depth, int val) {
    int adjusted = val + depth * 3;
    int res = leaf_fn(adjusted); /* LINE_MARK: GDB_MID_CALL */
    return res + 1;
}

__attribute__((noinline))
int compute_struct(int a, long long b, double c, const char *tag) {
    static int fn_static_hits = 3;
    fn_static_hits += 1;

    int local_i = 123;
    double local_d = 6.5;
    int arr[4] = {10, 20, 30, 40};
    struct Point pt;
    pt.x = 7;
    pt.y = 9001L;
    struct Point *p = &pt;

    struct Rect rect;
    rect.origin.x = 3;
    rect.origin.y = 4L;
    rect.w = 80;
    rect.h = 60;

    union Num u;
    u.i = 0x12345678;

    struct Flags fl;
    fl.mode = 5u;
    fl.level = 19u;

    enum Color col = COLOR_GREEN;

    int total = a + (int)(b & 0xff) + (int)c + local_i + (int)local_d /* LINE_MARK: GDB_INSPECT_LOCALS */
                + arr[0] + arr[3] + p->x + (int)p->y
                + rect.origin.x + rect.w + rect.h
                + (u.i & 0xf) + (int)fl.mode + (int)fl.level
                + (int)col + g_accum + s_tu_counter + fn_static_hits
                + (int)strlen(tag);

    g_accum += 5;
    return total;
}
