#ifndef TESTS_DWARF_GDB_TYPES_H
#define TESTS_DWARF_GDB_TYPES_H

struct Point {
    int x;
    long y;
};

struct Rect {
    struct Point origin;
    int w;
    int h;
};

union Num {
    int i;
    float f;
};

struct Flags {
    unsigned mode : 3;
    unsigned level : 5;
};

enum Color {
    COLOR_RED = 1,
    COLOR_GREEN = 2,
    COLOR_BLUE = 4
};

extern int g_accum;

int compute_struct(int a, long long b, double c, const char *tag);
int mid_fn(int depth, int val);
int leaf_fn(int val);
int helper_add(int x, int y);

#endif
