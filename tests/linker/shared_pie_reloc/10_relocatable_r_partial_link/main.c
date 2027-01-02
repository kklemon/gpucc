#include <stdio.h>

extern int part_a_fn(int x);
extern int part_b_fn(int x);

int main(void) {
    int a = part_a_fn(4);
    int b = part_b_fn(5);
    printf("reloc=%d,%d\n", a, b);
    return (a == 17 && b == 30) ? 0 : 1;
}
