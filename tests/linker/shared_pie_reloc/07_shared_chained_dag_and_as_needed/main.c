#include <stdio.h>

extern int high_compute(int x);

int main(void) {
    int v = high_compute(7);
    printf("dag=%d\n", v);
    return (v == 136) ? 0 : 1;
}
