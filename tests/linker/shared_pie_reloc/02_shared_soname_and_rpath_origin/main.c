#include <stdio.h>

extern int ver_major(void);
extern int ver_compute(int x);

int main(void) {
    int maj = ver_major();
    int val = ver_compute(4);
    printf("ver=%d val=%d\n", maj, val);
    return (maj == 1 && val == 47) ? 0 : 1;
}
