#include <stdint.h>
#include "dual.h"
#include <dual.h>
#include <sys_attached.h>
#if !defined(FOO) || (FOO != 10)
#error FOO must be 10
#endif
int combined_compute(int x, int unused_arg) {
    return (int)((int32_t)x + DUAL_QUOTE_VAL + DUAL_ANGLE_VAL + SYS_ATTACHED_VAL + FOO);
}
