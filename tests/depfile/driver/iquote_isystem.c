#include "dual.h"
#include <dual.h>
#include <sys_attached.h>
#include <sys_spaced.h>
int main(void) {
    int s = DUAL_QUOTE_VAL + DUAL_ANGLE_VAL + SYS_ATTACHED_VAL + SYS_SPACED_VAL;
    return (s == 127) ? 0 : 1;
}
