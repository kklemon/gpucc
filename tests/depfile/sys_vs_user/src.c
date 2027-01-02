#include <stdint.h>
#include <stdio.h>
#include <sys_ext.h>
#include "user.h"

int sys_user_sum(void) {
    int32_t total = USER_VAL + SYS_EXT_VAL;
    return (int)total;
}
