#include <stdint.h>
#include "local_a.h"
#include "local_b.h"

int basic_helper(int x) {
    int32_t v = (int32_t)(x + LOCAL_A_VAL + LOCAL_B_VAL);
    return (int)v;
}
