#define TARGET_HDR "computed_target.h"
#include TARGET_HDR
#define ANGLE_HDR <computed_angle.h>
#include ANGLE_HDR

int computed_fn(void) {
    return COMPUTED_QUOTE_VAL + COMPUTED_ANGLE_VAL;
}
