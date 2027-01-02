#if 0
#include "nonexistent_dead_12345.h"
#endif
#ifdef DISABLED_BRANCH
#include "dead_branch.h"
#endif
#ifdef ENABLE_LIVE
#include "live_branch.h"
#endif

int if0_fn(void) {
    return LIVE_BRANCH_VAL;
}
