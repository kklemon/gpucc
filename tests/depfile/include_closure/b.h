#ifndef DIAMOND_B_H
#define DIAMOND_B_H
#include "common_once.h"
#include "common_guard.h"
static inline int from_b(void) { return guard_val() + 2; }
#endif
