#ifndef DIAMOND_A_H
#define DIAMOND_A_H
#include "common_once.h"
#include "common_guard.h"
static inline int from_a(void) { return once_val() + 1; }
#endif
