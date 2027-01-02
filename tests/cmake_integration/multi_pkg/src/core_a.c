#include "core.h"
#include "core_magic.h"
#include "nested/ephemeral_wrapper.h"

int core_magic_add(int x) {
    return x + CORE_MAGIC + EPHEMERAL_TAG;
}
