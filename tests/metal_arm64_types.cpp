// Check the type summaries used by arm_tree against a separate C compiler.
// This generator emits declarations only. Tests use __typeof__ to inspect
// each compiler's usual arithmetic conversions without evaluating anything.
#include "../src/metal/arm64.hpp"
#include <cstdio>

int main() {
    using namespace gpucc;
    constexpr const char* names[] = {"int", "unsigned", "long", "unsigned long",
        "long long", "unsigned long long", "short", "unsigned short", "signed char",
        "unsigned char", "char", "_Bool", "void", "float", "double"};
    static_assert(sizeof(names)/sizeof(*names) == ARM_HALF);
    for (unsigned a = 0; a < ARM_HALF; ++a) {
        if (a == ARM_VOID) continue;
        for (unsigned b = 0; b < ARM_HALF; ++b) {
            if (b == ARM_VOID) continue;
            auto result = arm_common(a,b);
            if (result >= ARM_HALF || result == ARM_VOID || result != arm_common(b,a)) return 1;
            std::printf("extern %s pair_%u_%u(void);\n",names[result],a,b);
            std::printf("extern __typeof__((%s)0 + (%s)0) pair_%u_%u(void);\n",names[a],names[b],a,b);
            // Only the type may be grouped differently when a range is split.
            for (unsigned c = 0; c < ARM_HALF; ++c) {
                if (c != ARM_VOID && arm_common(result,c) != arm_common(a,arm_common(b,c))) {
                    std::fprintf(stderr,"non-associative type summary for %s, %s, %s\n",
                                 names[a],names[b],names[c]);
                    return 1;
                }
            }
        }
    }
}
