#include <stdint.h>
__attribute__((visibility("hidden")))
static int hidden_helper(int x) {
    return x + 10;
}
int main(void) {
    int32_t v = hidden_helper(32);
    return (v == 42) ? 0 : 1;
}
