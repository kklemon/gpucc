#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

typedef unsigned long u64_t;
typedef int (*binary_op_t)(int, int);

struct Node {
    int id;
    struct Node *next;
};

typedef struct Node NodeAlias;

union Value {
    int as_int;
    double as_double;
    unsigned char bytes[8];
};

struct BitPack {
    unsigned a : 3;
    unsigned b : 5;
    int c : 6;
};

enum Status {
    STATUS_OK = 0,
    STATUS_WARN = 1,
    STATUS_ERR = -1
};

/* Live globals covering every required C type so no type DIE is pruned */
char g_c = 'A';
signed char g_sc = -12;
unsigned char g_uc = 200u;
short g_s = -3200;
unsigned short g_us = 60000u;
int g_i = -123456;
unsigned int g_ui = 3000000000u;
long g_l = -9000000000L;
unsigned long g_ul = 12000000000UL;
long long g_ll = -123456789012345LL;
_Bool g_b = 1;
float g_f = 1.5f;
double g_d = 2.75;
__int128 g_i128;

void *g_vptr = 0;
const int *g_ciptr = &g_i;
u64_t g_alias_u64 = 0xdeadbeefUL;
int g_arr1d[6] = {1, 2, 3, 4, 5, 6};
short g_mat2d[3][4] = {
    {1, 2, 3, 4},
    {5, 6, 7, 8},
    {9, 10, 11, 12}
};

struct Node g_node_tail = {2, 0};
NodeAlias g_node_head = {1, &g_node_tail};
union Value g_val = { .as_int = 0x55aa1234 };
struct BitPack g_bits = {5u, 21u, -7};
enum Status g_status = STATUS_WARN;

__attribute__((noinline))
int add_ints(int x, int y) {
    return x + y;
}

int (*op_fn)(int, int) = add_ints;
binary_op_t g_op_alias = add_ints;

__attribute__((noinline))
long inspect_all_types(void) {
    struct Node local_node = {99, &g_node_head};
    union Value local_val;
    local_val.as_double = 3.5;
    struct BitPack local_bits = {3u, 17u, 12};
    enum Status local_status = STATUS_OK;
    int (*local_op)(int, int) = op_fn;
    const int *local_cip = g_ciptr;
    void *local_vp = (void *)&local_node;
    g_vptr = local_vp;
    g_i128 = ((__int128)1 << 70) + 99;

    long acc = (long)g_c + (long)g_sc + (long)g_uc /* LINE_MARK: TYPES_INSPECT */
             + (long)g_s + (long)g_us + (long)g_i + (long)(g_ui & 0xffu)
             + (long)(g_l & 0xffL) + (long)(g_ul & 0xffUL) + (long)(g_ll & 0xffLL)
             + (long)g_b + (long)g_f + (long)g_d + (long)(g_i128 & 0xff)
             + (long)(g_alias_u64 & 0xffUL)
             + (long)g_arr1d[5] + (long)g_mat2d[2][3]
             + (long)local_node.id + (long)local_node.next->id
             + (long)g_val.as_int + (long)local_val.as_double
             + (long)g_bits.a + (long)g_bits.b + (long)g_bits.c
             + (long)local_bits.a + (long)local_bits.b + (long)local_bits.c
             + (long)g_status + (long)local_status
             + (long)local_op(*local_cip & 0xff, g_op_alias(3, 4));
    return acc;
}

int main(void) {
    long r = inspect_all_types();
    printf("types_ok r=%ld sizeof_node=%zu sizeof_val=%zu sizeof_i128=%zu\n",
           r, sizeof(struct Node), sizeof(union Value), sizeof(g_i128));
    return (r == 0) ? 1 : 0;
}
