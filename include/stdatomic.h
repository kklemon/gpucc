#ifndef _GPUCC_STDATOMIC_H
#define _GPUCC_STDATOMIC_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define _Atomic

#if __STDC_VERSION__ >= 202311L
#define __STDC_VERSION_STDATOMIC_H__ 202311L
#endif

#define ATOMIC_BOOL_LOCK_FREE 2
#define ATOMIC_CHAR_LOCK_FREE 2
#define ATOMIC_CHAR16_T_LOCK_FREE 2
#define ATOMIC_CHAR32_T_LOCK_FREE 2
#define ATOMIC_WCHAR_T_LOCK_FREE 2
#define ATOMIC_SHORT_LOCK_FREE 2
#define ATOMIC_INT_LOCK_FREE 2
#define ATOMIC_LONG_LOCK_FREE 2
#define ATOMIC_LLONG_LOCK_FREE 2
#define ATOMIC_POINTER_LOCK_FREE 2
#define kill_dependency(y) (y)
#define atomic_is_lock_free(obj) (sizeof(*(obj)) <= 8)

typedef enum {
    memory_order_relaxed = 0,
    memory_order_consume = 1,
    memory_order_acquire = 2,
    memory_order_release = 3,
    memory_order_acq_rel = 4,
    memory_order_seq_cst = 5
} memory_order;

typedef _Bool              atomic_bool;
typedef char               atomic_char;
typedef signed char        atomic_schar;
typedef unsigned char      atomic_uchar;
typedef short              atomic_short;
typedef unsigned short     atomic_ushort;
typedef int                atomic_int;
typedef unsigned int       atomic_uint;
typedef long               atomic_long;
typedef unsigned long      atomic_ulong;
typedef long long          atomic_llong;
typedef unsigned long long atomic_ullong;
typedef uint_least16_t     atomic_char16_t;
typedef uint_least32_t     atomic_char32_t;
typedef wchar_t            atomic_wchar_t;
typedef size_t             atomic_size_t;
typedef ptrdiff_t          atomic_ptrdiff_t;
typedef intptr_t           atomic_intptr_t;
typedef uintptr_t          atomic_uintptr_t;
typedef int_least32_t      atomic_int_least32_t;
typedef uint_least32_t     atomic_uint_least32_t;
typedef int_least64_t      atomic_int_least64_t;
typedef uint_least64_t     atomic_uint_least64_t;
typedef int_fast32_t       atomic_int_fast32_t;
typedef uint_fast32_t      atomic_uint_fast32_t;
typedef int_fast64_t       atomic_int_fast64_t;
typedef uint_fast64_t      atomic_uint_fast64_t;
typedef intmax_t           atomic_intmax_t;
typedef uintmax_t          atomic_uintmax_t;

typedef struct { unsigned char __flag; } atomic_flag;
#define ATOMIC_FLAG_INIT { 0 }
#define ATOMIC_VAR_INIT(val) (val)
#define atomic_init(obj, val) (*(obj) = (val))

// x86-64 implementation. Aligned loads are atomic and already have acquire
// semantics; every store and read-modify-write uses a locked instruction, which
// is a full barrier, so the requested memory order is always satisfied.
#define __gpucc_atomic_barrier() __asm__ volatile("" : : : "memory")

#define atomic_load_explicit(obj, order) \
    ({ __typeof__(*(obj)) __ld = *(volatile __typeof__(*(obj)) *)(obj); __gpucc_atomic_barrier(); __ld; })
#define atomic_load(obj) atomic_load_explicit(obj, memory_order_seq_cst)

#define atomic_exchange_explicit(obj, val, order) \
    ({ __typeof__(*(obj)) *__xp = (__typeof__(*(obj)) *)(obj); __typeof__(*(obj)) __xv = (val); \
       __asm__ volatile("xchg %0, %1" : "+r"(__xv), "+m"(*__xp) : : "memory"); __xv; })
#define atomic_exchange(obj, val) atomic_exchange_explicit(obj, val, memory_order_seq_cst)
#define atomic_store_explicit(obj, val, order) ((void)atomic_exchange_explicit(obj, val, order))
#define atomic_store(obj, val) atomic_store_explicit(obj, val, memory_order_seq_cst)

#define atomic_compare_exchange_strong_explicit(obj, exp, des, s, f) \
    ({ __typeof__(*(obj)) *__cp = (__typeof__(*(obj)) *)(obj); __typeof__(*(obj)) *__ce = (__typeof__(*(obj)) *)(exp); \
       __typeof__(*(obj)) __cd = (des); __typeof__(*(obj)) __ca = *__ce; unsigned char __ok; \
       __asm__ volatile("lock; cmpxchg %3, %1; sete %2" \
                        : "+a"(__ca), "+m"(*__cp), "=q"(__ok) : "r"(__cd) : "memory", "cc"); \
       if (!__ok) *__ce = __ca; (_Bool)__ok; })
#define atomic_compare_exchange_strong(obj, exp, des) \
    atomic_compare_exchange_strong_explicit(obj, exp, des, memory_order_seq_cst, memory_order_seq_cst)
#define atomic_compare_exchange_weak_explicit(obj, exp, des, s, f) \
    atomic_compare_exchange_strong_explicit(obj, exp, des, s, f)
#define atomic_compare_exchange_weak(obj, exp, des) \
    atomic_compare_exchange_strong(obj, exp, des)

// Read-modify-write through a compare-exchange loop; yields the old value.
#define __gpucc_atomic_rmw(obj, op, arg) \
    ({ __typeof__(*(obj)) *__rp = (__typeof__(*(obj)) *)(obj); __typeof__(arg) __ra = (arg); \
       __typeof__(*(obj)) __ro = *(volatile __typeof__(*(obj)) *)__rp; \
       while (!atomic_compare_exchange_strong(__rp, &__ro, (__typeof__(*(obj)))(__ro op __ra))) { } \
       __ro; })

#define atomic_fetch_add_explicit(obj, arg, order) __gpucc_atomic_rmw(obj, +, arg)
#define atomic_fetch_add(obj, arg) atomic_fetch_add_explicit(obj, arg, memory_order_seq_cst)
#define atomic_fetch_sub_explicit(obj, arg, order) __gpucc_atomic_rmw(obj, -, arg)
#define atomic_fetch_sub(obj, arg) atomic_fetch_sub_explicit(obj, arg, memory_order_seq_cst)
#define atomic_fetch_or_explicit(obj, arg, order)  __gpucc_atomic_rmw(obj, |, arg)
#define atomic_fetch_or(obj, arg)  atomic_fetch_or_explicit(obj, arg, memory_order_seq_cst)
#define atomic_fetch_and_explicit(obj, arg, order) __gpucc_atomic_rmw(obj, &, arg)
#define atomic_fetch_and(obj, arg) atomic_fetch_and_explicit(obj, arg, memory_order_seq_cst)
#define atomic_fetch_xor_explicit(obj, arg, order) __gpucc_atomic_rmw(obj, ^, arg)
#define atomic_fetch_xor(obj, arg) atomic_fetch_xor_explicit(obj, arg, memory_order_seq_cst)

#define atomic_thread_fence(order) __asm__ volatile("mfence" : : : "memory")
#define atomic_signal_fence(order) __gpucc_atomic_barrier()
#define atomic_flag_test_and_set_explicit(obj, order) ((_Bool)atomic_exchange_explicit(&(obj)->__flag, 1, order))
#define atomic_flag_test_and_set(obj) atomic_flag_test_and_set_explicit(obj, memory_order_seq_cst)
#define atomic_flag_clear_explicit(obj, order) atomic_store_explicit(&(obj)->__flag, 0, order)
#define atomic_flag_clear(obj) atomic_flag_clear_explicit(obj, memory_order_seq_cst)

#endif
