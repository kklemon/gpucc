// Aligned memory for vectors
#ifndef _GPUCC_MM_MALLOC_H
#define _GPUCC_MM_MALLOC_H

#include <stdlib.h>

extern int posix_memalign(void **, size_t, size_t);

static __inline__ void *_mm_malloc(size_t size, size_t align) {
    void *p;
    if (align < sizeof(void *)) align = sizeof(void *);
    return posix_memalign(&p, align, size) == 0 ? p : (void *)0;
}
static __inline__ void _mm_free(void *p) { free(p); }

#endif
