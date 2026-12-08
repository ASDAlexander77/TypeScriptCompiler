#ifndef TYPESCRIPT_MIMALLOC_LARGE_BLOCKS_H_
#define TYPESCRIPT_MIMALLOC_LARGE_BLOCKS_H_

// Large blocks from mimalloc, each at a place of its own in a 4 KiB page (GitHub #1153). Windows: the process-heap
// entry points of an executable tslang links (TypeScriptMimalloc's MimallocHeap.c) and of the JIT on mimalloc
// (jit.cpp). Linux: malloc, calloc and realloc of mimalloc's override (lib/mimalloc/src/alloc-override.c, built with
// TSLANG_LARGE_BLOCKS), the process's own, which an executable tslang links and tslang itself, for the JIT, define.
//
// mimalloc gives every block past its medium size (64 KiB) a page of its own, so all of them started at the same
// offset in a 4 KiB page. A loop over several such arrays in step (`x[i] = x[i] + vx[i] * dt` over four number[]
// of 100000) had each load share its address's low 12 bits with the stores just before it, which the CPU takes for
// a dependency (4K aliasing): about 5 times slower than the same loop over arrays apart, and two runs of the same
// program differed by that much. Each large block is placed 17 cache lines on from the one before, round the 64
// lines of a page: not one line on, which arrays the program itself indexes 8 elements apart (`y[i + 8]` beside
// `x[i]`) undid exactly.
//
// C and C++ alike: MimallocHeap.c is C (it pulls in no C++ runtime library).

#if defined(_WIN32) || defined(TSLANG_LARGE_BLOCKS)

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#include <intrin.h>
#endif

#include <mimalloc.h>

#define TSLANG_LARGE_BLOCK_SIZE (64 * 1024)
#define TSLANG_LARGE_BLOCK_LINES 64
#define TSLANG_LARGE_BLOCK_LINE_STEP 17
#define TSLANG_CACHE_LINE_SIZE 64
#define TSLANG_PAGE_SIZE_4K 4096

static volatile long tslangLargeBlockPlace;

static inline void *tslang_mi_malloc_large(size_t size, int zero)
{
#ifdef _WIN32
    size_t place = (size_t)(unsigned long)_InterlockedIncrement(&tslangLargeBlockPlace);
#else
    size_t place = (size_t)(unsigned long)__atomic_add_fetch(&tslangLargeBlockPlace, 1, __ATOMIC_RELAXED);
#endif
    // the block's start + offset is a multiple of 4 KiB: it starts that many cache lines back from a page boundary
    size_t offset = ((place * TSLANG_LARGE_BLOCK_LINE_STEP) % TSLANG_LARGE_BLOCK_LINES) * TSLANG_CACHE_LINE_SIZE;
    return zero ? mi_zalloc_aligned_at(size, TSLANG_PAGE_SIZE_4K, offset)
                : mi_malloc_aligned_at(size, TSLANG_PAGE_SIZE_4K, offset);
}

// as the process heap's (TypeScript/ProcessHeap.h): an allocation of nothing is a block of its own
static inline void *tslang_mi_malloc(size_t size)
{
    return size >= TSLANG_LARGE_BLOCK_SIZE ? tslang_mi_malloc_large(size, 0) : mi_malloc(size ? size : 1);
}

static inline void *tslang_mi_calloc(size_t count, size_t size)
{
    if (count == 0 || size == 0)
    {
        return mi_calloc(1, 1);
    }

    if (count <= SIZE_MAX / size && count * size >= TSLANG_LARGE_BLOCK_SIZE)
    {
        return tslang_mi_malloc_large(count * size, 1);
    }

    // mi_calloc refuses a count * size that overflows
    return mi_calloc(count, size);
}

// as the process heap's: a block resized to nothing is freed, and there is none
static inline void *tslang_mi_realloc(void *ptr, size_t size)
{
    if (ptr && size == 0)
    {
        mi_free(ptr);
        return NULL;
    }

    if (size < TSLANG_LARGE_BLOCK_SIZE)
    {
        return mi_realloc(ptr, size);
    }

    // a large block keeps its place where it still fits, as mi_realloc keeps a block that is not halved; else a new
    // one, placed as a fresh large block is
    size_t usable = 0;
    if (ptr)
    {
        usable = mi_usable_size(ptr);
        if (size <= usable && size >= usable / 2)
        {
            return ptr;
        }
    }

    void *grown = tslang_mi_malloc_large(size, 0);
    if (!grown)
    {
        return NULL;
    }

    if (ptr)
    {
        memcpy(grown, ptr, usable < size ? usable : size);
        mi_free(ptr);
    }

    return grown;
}

#endif // _WIN32 || TSLANG_LARGE_BLOCKS

#endif // TYPESCRIPT_MIMALLOC_LARGE_BLOCKS_H_
