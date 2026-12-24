// A block a runtime makes for the program to count (-mm=rc and own): the 8 bytes in front of what is in it are the
// compiler's block header (CompileOptions::heapBlockHeaderBytes), the count its last 4. The first 4 are the stored length
// of a string, which these are not. One place for the runtimes' C code: a copy in GpuRuntime.c that kept the count as
// one 8-byte word gave a new GpuArray back at its first release (#2457).
#ifndef TSLANG_COUNTED_BLOCK_H
#define TSLANG_COUNTED_BLOCK_H

#include <stdint.h>
#include <stdlib.h>

#define HEAP_BLOCK_HEADER_BYTES 8

// zeroed, and the caller's: its count one. NULL where there is no memory
static void *countedBlockNew(size_t bytes)
{
    char *block = (char *)calloc(1, HEAP_BLOCK_HEADER_BYTES + bytes);
    if (!block)
        return NULL;
    ((int32_t *)(block + HEAP_BLOCK_HEADER_BYTES))[-1] = 1;
    return block + HEAP_BLOCK_HEADER_BYTES;
}

static void countedBlockFree(void *payload)
{
    free((char *)payload - HEAP_BLOCK_HEADER_BYTES);
}

#endif
