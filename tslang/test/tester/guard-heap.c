// The heap of an executable under test, in place of the one tslang links: the process-heap entry points (PROCESS_HEAP_*
// in TypeScript/Defines.h), as TypeScriptMimalloc defines them, given with --process-heap --obj=<this>. All that the
// program and the default library it links allocate comes from here.
//
// Every block has pages of its own, ends where they end, and once freed its pages are not to be touched and are never
// given out again. (Its size is rounded up to 16 bytes: a use of up to 15 bytes past what was asked for is not seen.)
// So the first read or write of a freed block, or past the end of one, stops the program with
// "GUARD HEAP: ..." and exit code 99, wherever it is done: code built without instrumentation too, as the default
// library's is. A block freed twice stops it as well. At exit it says how many blocks were made and how many were left.
//
// Windows only: tslang links these entry points into Windows programs alone.

#include <windows.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAGE ((size_t)4096)
// address space, not memory
#define ARENA ((size_t)1 << 38)

static char *arena;
static size_t used;
static CRITICAL_SECTION lock;
static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
static long long made;
static long long live;

static void stop(const char *what, const void *address)
{
    printf("GUARD HEAP: %s at %p\n", what, address);
    fflush(stdout);
    TerminateProcess(GetCurrentProcess(), 99);
}

// before any handler of the program: a `catch` must not take it
static LONG CALLBACK onException(EXCEPTION_POINTERS *info)
{
    const EXCEPTION_RECORD *record = info->ExceptionRecord;
    if (record->ExceptionCode == EXCEPTION_ACCESS_VIOLATION)
    {
        const char *address = (const char *)record->ExceptionInformation[1];
        if (address >= arena && address < arena + ARENA)
        {
            stop(record->ExceptionInformation[0] ? "a write of memory that is freed or not the program's"
                                                 : "a read of memory that is freed or not the program's",
                 address);
        }
    }

    return EXCEPTION_CONTINUE_SEARCH;
}

static void report(void)
{
    printf("GUARD HEAP: %lld blocks made, %lld left\n", made, live);
    fflush(stdout);
}

static BOOL CALLBACK start(INIT_ONCE *self, void *parameter, void **context)
{
    (void)self;
    (void)parameter;
    (void)context;
    InitializeCriticalSection(&lock);
    arena = (char *)VirtualAlloc(NULL, ARENA, MEM_RESERVE, PAGE_NOACCESS);
    if (!arena)
    {
        stop("no address space", NULL);
    }

    AddVectoredExceptionHandler(1, onException);
    atexit(report);
    return TRUE;
}

// a block's first page holds its size, in front of the pages it lies at the end of; a page never committed follows
static void *allocate(size_t size, size_t alignment)
{
    size_t bytes;
    size_t pages;
    char *first;
    InitOnceExecuteOnce(&once, start, NULL, NULL);
    if (alignment < 16)
    {
        alignment = 16;
    }

    bytes = ((size ? size : 1) + alignment - 1) / alignment * alignment;
    pages = (bytes + PAGE - 1) / PAGE;
    EnterCriticalSection(&lock);
    first = arena + used;
    used += (pages + 2) * PAGE;
    made++;
    live++;
    LeaveCriticalSection(&lock);
    if (used > ARENA || alignment > PAGE || !VirtualAlloc(first, (pages + 1) * PAGE, MEM_COMMIT, PAGE_READWRITE))
    {
        stop("no memory", first);
    }

    ((size_t *)first)[0] = size;
    ((size_t *)first)[1] = pages;
    ((char **)first)[2] = first + (pages + 1) * PAGE - bytes;
    return ((char **)first)[2];
}

// the first page of the block, which must be one that is there
static char *pageOf(const void *block)
{
    char *first = (char *)((size_t)block / PAGE * PAGE);
    MEMORY_BASIC_INFORMATION info;
    if (first <= arena || first >= arena + ARENA)
    {
        stop("a free of what is no block", block);
    }

    if (!VirtualQuery(block, &info, sizeof(info)) || info.State != MEM_COMMIT)
    {
        stop("a free of a block that is freed", block);
    }

    // (a block starts in the first of its pages: the size is in the one in front)
    first -= PAGE;
    if (((char **)first)[2] != block)
    {
        stop("a free of what is no block", block);
    }

    return first;
}

void *__tslang_heap_malloc(size_t size)
{
    void *block = allocate(size, 16);
    // not zeros, which a program that reads what it never wrote may take for a value
    memset(block, 0xCD, size);
    return block;
}

void *__tslang_heap_calloc(size_t count, size_t size)
{
    // (a page is zeros)
    return allocate(count * size, 16);
}

void __tslang_heap_free(void *block)
{
    char *first;
    if (!block)
    {
        return;
    }

    first = pageOf(block);
    EnterCriticalSection(&lock);
    live--;
    LeaveCriticalSection(&lock);
    VirtualFree(first, (((size_t *)first)[1] + 1) * PAGE, MEM_DECOMMIT);
}

void *__tslang_heap_realloc(void *block, size_t size)
{
    void *moved = NULL;
    if (!block)
    {
        return __tslang_heap_malloc(size);
    }

    if (size)
    {
        size_t old = ((size_t *)pageOf(block))[0];
        moved = __tslang_heap_malloc(size);
        memcpy(moved, block, old < size ? old : size);
    }

    __tslang_heap_free(block);
    return moved;
}

void *__tslang_heap_aligned_alloc(size_t alignment, size_t size)
{
    return allocate(size, alignment);
}
