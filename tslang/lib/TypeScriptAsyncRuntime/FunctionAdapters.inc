// The adapters of functions given as another function type (TypeScript/Pass/FunctionAdaptersPass.h), of every library of
// the process: `f === g` of a function adapted in one and compared in another (#2723). What is linked together keeps a
// chain of its tables; a shared library, and a program that loads one, says here where its chain is.
//
// Each library carries a runtime of its own, and the program may be one tslang did not build: the list is found by a name
// every one of them makes the same. On Windows a mapping named with the process's id holds its address; elsewhere it is
// the first `__tslang_adapter_chains` the loader finds.
//
// Included by FunctionAdapters.cpp, for what tslang links, and by tslang's jit.cpp, for the programs it runs.
#include <atomic>
#include <cstdint>
#include <cstdlib>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <sched.h>
#endif

namespace tslang_function_adapters
{

struct Entry
{
    void *code;
    void *callee;
    intptr_t kind;
};

struct Table
{
    Table *next;
    Entry *entries;
    intptr_t count;
};

// A chain, and the runtime that told of it: each library has a runtime of its own, and takes its chains out when it goes.
// (One runtime may have many: every module tslang runs from memory has its own.)
struct Chain
{
    Chain *next;
    Table **tables;
    void *owner;
};

// The process's list. Its layout, and those above, are between runtimes of different tslang versions: another layout
// takes another name.
struct Chains
{
    std::atomic<int> lock;
    Chain *first;

    void take()
    {
        while (lock.exchange(1, std::memory_order_acquire))
        {
#if defined(_WIN32)
            Sleep(0);
#else
            sched_yield();
#endif
        }
    }

    void give()
    {
        lock.store(0, std::memory_order_release);
    }
};

// (the process's heap, not this library's CRT, which goes with it)
static void *allocate(size_t size)
{
#if defined(_WIN32)
    return HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, size);
#else
    return std::calloc(1, size);
#endif
}

static void release(void *memory)
{
#if defined(_WIN32)
    HeapFree(GetProcessHeap(), 0, memory);
#else
    std::free(memory);
#endif
}

#if !defined(_WIN32)
extern "C" __attribute__((visibility("default"), weak)) std::atomic<Chains *> __tslang_adapter_chains{nullptr};
#endif

static Chains *findChains()
{
#if defined(_WIN32)
    // (its number written out here: a printf would be linked into a program that has none)
    wchar_t name[] = L"Local\\tslang-function-adapters-1-0000000000";
    auto digit = sizeof(name) / sizeof(name[0]) - 2;
    for (auto id = GetCurrentProcessId(); id; id /= 10)
    {
        name[digit--] = static_cast<wchar_t>(L'0' + id % 10);
    }

    // (kept open: the name lasts as long as the process)
    auto mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(void *), name);
    if (!mapping)
    {
        return nullptr;
    }

    auto *address = static_cast<std::atomic<Chains *> *>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(void *)));
    if (!address)
    {
        CloseHandle(mapping);
        return nullptr;
    }
#else
    auto *address = static_cast<std::atomic<Chains *> *>(dlsym(RTLD_DEFAULT, "__tslang_adapter_chains"));
    if (!address)
    {
        address = &__tslang_adapter_chains;
    }
#endif

    auto *found = address->load(std::memory_order_acquire);
    if (!found)
    {
        auto *made = static_cast<Chains *>(allocate(sizeof(Chains)));
        if (address->compare_exchange_strong(found, made, std::memory_order_acq_rel))
        {
            found = made;
        }
        else
        {
            release(made);
        }
    }

#if defined(_WIN32)
    UnmapViewOfFile(address);
#endif
    return found;
}

// This runtime's chains are taken out of the list when it goes (its CRT destroys this when the library is unloaded)
struct Own
{
    Chains *all = nullptr;

    ~Own()
    {
        if (!all)
        {
            return;
        }

        all->take();
        for (auto **at = &all->first; *at;)
        {
            if (auto *chain = *at; chain->owner == this)
            {
                *at = chain->next;
                release(chain);
            }
            else
            {
                at = &chain->next;
            }
        }

        all->give();
    }
};

static Own own;

static void add(Chains *all, Table **tables)
{
    auto *chain = static_cast<Chain *>(allocate(sizeof(Chain)));
    if (!chain)
    {
        return;
    }

    chain->tables = tables;
    chain->owner = &own;
    all->take();
    for (auto *each = all->first; each; each = each->next)
    {
        if (each->tables == tables)
        {
            all->give();
            release(chain);
            return;
        }
    }

    chain->next = all->first;
    all->first = chain;
    all->give();
}

static Entry *findIn(Table *table, uintptr_t code)
{
    for (; table; table = table->next)
    {
        for (intptr_t index = 0; index < table->count; index++)
        {
            if (reinterpret_cast<uintptr_t>(table->entries[index].code) == code)
            {
                return &table->entries[index];
            }
        }
    }

    return nullptr;
}

static Entry *findAdapter(uintptr_t code)
{
    Entry *found = nullptr;
    own.all->take();
    for (auto *chain = own.all->first; chain && !found; chain = chain->next)
    {
        found = findIn(*chain->tables, code);
    }

    own.all->give();
    return found;
}

} // namespace tslang_function_adapters

// Called by a constructor of each module of a library, and of a program that loads one or is linked by hand, with the
// chain its tables are in. Gives what looks through every chain of the process.
extern "C" void *__tslang_share_function_adapters(void *tables)
{
    using namespace tslang_function_adapters;
    if (!own.all)
    {
        own.all = findChains();
        if (!own.all)
        {
            return nullptr;
        }
    }

    add(own.all, static_cast<Table **>(tables));
    return reinterpret_cast<void *>(&findAdapter);
}
