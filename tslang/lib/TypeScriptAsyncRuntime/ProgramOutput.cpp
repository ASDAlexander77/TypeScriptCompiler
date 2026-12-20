// print() in a library writes with the program's stdout (GitHub #1997).
//
// On Windows every module tslang links carries the static CRT (/MT, exe.cpp), so a library has a stdout
// buffer of its own beside the program's. Under a pipe or a redirect both are fully buffered: an
// executable wrote a library's lines when the library was unloaded at exit, after all of its own, and
// the JIT ends with TerminateProcess (jit.cpp), which unloads nothing, so they were lost.
//
// The program writes for both. `__tslang_puts` is the program's print: an executable's link exports
// it (-export:__tslang_puts, exe.cpp) and tslang.exe exports its own for the programs it runs (jit.cpp).
// Not __declspec(dllexport) here: a library links this runtime too, and must not export it - another
// library linking the first's import library would have it twice (as ProcessHeapExports.inc says of
// the heap's). A library's print calls `__tslang_library_puts` (LowerToLLVM.cpp, PrintOpLowering),
// which finds the program's at its first line and calls it. A program that exports none - a host
// tslang did not build, an executable linked with an older runtime - leaves the library on its own
// stdout, flushed at every line, so that nothing is lost: only the order can differ there.
#if defined(_WIN32)

#include <atomic>
#include <cstdio>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

extern "C" void __tslang_puts(const char *s)
{
    std::puts(s);
}

namespace
{

using PutsFn = void (*)(const char *);

void libraryOwnPuts(const char *s)
{
    std::puts(s);
    std::fflush(stdout);
}

std::atomic<PutsFn> programPuts{nullptr};

} // namespace

extern "C" void __tslang_library_puts(const char *s)
{
    auto puts = programPuts.load(std::memory_order_acquire);
    if (puts == nullptr)
    {
        puts = reinterpret_cast<PutsFn>(GetProcAddress(GetModuleHandleW(nullptr), "__tslang_puts"));
        if (puts == nullptr)
        {
            puts = &libraryOwnPuts;
        }

        programPuts.store(puts, std::memory_order_release);
    }

    puts(s);
}

#endif
