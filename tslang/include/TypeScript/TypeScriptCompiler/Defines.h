#ifndef TYPESCRIPT_COMPILER_DEFINES_H_
#define TYPESCRIPT_COMPILER_DEFINES_H_

enum Action
{
    ActionNotSet,
    DumpAST,
    DumpMLIR,
    DumpMLIRAffine,
    DumpMLIRLLVM,
    DumpLLVMIR,
    DumpByteCode,
    DumpObj,
    DumpAssembly,
    BuildExe,
    BuildDll,
    RunJIT,
    // --emit=check: every error and warning a build reports (the MLIR passes run down to the LLVM
    // dialect, where the ownership passes and LowerToLLVM report theirs), and nothing written. Last,
    // so that `>= DumpMLIRLLVM` lowers it all the way and `<= DumpMLIRLLVM` does not dump it.
    Check
};

// How compiled code reclaims heap memory. There have always been three of these - the flag
// this replaced meant "leak everything", not "collect differently" - but they were spelled
// as one boolean. See docs/reference-counting-evaluation.md.
enum MemoryModel
{
    // Boehm-Demers-Weiser collector. The default, and the only model that reclaims today.
    MemoryModelGC,
    // Reference counting. In development, and now standing on its own: the block header holds
    // the count, the insertion points maintain it, and reaching zero frees through `free`. No
    // collector runs behind it, so what the counts miss - a cycle, an unowned case not yet
    // covered - leaks rather than being swept up. See sections 9.6 and 9.28.
    MemoryModelRC,
    // No reclamation at all.
    MemoryModelNone,
    // Single ownership, inferred at compile time: every mortal block has exactly one owner,
    // which destroys it. No count is kept; a program whose ownership cannot be proven is a
    // compile error. See docs/superpowers/specs/2026-09-24-own-memory-model-design.md.
    MemoryModelOwn
};

// --default-lib-adapters: whether the keys adapters of the default library's Error classes are taken from it
enum DefaultLibAdapters
{
    // by an executable, which this tslang links with the library it read
    DefaultLibAdaptersAuto,
    DefaultLibAdaptersOn,
    DefaultLibAdaptersOff
};

// The spelling used both by the `-mm=` flag and by the shared-library marker symbol, so the
// two can never disagree about what a model is called.
inline const char *memoryModelName(enum MemoryModel model)
{
    switch (model)
    {
    case MemoryModelRC:
        return "rc";
    case MemoryModelNone:
        return "none";
    case MemoryModelOwn:
        return "own";
    default:
        return "gc";
    }
}

#endif // TYPESCRIPT_COMPILER_DEFINES_H_