#ifndef TYPESCRIPT_PASS_HEAPCALLS_H_
#define TYPESCRIPT_PASS_HEAPCALLS_H_

#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstrTypes.h"

// What makes a block of the heap and what frees one, for the passes that follow a block: asked here and nowhere
// else. The functions have other names on each platform and under each memory model - the collector's, the process
// heap's on Windows (`__tslang_heap_*`, ProcessHeapPass), the C library's on Linux - and a pass that tested one set
// of names did nothing where the other is used, with no error (#2505). What a function is to the heap is declared
// on it (`allockind`), under every name; the names below are only for a declaration that lost it.
namespace typescript
{

inline bool hasHeapKind(const llvm::CallBase &call, llvm::AllocFnKind wanted)
{
    auto kind = call.getFnAttr(llvm::Attribute::AllocKind);
    return kind.isValid() && (kind.getAllocKind() & wanted) != llvm::AllocFnKind::Unknown;
}

// frees the block it is given
inline bool isBlockFree(const llvm::CallBase &call)
{
    if (hasHeapKind(call, llvm::AllocFnKind::Free))
    {
        return true;
    }

    auto *callee = call.getCalledFunction();
    if (!callee || !callee->isDeclaration())
    {
        return false;
    }

    auto name = callee->getName();
    return name == "__tslang_heap_free" || name == "free" || name == "GC_free";
}

// makes a new block
inline bool isBlockAlloc(const llvm::CallBase &call)
{
    return hasHeapKind(call, llvm::AllocFnKind::Alloc);
}

} // namespace typescript

#endif // TYPESCRIPT_PASS_HEAPCALLS_H_
