#ifndef TYPESCRIPT_PASS_HEAPCALLS_H_
#define TYPESCRIPT_PASS_HEAPCALLS_H_

#include "llvm/IR/Attributes.h"
#include "llvm/IR/Constants.h"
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

// The bytes of the block a call makes, where they are a constant: from `allocsize` where the declaration has it,
// and otherwise by the shape every allocator used here has - one size (malloc, GC_malloc, GC_malloc_atomic,
// __tslang_heap_alloc) or a count and a size (calloc, __tslang_heap_calloc).
inline bool constantBlockSize(const llvm::CallBase &call, uint64_t &bytes)
{
    if (!isBlockAlloc(call) || hasHeapKind(call, llvm::AllocFnKind::Aligned))
    {
        return false;
    }

    auto constantArg = [&](unsigned index, uint64_t &value) {
        auto *constant = index < call.arg_size() ? llvm::dyn_cast<llvm::ConstantInt>(call.getArgOperand(index)) : nullptr;
        if (!constant || constant->getValue().getActiveBits() > 32)
        {
            return false;
        }

        value = constant->getZExtValue();
        return true;
    };

    uint64_t first = 0, second = 1;
    auto sizeAttr = call.getFnAttr(llvm::Attribute::AllocSize);
    if (sizeAttr.isValid())
    {
        auto [sizeArg, countArg] = sizeAttr.getAllocSizeArgs();
        if (!constantArg(sizeArg, first) || (countArg && !constantArg(*countArg, second)))
        {
            return false;
        }
    }
    else if (call.arg_size() == 1)
    {
        if (!constantArg(0, first))
        {
            return false;
        }
    }
    else if (call.arg_size() == 2)
    {
        if (!constantArg(0, first) || !constantArg(1, second))
        {
            return false;
        }
    }
    else
    {
        return false;
    }

    bytes = first * second;
    return true;
}

} // namespace typescript

#endif // TYPESCRIPT_PASS_HEAPCALLS_H_
