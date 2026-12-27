#ifndef LOCAL_BLOCK_PASS__H
#define LOCAL_BLOCK_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // A small block of the heap that its function only writes and reads goes on the stack (#2563).
    //
    // The text of a number is such a block: `id=${r} x=${k}` made one for each number, wrote the digits into
    // it, copied them into the line and left it to the collector - three blocks for one text, and the block is
    // most of what a short text costs. The same holds for any block of a size known now that is never stored
    // anywhere, returned, or given to a function that may keep it.
    //
    // A block is taken when its size is a constant no larger than the limit and every use of its address, through
    // any offsets, is a load from it, a store into it, a memcpy/memmove/memset on it, a comparison with null, a
    // call that does not keep the argument, or a call that frees it (which is dropped). The address may not pass
    // through a phi or a select: one slot serves every pass of a loop around the site, and with none of those each
    // use reads the block of its own pass.
    //
    // Under rc such a block has a count, changed by atomic instructions where the object may be shared. A block of
    // the stack is not: they become a plain load, add and store.
    class LocalBlockPass : public llvm::PassInfoMixin<LocalBlockPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &AM);
    };
}

#endif // LOCAL_BLOCK_PASS__H
