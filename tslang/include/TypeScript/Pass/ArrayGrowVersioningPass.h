#ifndef ARRAY_GROW_VERSIONING_PASS__H
#define ARRAY_GROW_VERSIONING_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // Array loops whose element writes may grow the array (GitHub #1144 part b). `a[i] = v` checks `i` against
    // the array's length on every iteration and grows the array past its end, which writes the header: the
    // length is never read once for the loop and the loop is never vectorized. When the check's in-range side
    // writes none of what the length is read from, this pass works out before the loop whether every iteration
    // will be in range - the last index against the length on entry - and makes the check `inRange || check`.
    // That changes nothing a program can see (when the first holds, so does the second, on every iteration);
    // loop unswitching, run after it, then makes a copy of the loop for the case known in range, in which the
    // growth is gone.
    class ArrayGrowVersioningPass : public llvm::PassInfoMixin<ArrayGrowVersioningPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // ARRAY_GROW_VERSIONING_PASS__H
