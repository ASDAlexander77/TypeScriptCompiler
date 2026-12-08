#ifndef ARRAY_GROW_VERSIONING_PASS__H
#define ARRAY_GROW_VERSIONING_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // Array loops whose element writes may grow the array (GitHub #1144 part b). `a[i] = v` checks `i` against
    // the array's length on every iteration and grows the array past its end, which writes the header: the
    // length is never read once for the loop and the loop is never vectorized. When the check's in-range side
    // writes none of what the length is read from, this pass works out before the loop whether every iteration
    // will be in range - the last index against the length on entry - and, when it is, runs a copy of the loop in
    // which the check is always in range and the growth is gone; otherwise the loop as it was. That changes
    // nothing a program can see (when inRange holds, so does the check, on every iteration). The pass makes the
    // copy itself: loop unswitching would, but its cost limit grows with every copy under the same outer loop and
    // turned down the second of two such loops (TSLANG_ISSUES 273).
    class ArrayGrowVersioningPass : public llvm::PassInfoMixin<ArrayGrowVersioningPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // ARRAY_GROW_VERSIONING_PASS__H
