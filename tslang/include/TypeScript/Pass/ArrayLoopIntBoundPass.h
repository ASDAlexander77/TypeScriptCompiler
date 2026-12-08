#ifndef ARRAY_LOOP_INT_BOUND_PASS__H
#define ARRAY_LOOP_INT_BOUND_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // Loops bounded by a `number` (GitHub #1144 part b). `for (let i = 0; i < n; i++)` with `n: number` tests
    // `(double)i < n`, which gives the loop no trip count: neither the vectorizer nor ArrayGrowVersioningPass can
    // work with it. For an integer i and a finite n, `i < n` says what `i < ceil(n)` does (and `i <= n` what
    // `i <= floor(n)` does, mirrored for `>` and `>=`), so this pass makes two copies of such a loop: one comparing
    // integers, run when that integer bound fits the index's type, and the original for every other n - NaN,
    // infinities and bounds past the index's range - which runs as it always did.
    class ArrayLoopIntBoundPass : public llvm::PassInfoMixin<ArrayLoopIntBoundPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // ARRAY_LOOP_INT_BOUND_PASS__H
