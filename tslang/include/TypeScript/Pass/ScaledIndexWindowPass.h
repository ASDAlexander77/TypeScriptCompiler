#ifndef SCALED_INDEX_WINDOW_PASS__H
#define SCALED_INDEX_WINDOW_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `o[2 * i] = a[i]; o[2 * i + 1] = b[i]` in a counted loop (#2556): the index is the counter times a constant,
    // plus one, and IRCE splits a loop only for an index that steps as the counter does. So each store kept the
    // test of its index against the view's window, and the loop was not vectorized.
    //
    // The tests of such an index - one that steps by a constant of two or more, against 0 and against a count the
    // loop does not change - all hold when they hold for the first and the last iteration. The loop gets a copy
    // with none of them, run when they do (worked out in 64 bits from the loop's count, where nothing wraps); any
    // other count runs the loop as it was.
    class ScaledIndexWindowPass : public llvm::PassInfoMixin<ScaledIndexWindowPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // SCALED_INDEX_WINDOW_PASS__H
