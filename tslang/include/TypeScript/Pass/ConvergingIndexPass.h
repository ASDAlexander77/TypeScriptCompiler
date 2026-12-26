#ifndef CONVERGING_INDEX_PASS__H
#define CONVERGING_INDEX_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // A binary search (#2556): `while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] < key) lo = mid + 1; else
    // hi = mid; }`. The middle is no counter, so the test of it against the typed array's window stayed in every
    // step, though it cannot fail: lo only goes up, to no more than hi, and hi only comes down, to no less than lo,
    // so the middle stays between where the two started.
    //
    // For a loop of that form - two s32 values, the middle of them by a shift, each next value its old one or the
    // middle (plus one for the lower), going round only while lower < upper - the loop gets a copy without the
    // tests of the middle against 0 and against a count the loop does not change. It is run when 0 <= lower <
    // upper <= count at the start (and upper is no more than 2^30, so the sum of the two does not wrap); anything
    // else runs the loop as it was.
    class ConvergingIndexPass : public llvm::PassInfoMixin<ConvergingIndexPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // CONVERGING_INDEX_PASS__H
