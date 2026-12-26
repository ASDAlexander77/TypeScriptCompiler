#ifndef COUNTERS_MEET_PASS__H
#define COUNTERS_MEET_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `for (let i = 0, j = a.length - 1; i < j; i++, j--)` (#2524): two counters that go toward each other, the loop
    // round while the one that goes up is below the one that goes down. Inside the loop `i < j`, and j is no more
    // than where it started: neither leaves the range between the two starts. The passes after this one do not
    // see that - j starts from a length (64 bits wide for a number[], with no known sign for a typed array), so
    // the loop has no count and the checks of j stay.
    //
    // The loop gets a copy, run when j starts as an s32 above i and below every bound the loop tests the two
    // against. There j is an s32, neither step wraps, the tests against those bounds hold, and - i started at no
    // less than 0 - neither is negative. Every other start runs the loop as it was.
    class CountersMeetPass : public llvm::PassInfoMixin<CountersMeetPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // COUNTERS_MEET_PASS__H
