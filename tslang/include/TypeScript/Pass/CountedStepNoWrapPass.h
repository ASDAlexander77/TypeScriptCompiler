#ifndef COUNTED_STEP_NO_WRAP_PASS__H
#define COUNTED_STEP_NO_WRAP_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `for (let i = 1; i < n; i++)`: `i + 1` cannot wrap where `i < n` held, and says so (`nsw`) from here on.
    // LLVM works that out itself (CorrelatedValuePropagation), but only after JumpThreading: a body with several
    // element reads - `a[i - 1] + a[i] + a[i + 1]` of a typed array, each with its window test - is threaded into
    // paths that each get their own `i + 1`, some of them no longer below the loop's test, and the counter is no
    // induction any more: the tests of `i - 1 < 0` stay, the loop is not split and not vectorized (#2514). Said
    // before the threading, the flag is on every copy, the counter is known to stay above its start, and the
    // tests against 0 fold. The same for `i - 1` where `i > n` (or `i >= c`) held, a loop that counts down.
    class CountedStepNoWrapPass : public llvm::PassInfoMixin<CountedStepNoWrapPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // COUNTED_STEP_NO_WRAP_PASS__H
