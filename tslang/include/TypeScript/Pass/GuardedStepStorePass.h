#ifndef GUARDED_STEP_STORE_PASS__H
#define GUARDED_STEP_STORE_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `for (let j = k * k; j < n; j += k) seen[j] = 1`: the sieve. The start may have wrapped round, so the store stays
    // under its window test, and the elements are `k` apart. The vectorizer took such a loop for a gain - the counters and
    // the tests are done a vector at a time - but each element is stored on its own, after its own bit of the test has been
    // taken out of the vector and jumped on: 5 times the time over bytes, twice over 32-bit integers.
    //
    // A loop that touches memory only at such steps, stores under a test, and works out nothing but its counters,
    // addresses and tests is told not to be vectorized. One that reads elements next to each other (`if (a[i] > 50)
    // b[i * 3] = k`), or computes with floating-point numbers, is left to the vectorizer.
    class GuardedStepStorePass : public llvm::PassInfoMixin<GuardedStepStorePass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // GUARDED_STEP_STORE_PASS__H
