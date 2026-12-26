#ifndef CARRIED_SELECT_PASS__H
#define CARRIED_SELECT_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // A value that comes round a loop as one of two (#2517), which LLVM writes as a select on the value every step
    // waits for:
    //
    // `if (a[i] > m) m = a[i]`, a maximum or a minimum. The vectorizer takes one only where no value is a NaN and
    // either zero will do. So the loop is entered when the start is no NaN, an element that is one counts as the
    // infinity that is never taken, and when the loop ends on a zero a copy of the loop as it was runs from the start.
    // Only a loop that writes nothing: it can be run twice.
    //
    // `m = Math.max(m, a[i])` (llvm.maximum, #2523) goes the same way; its NaN that wins is a flag or-ed on the side,
    // and a NaN seen sends the copy from the start as a zero does.
    //
    // `if (a[i] > 0.5) s += a[i]`: `s + (test ? a[i] : -0.0)`, the same sum for every s, with the choice off the
    // value that comes round.
    class CarriedSelectPass : public llvm::PassInfoMixin<CarriedSelectPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // CARRIED_SELECT_PASS__H
