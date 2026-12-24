#ifndef INTEGER_REMAINDER_PASS__H
#define INTEGER_REMAINDER_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `i % 7` of two numbers (#2447): `frem`, a call of fmod. Where both are whole numbers of 32 bits, as nearly always, it
    // is an integer's remainder instead, and fmod is called for the rest. A test of the values in place, or none where
    // they are known to be whole.
    class IntegerRemainderPass : public llvm::PassInfoMixin<IntegerRemainderPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // INTEGER_REMAINDER_PASS__H
