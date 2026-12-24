#ifndef INTEGER_SUM_PASS__H
#define INTEGER_SUM_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `h = (h * 31 + s.charCodeAt(i)) & 0xffffff`, `count += Math.clz32(i)` of an int `count`: a sum of two whole numbers of
    // at most 32 bits, one of them a `number`, that is made an int again. It is worked out as an integer - the double sum
    // is exact, so it is the same - where it went to a double and back with a test of its size on each pass of a loop.
    // Only where nothing else reads the double sum.
    class IntegerSumPass : public llvm::PassInfoMixin<IntegerSumPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // INTEGER_SUM_PASS__H
