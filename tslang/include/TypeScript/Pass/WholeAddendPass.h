#ifndef WHOLE_ADDEND_PASS__H
#define WHOLE_ADDEND_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `s = (s + a[i]) | 0` over a number[] (#2516): the sum comes round the loop as an s32 made a double, is added
    // to the element as doubles and made an s32 again - two conversions, a sum and a test of its size on the
    // value every step waits for. Where the element is itself a whole number that fits an s32 the result is the
    // sum of the two integers with its wrap-around (both are exact as doubles, and so is their sum), so the loop
    // carries the integer: an element is tested (it is converted and compared with itself, which waits for no
    // earlier step), a whole one is added as an integer, and any other takes the way it took before.
    class WholeAddendPass : public llvm::PassInfoMixin<WholeAddendPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // WHOLE_ADDEND_PASS__H
