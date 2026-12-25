#ifndef INTEGER_SUM_PASS__H
#define INTEGER_SUM_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `h = (h * 31 + s.charCodeAt(i)) & 0xffffff`, `count += Math.clz32(i)` of an int `count`: a `number` worked out
    // of whole numbers - integers made doubles, constants, their sums, differences and products, one of two of them, a
    // value that comes round a loop as one of them (#2491: `let h: number`) - that is made an integer again, or tested
    // against a constant. While its bounds stay inside 2^53 the doubles are exact, so the same arithmetic on integers
    // gives the same number, with no conversion and no test of its size on each pass of a loop.
    // A `number` that counts up by a whole step while the loop's test holds it below a whole number with bounds - an
    // index against an array's length - is one of them.
    //
    // And `x % 2 == 0`, `x % 4 != 1` of a `number` x: a test of x for a whole number and of its low bits, with no
    // remainder taken.
    class IntegerSumPass : public llvm::PassInfoMixin<IntegerSumPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // INTEGER_SUM_PASS__H
