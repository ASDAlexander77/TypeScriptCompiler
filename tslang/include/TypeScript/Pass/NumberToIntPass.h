#ifndef NUMBER_TO_INT_PASS__H
#define NUMBER_TO_INT_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `x | 0`, `s ^= a[i]`, `ints[i] = numbers[i] * 16`, `t[Math.floor(x)]` (#2530): a `number` made a 32-bit
    // integer goes through 64 bits - `fptosi double to i64`, cut to 32, and 0 for what is 2^63 or more or no number -
    // since a number of 2^31 or more wraps round, as in JavaScript. No x86 before AVX-512 converts doubles to 64-bit
    // integers in a vector, so a loop with one in it is not vectorized, or converts its elements one at a time.
    //
    // Nearly every number so converted is inside 32 bits, and those have a vector instruction. Before the vectorizer,
    // the conversions in innermost loops are written as calls of a function the vectorizer is told the vector forms
    // of (the pass with no `expand`); after it, the calls are written out again (`expand`): one left alone as it was,
    // one of a vector as the 32-bit conversion of all its elements, and - when one of them is not inside 32 bits, told
    // by one test of the whole vector - each element as before.
    // `Math.floor`, `Math.ceil` and `Math.trunc` of the number first are part of the call: a vector of them is the
    // conversion and a step down or up, with no call of floor() where the processor has no instruction for it.
    class NumberToIntPass : public llvm::PassInfoMixin<NumberToIntPass>
    {
        bool expand;

      public:
        explicit NumberToIntPass(bool expand = false) : expand(expand)
        {
        }

        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // NUMBER_TO_INT_PASS__H
