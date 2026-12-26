#ifndef SEARCH_LOOP_COUNTER_PASS__H
#define SEARCH_LOOP_COUNTER_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // A loop that looks for something and leaves when it has it - `some`, `every`, a `for` with a `break` or a
    // `return` - counted in an s32 against an array's length, which is 64 bits (#2550). `i + 1` may wrap, past a
    // length above the highest s32, so the counter stays 32 bits and is widened again for each element: a step
    // and a widening that the next element's address waits for, two cycles where the loop could take one. (A loop
    // with one way out is given its count by other passes; this one has none to give.)
    //
    // The loop gets a copy, run when the length is no more than the highest s32: there the step does not wrap, and
    // the counter is one of 64 bits that the addresses use as it is. Any other length runs the loop as it was.
    class SearchLoopCounterPass : public llvm::PassInfoMixin<SearchLoopCounterPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // SEARCH_LOOP_COUNTER_PASS__H
