#ifndef HELD_BASES_PASS__H
#define HELD_BASES_PASS__H

#include "llvm/IR/PassManager.h"

namespace typescript
{
    // Under -mm=gc, last: the pointer an indexed access in a loop starts from stays alive to the loop's end (#2735).
    //
    // `for (..) use(a[i % 10])`: the code generator's loop strength reduction steps `a + 8 * i` and takes the tens off at
    // each access. Where `a` is not used after the loop nothing else of it is left in a register, and that address is soon
    // past the array: the collector found no pointer into it, and freed what the loop still read.
    class HeldBasesPass : public llvm::PassInfoMixin<HeldBasesPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &AM);

        static bool isRequired()
        {
            return true;
        }
    };
}

#endif // HELD_BASES_PASS__H
