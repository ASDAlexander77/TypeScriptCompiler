#ifndef COUNTER_STEP_ROOM_PASS__H
#define COUNTER_STEP_ROOM_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `for (let i = 0; i + 1 < n; i += 2)` with an s32 n over typed arrays (#2525): a step of more than one may
    // wrap - past an n next to the highest s32 - so the loop has no count, and the window checks of what it reads
    // and writes stay in every step. The loop gets a copy, run when n leaves the step its room below the highest s32
    // and the first test holds; there the step does not wrap, and the passes after this one have a count. Every
    // other n runs the loop as it was. Only a loop that leaves by its latch alone and has a test of its own.
    class CounterStepRoomPass : public llvm::PassInfoMixin<CounterStepRoomPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // COUNTER_STEP_ROOM_PASS__H
