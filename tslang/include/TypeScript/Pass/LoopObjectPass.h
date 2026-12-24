#ifndef LOOP_OBJECT_PASS__H
#define LOOP_OBJECT_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `for (...) v = v.add(step)` (#2453): an object made in each pass of a loop and read only in the next, through the
    // variable that carries it. The variable is a phi of the objects, which keeps each in memory. What is read of the
    // object is carried instead, a phi for each field, and an object that nothing reads any more is not made. Objects no
    // one else sees only: used by loads, stores and frees, and by such phis.
    class LoopObjectPass : public llvm::PassInfoMixin<LoopObjectPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // LOOP_OBJECT_PASS__H
