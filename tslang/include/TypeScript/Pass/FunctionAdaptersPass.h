#ifndef FUNCTION_ADAPTERS_PASS__H
#define FUNCTION_ADAPTERS_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // A function given as another function type is an adapter that calls it, and `===` looks through the adapters
    // (#2714). An adapter is its module's own, and another file of the program, or a shared library, did not know it
    // for one (#2723). So each module lists its adapters, the lists of what is linked together are chained by a
    // constructor of each, and `__tslang_same_function(code, this, code, this)` looks there.
    //
    // Run last: only an adapter whose address is still taken is listed, so that nothing is kept for the list, and what
    // was inlined away stays away.
    //
    // `shares`: a shared library, or a module that may become one, or a program that loads one. Its chain is known to
    // the others in the process by the runtime (TypeScriptAsyncRuntime/FunctionAdapters.inc). `forOthers`: also of a
    // module with nothing of its own to say or ask, for the program's other files.
    class FunctionAdaptersPass : public llvm::PassInfoMixin<FunctionAdaptersPass>
    {
      public:
        FunctionAdaptersPass(bool shares, bool forOthers) : shares(shares), forOthers(forOthers)
        {
        }

        llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);

        static bool isRequired()
        {
            return true;
        }

      private:
        bool shares;
        bool forOthers;
    };
}

#endif // FUNCTION_ADAPTERS_PASS__H
