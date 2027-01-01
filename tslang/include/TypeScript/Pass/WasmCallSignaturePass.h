#ifndef WASM_CALL_SIGNATURE_PASS__H
#define WASM_CALL_SIGNATURE_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // A direct call whose arguments are not the function's makes a wasm module that does not load, also where it never
    // runs: wasm checks all code. A function value is called in two branches, with `this` and without, and when LLVM
    // knows the function the branch that never runs becomes such a call. LLVM repairs those (WebAssemblyFixFunctionBitcasts)
    // unless a struct is among the arguments or is the result, and a union value is one (#3046). Such a call has no defined
    // behaviour in LLVM IR, so the code is made unreachable from there on.
    //
    // Last in the pipeline: inlining is what makes the calls direct.
    class WasmCallSignaturePass : public llvm::PassInfoMixin<WasmCallSignaturePass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);

        static bool isRequired()
        {
            return true;
        }
    };
}

#endif // WASM_CALL_SIGNATURE_PASS__H
