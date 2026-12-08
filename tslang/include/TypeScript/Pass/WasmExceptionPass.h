#ifndef WASMEXCEPTIONPASS__H
#define WASMEXCEPTIONPASS__H

#include "llvm/Pass.h"
#include "llvm/IR/PassManager.h"

namespace ts
{
    // wasm32/wasm64: turns the Itanium landing pads tslang emits into the funclets wasm exception
    // handling is built on. cxxRuntime (Emscripten): the C++ runtime is a real one, libc++abi, whose
    // personality routine decides the catches. See WasmExceptionPass.cpp.
    class WasmExceptionPass : public llvm::PassInfoMixin<WasmExceptionPass>
    {
        bool cxxRuntime;

    public:
        explicit WasmExceptionPass(bool cxxRuntime = false) : cxxRuntime(cxxRuntime)
        {
        }

        llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &AM);

        static bool isRequired()
        {
            return true;
        }
    };
}

#endif // WASMEXCEPTIONPASS__H
