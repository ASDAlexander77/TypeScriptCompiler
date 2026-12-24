#ifndef LIBRARY_MATH_PASS__H
#define LIBRARY_MATH_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // The library's Math functions that are an instruction or a few (`Math.floor`, `Math.imul`, `Math.clz32`), and its
    // tests of a number (`Number.isNaN`), made those (#2448). The library is compiled on its own, so each was a call, and
    // a loop with one was not vectorized. The GPU's are gpu.cpp's inlineMathFunctions.
    //
    // First in the pipeline, beside CharCodeAtPass. A function the program defines itself, or names as a value, is left.
    class LibraryMathPass : public llvm::PassInfoMixin<LibraryMathPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // LIBRARY_MATH_PASS__H
