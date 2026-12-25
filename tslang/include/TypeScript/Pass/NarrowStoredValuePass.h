#ifndef NARROW_STORED_VALUE_PASS__H
#define NARROW_STORED_VALUE_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `a[i] = (i * 7 + r) & 255` of a Uint8Array in a loop: the loop's counter is 64 bits wide by now, so the value is
    // multiplied and added in 64 bits and then cut to the byte that is stored. A vector of 64-bit products costs more
    // than the loop it replaces at the default CPU level, and the vectorizer leaves the loop alone (#2473). The sums,
    // products and bit operations of a value that a loop only stores, cut to fewer bits, are worked out in those bits:
    // the low bits of each are the same.
    class NarrowStoredValuePass : public llvm::PassInfoMixin<NarrowStoredValuePass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // NARROW_STORED_VALUE_PASS__H
