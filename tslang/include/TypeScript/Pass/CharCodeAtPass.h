#ifndef CHAR_CODE_AT_PASS__H
#define CHAR_CODE_AT_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // The library's `charCodeAt(this: string, index: int): number` made a check against the string's length and a read.
    // The library is compiled on its own, so its body is not there to be inlined, and a loop over a text's characters
    // called it for each. The length is in front of the text (LLVMCodeHelperBase::StringAlloc), two words before it.
    //
    // First in the pipeline, so what follows sees the check and the read: the length is read once for a loop.
    class CharCodeAtPass : public llvm::PassInfoMixin<CharCodeAtPass>
    {
        // how far before the text its length is; CompileOptions::aliasTags
        unsigned prefixBytes;
        bool aliasTags;

      public:
        CharCodeAtPass(unsigned prefixBytes, bool aliasTags) : prefixBytes(prefixBytes), aliasTags(aliasTags)
        {
        }

        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // CHAR_CODE_AT_PASS__H
