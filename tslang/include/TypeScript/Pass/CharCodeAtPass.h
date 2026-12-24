#ifndef CHAR_CODE_AT_PASS__H
#define CHAR_CODE_AT_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // The library's `charCodeAt(this: string, index: int): number` made a check against the string's length and a read.
    // The library is compiled on its own, so its body is not there to be inlined, and a loop over a text's characters
    // called it for each. The length is in front of the text (CompileOptions::heapBlockHeaderBytes), 32 bits of its block's header.
    //
    // First in the pipeline, so what follows sees the check and the read: the length is read once for a loop. Every read
    // of a string's length is said to be no negative number here too.
    class CharCodeAtPass : public llvm::PassInfoMixin<CharCodeAtPass>
    {
        // how far before the text its length is; CompileOptions::aliasTags
        unsigned headerBytes;
        bool aliasTags;

      public:
        CharCodeAtPass(unsigned headerBytes, bool aliasTags) : headerBytes(headerBytes), aliasTags(aliasTags)
        {
        }

        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

namespace ts
{
    // The library's functions that only read a string (`charCodeAt`, `startsWith`, `indexOf`, ...) are said to: they give
    // nothing back and throw nothing, so -mm=rc's reference of the string held around such a call is not needed
    // (RcPairEliminationPass, #2454), and the call needs no way out for an exception.
    class StringReadsPass : public llvm::PassInfoMixin<StringReadsPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
    };
}

#endif // CHAR_CODE_AT_PASS__H
