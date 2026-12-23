#ifndef STRING_LENGTH_PASS__H
#define STRING_LENGTH_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // A string's length, found once. A string is a C string, so `s.length` is a walk to its end (strlen), and a loop
    // `for (let i = 0; i < s.length; i++) ... s.charCodeAt(i)` walked it twice a character: its time grew with the
    // square of the text. LLVM cannot tell that a string does not change, so it kept every walk.
    //
    // Here a length the compiler asked for (LowerToLLVM/AliasTags.h, tagStringLength) is taken from an earlier one of the
    // same string that every path passes, unless something between them may write into the string's bytes. And a call of
    // the library's `charCodeAt` on a string whose length is known that way becomes a check against it and a read.
    //
    // The length only ever moves to where it was already found: it is never asked for where the program did not, of a
    // string that may be null or freed there. A raw pointer made a string is a new value each time (the cast launders
    // it), so a buffer filled again and read again as a string is two strings here.
    class StringLengthPass : public llvm::PassInfoMixin<StringLengthPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // STRING_LENGTH_PASS__H
