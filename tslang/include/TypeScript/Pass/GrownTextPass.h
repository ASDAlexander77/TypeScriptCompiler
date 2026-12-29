#ifndef GROWN_TEXT_PASS__H
#define GROWN_TEXT_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `a.reduce((s, x) => s + x, "")`, `a.forEach(x => { u += x; })` (#2665), under rc and own: a joined text is a new
    // block with the old text copied to its start, and the old one is let go right after it. The builder of #1189 sees
    // that where one function appends; here the `+` is in one function and the variable in another, and they come
    // together only when one is inlined into the other.
    //
    // Where the old text has the one reference that is about to go - its count word says so - its block is made larger
    // in place of a new one made, copied to and the old one freed: a long text built a piece at a time took time
    // that grew with the square of its length. The block grows in steps of an eighth of its size.
    //
    // `unique` is the count word of a text with one reference: 1 under rc, 0 under own.
    class GrownTextPass : public llvm::PassInfoMixin<GrownTextPass>
    {
      public:
        explicit GrownTextPass(int unique) : unique(unique)
        {
        }

        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);

      private:
        int unique;
    };
}

#endif // GROWN_TEXT_PASS__H
