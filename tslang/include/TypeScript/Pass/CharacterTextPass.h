#ifndef CHARACTER_TEXT_PASS__H
#define CHARACTER_TEXT_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // What is read of a one-character text of the table (LLVMCodeHelperBase::getCharacterText) is known: its character, the
    // NUL after it, its length and its count. `s[i] == "d"` is then a compare of two characters, with no read of the
    // table (#2445).
    class CharacterTextPass : public llvm::PassInfoMixin<CharacterTextPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // CHARACTER_TEXT_PASS__H
