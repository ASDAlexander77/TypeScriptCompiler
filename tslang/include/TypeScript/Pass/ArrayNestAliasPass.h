#ifndef ARRAY_NEST_ALIAS_PASS__H
#define ARRAY_NEST_ALIAS_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // Loop nests over arrays whose data alias analysis cannot tell apart (GitHub #1845). An array is a reference to
    // its header, and its data is read from the header: two arrays' elements may be the same memory, as far as LLVM
    // knows. The vectorizer then checks at run time, around each inner loop, that what one writes does not overlap
    // what another reads, and LICM can keep nothing written in registers across the outer loop (matmul's row of c
    // across k), its stores being on one side of that check. This pass checks once, before the outer loop, that the
    // bytes each array's accesses in the nest reach do not overlap those of any other the nest writes - the first and
    // last address of each, from their scalar evolution - and runs a copy of the nest in which the accesses of each
    // array are in a scope the others' are not (`!alias.scope`, `!noalias`); otherwise the nest as it was. That changes
    // nothing a program can see: the arrays are the same memory only where the check fails (`matmul(a, a, a)`).
    class ArrayNestAliasPass : public llvm::PassInfoMixin<ArrayNestAliasPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // ARRAY_NEST_ALIAS_PASS__H
