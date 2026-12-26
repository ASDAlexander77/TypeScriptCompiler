#ifndef ARRAY_RANGE_CHECK_FORM_PASS__H
#define ARRAY_RANGE_CHECK_FORM_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // A window check in the form IRCE reads (TSLANG_ISSUES 270). A typed array's `get`/`set` test
    // `index < 0 || index >= count`; once `count` is read before the loop, SimplifyCFG makes the two tests one
    // branch, `br (a || b), skip, body`. IRCE looks for the conditions under which the loop goes on into its body -
    // a comparison, or an `and` of them, on the branch's first successor - and found none in that `or`, so the
    // loop kept its check and was not vectorized. In an innermost loop this pass writes such a branch as
    // `br (!a && !b), body, skip`, the same branch, when a or b compares the loop's induction; InstCombine, after
    // IRCE, writes what is left as it likes. The same for a test InstCombine turned round: `a[i - 1]`'s
    // `i - 1 < count` is `br (i > count), skip, body` by then, which the pass writes back.
    class ArrayRangeCheckFormPass : public llvm::PassInfoMixin<ArrayRangeCheckFormPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // ARRAY_RANGE_CHECK_FORM_PASS__H
