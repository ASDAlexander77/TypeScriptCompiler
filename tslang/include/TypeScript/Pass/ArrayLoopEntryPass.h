#ifndef ARRAY_LOOP_ENTRY_PASS__H
#define ARRAY_LOOP_ENTRY_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // What a counted loop says about its bound, written in front of it for IRCE. `for (i = 0; i < n; i++)`
    // becomes a loop left when `i + 1 == n`, behind a test `0 < n`; IRCE splits a loop only when it finds that
    // test straight above the loop. Once the loops that fill the arrays are inlined above it - `const a = mk(n)` -
    // the test is theirs, further up and past a join, and the loop kept every window check and was not
    // vectorized. But the loop says it itself: a counter that goes up by one with no wrap and leaves only at
    // `== n` started below n. For an innermost loop with that one exit and nothing in it that may not return,
    // this pass writes `assume(start < n)` in its preheader. Also IRCE itself hides the test: splitting the loop
    // above puts a join between that loop's test and this one, so the assumption is written whether or not the
    // test is in sight now; and for a loop that does not say it (one with a `break`, or a call), the test in
    // sight now is written down the same way. With `remove` the pass takes its assumptions out again, once the
    // loops are split.
    class ArrayLoopEntryPass : public llvm::PassInfoMixin<ArrayLoopEntryPass>
    {
        bool remove;

      public:
        explicit ArrayLoopEntryPass(bool remove = false) : remove(remove)
        {
        }

        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // ARRAY_LOOP_ENTRY_PASS__H
