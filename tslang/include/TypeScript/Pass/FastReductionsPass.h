#ifndef FAST_REDUCTIONS_PASS__H
#define FAST_REDUCTIONS_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // --fast-reductions (GitHub #1144 part b, off by default): a floating-point sum or product carried around a
    // loop (`s += a[i]`, `p *= a[i]`, `s -= a[i]`) is added in JavaScript's order, one element after another,
    // which keeps the loop vectorizer away from it. This pass marks the operations of each such reduction
    // `reassoc`, and nothing else: the vectorizer then adds several elements at a time in separate partial sums
    // and adds those at the end, so the result may differ in its last bits from the order the program wrote,
    // between CPUs, and between a JIT run and an executable. No other floating-point code changes (--fast-math
    // is the broad option).
    class FastReductionsPass : public llvm::PassInfoMixin<FastReductionsPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // FAST_REDUCTIONS_PASS__H
