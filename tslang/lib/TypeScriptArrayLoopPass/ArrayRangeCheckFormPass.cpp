#include "TypeScript/Pass/ArrayRangeCheckFormPass.h"

#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// a comparison of an induction of `loop` with a value the loop does not change
bool comparesInduction(ICmpInst *compare, Loop &loop, ScalarEvolution &se)
{
    for (unsigned side = 0; side < 2; side++)
    {
        auto *rec = dyn_cast<SCEVAddRecExpr>(se.getSCEV(compare->getOperand(side)));
        if (rec && rec->getLoop() == &loop && loop.isLoopInvariant(compare->getOperand(1 - side)))
        {
            return true;
        }
    }

    return false;
}

bool rewrite(CondBrInst *branch, Loop &loop, ScalarEvolution &se)
{
    // the body - where both tests fail - is the second successor, in the loop
    if (!loop.contains(branch->getSuccessor(1)))
    {
        return false;
    }

    Value *first;
    Value *second;
    auto *condition = branch->getCondition();
    auto logical = match(condition, m_LogicalOr(m_Value(first), m_Value(second)));
    if (!logical)
    {
        return false;
    }

    // a test already known to fail - `index < 0` for an index from 0 with no wrap - leaves the other one alone:
    // `false || b` is b, and `a || false` is a
    IRBuilder<> atBranch(branch);
    auto inverted = [&](ICmpInst *compare) {
        return atBranch.CreateICmp(compare->getInversePredicate(), compare->getOperand(0), compare->getOperand(1),
                                   "range.in");
    };
    Value *inRange = nullptr;
    if (match(first, m_ZeroInt()) || match(second, m_ZeroInt()))
    {
        auto *only = dyn_cast<ICmpInst>(match(first, m_ZeroInt()) ? second : first);
        if (!only || !comparesInduction(only, loop, se))
        {
            return false;
        }

        inRange = inverted(only);
    }
    else
    {
        auto *a = dyn_cast<ICmpInst>(first);
        auto *b = dyn_cast<ICmpInst>(second);
        if (!a || !b || (!comparesInduction(a, loop, se) && !comparesInduction(b, loop, se)))
        {
            return false;
        }

        // `a || b` as a select ignores b when a holds (b may be poison then): `!a && !b`, as a select, ignores b
        // when !a fails - the same
        auto *notA = inverted(a);
        auto *notB = inverted(b);
        inRange = isa<SelectInst>(condition) ? atBranch.CreateLogicalAnd(notA, notB, "range.in")
                                             : atBranch.CreateAnd(notA, notB, "range.in");
    }

    branch->setCondition(inRange);
    branch->swapSuccessors();
    if (condition->use_empty())
    {
        cast<Instruction>(condition)->eraseFromParent();
    }

    return true;
}

} // namespace

PreservedAnalyses ts::ArrayRangeCheckFormPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);

    auto changed = false;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        if (!loop->isInnermost())
        {
            continue;
        }

        for (auto *block : loop->blocks())
        {
            if (auto *branch = dyn_cast<CondBrInst>(block->getTerminator()); branch && block != loop->getLoopLatch())
            {
                changed |= rewrite(branch, *loop, se);
            }
        }

        if (changed)
        {
            se.forgetLoop(loop);
        }
    }

    if (!changed)
    {
        return PreservedAnalyses::all();
    }

    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
}
