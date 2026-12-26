#include "TypeScript/Pass/ArrayLoopEntryPass.h"

#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// marks the assumptions this pass wrote, for the pass that takes them out
const char *LOOP_ENTERED = "tslang.loop.entered";

// the loop is left only from its latch, when `counter + 1 == bound`: the counter's start, the bound and whether
// the counter's step has no signed wrap (otherwise no unsigned wrap)
struct CountedExit
{
    Value *start = nullptr;
    Value *bound = nullptr;
    bool isSigned = false;
};

bool countedExit(Loop &loop, CountedExit &result)
{
    auto *preheader = loop.getLoopPreheader();
    auto *latch = loop.getLoopLatch();
    if (!preheader || !latch || loop.getExitingBlock() != latch)
    {
        return false;
    }

    auto *branch = dyn_cast<CondBrInst>(latch->getTerminator());
    if (!branch)
    {
        return false;
    }

    CmpPredicate predicate;
    Value *next;
    Value *bound;
    if (!match(branch->getCondition(), m_ICmp(predicate, m_Value(next), m_Value(bound))))
    {
        return false;
    }

    // left when the two are equal
    auto leavesOnTrue = !loop.contains(branch->getSuccessor(0));
    if (predicate != (leavesOnTrue ? ICmpInst::ICMP_EQ : ICmpInst::ICMP_NE))
    {
        return false;
    }

    if (!loop.isLoopInvariant(bound))
    {
        std::swap(next, bound);
    }

    auto *step = dyn_cast<BinaryOperator>(next);
    if (!loop.isLoopInvariant(bound) || !step || step->getOpcode() != Instruction::Add || !loop.contains(step) ||
        (!step->hasNoSignedWrap() && !step->hasNoUnsignedWrap()))
    {
        return false;
    }

    Value *stepped;
    auto *counter = match(step, m_c_Add(m_Value(stepped), m_One())) ? dyn_cast<PHINode>(stepped) : nullptr;
    if (!counter || counter->getParent() != loop.getHeader() || counter->getNumIncomingValues() != 2 ||
        counter->getIncomingValueForBlock(latch) != step)
    {
        return false;
    }

    result.start = counter->getIncomingValueForBlock(preheader);
    result.bound = bound;
    result.isSigned = step->hasNoSignedWrap();
    return result.start != nullptr;
}

// every step of the loop reaches the next one: nothing in it throws, exits or waits for ever, so a wrap of the
// counter - undefined once the latch branches on it - is reached whenever the bound is not above the start
bool alwaysGoesOn(Loop &loop)
{
    for (auto *block : loop.blocks())
    {
        for (auto &instruction : *block)
        {
            if (!isGuaranteedToTransferExecutionToSuccessor(&instruction))
            {
                return false;
            }
        }
    }

    return true;
}

} // namespace

PreservedAnalyses ts::ArrayLoopEntryPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto changed = false;
    if (remove)
    {
        for (auto &instruction : make_early_inc_range(instructions(F)))
        {
            if (auto *assume = dyn_cast<AssumeInst>(&instruction); assume && assume->getMetadata(LOOP_ENTERED))
            {
                auto *condition = dyn_cast<Instruction>(assume->getArgOperand(0));
                FAM.getResult<AssumptionAnalysis>(F).unregisterAssumption(assume);
                assume->eraseFromParent();
                if (condition && condition->use_empty())
                {
                    condition->eraseFromParent();
                }

                changed = true;
            }
        }
    }
    else
    {
        auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
        auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);
        auto &assumptions = FAM.getResult<AssumptionAnalysis>(F);

        for (auto *loop : loopInfo.getLoopsInPreorder())
        {
            // a loop of one block has no test for IRCE to take out
            CountedExit exit;
            if (!loop->isInnermost() || loop->getNumBlocks() < 2 || !countedExit(*loop, exit) || !alwaysGoesOn(*loop))
            {
                continue;
            }

            // (not `isLoopEntryGuardedByCond`: the test it finds above the loop is the one IRCE's split of the loop
            // before this one puts behind a join)
            auto predicate = exit.isSigned ? ICmpInst::ICMP_SLT : ICmpInst::ICMP_ULT;
            if (se.isKnownPredicate(predicate, se.getSCEV(exit.start), se.getSCEV(exit.bound)))
            {
                continue;
            }

            IRBuilder<> atEntry(loop->getLoopPreheader()->getTerminator());
            auto *assume = atEntry.CreateAssumption(atEntry.CreateICmp(predicate, exit.start, exit.bound, "loop.entered"));
            assume->setMetadata(LOOP_ENTERED, MDNode::get(F.getContext(), {}));
            assumptions.registerAssumption(cast<AssumeInst>(assume));
            se.forgetLoop(loop);
            changed = true;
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
