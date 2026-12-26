#include "TypeScript/Pass/CountedStepNoWrapPass.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// how far up the dominator tree a test of the counter is looked for
const unsigned MaxDominators = 16;

// Whether `value` is below some value (up: `value < x`, so value + 1 does not wrap) or above one (`value > x`,
// so value - 1 does not) on every way to `block`, by a branch above it; `isSigned` picks the comparison.
bool boundedAt(Value *value, bool up, bool isSigned, BasicBlock *block, DominatorTree &dt)
{
    auto *node = dt.getNode(block);
    for (unsigned depth = 0; node && depth < MaxDominators; depth++)
    {
        node = node->getIDom();
        if (!node)
        {
            break;
        }

        auto *branch = dyn_cast<CondBrInst>(node->getBlock()->getTerminator());
        auto *compare = branch ? dyn_cast<ICmpInst>(branch->getCondition()) : nullptr;
        if (!compare || branch->getSuccessor(0) == branch->getSuccessor(1))
        {
            continue;
        }

        for (unsigned successor = 0; successor < 2; successor++)
        {
            // the test as it holds on this edge, with `value` on its left
            auto predicate = successor == 0 ? compare->getPredicate() : compare->getInversePredicate();
            auto *other = compare->getOperand(1);
            if (compare->getOperand(1) == value)
            {
                predicate = ICmpInst::getSwappedPredicate(predicate);
                other = compare->getOperand(0);
            }
            else if (compare->getOperand(0) != value)
            {
                break;
            }

            // strictly below or above anything; or not below (not above) a constant that is not the last value
            auto strict = up ? (isSigned ? ICmpInst::ICMP_SLT : ICmpInst::ICMP_ULT) : (isSigned ? ICmpInst::ICMP_SGT : ICmpInst::ICMP_UGT);
            auto loose = up ? (isSigned ? ICmpInst::ICMP_SLE : ICmpInst::ICMP_ULE) : (isSigned ? ICmpInst::ICMP_SGE : ICmpInst::ICMP_UGE);
            auto holds = predicate == strict;
            if (!holds && predicate == loose)
            {
                if (auto *constant = dyn_cast<ConstantInt>(other))
                {
                    auto &limit = constant->getValue();
                    holds = up ? (isSigned ? !limit.isMaxSignedValue() : !limit.isMaxValue())
                               : (isSigned ? !limit.isMinSignedValue() : !limit.isMinValue());
                }
            }

            if (holds && dt.dominates(BasicBlockEdge(node->getBlock(), branch->getSuccessor(successor)), block))
            {
                return true;
            }
        }
    }

    return false;
}

} // namespace

PreservedAnalyses ts::CountedStepNoWrapPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    DominatorTree *dt = nullptr;
    auto changed = false;
    for (auto &block : F)
    {
        for (auto &instruction : block)
        {
            // a step of a loop's counter, or of a value that goes round a loop some other way: x + 1, x - 1
            auto *step = dyn_cast<BinaryOperator>(&instruction);
            Value *value = nullptr;
            auto up = false;
            if (!step || !step->getType()->isIntegerTy())
            {
                continue;
            }

            if (match(step, m_Add(m_Value(value), m_One())) || match(step, m_Sub(m_Value(value), m_AllOnes())))
            {
                up = true;
            }
            else if (!match(step, m_Add(m_Value(value), m_AllOnes())) && !match(step, m_Sub(m_Value(value), m_One())))
            {
                continue;
            }

            if (!isa<PHINode>(value) || (step->hasNoSignedWrap() && step->hasNoUnsignedWrap()))
            {
                continue;
            }

            if (!dt)
            {
                dt = &FAM.getResult<DominatorTreeAnalysis>(F);
            }

            // (`x - 1` written `x + -1` wraps as an unsigned sum whenever x is not 0: only the signed flag there, and
            // likewise for `x - -1`)
            auto isSum = step->getOpcode() == Instruction::Add;
            if (!step->hasNoSignedWrap() && boundedAt(value, up, /*isSigned=*/true, &block, *dt))
            {
                step->setHasNoSignedWrap(true);
                changed = true;
            }

            if (!step->hasNoUnsignedWrap() && isSum == up && boundedAt(value, up, /*isSigned=*/false, &block, *dt))
            {
                step->setHasNoUnsignedWrap(true);
                changed = true;
            }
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
