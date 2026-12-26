#include "TypeScript/Pass/ConvergingIndexPass.h"

#include "LoopCopy.h"

#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// the longest loop copied
const unsigned MaxInstructions = 96;

struct Converging
{
    Loop *loop;
    PHINode *lower;
    PHINode *upper;
    Instruction *middle;
    // a test of the middle and what it is while the middle is inside; the count it is tested against, or null
    // for a test against 0
    SmallVector<std::tuple<ICmpInst *, bool, Value *>, 4> tests;
};

// `next`, what comes round for `value`, is `value` itself or `other` on every way: a select or a phi of the two,
// or one of them
bool isOneOf(Value *next, Value *value, Value *other, Loop &loop, unsigned depth = 0)
{
    if (next == value || next == other)
    {
        return true;
    }

    if (depth > 4)
    {
        return false;
    }

    if (auto *select = dyn_cast<SelectInst>(next))
    {
        return isOneOf(select->getTrueValue(), value, other, loop, depth + 1) &&
               isOneOf(select->getFalseValue(), value, other, loop, depth + 1);
    }

    auto *phi = dyn_cast<PHINode>(next);
    return phi && loop.contains(phi) && phi->getParent() != loop.getHeader() &&
           all_of(phi->incoming_values(), [&](Value *incoming) { return isOneOf(incoming, value, other, loop, depth + 1); });
}

bool findConverging(Loop &loop, Converging &found)
{
    auto *latch = loop.getLoopLatch();
    auto *branch = latch ? dyn_cast<CondBrInst>(latch->getTerminator()) : nullptr;
    auto *goesRound = branch ? dyn_cast<ICmpInst>(branch->getCondition()) : nullptr;
    if (!goesRound || !loop.isInnermost() || !loop.getLoopPredecessor() || !ts::safeToCopy(loop))
    {
        return false;
    }

    // the latch goes round on `lower < upper`, the two that come round
    auto predicate = branch->getSuccessor(0) == loop.getHeader() ? goesRound->getPredicate() : goesRound->getInversePredicate();
    auto *nextLower = goesRound->getOperand(0);
    auto *nextUpper = goesRound->getOperand(1);
    if (predicate == CmpInst::ICMP_SGT)
    {
        std::swap(nextLower, nextUpper);
        predicate = CmpInst::ICMP_SLT;
    }

    if (predicate != CmpInst::ICMP_SLT || !nextLower->getType()->isIntegerTy(32))
    {
        return false;
    }

    unsigned size = 0;
    for (auto *block : loop.blocks())
    {
        size += block->size();
    }

    if (size > MaxInstructions)
    {
        return false;
    }

    for (auto &lower : loop.getHeader()->phis())
    {
        for (auto &upper : loop.getHeader()->phis())
        {
            if (&lower == &upper || lower.getIncomingValueForBlock(latch) != nextLower ||
                upper.getIncomingValueForBlock(latch) != nextUpper || lower.getNumIncomingValues() != 2 ||
                upper.getNumIncomingValues() != 2)
            {
                continue;
            }

            // the middle: (lower + upper) >> 1, in the loop
            Instruction *middle = nullptr;
            for (auto *user : lower.users())
            {
                auto *sum = dyn_cast<Instruction>(user);
                if (!sum || !loop.contains(sum) || !match(sum, m_c_Add(m_Specific(&lower), m_Specific(&upper))))
                {
                    continue;
                }

                for (auto *half : sum->users())
                {
                    if (match(half, m_Shr(m_Specific(sum), m_One())) && loop.contains(cast<Instruction>(half)))
                    {
                        middle = cast<Instruction>(half);
                    }
                }
            }

            if (!middle)
            {
                continue;
            }

            // the lower one next is itself or the middle plus one; the upper one itself or the middle
            Value *above = nullptr;
            for (auto *user : middle->users())
            {
                if (match(user, m_Add(m_Specific(middle), m_One())))
                {
                    above = user;
                }
            }

            if (!isOneOf(nextLower, &lower, above ? above : &lower, loop) || !isOneOf(nextUpper, &upper, middle, loop))
            {
                continue;
            }

            found.loop = &loop;
            found.lower = &lower;
            found.upper = &upper;
            found.middle = middle;
            for (auto *user : middle->users())
            {
                auto *test = dyn_cast<ICmpInst>(user);
                if (!test || !loop.contains(test))
                {
                    continue;
                }

                auto testPredicate = test->getPredicate();
                auto *against = test->getOperand(1);
                if (against == middle)
                {
                    testPredicate = ICmpInst::getSwappedPredicate(testPredicate);
                    against = test->getOperand(0);
                }

                if (!loop.isLoopInvariant(against))
                {
                    continue;
                }

                auto *constant = dyn_cast<ConstantInt>(against);
                if (constant && constant->isZero() && (testPredicate == CmpInst::ICMP_SLT || testPredicate == CmpInst::ICMP_SGE))
                {
                    found.tests.push_back({test, testPredicate == CmpInst::ICMP_SGE, nullptr});
                }
                else if (constant && constant->isMinusOne() && (testPredicate == CmpInst::ICMP_SLE || testPredicate == CmpInst::ICMP_SGT))
                {
                    found.tests.push_back({test, testPredicate == CmpInst::ICMP_SGT, nullptr});
                }
                else if (testPredicate == CmpInst::ICMP_SLT || testPredicate == CmpInst::ICMP_ULT)
                {
                    found.tests.push_back({test, true, against});
                }
                else if (testPredicate == CmpInst::ICMP_SGE || testPredicate == CmpInst::ICMP_UGE)
                {
                    found.tests.push_back({test, false, against});
                }
            }

            return !found.tests.empty();
        }
    }

    return false;
}

void version(Converging &found, Function &function, LoopInfo &loopInfo, DominatorTree &dt, ScalarEvolution &se, AssumptionCache &ac)
{
    auto &loop = *found.loop;
    simplifyLoop(&loop, &dt, &loopInfo, &se, &ac, nullptr, /*PreserveLCSSA=*/false);
    if (!loop.isLoopSimplifyForm())
    {
        return;
    }

    formLCSSARecursively(loop, dt, &loopInfo, &se);

    auto *check = loop.getLoopPreheader();
    auto *preheader = SplitBlock(check, check->getTerminator(), &dt, &loopInfo, nullptr, loop.getHeader()->getName() + ".converging.ph");

    // 0 <= lower < upper <= 2^30 at the start, and upper no more than each count: the middle of the two is then
    // between them, with no wrap, at every step
    IRBuilder<> atCheck(check->getTerminator());
    auto *lower = found.lower->getIncomingValueForBlock(preheader);
    auto *upper = found.upper->getIncomingValueForBlock(preheader);
    auto *type = lower->getType();
    Value *inside = atCheck.CreateAnd(atCheck.CreateICmpSGE(lower, ConstantInt::get(type, 0)), atCheck.CreateICmpSLT(lower, upper));
    inside = atCheck.CreateAnd(inside, atCheck.CreateICmpSLE(upper, ConstantInt::get(type, 1 << 30)));
    SmallPtrSet<Value *, 4> counts;
    for (auto &[test, whenInside, count] : found.tests)
    {
        if (count && counts.insert(count).second)
        {
            inside = atCheck.CreateAnd(inside, atCheck.CreateICmpSLE(upper, count));
        }
    }

    inside->setName("converging.index.inside");

    ValueToValueMapTy map;
    auto *original = ts::copyLoop(loop, check, preheader, ".tested", loopInfo, dt, map);
    ts::enterEither(check, inside, preheader, original->getLoopPreheader(), dt);

    for (auto &[test, whenInside, count] : found.tests)
    {
        test->replaceAllUsesWith(ConstantInt::getBool(test->getContext(), whenInside));
        test->eraseFromParent();
    }

    // (a name the loop is known by in the IR, for the tests)
    loop.getHeader()->setName("converging.index.loop");
    ts::foldKnownBranches(loop, loopInfo);
    dt.recalculate(function);
    se.forgetLoop(&loop);
}

} // namespace

PreservedAnalyses ts::ConvergingIndexPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    SmallVector<Converging, 2> all;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        Converging found;
        if (findConverging(*loop, found))
        {
            all.push_back(std::move(found));
        }
    }

    if (all.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);
    auto &ac = FAM.getResult<AssumptionAnalysis>(F);
    for (auto &found : all)
    {
        version(found, F, loopInfo, dt, se, ac);
    }

    return PreservedAnalyses::none();
}
