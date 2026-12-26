#include "TypeScript/Pass/SearchLoopCounterPass.h"

#include "LoopCopy.h"

#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

#include <optional>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// the longest loop copied
const unsigned MaxInstructions = 64;

// the latch goes round on `sext(counter + 1) < bound`: an s32 counter from a constant, a 64-bit bound the loop
// does not change
struct Search
{
    Loop *loop;
    PHINode *counter;
    BinaryOperator *next;
    Value *bound;
};

std::optional<Search> findSearch(Loop &loop)
{
    auto *latch = loop.getLoopLatch();
    auto *branch = latch ? dyn_cast<CondBrInst>(latch->getTerminator()) : nullptr;
    auto *test = branch ? dyn_cast<ICmpInst>(branch->getCondition()) : nullptr;
    // (with one way out the loop has a count, or other passes give it one)
    if (!test || !loop.isInnermost() || loop.getExitingBlock() || !test->getOperand(0)->getType()->isIntegerTy(64))
    {
        return std::nullopt;
    }

    auto predicate = branch->getSuccessor(0) == loop.getHeader() ? test->getPredicate() : test->getInversePredicate();
    auto *left = test->getOperand(0);
    auto *right = test->getOperand(1);
    if (predicate == CmpInst::ICMP_SGT)
    {
        std::swap(left, right);
        predicate = CmpInst::ICMP_SLT;
    }

    Value *stepped;
    if (predicate != CmpInst::ICMP_SLT || !loop.isLoopInvariant(right) || !match(left, m_SExt(m_Value(stepped))))
    {
        return std::nullopt;
    }

    Search found{&loop, nullptr, dyn_cast<BinaryOperator>(stepped), right};
    if (!found.next || !loop.contains(found.next) || !found.next->getType()->isIntegerTy(32) || found.next->hasNoSignedWrap() ||
        !match(found.next, m_Add(m_Value(), m_One())))
    {
        return std::nullopt;
    }

    found.counter = dyn_cast<PHINode>(found.next->getOperand(0));
    if (!found.counter || found.counter->getParent() != loop.getHeader() || found.counter->getNumIncomingValues() != 2 ||
        found.counter->getIncomingValueForBlock(latch) != found.next)
    {
        return std::nullopt;
    }

    // (a copy of a short loop: a long one does not wait for its counter)
    unsigned size = 0;
    for (auto *block : loop.blocks())
    {
        size += block->size();
    }

    if (size > MaxInstructions)
    {
        return std::nullopt;
    }

    // from a constant with room for the first step
    auto *preheader = loop.getLoopPredecessor();
    auto *from = preheader ? dyn_cast<ConstantInt>(found.counter->getIncomingValueForBlock(preheader)) : nullptr;
    if (!from || from->isNegative() || from->getValue().isMaxSignedValue() || !ts::safeToCopy(loop))
    {
        return std::nullopt;
    }

    return found;
}

void version(const Search &found, Function &function, LoopInfo &loopInfo, DominatorTree &dt, ScalarEvolution &se,
             AssumptionCache &ac)
{
    auto &loop = *found.loop;
    simplifyLoop(&loop, &dt, &loopInfo, &se, &ac, nullptr, /*PreserveLCSSA=*/false);
    if (!loop.isLoopSimplifyForm())
    {
        return;
    }

    formLCSSARecursively(loop, dt, &loopInfo, &se);

    auto *check = loop.getLoopPreheader();
    auto *preheader = SplitBlock(check, check->getTerminator(), &dt, &loopInfo, nullptr, loop.getHeader()->getName() + ".search.ph");

    IRBuilder<> atCheck(check->getTerminator());
    auto *wideType = atCheck.getInt64Ty();
    auto *room = atCheck.CreateICmpSLE(found.bound, ConstantInt::get(wideType, static_cast<int64_t>(INT32_MAX)), "search.counter.room");

    // the loop as it was, for a longer bound
    ValueToValueMapTy map;
    auto *original = ts::copyLoop(loop, check, preheader, ".wraps", loopInfo, dt, map);
    ts::enterEither(check, room, preheader, original->getLoopPreheader(), dt);

    // A counter the test let in is below a bound of no more than the highest s32: the step does not wrap, and the
    // counter and its step are the low halves of 64-bit ones.
    found.next->setHasNoSignedWrap(true);
    found.next->setHasNoUnsignedWrap(true);

    auto *latch = loop.getLoopLatch();
    auto *from = cast<ConstantInt>(found.counter->getIncomingValueForBlock(preheader));
    auto *wide = PHINode::Create(wideType, 2, found.counter->getName() + ".wide", found.counter->getIterator());
    auto *wideNext = BinaryOperator::CreateNUWAdd(wide, ConstantInt::get(wideType, 1), found.next->getName() + ".wide",
                                                  std::next(found.next->getIterator()));
    wideNext->setHasNoSignedWrap(true);
    wideNext->setDebugLoc(found.next->getDebugLoc());
    wide->addIncoming(ConstantInt::get(wideType, from->getSExtValue()), preheader);
    wide->addIncoming(wideNext, latch);

    for (auto [narrow, replacement] : {std::pair<Value *, Value *>{found.counter, wide}, {found.next, wideNext}})
    {
        for (auto *user : make_early_inc_range(narrow->users()))
        {
            auto *widened = dyn_cast<CastInst>(user);
            if (widened && (isa<SExtInst>(widened) || isa<ZExtInst>(widened)) && widened->getType() == wideType &&
                loop.contains(widened))
            {
                widened->replaceAllUsesWith(replacement);
                widened->eraseFromParent();
            }
        }
    }

    dt.recalculate(function);
    se.forgetLoop(&loop);
}

} // namespace

PreservedAnalyses ts::SearchLoopCounterPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    SmallVector<Search, 4> all;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        if (auto found = findSearch(*loop))
        {
            all.push_back(*found);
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
