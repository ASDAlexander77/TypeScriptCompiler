#include "TypeScript/Pass/CounterStepRoomPass.h"

#include "LoopCopy.h"

#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/SimplifyIndVar.h"

#include <optional>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// The latch goes round on `counter + step + ahead < bound`, s32 values: step a constant above one, ahead a constant
// of none or more (`i + 1 < n`), bound a value the loop does not change. The bound may be a 64-bit value, an array's
// length, with the s32 sum widened for the test (`i + 1 < a.length`, #2574: a swap written as a destructuring has
// no growing store, so no other pass gave its counter the word that it does not wrap).
struct Stepped
{
    Loop *loop;
    PHINode *counter;
    BinaryOperator *next;
    // next plus ahead, where there is one
    Instruction *tested;
    int64_t step;
    int64_t ahead;
    Value *bound;
};

std::optional<Stepped> findStepped(Loop &loop)
{
    auto *latch = loop.getLoopLatch();
    auto *branch = latch ? dyn_cast<CondBrInst>(latch->getTerminator()) : nullptr;
    auto *test = branch ? dyn_cast<ICmpInst>(branch->getCondition()) : nullptr;
    // (one way out: ScalarEvolution then takes the step's word that it does not wrap)
    auto *testedType = test ? test->getOperand(0)->getType() : nullptr;
    if (!test || !loop.isInnermost() || loop.getExitingBlock() != latch ||
        !(testedType->isIntegerTy(32) || testedType->isIntegerTy(64)))
    {
        return std::nullopt;
    }

    // the test that goes round, as `left < right`
    auto predicate = branch->getSuccessor(0) == loop.getHeader() ? test->getPredicate() : test->getInversePredicate();
    auto *left = test->getOperand(0);
    auto *right = test->getOperand(1);
    if (predicate == CmpInst::ICMP_SGT)
    {
        std::swap(left, right);
        predicate = CmpInst::ICMP_SLT;
    }

    if (predicate != CmpInst::ICMP_SLT || !loop.isLoopInvariant(right) || isa<Constant>(right))
    {
        return std::nullopt;
    }

    // (a 64-bit test is of the s32 sum, widened)
    if (testedType->isIntegerTy(64))
    {
        Value *narrow;
        if (!match(left, m_SExt(m_Value(narrow))) || !narrow->getType()->isIntegerTy(32))
        {
            return std::nullopt;
        }

        left = narrow;
    }

    Stepped found{&loop, nullptr, nullptr, nullptr, 0, 0, right};
    Value *stepped = left;
    Value *inner;
    const APInt *ahead;
    if ((match(left, m_Add(m_Value(inner), m_APInt(ahead))) || match(left, m_DisjointOr(m_Value(inner), m_APInt(ahead)))) &&
        !(isa<PHINode>(inner) && cast<PHINode>(inner)->getParent() == loop.getHeader()))
    {
        if (ahead->isNegative() || ahead->sgt(1024))
        {
            return std::nullopt;
        }

        found.ahead = ahead->getSExtValue();
        found.tested = cast<Instruction>(left);
        stepped = inner;
    }

    found.next = dyn_cast<BinaryOperator>(stepped);
    const APInt *step;
    if (!found.next || !loop.contains(found.next) || found.next->hasNoSignedWrap() ||
        !match(found.next, m_Add(m_Value(), m_APInt(step))) || step->slt(2) || step->sgt(1024))
    {
        return std::nullopt;
    }

    found.step = step->getSExtValue();
    found.counter = dyn_cast<PHINode>(found.next->getOperand(0));
    if (!found.counter || found.counter->getParent() != loop.getHeader() || found.counter->getNumIncomingValues() != 2 ||
        found.counter->getIncomingValueForBlock(latch) != found.next)
    {
        return std::nullopt;
    }

    // a test of its own: a check the passes after this one may take out
    auto tests = any_of(loop.blocks(), [&](BasicBlock *block) {
        auto *inner = block == latch ? nullptr : dyn_cast<CondBrInst>(block->getTerminator());
        return inner && isa<ICmpInst>(inner->getCondition());
    });
    // ...or no test at all and a store: a loop of one block is what the vectorizer takes, once it can count it
    auto plain = loop.getNumBlocks() == 1 && any_of(*latch, [](Instruction &instruction) { return isa<StoreInst>(instruction); });
    if ((!tests && !plain) || !ts::safeToCopy(loop))
    {
        return std::nullopt;
    }

    return found;
}

bool version(const Stepped &found, Function &function, LoopInfo &loopInfo, DominatorTree &dt, ScalarEvolution &se,
             AssumptionCache &ac, const TargetTransformInfo &tti)
{
    auto &loop = *found.loop;
    // the function passes before this one may have folded the loop's preheader into the block before it
    simplifyLoop(&loop, &dt, &loopInfo, &se, &ac, nullptr, /*PreserveLCSSA=*/false);
    if (!loop.isLoopSimplifyForm())
    {
        return true;
    }

    formLCSSARecursively(loop, dt, &loopInfo, &se);

    auto *check = loop.getLoopPreheader();
    auto *preheader = SplitBlock(check, check->getTerminator(), &dt, &loopInfo, nullptr, loop.getHeader()->getName() + ".room.ph");

    // The bound leaves the step and what the test adds their room, and the test holds before the first iteration
    // (in 64 bits: neither sum wraps). Then a counter the test let in is below the bound less ahead, and its next
    // one, with ahead, is no more than the highest s32.
    IRBuilder<> atCheck(check->getTerminator());
    auto *wideType = atCheck.getInt64Ty();
    auto *from = atCheck.CreateSExt(found.counter->getIncomingValueForBlock(preheader), wideType);
    auto *bound = atCheck.CreateSExtOrBitCast(found.bound, wideType);
    auto *room = atCheck.CreateAnd(
        atCheck.CreateICmpSLE(bound, ConstantInt::get(wideType, static_cast<int64_t>(INT32_MAX) - found.step)),
        atCheck.CreateICmpSLT(atCheck.CreateAdd(from, ConstantInt::get(wideType, found.ahead)), bound), "counter.step.room");

    // the loop as it was, for every other bound
    ValueToValueMapTy map;
    auto *original = ts::copyLoop(loop, check, preheader, ".wraps", loopInfo, dt, map);
    ts::enterEither(check, room, preheader, original->getLoopPreheader(), dt);

    found.next->setHasNoSignedWrap(true);
    if (auto *sum = dyn_cast_or_null<BinaryOperator>(found.tested); sum && sum->getOpcode() == Instruction::Add)
    {
        sum->setHasNoSignedWrap(true);
    }

    // The test's sum carried round as a wide value of its own (`p = [start + ahead, widened(next + ahead)]`, what is
    // left of `a[i + 1]` when its index is the sum the test widens): it is the counter and ahead, widened, in every
    // iteration, and said so it is a recurrence the vectorizer can follow. Left as it was, the address it indexes had
    // no known stride and the loop stayed scalar.
    auto *latchBlock = loop.getLoopLatch();
    auto *startValue = dyn_cast<ConstantInt>(found.counter->getIncomingValueForBlock(preheader));
    Value *carriedSum = found.tested ? static_cast<Value *>(found.tested) : found.next;
    SmallVector<PHINode *, 2> carried;
    for (auto &phi : loop.getHeader()->phis())
    {
        if (&phi == found.counter || !phi.getType()->isIntegerTy(64) || phi.getNumIncomingValues() != 2 || !startValue)
        {
            continue;
        }

        auto *first = dyn_cast<ConstantInt>(phi.getIncomingValueForBlock(preheader));
        auto *round = phi.getIncomingValueForBlock(latchBlock);
        if (first && first->getSExtValue() == startValue->getSExtValue() + found.ahead &&
            (match(round, m_SExt(m_Specific(carriedSum))) || match(round, m_ZExt(m_Specific(carriedSum)))))
        {
            carried.push_back(&phi);
        }
    }

    for (auto *phi : carried)
    {
        IRBuilder<> atHeader(&*loop.getHeader()->getFirstInsertionPt());
        auto *sum = atHeader.CreateAdd(found.counter, ConstantInt::get(found.counter->getType(), found.ahead), "", /*HasNUW=*/false,
                                       /*HasNSW=*/true);
        phi->replaceAllUsesWith(atHeader.CreateSExt(sum, phi->getType()));
        phi->eraseFromParent();
    }

    dt.recalculate(function);
    se.forgetLoop(&loop);

    SmallVector<WeakTrackingVH, 8> dead;
    simplifyLoopIVs(&loop, &se, &dt, &loopInfo, &tti, dead);
    RecursivelyDeleteTriviallyDeadInstructionsPermissive(dead);
    ts::foldKnownBranches(loop, loopInfo);
    dt.recalculate(function);
    se.forgetLoop(&loop);
    return true;
}

} // namespace

PreservedAnalyses ts::CounterStepRoomPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    SmallVector<Stepped, 4> all;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        if (auto found = findStepped(*loop))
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
    auto &tti = FAM.getResult<TargetIRAnalysis>(F);
    auto changed = false;
    for (auto &found : all)
    {
        changed |= version(found, F, loopInfo, dt, se, ac, tti);
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
