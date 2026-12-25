#include "TypeScript/Pass/ArrayLoopIntBoundPass.h"

#include "LoopCopy.h"

#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#include "llvm/Transforms/Utils/SimplifyIndVar.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <cmath>
#include <optional>

using namespace llvm;

namespace
{

// The loop goes round or leaves on `(double)index predicate bound`, in its latch: index an integer of at most 32
// bits (so the conversion is exact) that changes each iteration, bound a double the loop does not change.
struct NumberBound
{
    Loop *loop;
    CondBrInst *latchBranch;
    Value *index;
    Value *bound;
    // the test that sends the loop round again, ordered, with the index on the left: FCMP_OLT, FCMP_OLE, FCMP_OGT
    // or FCMP_OGE
    CmpInst::Predicate predicate;
    // the latch's first successor is the header: the comparison as it is sends the loop round (InstCombine
    // writes `round on i >= n` as `leave on i < n`)
    bool roundFirst;
};

std::optional<NumberBound> findNumberBound(Loop &loop, ScalarEvolution &se)
{
    auto *latch = loop.getLoopLatch();
    auto *branch = latch ? dyn_cast<CondBrInst>(latch->getTerminator()) : nullptr;
    if (!branch)
    {
        return std::nullopt;
    }

    // one way round, one way out
    auto *header = loop.getHeader();
    auto roundFirst = branch->getSuccessor(0) == header;
    if (roundFirst == (branch->getSuccessor(1) == header) || loop.contains(branch->getSuccessor(roundFirst ? 1 : 0)))
    {
        return std::nullopt;
    }

    auto *compare = dyn_cast<FCmpInst>(branch->getCondition());
    if (!compare)
    {
        return std::nullopt;
    }

    auto predicate = compare->getPredicate();
    auto *converted = dyn_cast<SIToFPInst>(compare->getOperand(0));
    auto *bound = compare->getOperand(1);
    if (!converted)
    {
        converted = dyn_cast<SIToFPInst>(compare->getOperand(1));
        bound = compare->getOperand(0);
        predicate = CmpInst::getSwappedPredicate(predicate);
    }

    if (!converted || !bound->getType()->isDoubleTy() || !loop.isLoopInvariant(bound))
    {
        return std::nullopt;
    }

    auto *index = converted->getOperand(0);
    if (!index->getType()->isIntegerTy() || index->getType()->getIntegerBitWidth() > 32)
    {
        return std::nullopt;
    }

    // the test that goes round: the latch's comparison, or its inverse when it is the test that leaves
    if (!roundFirst)
    {
        predicate = CmpInst::getInversePredicate(predicate);
    }

    // NaN never reaches the integer copy, so the unordered comparisons say what the ordered ones do there
    predicate = CmpInst::getOrderedPredicate(predicate);
    if (predicate != CmpInst::FCMP_OLT && predicate != CmpInst::FCMP_OLE && predicate != CmpInst::FCMP_OGT &&
        predicate != CmpInst::FCMP_OGE)
    {
        return std::nullopt;
    }

    // worth a copy only when the index is the loop's induction: then the integer copy has a trip count
    auto *rising = dyn_cast<SCEVAddRecExpr>(se.getSCEV(index));
    if (!rising || rising->getLoop() != &loop)
    {
        return std::nullopt;
    }

    // as SimpleLoopUnswitch asks before it copies a loop: no exception pads in it or where it leaves (a
    // try/catch in the loop's body), no token used outside its block, nothing that may not be duplicated
    if (!loop.isSafeToClone())
    {
        return std::nullopt;
    }

    for (auto *block : loop.blocks())
    {
        if (block->isEHPad())
        {
            return std::nullopt;
        }

        for (auto &instruction : *block)
        {
            if (instruction.getType()->isTokenTy() && instruction.isUsedOutsideOfBlock(block))
            {
                return std::nullopt;
            }

            if (auto *call = dyn_cast<CallBase>(&instruction); call && call->isConvergent())
            {
                return std::nullopt;
            }
        }
    }

    SmallVector<BasicBlock *, 4> exits;
    loop.getUniqueExitBlocks(exits);
    for (auto *exit : exits)
    {
        if (exit->isEHPad())
        {
            return std::nullopt;
        }
    }

    return NumberBound{&loop, branch, index, bound, predicate, roundFirst};
}

// For an integer i and a finite n:
//   i < n  <=> i < ceil(n)     i >= n <=> i >= ceil(n)
//   i <= n <=> i <= floor(n)   i > n  <=> i > floor(n)
// The integer bound m must hold in the index's type, iN. Past the side of the range where every i gives the same
// answer the bound is clamped: ceil(n) <= INT_MIN makes `i < n` false and `i >= n` true for every i, as
// INT_MIN does; floor(n) >= INT_MAX makes `i <= n` true and `i > n` false, as INT_MAX does. Past the other side
// (ceil(n) > INT_MAX, floor(n) < INT_MIN) no integer bound says the same, so that n - and NaN, which fails every
// ordered comparison - runs the original loop.
bool version(const NumberBound &found, Function &function, LoopInfo &loopInfo, DominatorTree &dt,
             ScalarEvolution &se, AssumptionCache &ac, const TargetTransformInfo &tti)
{
    auto &loop = *found.loop;
    // the function passes before this one may have folded the loop's preheader into the block before it
    auto changed = simplifyLoop(&loop, &dt, &loopInfo, &se, &ac, nullptr, /*PreserveLCSSA=*/false);
    if (!loop.isLoopSimplifyForm())
    {
        return changed;
    }

    formLCSSARecursively(loop, dt, &loopInfo, &se);

    auto *check = loop.getLoopPreheader();
    auto *preheader = SplitBlock(check, check->getTerminator(), &dt, &loopInfo, nullptr,
                                 loop.getHeader()->getName() + ".int.ph");

    auto roundedUp = found.predicate == CmpInst::FCMP_OLT || found.predicate == CmpInst::FCMP_OGE;
    auto bits = found.index->getType()->getIntegerBitWidth();
    auto *doubleType = found.bound->getType();
    auto half = std::ldexp(1.0, bits - 1);
    auto *beyondHighest = ConstantFP::get(doubleType, half);
    auto *highest = ConstantFP::get(doubleType, half - 1);
    auto *lowest = ConstantFP::get(doubleType, -half);

    auto integerPredicate = found.predicate == CmpInst::FCMP_OLT   ? CmpInst::ICMP_SLT
                            : found.predicate == CmpInst::FCMP_OLE ? CmpInst::ICMP_SLE
                            : found.predicate == CmpInst::FCMP_OGT ? CmpInst::ICMP_SGT
                                                                   : CmpInst::ICMP_SGE;

    // the index steps by one toward the bound: `p + 1` against m (`p - 1`)
    auto *step = dyn_cast<BinaryOperator>(found.index);
    auto *phi = step && step->getOpcode() == Instruction::Add ? dyn_cast<PHINode>(step->getOperand(0)) : nullptr;
    auto *stepBy = step ? dyn_cast<ConstantInt>(step->getOperand(1)) : nullptr;
    auto upward = integerPredicate == CmpInst::ICMP_SLT || integerPredicate == CmpInst::ICMP_SLE;
    auto towardBound = phi && stepBy && phi->getParent() == loop.getHeader() &&
                       phi->getIncomingValueForBlock(loop.getLoopLatch()) == step &&
                       (upward ? stepBy->isOne() : stepBy->isMinusOne());
    auto strict = integerPredicate == CmpInst::ICMP_SLT || integerPredicate == CmpInst::ICMP_SGT;
    // or by more than one (#2487: `i += 2` against `n: number`), against a strict bound
    auto stride = stepBy && stepBy->getValue().getSignificantBits() <= 11 ? stepBy->getSExtValue() : 0;
    auto strides = phi && strict && phi->getParent() == loop.getHeader() &&
                   phi->getIncomingValueForBlock(loop.getLoopLatch()) == step && (upward ? stride > 1 : stride < -1);

    IRBuilder<> atCheck(check->getTerminator());
    auto *whole = atCheck.CreateUnaryIntrinsic(roundedUp ? Intrinsic::ceil : Intrinsic::floor, found.bound);
    Value *fits = roundedUp ? atCheck.CreateFCmpOLT(whole, beyondHighest, "number.bound.fits")
                            : atCheck.CreateFCmpOGE(whole, lowest, "number.bound.fits");
    auto *clamped = roundedUp ? atCheck.CreateBinaryIntrinsic(Intrinsic::maxnum, whole, lowest)
                              : atCheck.CreateBinaryIntrinsic(Intrinsic::minnum, whole, highest);
    // poison when the bound does not fit: read only behind `fits`
    auto *integerBound = atCheck.CreateFPToSI(clamped, found.index->getType(), "number.bound");
    // `i <= n` with floor(n) >= INT_MAX (`i >= n`, ceil(n) <= INT_MIN) goes round for every i: the index wraps,
    // and only another exit ends the loop. That n runs the original loop, so the integer copy's step does not wrap,
    // and its latch is the strict `p + 1 < m + 1` (`p - 1 > m - 1`), which ScalarEvolution counts - it counts
    // `p + 1 <= m` only for an index it knows does not wrap as a signed value.
    Value *roundBound = integerBound;
    auto roundPredicate = integerPredicate;
    if (towardBound && !strict)
    {
        auto *indexType = cast<IntegerType>(found.index->getType());
        fits = atCheck.CreateLogicalAnd(
            fits,
            upward ? atCheck.CreateICmpSLT(integerBound, ConstantInt::get(indexType, APInt::getSignedMaxValue(bits)))
                   : atCheck.CreateICmpSGT(integerBound, ConstantInt::get(indexType, APInt::getSignedMinValue(bits))),
            "number.bound.inside");
        roundBound = atCheck.CreateAdd(integerBound, ConstantInt::getSigned(indexType, upward ? 1 : -1),
                                       "number.bound.next", /*HasNUW=*/false, /*HasNSW=*/true);
        roundPredicate = upward ? CmpInst::ICMP_SLT : CmpInst::ICMP_SGT;
    }

    // A step of k wraps from the last k - 1 values below INT_MAX: the integer copy runs for a bound that leaves
    // them out, so that an index the latch let in has its next one.
    if (strides)
    {
        auto *indexType = cast<IntegerType>(found.index->getType());
        fits = atCheck.CreateLogicalAnd(
            fits,
            upward ? atCheck.CreateICmpSLE(integerBound,
                                           ConstantInt::get(indexType, APInt::getSignedMaxValue(bits) - (stride - 1)))
                   : atCheck.CreateICmpSGE(integerBound,
                                           ConstantInt::get(indexType, APInt::getSignedMinValue(bits) + (-stride - 1))),
            "number.bound.inside");
    }

    // The integer copy also runs only when the latch would let in the index before the first iteration (the
    // loop was rotated behind the same test in its `number` form, so this holds whenever the loop is entered):
    // IRCE, which splits typed-array window checks, wants to see it before the loop, as integers.
    SCEVExpander expander(se, "number.bound");
    auto *index = dyn_cast<SCEVAddRecExpr>(se.getSCEV(found.index));
    auto *before = index ? se.getMinusSCEV(index->getStart(), index->getStepRecurrence(se)) : nullptr;
    auto entered = before && expander.isSafeToExpandAt(before, check->getTerminator());
    if (entered)
    {
        auto *indexBefore = expander.expandCodeFor(before, found.index->getType(), check->getTerminator());
        fits = atCheck.CreateLogicalAnd(fits, atCheck.CreateICmp(integerPredicate, indexBefore, integerBound),
                                        "number.bound.entered");
    }

    // the original loop, for every other bound
    ValueToValueMapTy map;
    auto *original = ts::copyLoop(loop, check, preheader, ".number", loopInfo, dt, map);
    ts::enterEither(check, fits, preheader, original->getLoopPreheader(), dt);

    // the integer copy
    IRBuilder<> atLatch(found.latchBranch);
    // the integer test goes round: the latch's successors follow it
    found.latchBranch->setCondition(atLatch.CreateICmp(roundPredicate, found.index, roundBound, "number.round"));
    if (!found.roundFirst)
    {
        found.latchBranch->swapSuccessors();
    }

    // In the integer copy the bound keeps the index's step from wrapping: the index before the first iteration is
    // inside m (entered), and the latch goes round only on `p + 1 < m` with m no more than INT_MAX, or on
    // `p + 1 < m + 1` with m less than INT_MAX (`p - 1 > m`, `p - 1 > m - 1` at the bottom). Said as nsw, the index's
    // other tests - `i < 0` in a window check - fold away, and the loads behind them run on every iteration, where
    // LICM can hoist them; and the loop has a trip count, which grow-check splitting reads.
    // (and with a step of k, on `p + k < m` with m no more than INT_MAX - (k - 1))
    if (entered && (towardBound || strides))
    {
        step->setHasNoSignedWrap(true);
    }

    // the blocks after the loops are now reached from both copies
    dt.recalculate(function);
    se.forgetLoop(&loop);

    SmallVector<WeakTrackingVH, 8> dead;
    if (simplifyLoopIVs(&loop, &se, &dt, &loopInfo, &tti, dead))
    {
        RecursivelyDeleteTriviallyDeadInstructionsPermissive(dead);

        // A test that folded leaves `br i1 false` behind: while it stays, the blocks after it do not run on every
        // iteration, and LICM, before IRCE looks at the loop, hoists none of their loads (the window's count).
        // An exit it leaves behind - the negative-index test of a store, which nsw makes false - keeps grow-check
        // splitting from the loop. Only branches that stay in the loop are folded, the dropped successor with
        // another way in, or an exit in no loop: every loop keeps its blocks.
        for (auto *block : loop.blocks())
        {
            auto *branch = dyn_cast<CondBrInst>(block->getTerminator());
            auto *known = branch ? dyn_cast<ConstantInt>(branch->getCondition()) : nullptr;
            if (!known)
            {
                continue;
            }

            auto *taken = branch->getSuccessor(known->isOne() ? 0 : 1);
            auto *dropped = branch->getSuccessor(known->isOne() ? 1 : 0);
            if (taken == dropped || !loop.contains(taken) ||
                (dropped->getSinglePredecessor() == block && (loop.contains(dropped) || loopInfo.getLoopFor(dropped))))
            {
                continue;
            }

            dropped->removePredecessor(block);
            UncondBrInst::Create(taken, branch->getIterator());
            branch->eraseFromParent();
        }

        dt.recalculate(function);
        se.forgetLoop(&loop);
    }

    return true;
}

} // namespace

PreservedAnalyses ts::ArrayLoopIntBoundPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);
    auto &ac = FAM.getResult<AssumptionAnalysis>(F);
    auto &tti = FAM.getResult<TargetIRAnalysis>(F);

    SmallVector<NumberBound, 4> bounds;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        if (loop->isInnermost())
        {
            if (auto found = findNumberBound(*loop, se))
            {
                bounds.push_back(*found);
            }
        }
    }

    if (bounds.empty())
    {
        return PreservedAnalyses::all();
    }

    auto changed = false;
    for (auto &found : bounds)
    {
        changed |= version(found, F, loopInfo, dt, se, ac, tti);
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
