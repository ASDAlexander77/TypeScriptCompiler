#include "TypeScript/Pass/ArrayLoopIntBoundPass.h"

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
    // ordered, with the index on the left: FCMP_OLT, FCMP_OLE, FCMP_OGT or FCMP_OGE
    CmpInst::Predicate predicate;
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

    return NumberBound{&loop, branch, index, bound, predicate};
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

    IRBuilder<> atCheck(check->getTerminator());
    auto *whole = atCheck.CreateUnaryIntrinsic(roundedUp ? Intrinsic::ceil : Intrinsic::floor, found.bound);
    Value *fits = roundedUp ? atCheck.CreateFCmpOLT(whole, beyondHighest, "number.bound.fits")
                            : atCheck.CreateFCmpOGE(whole, lowest, "number.bound.fits");
    auto *clamped = roundedUp ? atCheck.CreateBinaryIntrinsic(Intrinsic::maxnum, whole, lowest)
                              : atCheck.CreateBinaryIntrinsic(Intrinsic::minnum, whole, highest);
    // poison when the bound does not fit: read only behind `fits`
    auto *integerBound = atCheck.CreateFPToSI(clamped, found.index->getType(), "number.bound");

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
    SmallVector<BasicBlock *, 16> blocks;
    auto *original = cloneLoopWithPreheader(preheader, check, &loop, map, ".number", &loopInfo, &dt, blocks);
    remapInstructionsInBlocks(blocks, map);

    // the copies leave to the same blocks: what the loop's values are there (LCSSA phis) comes from either
    SmallVector<BasicBlock *, 4> exits;
    loop.getUniqueExitBlocks(exits);
    for (auto *exit : exits)
    {
        for (auto &phi : exit->phis())
        {
            SmallVector<std::pair<Value *, BasicBlock *>, 4> fromOriginal;
            for (unsigned i = 0, count = phi.getNumIncomingValues(); i < count; i++)
            {
                auto *from = phi.getIncomingBlock(i);
                if (!loop.contains(from))
                {
                    continue;
                }

                Value *value = phi.getIncomingValue(i);
                if (Value *mapped = map.lookup(value))
                {
                    value = mapped;
                }

                fromOriginal.push_back({value, cast<BasicBlock>(map[from])});
            }

            for (auto &[value, from] : fromOriginal)
            {
                phi.addIncoming(value, from);
            }
        }
    }

    auto *entry = check->getTerminator();
    CondBrInst::Create(fits, preheader, original->getLoopPreheader(), entry->getIterator());
    entry->eraseFromParent();

    // the integer copy
    IRBuilder<> atLatch(found.latchBranch);
    found.latchBranch->setCondition(atLatch.CreateICmp(integerPredicate, found.index, integerBound, "number.round"));

    // In the integer copy a strict bound keeps the index's step from wrapping: the index before the first
    // iteration is inside m (entered), and the latch goes round only on `p + 1 < m` (`p - 1 > m`), with m no more
    // than INT_MAX (no less than INT_MIN). Said as nsw, the index's other tests - `i < 0` in a window check -
    // fold away, and the loads behind them run on every iteration, where LICM can hoist them.
    auto *step = dyn_cast<BinaryOperator>(found.index);
    auto *phi = step && step->getOpcode() == Instruction::Add ? dyn_cast<PHINode>(step->getOperand(0)) : nullptr;
    auto *stepBy = step ? dyn_cast<ConstantInt>(step->getOperand(1)) : nullptr;
    if (entered && phi && stepBy && phi->getParent() == loop.getHeader() &&
        phi->getIncomingValueForBlock(loop.getLoopLatch()) == step &&
        ((integerPredicate == CmpInst::ICMP_SLT && stepBy->isOne()) ||
         (integerPredicate == CmpInst::ICMP_SGT && stepBy->isMinusOne())))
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
        // Only branches whose both successors are in the loop, the dropped one with another way in, are folded:
        // the loop keeps its blocks.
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
            if (taken == dropped || !loop.contains(taken) || !loop.contains(dropped) ||
                dropped->getSinglePredecessor() == block)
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
