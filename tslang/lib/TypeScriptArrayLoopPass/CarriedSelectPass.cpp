#include "TypeScript/Pass/CarriedSelectPass.h"

#include "LoopCopy.h"

#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// `carried` comes round the loop as `result`, one of itself and `other`
struct Chosen
{
    PHINode *carried;
    SelectInst *result;
    Value *other;
    // other is the true value
    bool otherWhenTrue;
    // or `carried` comes round as llvm.maximum / llvm.minimum of itself and `other` (Math.max, Math.min: no result)
    IntrinsicInst *call = nullptr;

    Instruction *made() const
    {
        return call ? cast<Instruction>(call) : result;
    }
};

// Math.max(m, a[i]), Math.min: a NaN wins and -0 is below 0
std::optional<std::pair<Chosen, bool>> mathExtreme(PHINode *carried, Loop &loop)
{
    auto *latch = loop.getLoopLatch();
    if (!latch || !carried->getType()->isFloatingPointTy() || carried->getBasicBlockIndex(latch) < 0)
    {
        return std::nullopt;
    }

    auto *call = dyn_cast<IntrinsicInst>(carried->getIncomingValueForBlock(latch));
    if (!call || !loop.contains(call) ||
        (call->getIntrinsicID() != Intrinsic::maximum && call->getIntrinsicID() != Intrinsic::minimum))
    {
        return std::nullopt;
    }

    auto *left = call->getArgOperand(0);
    auto *right = call->getArgOperand(1);
    if ((left == carried) == (right == carried))
    {
        return std::nullopt;
    }

    return std::pair{Chosen{carried, nullptr, left == carried ? right : left, false, call}, call->getIntrinsicID() == Intrinsic::maximum};
}

// `if (x < m) m = x` as it is before the branch is folded - a block that chooses, an empty one, and `either` a phi
// of the block both go to: the select it is, and the branch gone. (After the loop is cut in ranges the folding has
// not been done yet.)
SelectInst *selectOf(PHINode *either, Loop &loop, LoopInfo &loopInfo, DominatorTree &dt)
{
    auto *join = either->getParent();
    if (either->getNumIncomingValues() != 2 || loopInfo.getLoopFor(join) != &loop)
    {
        return nullptr;
    }

    for (unsigned i = 0; i < 2; i++)
    {
        auto *chooser = either->getIncomingBlock(i);
        auto *empty = either->getIncomingBlock(1 - i);
        auto *choice = dyn_cast<CondBrInst>(chooser->getTerminator());
        if (!choice || chooser == empty || empty->getSinglePredecessor() != chooser || &empty->front() != empty->getTerminator() ||
            empty->getSingleSuccessor() != join || loopInfo.getLoopFor(empty) != &loop)
        {
            continue;
        }

        auto emptyWhenTrue = choice->getSuccessor(0) == empty && choice->getSuccessor(1) == join;
        if (!emptyWhenTrue && !(choice->getSuccessor(0) == join && choice->getSuccessor(1) == empty))
        {
            continue;
        }

        SmallVector<PHINode *, 4> phis;
        for (auto &phi : join->phis())
        {
            phis.push_back(&phi);
        }

        SelectInst *made = nullptr;
        for (auto *phi : phis)
        {
            auto *whenEmpty = phi->getIncomingValueForBlock(empty);
            auto *otherwise = phi->getIncomingValueForBlock(chooser);
            auto *select = cast<SelectInst>(SelectInst::Create(choice->getCondition(), emptyWhenTrue ? whenEmpty : otherwise,
                                                               emptyWhenTrue ? otherwise : whenEmpty, "", join->getFirstInsertionPt()));
            select->takeName(phi);
            phi->replaceAllUsesWith(select);
            if (phi == either)
            {
                made = select;
            }

            phi->eraseFromParent();
        }

        IRBuilder<> atChoice(choice);
        atChoice.CreateBr(join);
        choice->eraseFromParent();
        loopInfo.removeBlock(empty);
        empty->eraseFromParent();
        dt.recalculate(*join->getParent());
        return made;
    }

    return nullptr;
}

std::optional<Chosen> chosenOf(PHINode *carried, Loop &loop, LoopInfo &loopInfo, DominatorTree &dt, bool &changed)
{
    auto *latch = loop.getLoopLatch();
    if (!latch || !carried->getType()->isFloatingPointTy() || carried->getBasicBlockIndex(latch) < 0)
    {
        return std::nullopt;
    }

    auto *next = carried->getIncomingValueForBlock(latch);
    if (auto *either = dyn_cast<PHINode>(next); either && either != carried && is_contained(either->incoming_values(), carried))
    {
        if (auto *select = selectOf(either, loop, loopInfo, dt))
        {
            changed = true;
            next = select;
        }
    }

    auto *result = dyn_cast<SelectInst>(next);
    if (!result || !loop.contains(result))
    {
        return std::nullopt;
    }

    if (result->getFalseValue() == carried && result->getTrueValue() != carried)
    {
        return Chosen{carried, result, result->getTrueValue(), true};
    }

    if (result->getTrueValue() == carried && result->getFalseValue() != carried)
    {
        return Chosen{carried, result, result->getFalseValue(), false};
    }

    return std::nullopt;
}

// `test ? s + x : s`: s + (test ? x : -0.0); a difference `s - x` with +0.0. Either is s itself for every s
// (a NaN stays one), so the sum does not wait for the choice.
bool sumUnderTest(const Chosen &chosen)
{
    auto *sum = dyn_cast<BinaryOperator>(chosen.other);
    if (!sum || !sum->hasOneUse() || sum->getParent() != chosen.result->getParent())
    {
        return false;
    }

    Value *addend = nullptr;
    auto isSum = sum->getOpcode() == Instruction::FAdd;
    if (isSum && (sum->getOperand(0) == chosen.carried) != (sum->getOperand(1) == chosen.carried))
    {
        addend = sum->getOperand(sum->getOperand(0) == chosen.carried ? 1 : 0);
    }
    else if (sum->getOpcode() == Instruction::FSub && sum->getOperand(0) == chosen.carried && sum->getOperand(1) != chosen.carried)
    {
        addend = sum->getOperand(1);
    }

    if (!addend)
    {
        return false;
    }

    auto *nothing = ConstantFP::get(addend->getType(), isSum ? -0.0 : 0.0);
    IRBuilder<> builder(chosen.result);
    auto *part = chosen.otherWhenTrue ? builder.CreateSelect(chosen.result->getCondition(), addend, nothing, "addend.or.none")
                                      : builder.CreateSelect(chosen.result->getCondition(), nothing, addend, "addend.or.none");
    auto *all = isSum ? builder.CreateFAdd(chosen.carried, part) : builder.CreateFSub(chosen.carried, part);
    if (auto *made = dyn_cast<Instruction>(all))
    {
        made->copyFastMathFlags(sum);
    }

    all->takeName(chosen.result);
    chosen.result->replaceAllUsesWith(all);
    chosen.result->eraseFromParent();
    sum->eraseFromParent();
    return true;
}

// `x > m ? x : m` and its like: whether the greater of the two is kept (or the less); none when the choice is
// not that - an element that is a NaN must leave m as it is
std::optional<bool> keepsGreater(const Chosen &chosen)
{
    auto *test = dyn_cast<FCmpInst>(chosen.result->getCondition());
    if (!test || !test->hasOneUse())
    {
        return std::nullopt;
    }

    // `other predicate carried` holds exactly when other is taken
    auto predicate = test->getPredicate();
    if (test->getOperand(0) == chosen.carried && test->getOperand(1) == chosen.other)
    {
        predicate = test->getSwappedPredicate();
    }
    else if (test->getOperand(0) != chosen.other || test->getOperand(1) != chosen.carried)
    {
        return std::nullopt;
    }

    if (!chosen.otherWhenTrue)
    {
        predicate = FCmpInst::getInversePredicate(predicate);
    }

    switch (predicate)
    {
    case FCmpInst::FCMP_OGT:
    case FCmpInst::FCMP_OGE:
        return true;
    case FCmpInst::FCMP_OLT:
    case FCmpInst::FCMP_OLE:
        return false;
    default:
        return std::nullopt;
    }
}

// the loop can be run a second time from its start: it writes nothing and stops nowhere, and leaves by its latch
bool runsTwice(Loop &loop)
{
    auto *latch = loop.getLoopLatch();
    if (!loop.getLoopPreheader() || !latch || loop.getExitingBlock() != latch || !loop.getExitBlock() || !loop.isInnermost() ||
        !loop.isLoopSimplifyForm())
    {
        return false;
    }

    for (auto *block : loop.blocks())
    {
        if (block->isEHPad())
        {
            return false;
        }

        for (auto &instruction : *block)
        {
            if (instruction.mayHaveSideEffects() || instruction.getType()->isTokenTy())
            {
                return false;
            }
        }
    }

    return true;
}

// the value is read by its test and its choice only, and what is chosen is read after the loop only
bool readAfterOnly(const Chosen &chosen, Loop &loop)
{
    auto *carried = chosen.carried;
    auto *result = chosen.made();
    Value *test = chosen.result ? chosen.result->getCondition() : nullptr;
    return none_of(carried->users(), [&](User *user) { return user != test && user != result; }) &&
           none_of(result->users(), [&](User *user) {
               auto *reader = dyn_cast<Instruction>(user);
               return reader != carried && (!reader || loop.contains(reader));
           });
}

// (chosen, the greater is kept): the maximums and minimums of one loop
void extremes(ArrayRef<std::pair<Chosen, bool>> all, Loop &loop, LoopInfo &loopInfo, DominatorTree &dt, ScalarEvolution &se)
{
    auto *preheader = loop.getLoopPreheader();
    auto *header = loop.getHeader();
    auto *latch = loop.getLoopLatch();

    // The loop as it was, a copy: entered when a start is a NaN
    formLCSSARecursively(loop, dt, &loopInfo, &se);
    auto *ownPreheader = SplitBlock(preheader, preheader->getTerminator(), &dt, &loopInfo, nullptr, header->getName() + ".extreme.ph");
    ValueToValueMapTy map;
    auto *exact = ts::copyLoop(loop, preheader, ownPreheader, ".exact", loopInfo, dt, map);
    IRBuilder<> atEntry(preheader->getTerminator());
    Value *starts = nullptr;
    for (auto &[chosen, greater] : all)
    {
        auto *start = chosen.carried->getIncomingValueForBlock(ownPreheader);
        auto *isNumber = atEntry.CreateFCmpORD(start, start, "extreme.start");
        starts = starts ? atEntry.CreateAnd(starts, isNumber) : isNumber;
    }

    ts::enterEither(preheader, starts, ownPreheader, exact->getLoopPreheader(), dt);

    // The loop itself. An element that is a NaN is never taken: it is the infinity that is never taken either, and
    // then neither of the two is a NaN - the start is none - which is what the vectorizer asks of a maximum; which
    // zero of two is kept is settled on the way out.
    // Math.max's NaN that wins is seen on the side - a flag, or-ed - and settled on the way out, too.
    SmallVector<Value *, 2> results;
    SmallVector<Value *, 2> sawNaN;
    for (auto &[chosen, greater] : all)
    {
        auto *result = chosen.made();
        IRBuilder<> atResult(result);
        auto *other = chosen.other;
        if (chosen.call)
        {
            auto *seenBefore = PHINode::Create(atResult.getInt1Ty(), 2, "extreme.nan", header->begin());
            auto *seen = atResult.CreateOr(seenBefore, atResult.CreateFCmpUNO(other, other), "extreme.nan.next");
            seenBefore->addIncoming(atResult.getFalse(), ownPreheader);
            seenBefore->addIncoming(seen, latch);
            sawNaN.push_back(seen);
        }

        auto *number = atResult.CreateSelect(atResult.CreateFCmpORD(other, other), other, ConstantFP::getInfinity(other->getType(), greater),
                                             "extreme.number");
        FastMathFlags flags;
        flags.setNoNaNs();
        flags.setNoSignedZeros();
        auto *isBeyond = cast<Instruction>(atResult.CreateFCmp(greater ? FCmpInst::FCMP_OGT : FCmpInst::FCMP_OLT, number, chosen.carried));
        isBeyond->setFastMathFlags(flags);
        auto *kept = cast<Instruction>(atResult.CreateSelect(isBeyond, number, chosen.carried));
        kept->setFastMathFlags(flags);
        kept->takeName(result);
        result->replaceAllUsesWith(kept);
        if (chosen.result)
        {
            auto *test = cast<Instruction>(chosen.result->getCondition());
            result->eraseFromParent();
            test->eraseFromParent();
        }
        else
        {
            result->eraseFromParent();
        }

        results.push_back(kept);
    }

    // each step waits for the one before, and the vectorizer's own two in a row are not enough of them side by side
    addStringMetadataToLoop(&loop, "llvm.loop.interleave.count", 8);

    // on the way out: a zero may be the other zero, so the copy runs from the start
    auto *exit = loop.getExitBlock();
    auto *check = SplitEdge(latch, exit, &dt, &loopInfo);
    auto *leave = check->getTerminator();
    IRBuilder<> atCheck(leave);
    Value *zeros = nullptr;
    for (auto *seen : sawNaN)
    {
        zeros = zeros ? atCheck.CreateOr(zeros, seen) : seen;
    }

    for (auto *kept : results)
    {
        auto *isZero = atCheck.CreateFCmpOEQ(kept, ConstantFP::get(kept->getType(), 0.0), "extreme.zero");
        zeros = zeros ? atCheck.CreateOr(zeros, isZero) : isZero;
    }

    auto *again = CondBrInst::Create(zeros, exact->getLoopPreheader(), exit, leave->getIterator());
    again->setMetadata(LLVMContext::MD_prof, MDBuilder(header->getContext()).createBranchWeights(1, 2000));
    leave->eraseFromParent();
    dt.recalculate(*header->getParent());
    formLCSSARecursively(loop, dt, &loopInfo, &se);
    se.forgetLoop(&loop);
}

} // namespace

PreservedAnalyses ts::CarriedSelectPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    if (loopInfo.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);

    // (the loops there are now: a copy made below is not looked at)
    SmallVector<Loop *, 8> loops(loopInfo.getLoopsInPreorder());
    auto changed = false;
    for (auto *loop : loops)
    {
        SmallVector<PHINode *, 4> phis;
        for (auto &phi : loop->getHeader()->phis())
        {
            phis.push_back(&phi);
        }

        SmallVector<std::pair<Chosen, bool>, 2> kept;
        for (auto *phi : phis)
        {
            auto chosen = chosenOf(phi, *loop, loopInfo, dt, changed);
            if (!chosen)
            {
                if (auto math = mathExtreme(phi, *loop); math && readAfterOnly(math->first, *loop))
                {
                    kept.push_back(*math);
                }

                continue;
            }

            if (sumUnderTest(*chosen))
            {
                changed = true;
            }
            else if (auto greater = keepsGreater(*chosen); greater && readAfterOnly(*chosen, *loop))
            {
                kept.push_back({*chosen, *greater});
            }
        }

        if (!kept.empty() && runsTwice(*loop))
        {
            extremes(kept, *loop, loopInfo, dt, se);
            changed = true;
        }
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
