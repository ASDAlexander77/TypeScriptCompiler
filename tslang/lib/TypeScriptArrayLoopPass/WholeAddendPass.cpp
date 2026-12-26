#include "TypeScript/Pass/WholeAddendPass.h"
#include "TypeScript/Pass/NumberToIntPass.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// The sum that comes round: `carried` is a header phi that `result` comes back to, and result is the sum made an
// s32 again:
//   sum     = number + addend           (or a difference of the two)
//   whole   = fptosi sum                (to i64 and truncated, or to i32)
//   inside  = |sum| < limit             (the test before a number is made an integer; what does not pass is 0)
//   result  = inside ? narrow : 0
// where carried is an s32 and number is it made a double (`let s = 0`), or carried is the double itself, a phi of
// whole numbers and of the result made a double (`let s: number = 0`):
//   result  = inside ? sitofp narrow : 0.0
struct CarriedSum
{
    PHINode *carried;
    // carried itself, or its sitofp
    Value *number;
    BinaryOperator *sum;
    Value *addend;
    Instruction *magnitude;
    FCmpInst *inside;
    FPToSIInst *whole;
    // whole itself when it is an i32
    Instruction *narrow;
    // (carried a double)
    SIToFPInst *again;
    SelectInst *result;
    // what the result is when the sum is not inside: 0, or the call that wraps a number of 2^63 or more (#2532)
    CallInst *wrapped = nullptr;
    // (carried a double) the result is the integer chosen, made a double after: `sitofp (inside ? narrow : wrapped)`
    bool wholeResult = false;
};

// the call that gives a number of 2^63 or more as an integer; null for 0 and for anything else
CallInst *wrapCall(Value *value)
{
    auto *call = dyn_cast<CallInst>(value);
    return call && call->getCalledFunction() && call->getCalledFunction()->getName() == ts::NumberWrapPass::Name ? call : nullptr;
}

// a constant that is a whole number of an s32 (-0.0 adds as 0 does)
std::optional<int32_t> wholeConstant(Value *value)
{
    auto *constant = dyn_cast<ConstantFP>(value);
    if (!constant)
    {
        return std::nullopt;
    }

    APSInt whole(32, /*isUnsigned=*/false);
    auto exact = false;
    if (constant->getValueAPF().convertToInteger(whole, APFloat::rmTowardZero, &exact) != APFloat::opOK || !exact)
    {
        return std::nullopt;
    }

    return static_cast<int32_t>(whole.getSExtValue());
}

// a double that comes into the loop as a whole number of an s32: that number (`make`: with what it takes to have
// it - one of two whole numbers is one of the two integers)
Value *wholeFromOutside(Value *value, Loop &loop, bool make)
{
    if (auto constant = wholeConstant(value))
    {
        return ConstantInt::getSigned(Type::getInt32Ty(value->getContext()), *constant);
    }

    auto *made = dyn_cast<SIToFPInst>(value);
    if (made && !loop.contains(made) && made->getOperand(0)->getType()->isIntegerTy(32))
    {
        return made->getOperand(0);
    }

    auto *chosen = dyn_cast<SelectInst>(value);
    if (chosen && !loop.contains(chosen))
    {
        auto *first = wholeFromOutside(chosen->getTrueValue(), loop, make);
        auto *second = first ? wholeFromOutside(chosen->getFalseValue(), loop, make) : nullptr;
        if (!second || !make)
        {
            return second;
        }

        return SelectInst::Create(chosen->getCondition(), first, second, "whole", std::next(chosen->getIterator()));
    }

    return nullptr;
}

std::optional<CarriedSum> carriedSumOf(PHINode *carried, Loop &loop)
{
    auto isNumber = carried->getType()->isDoubleTy();
    if (!isNumber && !carried->getType()->isIntegerTy(32))
    {
        return std::nullopt;
    }

    // what comes round is one result; a double comes in as whole numbers
    CarriedSum found{carried};
    for (unsigned index = 0; index < carried->getNumIncomingValues(); index++)
    {
        auto *value = carried->getIncomingValue(index);
        if (!loop.contains(carried->getIncomingBlock(index)))
        {
            if (isNumber && !wholeFromOutside(value, loop, /*make=*/false))
            {
                return std::nullopt;
            }

            continue;
        }

        auto *result = dyn_cast<SelectInst>(value);
        // (with the call for a number of 2^63 or more on its other side, the choice is of two integers)
        if (auto *again = dyn_cast<SIToFPInst>(value); again && isNumber && isa<SelectInst>(again->getOperand(0)))
        {
            result = cast<SelectInst>(again->getOperand(0));
            if (found.again && found.again != again)
            {
                return std::nullopt;
            }

            found.again = again;
            found.wholeResult = true;
        }

        if (!result || (found.result && found.result != result))
        {
            return std::nullopt;
        }

        found.result = result;
    }

    if (!found.result || !loop.contains(found.result))
    {
        return std::nullopt;
    }

    // inside ? narrow : 0
    auto *block = found.result->getParent();
    found.inside = dyn_cast<FCmpInst>(found.result->getCondition());
    if (!found.inside || found.inside->getParent() != block)
    {
        return std::nullopt;
    }

    if (isNumber && found.wholeResult)
    {
        found.wrapped = wrapCall(found.result->getFalseValue());
        if (!found.wrapped || found.wrapped->getParent() != block || found.again->getParent() != block ||
            !found.result->getType()->isIntegerTy(32))
        {
            return std::nullopt;
        }

        found.narrow = dyn_cast<Instruction>(found.result->getTrueValue());
    }
    else if (isNumber)
    {
        found.again = dyn_cast<SIToFPInst>(found.result->getTrueValue());
        auto zero = wholeConstant(found.result->getFalseValue());
        if (!found.again || !zero || *zero != 0 || found.again->getParent() != block ||
            !found.again->getOperand(0)->getType()->isIntegerTy(32))
        {
            return std::nullopt;
        }

        found.narrow = dyn_cast<Instruction>(found.again->getOperand(0));
    }
    else
    {
        found.wrapped = wrapCall(found.result->getFalseValue());
        if (!match(found.result->getFalseValue(), m_Zero()) && (!found.wrapped || found.wrapped->getParent() != block))
        {
            return std::nullopt;
        }

        found.narrow = dyn_cast<Instruction>(found.result->getTrueValue());
    }

    if (!found.narrow || found.narrow->getParent() != block)
    {
        return std::nullopt;
    }

    found.whole = dyn_cast<FPToSIInst>(found.narrow);
    if (!found.whole)
    {
        auto *truncated = dyn_cast<TruncInst>(found.narrow);
        found.whole = truncated ? dyn_cast<FPToSIInst>(truncated->getOperand(0)) : nullptr;
    }

    if (!found.whole || found.whole->getParent() != block || found.whole->getType()->getIntegerBitWidth() > 64)
    {
        return std::nullopt;
    }

    found.sum = dyn_cast<BinaryOperator>(found.whole->getOperand(0));
    if (!found.sum || found.sum->getParent() != block ||
        (found.sum->getOpcode() != Instruction::FAdd && found.sum->getOpcode() != Instruction::FSub))
    {
        return std::nullopt;
    }

    if (found.wrapped && (found.wrapped->getArgOperand(0) != found.sum || !found.wrapped->hasOneUse()))
    {
        return std::nullopt;
    }

    // one side of the sum is what came round
    for (unsigned side = 0; side < 2 && !found.number; side++)
    {
        auto *operand = found.sum->getOperand(side);
        auto *made = dyn_cast<SIToFPInst>(operand);
        if (isNumber ? operand == carried : made && made->getOperand(0) == carried && loop.contains(made))
        {
            found.number = operand;
            found.addend = found.sum->getOperand(1 - side);
        }
    }

    if (!found.number || found.addend == found.number || (isNumber && !carried->hasOneUse()))
    {
        return std::nullopt;
    }

    // |sum| < limit, a limit no sum of two s32 reaches
    const APFloat *limit = nullptr;
    Value *magnitude = nullptr;
    if ((found.inside->getPredicate() != FCmpInst::FCMP_OLT && found.inside->getPredicate() != FCmpInst::FCMP_ULT) ||
        !match(found.inside, m_FCmp(m_Value(magnitude), m_APFloat(limit))) ||
        !match(magnitude, m_FAbs(m_Specific(found.sum))) || limit->isNaN() || limit->isNegative() ||
        *limit < APFloat(4294967296.0))
    {
        return std::nullopt;
    }

    found.magnitude = cast<Instruction>(magnitude);
    if (found.magnitude->getParent() != block)
    {
        return std::nullopt;
    }

    // the addend is no part of the sum
    if (auto *made = dyn_cast<Instruction>(found.addend);
        made && (made == found.result || made == found.again || made == found.narrow || made == found.whole ||
                 made == found.inside || made == found.magnitude))
    {
        return std::nullopt;
    }

    return found;
}

void rewrite(CarriedSum &found, Loop &loop, DominatorTree &dt, LoopInfo &loopInfo)
{
    auto &context = found.sum->getContext();
    auto *int32Type = Type::getInt32Ty(context);
    auto *block = found.sum->getParent();
    auto isNumber = found.carried->getType()->isDoubleTy();

    // the parts of the sum, in the order they are in the block; the first of them is where the block is split
    SmallVector<Instruction *, 8> parts;
    SmallPtrSet<Instruction *, 8> isPart{found.sum, found.magnitude, found.inside, found.whole, found.narrow, found.result};
    if (found.again)
    {
        isPart.insert(found.again);
    }

    if (found.wrapped)
    {
        isPart.insert(found.wrapped);
    }

    for (auto &instruction : *block)
    {
        if (isPart.count(&instruction))
        {
            parts.push_back(&instruction);
        }
    }

    // the sum as an integer comes round
    auto *carriedWhole = isNumber ? PHINode::Create(int32Type, found.carried->getNumIncomingValues(), "sum.whole",
                                                    found.carried->getIterator())
                                  : found.carried;

    // the addend as an s32, when it is one: converted and compared with itself (an addend that fits no s32
    // converts to any value at all, and none of them is the addend)
    IRBuilder<> builder(parts.front());
    auto *addendWhole = builder.CreateFreeze(builder.CreateFPToSI(found.addend, int32Type), "addend.whole");
    auto *isWhole =
        builder.CreateFCmpOEQ(builder.CreateSIToFP(addendWhole, found.addend->getType()), found.addend, "addend.is.whole");

    // block: ... isWhole ? fast : slow;  slow: the parts;  tail: the rest
    auto *tail = SplitBlock(block, parts.front(), &dt, &loopInfo, nullptr, block->getName() + ".sum.done");
    auto *function = block->getParent();
    auto *fast = BasicBlock::Create(context, block->getName() + ".sum.whole", function, tail);
    auto *slow = BasicBlock::Create(context, block->getName() + ".sum.other", function, tail);
    block->getTerminator()->eraseFromParent();
    auto *choice = CondBrInst::Create(isWhole, fast, slow, block);
    choice->setMetadata(LLVMContext::MD_prof, MDBuilder(context).createBranchWeights(2000, 1));
    // (the two blocks between: of the loop the block is in, below the block; the rest stays below it)
    dt.addNewBlock(fast, block);
    dt.addNewBlock(slow, block);
    if (auto *inner = loopInfo.getLoopFor(block))
    {
        inner->addBasicBlockToLoop(fast, loopInfo);
        inner->addBasicBlockToLoop(slow, loopInfo);
    }

    // slow: as it was, on the integer made a double
    auto *leaveSlow = UncondBrInst::Create(tail, slow);
    for (auto *part : parts)
    {
        part->moveBefore(leaveSlow->getIterator());
    }

    Value *slowWhole = found.result;
    if (isNumber)
    {
        auto *number = new SIToFPInst(carriedWhole, found.carried->getType(), "sum.number", found.sum->getIterator());
        found.sum->replaceUsesOfWith(found.carried, number);
        if (!found.wholeResult)
        {
            IRBuilder<> inSlow(leaveSlow);
            slowWhole = inSlow.CreateSelect(found.inside, found.narrow, ConstantInt::get(int32Type, 0), "sum.other");
        }
    }

    // fast: the two integers added - in 32 bits what the sum is made, in 64 what it is
    auto isSum = found.sum->getOpcode() == Instruction::FAdd;
    auto carriedFirst = found.sum->getOperand(0) != found.addend;
    IRBuilder<> inFast(fast);
    auto combine = [&](IRBuilder<> &at, Value *mine, Value *other, const Twine &name, bool exact) {
        return isSum          ? at.CreateAdd(mine, other, name, /*HasNUW=*/false, /*HasNSW=*/exact)
               : carriedFirst ? at.CreateSub(mine, other, name, /*HasNUW=*/false, /*HasNSW=*/exact)
                              : at.CreateSub(other, mine, name, /*HasNUW=*/false, /*HasNSW=*/exact);
    };
    auto *fastWhole = combine(inFast, carriedWhole, addendWhole, "sum.next", /*exact=*/false);
    auto *leaveFast = inFast.CreateBr(tail);

    IRBuilder<> inTail(tail, tail->getFirstInsertionPt());
    auto *nextWhole = inTail.CreatePHI(int32Type, 2, "sum.whole.next");
    nextWhole->addIncoming(fastWhole, fast);
    nextWhole->addIncoming(slowWhole, slow);

    // What else reads a part of the sum reads, after a whole addend, what that part would have been: the exact sum
    // of the two integers, which is inside the limit.
    auto readsElsewhere = [&](Use &use) {
        auto *reader = dyn_cast<Instruction>(use.getUser());
        return !reader || (!isPart.count(reader) && reader != slowWhole && reader != nextWhole &&
                           !(isNumber && reader == found.carried));
    };
    auto either = [&](Instruction *part, function_ref<Value *(IRBuilder<> &)> whenWhole) {
        SmallVector<Use *, 4> uses;
        for (auto &use : part->uses())
        {
            if (readsElsewhere(use))
            {
                uses.push_back(&use);
            }
        }

        if (uses.empty())
        {
            return;
        }

        IRBuilder<> beforeLeaving(leaveFast);
        auto *value = whenWhole(beforeLeaving);
        auto *merged = PHINode::Create(part->getType(), 2, part->getName() + ".either", tail->getFirstNonPHIIt());
        merged->addIncoming(value, fast);
        merged->addIncoming(part, slow);
        for (auto *use : uses)
        {
            use->set(merged);
        }
    };
    Value *exact = nullptr;
    auto exactSum = [&](IRBuilder<> &at) {
        if (!exact)
        {
            auto *wide = Type::getInt64Ty(context);
            exact = combine(at, at.CreateSExt(carriedWhole, wide), at.CreateSExt(addendWhole, wide), "sum.exact", /*exact=*/true);
        }

        return exact;
    };
    either(found.sum, [&](IRBuilder<> &at) { return at.CreateSIToFP(exactSum(at), found.sum->getType()); });
    either(found.magnitude, [&](IRBuilder<> &at) {
        return at.CreateUnaryIntrinsic(Intrinsic::fabs, at.CreateSIToFP(exactSum(at), found.sum->getType()));
    });
    either(found.inside, [&](IRBuilder<> &at) { return at.getTrue(); });
    if (found.whole != found.narrow)
    {
        either(found.whole, [&](IRBuilder<> &at) { return at.CreateSExtOrTrunc(exactSum(at), found.whole->getType()); });
    }

    either(found.narrow, [&](IRBuilder<> &) { return fastWhole; });
    if (!isNumber)
    {
        // the result, an s32: what comes round and what else reads it
        SmallVector<Use *, 4> uses;
        for (auto &use : found.result->uses())
        {
            if (use.getUser() != nextWhole)
            {
                uses.push_back(&use);
            }
        }

        for (auto *use : uses)
        {
            use->set(nextWhole);
        }

        return;
    }

    either(found.again, [&](IRBuilder<> &at) { return at.CreateSIToFP(fastWhole, found.again->getType()); });
    for (unsigned index = 0; index < found.carried->getNumIncomingValues(); index++)
    {
        auto *value = found.carried->getIncomingValue(index);
        auto *from = found.carried->getIncomingBlock(index);
        carriedWhole->addIncoming(loop.contains(from) ? nextWhole : wholeFromOutside(value, loop, /*make=*/true), from);
    }

    // the result where it is read as a number: the integer made one (the phi that carried it is no reader now)
    found.carried->replaceAllUsesWith(PoisonValue::get(found.carried->getType()));
    found.carried->eraseFromParent();
    // (the integer chosen stays where a part addend goes, with its double; what else reads it reads what comes round)
    if (found.wholeResult)
    {
        SmallVector<Use *, 4> uses;
        for (auto &use : found.result->uses())
        {
            if (use.getUser() != nextWhole && use.getUser() != found.again)
            {
                uses.push_back(&use);
            }
        }

        for (auto *use : uses)
        {
            use->set(nextWhole);
        }

        return;
    }

    if (!found.result->use_empty())
    {
        auto *number = new SIToFPInst(nextWhole, found.result->getType(), "sum.result", tail->getFirstNonPHIIt());
        found.result->replaceAllUsesWith(number);
    }

    found.result->eraseFromParent();
    // (the parts no one reads now go with the function's other dead values)
}

} // namespace

PreservedAnalyses ts::WholeAddendPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    if (loopInfo.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    SmallVector<std::pair<CarriedSum, Loop *>, 4> sums;
    SmallPtrSet<BasicBlock *, 4> taken;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        for (auto &phi : loop->getHeader()->phis())
        {
            // (one sum of a block: a second one's parts are not where they were once the block is split)
            if (auto found = carriedSumOf(&phi, *loop); found && taken.insert(found->sum->getParent()).second)
            {
                sums.push_back({*found, loop});
            }
        }
    }

    if (sums.empty())
    {
        return PreservedAnalyses::all();
    }

    for (auto &[found, loop] : sums)
    {
        rewrite(found, *loop, dt, loopInfo);
    }

    return PreservedAnalyses::none();
}
