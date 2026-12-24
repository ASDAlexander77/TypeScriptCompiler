#include "TypeScript/Pass/IntegerRemainderPass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// the 32-bit integer a double is, when it is made of one; null for another
Value *wholeOf(IRBuilder<> &builder, Value *number)
{
    auto *cast = dyn_cast<CastInst>(number);
    if (!cast || !cast->getSrcTy()->isIntegerTy())
    {
        return nullptr;
    }

    auto bits = cast->getSrcTy()->getIntegerBitWidth();
    if (isa<SIToFPInst>(cast) && bits <= 32)
    {
        return builder.CreateSExt(cast->getOperand(0), builder.getInt32Ty());
    }

    return isa<UIToFPInst>(cast) && bits < 32 ? builder.CreateZExt(cast->getOperand(0), builder.getInt32Ty()) : nullptr;
}

// whether nothing tells a remainder of -0 from one of 0
bool isSignOfZeroRead(Instruction *remainder)
{
    return !all_of(remainder->users(), [](User *user) { return isa<FCmpInst, FPToSIInst, FPToUIInst>(user); });
}

} // namespace

PreservedAnalyses ts::IntegerRemainderPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    // (more code than a call)
    if (F.hasOptSize())
    {
        return PreservedAnalyses::all();
    }

    SmallVector<BinaryOperator *, 4> remainders;
    for (auto &instruction : instructions(F))
    {
        if (auto *remainder = dyn_cast<BinaryOperator>(&instruction);
            remainder && remainder->getOpcode() == Instruction::FRem && remainder->getType()->isDoubleTy())
        {
            remainders.push_back(remainder);
        }
    }

    auto changed = false;
    for (auto *remainder : remainders)
    {
        IRBuilder<> builder(remainder);
        auto *left = remainder->getOperand(0);
        auto *right = remainder->getOperand(1);

        // The divisor's sign does not matter to the remainder, whose sign is the left side's. A positive one only: no
        // division by 0, and none of the least integer by -1
        Value *divisor = nullptr;
        if (const APFloat *constant; match(right, m_APFloat(constant)))
        {
            APSInt whole(32, /*isUnsigned=*/false);
            auto isExact = false;
            if (abs(*constant).convertToInteger(whole, APFloat::rmTowardZero, &isExact) != APFloat::opOK || !whole.isStrictlyPositive())
            {
                continue;
            }

            divisor = builder.getInt32(static_cast<uint32_t>(whole.getExtValue()));
        }

        SmallVector<Value *, 3> tests;
        // The number made an integer, and that is the number again: then it was that integer. Of a number that is none
        // the integer is anything, and frozen, so the same in both places
        auto integerOf = [&](Value *number) {
            if (auto *known = wholeOf(builder, number))
            {
                return known;
            }

            auto *integer = builder.CreateFreeze(builder.CreateFPToSI(number, builder.getInt32Ty()));
            tests.push_back(builder.CreateFCmpOEQ(builder.CreateSIToFP(integer, number->getType()), number));
            return integer;
        };

        auto *dividend = integerOf(left);
        if (!divisor)
        {
            divisor = integerOf(right);
            tests.push_back(builder.CreateICmpSGT(divisor, builder.getInt32(0)));
        }

        // -1 % 1 and -0 % 1 are -0
        auto keepsSign = isSignOfZeroRead(remainder) && !isa<UIToFPInst>(left);
        auto wholeRemainder = [&](IRBuilder<> &at) {
            auto *whole = at.CreateSIToFP(at.CreateSRem(dividend, divisor), remainder->getType());
            return keepsSign ? at.CreateCopySign(whole, left) : whole;
        };

        changed = true;
        if (tests.empty())
        {
            remainder->replaceAllUsesWith(wholeRemainder(builder));
            remainder->eraseFromParent();
            continue;
        }

        Instruction *whole = nullptr;
        Instruction *other = nullptr;
        SplitBlockAndInsertIfThenElse(builder.CreateAnd(tests), remainder->getIterator(), &whole, &other);
        IRBuilder<> wholeBuilder(whole);
        wholeBuilder.SetCurrentDebugLocation(remainder->getDebugLoc());
        auto *wholeValue = wholeRemainder(wholeBuilder);
        auto *phi = PHINode::Create(remainder->getType(), 2, "remainder", remainder->getIterator());
        remainder->replaceAllUsesWith(phi);
        remainder->moveBefore(other->getIterator());
        phi->addIncoming(wholeValue, whole->getParent());
        phi->addIncoming(remainder, other->getParent());
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
