#include "TypeScript/Pass/IntegerSumPass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// the 64-bit whole number a double is made of, when it is one of at most 32 bits; null for another
Value *wholeOf(IRBuilder<> &builder, Value *number)
{
    if (const APFloat *constant; match(number, m_APFloat(constant)))
    {
        // (-0 is the 0 of no integer, but a sum with it is the other number itself, or +0)
        APSInt whole(33, /*isUnsigned=*/false);
        bool isExact = false;
        return constant->convertToInteger(whole, APFloat::rmTowardZero, &isExact) == APFloat::opOK
                   ? builder.getInt64(whole.getExtValue())
                   : nullptr;
    }

    auto *cast = dyn_cast<CastInst>(number);
    if (!cast || !(isa<SIToFPInst>(cast) || isa<UIToFPInst>(cast)))
    {
        return nullptr;
    }

    auto *whole = cast->getOperand(0);
    if (!whole->getType()->isIntegerTy() || whole->getType()->getIntegerBitWidth() > 32)
    {
        return nullptr;
    }

    return isa<SIToFPInst>(cast) ? builder.CreateSExt(whole, builder.getInt64Ty()) : builder.CreateZExt(whole, builder.getInt64Ty());
}

bool isWhole(Value *number)
{
    IRBuilder<> builder(number->getContext());
    if (isa<ConstantFP>(number))
    {
        return wholeOf(builder, number) != nullptr;
    }

    auto *cast = dyn_cast<CastInst>(number);
    return cast && (isa<SIToFPInst>(cast) || isa<UIToFPInst>(cast)) && cast->getOperand(0)->getType()->isIntegerTy() &&
           cast->getOperand(0)->getType()->getIntegerBitWidth() <= 32;
}

// `|sum| < 2^63` (or `sum < 2^63`), the test before it is made an integer
bool isSizeTest(User *user, Value *sum)
{
    return match(user, m_SpecificFCmp(FCmpInst::FCMP_OLT, m_Specific(sum), m_SpecificFP(0x1p63)));
}

} // namespace

PreservedAnalyses ts::IntegerSumPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    SmallVector<BinaryOperator *, 4> sums;
    for (auto &instruction : instructions(F))
    {
        auto *sum = dyn_cast<BinaryOperator>(&instruction);
        if (!sum || (sum->getOpcode() != Instruction::FAdd && sum->getOpcode() != Instruction::FSub) || !sum->getType()->isDoubleTy() ||
            !isWhole(sum->getOperand(0)) || !isWhole(sum->getOperand(1)))
        {
            continue;
        }

        auto isInteger = false;
        auto onlyInteger = all_of(sum->users(), [&](User *user) {
            if (isa<FPToSIInst>(user) && user->getType()->isIntegerTy(64))
            {
                isInteger = true;
                return true;
            }

            return isSizeTest(user, sum) || (match(user, m_FAbs(m_Specific(sum))) &&
                                             all_of(user->users(), [&](User *test) { return isSizeTest(test, user); }));
        });
        if (isInteger && onlyInteger)
        {
            sums.push_back(sum);
        }
    }

    for (auto *sum : sums)
    {
        IRBuilder<> builder(sum);
        auto *left = wholeOf(builder, sum->getOperand(0));
        auto *right = wholeOf(builder, sum->getOperand(1));
        auto *whole = sum->getOpcode() == Instruction::FAdd ? builder.CreateNSWAdd(left, right) : builder.CreateNSWSub(left, right);
        for (auto *user : make_early_inc_range(sum->users()))
        {
            auto *read = cast<Instruction>(user);
            if (isa<FPToSIInst>(read))
            {
                read->replaceAllUsesWith(whole);
            }
            else if (isa<FCmpInst>(read))
            {
                read->replaceAllUsesWith(builder.getTrue());
            }
            else
            {
                for (auto *test : make_early_inc_range(read->users()))
                {
                    test->replaceAllUsesWith(builder.getTrue());
                    cast<Instruction>(test)->eraseFromParent();
                }
            }

            read->eraseFromParent();
        }

        RecursivelyDeleteTriviallyDeadInstructions(sum);
    }

    if (sums.empty())
    {
        return PreservedAnalyses::all();
    }

    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
}
