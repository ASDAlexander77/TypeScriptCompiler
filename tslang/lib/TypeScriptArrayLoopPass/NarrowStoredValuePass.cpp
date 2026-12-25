#include "TypeScript/Pass/NarrowStoredValuePass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"

using namespace llvm;

namespace
{
    // operations whose low bits depend only on the low bits of what they are given
    bool keepsLowBits(const BinaryOperator *operation)
    {
        switch (operation->getOpcode())
        {
        case Instruction::Add:
        case Instruction::Sub:
        case Instruction::Mul:
        case Instruction::And:
        case Instruction::Or:
        case Instruction::Xor:
            return true;
        default:
            return false;
        }
    }

    constexpr unsigned MAX_DEPTH = 6;

    // is `value` such an operation, read by nothing else, of the loop? Counts them
    bool isNarrowable(Value *value, const Loop *loop, unsigned depth, unsigned &operations)
    {
        auto *operation = dyn_cast<BinaryOperator>(value);
        if (!operation || !keepsLowBits(operation) || !operation->hasOneUse() || !loop->contains(operation) || depth >= MAX_DEPTH)
        {
            // a leaf: cut to the bits
            return true;
        }

        operations++;
        return isNarrowable(operation->getOperand(0), loop, depth + 1, operations) &&
               isNarrowable(operation->getOperand(1), loop, depth + 1, operations);
    }

    Value *narrowed(Value *value, Type *type, const Loop *loop, unsigned depth, IRBuilder<> &builder,
                    SmallVectorImpl<Instruction *> &dead)
    {
        if (auto *constant = dyn_cast<ConstantInt>(value))
        {
            return ConstantInt::get(type, constant->getValue().trunc(type->getIntegerBitWidth()));
        }

        auto *operation = dyn_cast<BinaryOperator>(value);
        if (!operation || !keepsLowBits(operation) || !operation->hasOneUse() || !loop->contains(operation) || depth >= MAX_DEPTH)
        {
            return builder.CreateTrunc(value, type);
        }

        auto *left = narrowed(operation->getOperand(0), type, loop, depth + 1, builder, dead);
        auto *right = narrowed(operation->getOperand(1), type, loop, depth + 1, builder, dead);
        dead.push_back(operation);
        // (no nuw/nsw: what did not wrap in 64 bits may in 8)
        return builder.CreateBinOp(operation->getOpcode(), left, right);
    }
}

namespace ts
{
    PreservedAnalyses NarrowStoredValuePass::run(Function &F, FunctionAnalysisManager &FAM)
    {
        auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
        SmallVector<std::pair<TruncInst *, Loop *>, 8> found;
        for (auto *loop : loopInfo.getLoopsInPreorder())
        {
            // the loops a vectorizer takes
            if (!loop->isInnermost())
            {
                continue;
            }

            for (auto *block : loop->blocks())
            {
                for (auto &instruction : *block)
                {
                    auto *cut = dyn_cast<TruncInst>(&instruction);
                    if (!cut || !cut->hasOneUse() || !cut->getType()->isIntegerTy())
                    {
                        continue;
                    }

                    // only a value the loop stores: the store is what the vectorizer has to make a vector of
                    auto *store = dyn_cast<StoreInst>(cut->user_back());
                    if (!store || store->getValueOperand() != cut)
                    {
                        continue;
                    }

                    unsigned operations = 0;
                    if (isNarrowable(cut->getOperand(0), loop, 0, operations) && operations > 0)
                    {
                        found.push_back({cut, loop});
                    }
                }
            }
        }

        if (found.empty())
        {
            return PreservedAnalyses::all();
        }

        for (auto &[cut, loop] : found)
        {
            IRBuilder<> builder(cut);
            SmallVector<Instruction *, 8> dead;
            auto *value = narrowed(cut->getOperand(0), cut->getType(), loop, 0, builder, dead);
            cut->replaceAllUsesWith(value);
            cut->eraseFromParent();
            // (each was read by the one after it alone: outermost first)
            for (auto *operation : reverse(dead))
            {
                if (operation->use_empty())
                {
                    operation->eraseFromParent();
                }
            }
        }

        PreservedAnalyses preserved;
        preserved.preserveSet<CFGAnalyses>();
        return preserved;
    }
}
