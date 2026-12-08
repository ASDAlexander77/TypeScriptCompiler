#include "TypeScript/Pass/FastReductionsPass.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/IVDescriptors.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Operator.h"

using namespace llvm;

namespace
{
    // a floating-point sum or product, the reductions whose order reassoc frees; min and max have none to free
    bool isArithmetic(RecurKind kind)
    {
        switch (kind)
        {
        case RecurKind::FAdd:
        case RecurKind::FAddChainWithSubs:
        case RecurKind::FSub:
        case RecurKind::FMul:
        case RecurKind::FMulAdd:
            return true;
        default:
            return false;
        }
    }

    bool isReductionStep(Instruction *inst)
    {
        switch (inst->getOpcode())
        {
        case Instruction::FAdd:
        case Instruction::FSub:
        case Instruction::FMul:
            return true;
        default:
            return RecurrenceDescriptor::isFMulAddIntrinsic(inst);
        }
    }

    // the operations that carry the sum from the phi to the value the loop carries back: those the phi reaches
    // through steps and phis in the loop, and that reach that value. An operand that does not depend on the phi
    // (the `x[i] * y[i]` of a dot product) keeps its flags.
    bool markChain(PHINode *phi, Instruction *exitInst, Loop *loop)
    {
        SmallPtrSet<Instruction *, 8> fromPhi;
        SmallVector<Instruction *, 8> work{phi};
        while (!work.empty())
        {
            auto *inst = work.pop_back_val();
            for (auto *user : inst->users())
            {
                auto *userInst = dyn_cast<Instruction>(user);
                if (userInst && userInst != phi && loop->contains(userInst) &&
                    (isReductionStep(userInst) || isa<PHINode>(userInst)) && fromPhi.insert(userInst).second)
                {
                    work.push_back(userInst);
                }
            }
        }

        auto changed = false;
        SmallPtrSet<Instruction *, 8> seen;
        work.push_back(exitInst);
        while (!work.empty())
        {
            auto *inst = work.pop_back_val();
            if (!fromPhi.contains(inst) || !seen.insert(inst).second)
            {
                continue;
            }

            // a phi of the chain inside the body (a sum made in a branch) passes it on
            if (isReductionStep(inst) && !inst->hasAllowReassoc())
            {
                inst->setHasAllowReassoc(true);
                changed = true;
            }

            for (auto &use : inst->operands())
            {
                if (auto *operand = dyn_cast<Instruction>(use.get()))
                {
                    work.push_back(operand);
                }
            }
        }

        return changed;
    }
}

namespace ts
{
    PreservedAnalyses FastReductionsPass::run(Function &F, FunctionAnalysisManager &FAM)
    {
        auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
        auto changed = false;
        for (auto *loop : loopInfo.getLoopsInPreorder())
        {
            for (auto &phi : loop->getHeader()->phis())
            {
                if (!phi.getType()->isFloatingPointTy())
                {
                    continue;
                }

                RecurrenceDescriptor reduction;
                if (!RecurrenceDescriptor::isReductionPHI(&phi, loop, reduction) || !isArithmetic(reduction.getRecurrenceKind()))
                {
                    continue;
                }

                if (auto *exitInst = reduction.getLoopExitInstr())
                {
                    changed |= markChain(&phi, exitInst, loop);
                }
            }
        }

        if (!changed)
        {
            return PreservedAnalyses::all();
        }

        // only instruction flags changed: no block, no instruction, no use
        PreservedAnalyses preserved;
        preserved.preserveSet<CFGAnalyses>();
        return preserved;
    }
}
