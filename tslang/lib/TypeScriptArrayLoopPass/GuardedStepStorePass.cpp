#include "TypeScript/Pass/GuardedStepStorePass.h"

#include "llvm/Analysis/LoopAccessAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;

namespace
{

// the counters of a loop an address is worked out from
struct CountersOf
{
    const Loop *loop;
    const SCEVAddRecExpr *found = nullptr;
    bool several = false;

    bool follow(const SCEV *part)
    {
        if (auto *counter = dyn_cast<SCEVAddRecExpr>(part); counter && counter->getLoop() == loop)
        {
            several = several || (found && found != counter);
            found = counter;
        }

        return true;
    }

    bool isDone() const
    {
        return false;
    }
};

// are the elements at `address` next to each other from one turn of the loop to the next, or the same one every turn?
bool isTogether(Value *address, Type *type, Loop &loop, ScalarEvolution &SE, const DataLayout &DL)
{
    auto *place = SE.getSCEV(address);
    if (SE.isLoopInvariant(place, &loop))
    {
        return true;
    }

    auto *steps = dyn_cast<SCEVAddRecExpr>(place);
    if (!steps || steps->getLoop() != &loop || !steps->isAffine())
    {
        // `seen[(int)j]` whose counter may wrap: by the counter inside
        CountersOf counters{&loop};
        visitAll(place, counters);
        auto *inner = counters.found;
        if (!inner || counters.several || !inner->isAffine())
        {
            return false;
        }

        auto *step = dyn_cast<SCEVConstant>(inner->getStepRecurrence(SE));
        return step && step->getAPInt().abs().isOne();
    }

    auto *step = dyn_cast<SCEVConstant>(steps->getStepRecurrence(SE));
    return step && step->getAPInt().abs() == DL.getTypeStoreSize(type).getFixedValue();
}

bool isGuardedStepStore(Loop &loop, ScalarEvolution &SE, DominatorTree &DT, const DataLayout &DL)
{
    auto *latch = loop.getLoopLatch();
    if (!latch)
    {
        return false;
    }

    auto guardedStore = false;
    for (auto *block : loop.blocks())
    {
        for (auto &instruction : *block)
        {
            if (auto *store = dyn_cast<StoreInst>(&instruction))
            {
                if (!store->isSimple() || isTogether(store->getPointerOperand(), store->getValueOperand()->getType(), loop, SE, DL))
                {
                    return false;
                }

                guardedStore = guardedStore || !DT.dominates(block, latch);
                continue;
            }

            if (auto *load = dyn_cast<LoadInst>(&instruction))
            {
                if (!load->isSimple() || isTogether(load->getPointerOperand(), load->getType(), loop, SE, DL))
                {
                    return false;
                }

                continue;
            }

            if (instruction.isDebugOrPseudoInst() || instruction.isTerminator() || isa<GetElementPtrInst>(instruction))
            {
                continue;
            }

            if (instruction.getType()->isFPOrFPVectorTy() && !isa<PHINode>(instruction))
            {
                return false;
            }

            if (isa<PHINode, BinaryOperator, ICmpInst, CastInst, SelectInst, FreezeInst>(instruction))
            {
                continue;
            }

            return false;
        }
    }

    return guardedStore;
}

} // namespace

PreservedAnalyses ts::GuardedStepStorePass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &LI = FAM.getResult<LoopAnalysis>(F);
    if (LI.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
    auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    for (auto *loop : LI.getLoopsInPreorder())
    {
        // (what the program or another pass has said of the loop stays)
        if (loop->isInnermost() && !findOptionMDForLoop(loop, "llvm.loop.vectorize.enable")
            && isGuardedStepStore(*loop, SE, DT, F.getDataLayout()))
        {
            addStringMetadataToLoop(loop, "llvm.loop.vectorize.enable", 0);
        }
    }

    // (only what is said of a loop changes)
    return PreservedAnalyses::all();
}
