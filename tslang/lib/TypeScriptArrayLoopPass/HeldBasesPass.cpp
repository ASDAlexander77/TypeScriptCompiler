#include "TypeScript/Pass/HeldBasesPass.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Operator.h"

using namespace llvm;

namespace
{

// The pointer `address` is made from by steps: indexed accesses, and a pointer a loop moves along. `isStepped` tells
// whether one of them is not a constant one (an object's field is at a fixed place, and stays a pointer into it).
Value *baseOf(Value *address, const LoopInfo &loops, bool &isStepped)
{
    SmallPtrSet<Value *, 4> seen;
    for (;;)
    {
        if (auto *gep = dyn_cast<GEPOperator>(address))
        {
            isStepped |= !gep->hasAllConstantIndices();
            address = gep->getPointerOperand();
            continue;
        }

        // p = phi [start], [p + n]
        auto *phi = dyn_cast<PHINode>(address);
        auto *loop = phi ? loops.getLoopFor(phi->getParent()) : nullptr;
        auto *entry = loop && loop->getHeader() == phi->getParent() ? loop->getLoopPredecessor() : nullptr;
        if (!entry || phi->getNumIncomingValues() != 2 || !seen.insert(phi).second)
        {
            return address;
        }

        auto *next = phi->getIncomingValue(phi->getIncomingBlock(0) == entry ? 1 : 0);
        while (auto *gep = dyn_cast<GEPOperator>(next))
        {
            next = gep->getPointerOperand();
        }

        if (next != phi)
        {
            return address;
        }

        isStepped = true;
        address = phi->getIncomingValueForBlock(entry);
    }
}

} // namespace

PreservedAnalyses typescript::HeldBasesPass::run(Function &F, FunctionAnalysisManager &AM)
{
    auto &loops = AM.getResult<LoopAnalysis>(F);
    if (loops.empty())
    {
        return PreservedAnalyses::all();
    }

    // by the outermost loop the base is made before: it is read again at the next turn of that one
    SmallSetVector<std::pair<Loop *, Value *>, 16> held;
    for (auto &inst : instructions(F))
    {
        auto *address = getLoadStorePointerOperand(&inst);
        auto *loop = loops.getLoopFor(inst.getParent());
        if (!loop || (!address && !isa<GetElementPtrInst>(inst)))
        {
            continue;
        }

        auto isStepped = false;
        auto *base = baseOf(address ? address : &inst, loops, isStepped);
        if (!isStepped || (!isa<Argument>(base) && !isa<Instruction>(base)) || isa<AllocaInst>(base) || !base->getType()->isPointerTy() ||
            !loop->isLoopInvariant(base))
        {
            continue;
        }

        while (loop->getParentLoop() && loop->getParentLoop()->isLoopInvariant(base))
        {
            loop = loop->getParentLoop();
        }

        held.insert({loop, base});
    }

    if (held.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &dominators = AM.getResult<DominatorTreeAnalysis>(F);
    IRBuilder<> builder(F.getContext());
    for (auto [loop, base] : held)
    {
        SmallVector<Instruction *, 4> places;
        SmallVector<std::pair<BasicBlock *, BasicBlock *>, 4> exits;
        loop->getExitEdges(exits);
        SmallPtrSet<BasicBlock *, 4> seen;
        for (auto [from, to] : exits)
        {
            auto place = to->getFirstInsertionPt();
            auto isInExit = !to->isEHPad() && place != to->end() && dominators.dominates(loop->getHeader(), to);
            if (seen.insert(isInExit ? to : from).second)
            {
                places.push_back(isInExit ? &*place : from->getTerminator());
            }
        }

        if (exits.empty())
        {
            places.push_back(loop->getHeader()->getTerminator());
        }

        for (auto *place : places)
        {
            builder.SetInsertPoint(place);
            builder.SetCurrentDebugLocation(DebugLoc());
            builder.CreateIntrinsic(Intrinsic::fake_use, {base});
        }
    }

    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
}
