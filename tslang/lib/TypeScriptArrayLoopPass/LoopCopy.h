#ifndef TYPESCRIPT_ARRAY_LOOP_PASS_LOOP_COPY__H
#define TYPESCRIPT_ARRAY_LOOP_PASS_LOOP_COPY__H

#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

namespace ts
{

// A copy of `loop` (loop-simplify and LCSSA form) and its preheader, placed before `preheader`, its preheader
// entered from `check` - the block before the loop's preheader, which the caller then makes choose between the two
// (enterEither). Both leave to the same blocks: what the loop's values are there (LCSSA phis) comes from either.
// `map` maps the loop's values to the copy's.
inline llvm::Loop *copyLoop(llvm::Loop &loop, llvm::BasicBlock *check, llvm::BasicBlock *preheader,
                            const llvm::Twine &suffix, llvm::LoopInfo &loopInfo, llvm::DominatorTree &dt,
                            llvm::ValueToValueMapTy &map)
{
    llvm::SmallVector<llvm::BasicBlock *, 16> blocks;
    auto *copy = llvm::cloneLoopWithPreheader(preheader, check, &loop, map, suffix, &loopInfo, &dt, blocks);
    llvm::remapInstructionsInBlocks(blocks, map);

    llvm::SmallVector<llvm::BasicBlock *, 4> exits;
    loop.getUniqueExitBlocks(exits);
    for (auto *exit : exits)
    {
        for (auto &phi : exit->phis())
        {
            llvm::SmallVector<std::pair<llvm::Value *, llvm::BasicBlock *>, 4> fromCopy;
            for (unsigned i = 0, count = phi.getNumIncomingValues(); i < count; i++)
            {
                auto *from = phi.getIncomingBlock(i);
                if (!loop.contains(from))
                {
                    continue;
                }

                llvm::Value *value = phi.getIncomingValue(i);
                if (llvm::Value *mapped = map.lookup(value))
                {
                    value = mapped;
                }

                fromCopy.push_back({value, llvm::cast<llvm::BasicBlock>(map[from])});
            }

            for (auto &[value, from] : fromCopy)
            {
                phi.addIncoming(value, from);
            }
        }
    }

    return copy;
}

// `check`, which went on to `ifTrue`, now goes on to `ifTrue` or `ifFalse` on `condition`; the blocks after both
// copies have other dominators now, so the tree is worked out again
inline void enterEither(llvm::BasicBlock *check, llvm::Value *condition, llvm::BasicBlock *ifTrue,
                        llvm::BasicBlock *ifFalse, llvm::DominatorTree &dt)
{
    auto *entry = check->getTerminator();
    llvm::CondBrInst::Create(condition, ifTrue, ifFalse, entry->getIterator());
    entry->eraseFromParent();
    dt.recalculate(*check->getParent());
}

// The branches of `loop` on a known condition that stay in the loop are made plain ones - the dropped successor
// with another way in, or an exit in no loop: every loop keeps its blocks. (The caller works the dominator tree
// out again.)
inline void foldKnownBranches(llvm::Loop &loop, llvm::LoopInfo &loopInfo)
{
    using namespace llvm;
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
}

// As SimpleLoopUnswitch asks before it copies a loop: no exception pads in it or where it leaves (a try/catch in
// the loop's body), no token used outside its block, nothing that may not be duplicated.
inline bool safeToCopy(llvm::Loop &loop)
{
    using namespace llvm;
    if (!loop.isSafeToClone())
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
            if (instruction.getType()->isTokenTy() && instruction.isUsedOutsideOfBlock(block))
            {
                return false;
            }

            if (auto *call = dyn_cast<CallBase>(&instruction); call && call->isConvergent())
            {
                return false;
            }
        }
    }

    SmallVector<BasicBlock *, 4> exits;
    loop.getUniqueExitBlocks(exits);
    return none_of(exits, [](BasicBlock *exit) { return exit->isEHPad(); });
}

} // namespace ts

#endif // TYPESCRIPT_ARRAY_LOOP_PASS_LOOP_COPY__H
