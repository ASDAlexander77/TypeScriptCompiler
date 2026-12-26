#include "TypeScript/Pass/ArrayGrowVersioningPass.h"

#include "LoopCopy.h"

#include <map>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"

#include <optional>

using namespace llvm;

namespace
{

// One loop of the function: finds its grow check and, for inRange, a copy with no growth (ArrayGrowVersioningPass.h).
//
// A grow check is a conditional branch on `iv < len` (signed or unsigned, either operand order, either successor
// in range) where
//  - iv rises by one each iteration, in a block run on every iteration;
//  - len is read in the loop - through loads, address arithmetic, casts, selects and phis - and nothing on the
//    in-range side of the loop (every block of it the out-of-range successor does not dominate) may write what
//    those loads read, nor change the phis it goes through;
//  - the out-of-range side, entered from the check alone, writes something len is read from: the growth.
// While no iteration has gone out of range, then, len is what it was on entry. inRange, worked out in the
// preheader, says that every iteration will be in range, in one of two ways:
//  - counted: the loop runs a known number of times (iv rises with no wrap of the comparison's kind), and its
//    last index is below len on entry;
//  - carried: len is a header phi (or its truncation) that the latch compares the next index with before going
//    round again - `for (i < a.length) a[i] = ...` - so each iteration after the first is in range because the
//    latch let it in; the first index is below len on entry, and when len is truncated, len on entry fits the
//    narrower type, where the latch's wide comparison and the check's narrow one agree.
class LoopGrowChecks
{
  public:
    LoopGrowChecks(Loop &loop, LoopInfo &loopInfo, DominatorTree &dt, ScalarEvolution &se, AAResults &aa)
        : loop(loop), loopInfo(loopInfo), dt(dt), se(se), aa(aa)
    {
    }

    bool run()
    {
        preheader = loop.getLoopPreheader();
        header = loop.getHeader();
        latch = loop.getLoopLatch();
        if (!preheader || !latch || !loop.isLoopExiting(latch) || !canCopy())
        {
            return false;
        }

        // one grow check by itself: the in-range side of a second would hold the first's growth
        for (auto *block : loop.blocks())
        {
            if (!dt.dominates(block, latch))
            {
                continue;
            }

            if (auto *branch = dyn_cast<CondBrInst>(block->getTerminator()); branch && rewrite(branch))
            {
                return true;
            }
        }

        return runTogether();
    }

    // Several grow checks of one loop (#2522: `o[i] = ...; p[i] = ...`, a swap of a[i] and a[j]), none of which
    // holds by itself because the growth of another is on its in-range side. Together: out of range, to each, is
    // the out-of-range side of all of them, and the loop for inRange is entered when every one's inRange holds.
    // Then no iteration goes out of range at any check - by each check's own argument, the first one to do so
    // would do it with every length and bound as it was on entry, where its inRange says it does not.
    // A check with no inRange of its own even so is left out, its growth is on the in-range side of the others,
    // and they are asked again.
    bool runTogether()
    {
        SmallVector<std::pair<CondBrInst *, BasicBlock *>, 4> candidates;
        for (auto *block : loop.blocks())
        {
            auto *branch = dt.dominates(block, latch) ? dyn_cast<CondBrInst>(block->getTerminator()) : nullptr;
            BasicBlock *growth = nullptr;
            probe = &growth;
            if (branch && rewrite(branch) && growth)
            {
                candidates.push_back({branch, growth});
            }

            probe = nullptr;
        }

        together = true;
        while (candidates.size() > 1)
        {
            otherGrowth.clear();
            for (auto &candidate : candidates)
            {
                for (auto *block : loop.blocks())
                {
                    if (dt.dominates(candidate.second, block))
                    {
                        otherGrowth.insert(block);
                    }
                }
            }

            established.clear();
            restoreLatch();
            auto failed = candidates.size();
            for (size_t index = 0; index < candidates.size(); index++)
            {
                auto before = established.size();
                if (!rewrite(candidates[index].first) || established.size() == before)
                {
                    failed = index;
                    break;
                }
            }

            if (failed == candidates.size())
            {
                break;
            }

            candidates.erase(candidates.begin() + failed);
        }

        together = false;
        otherGrowth.clear();
        if (candidates.size() < 2 || established.size() != candidates.size())
        {
            restoreLatch();
            established.clear();
            return false;
        }

        IRBuilder<> inPreheader(preheader->getTerminator());
        Value *all = nullptr;
        traps.clear();
        for (auto &each : established)
        {
            all = all ? inPreheader.CreateAnd(all, each.inRange) : each.inRange;
            for (auto &trap : each.traps)
            {
                if (!is_contained(traps, trap))
                {
                    traps.push_back(trap);
                }
            }
        }

        // every exit a check left to the others is one of theirs
        for (auto &each : established)
        {
            for (auto *branch : each.trapsOfOthers)
            {
                if (none_of(traps, [&](auto &trap) { return trap.first == branch; }))
                {
                    restoreLatch();
                    established.clear();
                    return false;
                }
            }
        }

        latchRestore.clear();
        return applyTo(established.front().check, established.front().check.compare, all, /*others=*/true);
    }

    // a latch that carried gave a narrow comparison for a check that is not versioned after all: as it was
    void restoreLatch()
    {
        for (auto &[branch, condition] : latchRestore)
        {
            branch->setCondition(condition);
        }

        latchRestore.clear();
    }

    // the branch in the preheader that apply made, between the loop for inRange and the copy, and inRange
    CondBrInst *entryBranch = nullptr;
    Value *entryInRange = nullptr;

    // The loop around one apply versioned (#1845): when what decided between the inner loop and its copy is the same in
    // every iteration of this loop that stays in range, it is decided once, before this loop - a copy of the whole of
    // it with no growth, where the array's data stays where it was and LICM keeps what it reads and writes in
    // registers across the iterations (matmul's row of c across k). In range is the inner choice's in-range side, and
    // the blocks the loop reaches going that way, and the taken way of a branch on a constant.
    bool versionNest(CondBrInst *innerEntry, Value *innerInRange)
    {
        preheader = loop.getLoopPreheader();
        header = loop.getHeader();
        latch = loop.getLoopLatch();
        if (!preheader || !latch || !loop.isLoopExiting(latch) || !canCopy() || !loop.contains(innerEntry) ||
            !dt.dominates(innerEntry->getParent(), latch))
        {
            return false;
        }

        // the blocks of the loop not reached in range
        SmallPtrSet<BasicBlock *, 32> reached{header};
        SmallVector<BasicBlock *, 16> work{header};
        while (!work.empty())
        {
            auto *block = work.pop_back_val();
            SmallVector<BasicBlock *, 2> next;
            if (auto *branch = dyn_cast<CondBrInst>(block->getTerminator()))
            {
                if (branch == innerEntry)
                {
                    next.push_back(branch->getSuccessor(0));
                }
                else if (auto *known = dyn_cast<ConstantInt>(branch->getCondition()))
                {
                    next.push_back(branch->getSuccessor(known->isOne() ? 0 : 1));
                }
                else
                {
                    next.append(succ_begin(block), succ_end(block));
                }
            }
            else
            {
                next.append(succ_begin(block), succ_end(block));
            }

            for (auto *successor : next)
            {
                if (loop.contains(successor) && successor != header && reached.insert(successor).second)
                {
                    work.push_back(successor);
                }
            }
        }

        outOfRange.clear();
        for (auto *block : loop.blocks())
        {
            if (!reached.count(block))
            {
                outOfRange.insert(block);
            }
        }

        if (!reached.count(latch))
        {
            return false;
        }

        // every iteration in range reaches the latch, as runsToLatch asks (no trap here)
        SmallVector<BasicBlock *, 4> exiting;
        loop.getExitingBlocks(exiting);
        for (auto *block : exiting)
        {
            if (block != latch && !outOfRange.count(block))
            {
                return false;
            }
        }

        for (auto *block : loop.blocks())
        {
            if (outOfRange.count(block))
            {
                continue;
            }

            for (auto &instruction : *block)
            {
                if (!isGuaranteedToTransferExecutionToSuccessor(&instruction))
                {
                    return false;
                }
            }
        }

        reset();
        traps.clear();
        if (!collect(innerInRange) || !readsKept())
        {
            return false;
        }

        auto *inRange = onEntry(innerInRange);
        Check check{innerEntry, nullptr, nullptr, ICmpInst::ICMP_SLT, 0, nullptr};
        return applyTo(check, innerEntry->getCondition(), inRange);
    }

  private:
    Loop &loop;
    LoopInfo &loopInfo;
    DominatorTree &dt;
    ScalarEvolution &se;
    AAResults &aa;
    BasicBlock *preheader = nullptr;
    BasicBlock *header = nullptr;
    BasicBlock *latch = nullptr;

    // the blocks of the loop the out-of-range successor dominates
    SmallPtrSet<BasicBlock *, 16> outOfRange;
    // what len (and, carried, the latch's bound) is computed from inside the loop, operands before their users
    SmallVector<Instruction *, 8> tree;
    SmallPtrSet<Value *, 16> inTree;
    // a phi off the header that has one value on the in-range side: that value
    DenseMap<Value *, Value *> sameAs;
    SmallVector<MemoryLocation, 4> reads;
    // the exits runsToLatch found not taken in range: each branch and its successor that leaves
    SmallVector<std::pair<CondBrInst *, unsigned>, 2> traps;
    // for an index that counts down: a trap leaves when iv plus `first` is below `second`, so it is not taken while
    // the lowest index plus `first` is not - counted asks that on entry
    SmallVector<std::pair<int64_t, APInt>, 2> lowerTraps;
    // runTogether: where rewrite puts a check's out-of-range successor, and stops
    BasicBlock **probe = nullptr;
    // runTogether: the out-of-range sides of all the checks it asks, and that rewrite keeps what it finds
    SmallPtrSet<BasicBlock *, 16> otherGrowth;
    bool together = false;
    // the latch's condition before carried wrote a narrow comparison for a check runTogether has not applied yet
    SmallVector<std::pair<CondBrInst *, Value *>, 2> latchRestore;

    struct Check
    {
        CondBrInst *branch;
        ICmpInst *compare;
        const SCEVAddRecExpr *iv;
        // `index predicate len` is in range: ICMP_SLT, ICMP_ULT, ICMP_SLE or ICMP_ULE
        ICmpInst::Predicate predicate;
        unsigned inRangeIndex;
        Value *len;
        // what the check compares: iv, or iv widened (sign- or zero-extended) to len's type
        const SCEV *index = nullptr;
        bool widened = false;
        // what iv goes up by each time round, or down (#2487: `i += 2`, `i--`)
        int64_t step = 1;
    };

    struct Established
    {
        Check check;
        Value *inRange;
        SmallVector<std::pair<CondBrInst *, unsigned>, 2> traps;
        SmallVector<CondBrInst *, 2> trapsOfOthers;
        BinaryOperator *roomStep;
    };
    SmallVector<Established, 4> established;
    // carried, an index a constant apart from the latch's value: the step of the counter, which does not wrap in the
    // loop for inRange (#2526) - said there, so that the loop has a count
    BinaryOperator *roomStep = nullptr;
    // runsToLatch, for runTogether: the exits the check asked about does not answer for
    SmallVector<CondBrInst *, 2> trapsOfOthers;

    bool found(const Check &check, Value *inRange)
    {
        if (!together)
        {
            return apply(check, inRange);
        }

        established.push_back({check, inRange, traps, trapsOfOthers, roomStep});
        return true;
    }

    static bool isInRangePredicate(ICmpInst::Predicate predicate)
    {
        return predicate == ICmpInst::ICMP_SLT || predicate == ICmpInst::ICMP_ULT || predicate == ICmpInst::ICMP_SLE ||
               predicate == ICmpInst::ICMP_ULE;
    }

    static bool isSignedPredicate(ICmpInst::Predicate predicate)
    {
        return predicate == ICmpInst::ICMP_SLT || predicate == ICmpInst::ICMP_SLE;
    }

    // as SimpleLoopUnswitch asks before it copies a loop: nothing that may not be duplicated, no token used outside
    // its block, no convergent call, and no catchswitch where it leaves. A landing pad takes another invoke, and so
    // does a cleanuppad: unswitching splits the blocks a loop leaves to, which it cannot do to a pad, and copyLoop
    // splits none - it adds the copy's blocks to the phis there (#2469: under rc on Windows the growth of every array
    // loop inlined into a routine with something to release unwinds to one, and none was copied)
    bool canCopy()
    {
        if (!loop.isSafeToClone())
        {
            return false;
        }

        for (auto *block : loop.blocks())
        {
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
        for (auto *exit : exits)
        {
            if (isa<CatchSwitchInst>(&*exit->getFirstNonPHIIt()))
            {
                return false;
            }
        }

        return true;
    }

    bool rewrite(CondBrInst *branch)
    {
        auto *compare = dyn_cast<ICmpInst>(branch->getCondition());
        if (!compare)
        {
            return false;
        }

        for (unsigned ivSide = 0; ivSide < 2; ivSide++)
        {
            Check check{branch, compare, nullptr, compare->getPredicate(), 0, compare->getOperand(1 - ivSide)};
            auto *ivValue = compare->getOperand(ivSide);
            if (!ivValue->getType()->isIntegerTy())
            {
                continue;
            }

            check.index = se.getSCEV(ivValue);
            auto *rising = check.index;
            if (auto *extended = dyn_cast<SCEVIntegralCastExpr>(rising);
                extended && isa<SCEVSignExtendExpr, SCEVZeroExtendExpr>(extended))
            {
                rising = extended->getOperand();
                check.widened = true;
            }

            // The widening of a counter and a constant, which ScalarEvolution writes as the widened counter plus
            // the constant where it sees the sum does not wrap (#2526: own's `sext(i + 1) <= len` in a loop that
            // steps by two): the value widened is the index.
            auto *widening = dyn_cast<CastInst>(ivValue);
            auto widenedByCast = false;
            if (!isa<SCEVAddRecExpr>(rising) && !check.widened && widening &&
                (widening->getOpcode() == Instruction::SExt || widening->getOpcode() == Instruction::ZExt))
            {
                rising = se.getSCEV(widening->getOperand(0));
                check.widened = true;
                widenedByCast = true;
            }

            // The widened index carried round the loop (#2528: under own GVN gives the check of `o[i]` the
            // latch's `sext(i + 3)` of the iteration before, in a phi that starts at 1): the latch's narrow value
            // of the iteration before is that value less its step in this one, so the phi is the widening of
            // that counter in every iteration when it starts as the widening of the counter's first value.
            if (auto *carriedIndex = dyn_cast<PHINode>(ivValue);
                carriedIndex && !isa<SCEVAddRecExpr>(rising) && !check.widened && carriedIndex->getParent() == header &&
                carriedIndex->getNumIncomingValues() == 2)
            {
                auto *widenedNext = dyn_cast<CastInst>(carriedIndex->getIncomingValueForBlock(latch));
                auto *narrowNext = widenedNext && (isa<SExtInst>(widenedNext) || isa<ZExtInst>(widenedNext))
                                       ? dyn_cast<SCEVAddRecExpr>(se.getSCEV(widenedNext->getOperand(0)))
                                       : nullptr;
                if (narrowNext && narrowNext->getLoop() == &loop && narrowNext->isAffine())
                {
                    auto *counter = dyn_cast<SCEVAddRecExpr>(se.getMinusSCEV(narrowNext, narrowNext->getStepRecurrence(se)));
                    auto *first = se.getSCEV(carriedIndex->getIncomingValueForBlock(preheader));
                    if (counter && counter->getLoop() == &loop &&
                        (first == se.getSignExtendExpr(counter->getStart(), first->getType()) || isa<ZExtInst>(widenedNext)) &&
                        (first == se.getZeroExtendExpr(counter->getStart(), first->getType()) || isa<SExtInst>(widenedNext)))
                    {
                        rising = counter;
                        check.widened = true;
                        widenedByCast = true;
                        widening = widenedNext;
                    }
                }
            }

            check.iv = dyn_cast<SCEVAddRecExpr>(rising);
            if (!check.iv || check.iv->getLoop() != &loop || !check.iv->isAffine())
            {
                continue;
            }

            auto *step = dyn_cast<SCEVConstant>(check.iv->getStepRecurrence(se));
            if (!step || step->getAPInt().isZero() || step->getAPInt().getSignificantBits() > 11)
            {
                continue;
            }

            check.step = step->getAPInt().getSExtValue();

            if (auto *lenRec = dyn_cast<SCEVAddRecExpr>(se.getSCEV(check.len)); lenRec && lenRec->getLoop() == &loop)
            {
                continue;
            }

            // `iv predicate len` when the branch takes its first successor
            if (ivSide == 1)
            {
                check.predicate = ICmpInst::getSwappedPredicate(check.predicate);
            }

            if (!isInRangePredicate(check.predicate))
            {
                check.predicate = ICmpInst::getInversePredicate(check.predicate);
                if (!isInRangePredicate(check.predicate))
                {
                    continue;
                }

                check.inRangeIndex = 1;
            }

            // a widened index widens as its comparison reads it
            auto widenedAsRead = isSignedPredicate(check.predicate) ? isa<SCEVSignExtendExpr>(check.index)
                                                                    : isa<SCEVZeroExtendExpr>(check.index);
            if (widenedByCast)
            {
                // (a zext of a value that is not negative is its sext too)
                auto *unsignedCast = dyn_cast<ZExtInst>(widening);
                widenedAsRead = isSignedPredicate(check.predicate) ? !unsignedCast || unsignedCast->hasNonNeg() : unsignedCast != nullptr;
            }

            if (check.widened && !widenedAsRead)
            {
                continue;
            }

            auto *outOfRangeBlock = branch->getSuccessor(1 - check.inRangeIndex);
            if (!loop.contains(outOfRangeBlock) || outOfRangeBlock->getSinglePredecessor() != branch->getParent())
            {
                continue;
            }

            if (probe)
            {
                // (a side the loop comes back from before its latch: not the rest of the loop below a trap)
                if (dt.dominates(outOfRangeBlock, latch))
                {
                    continue;
                }

                *probe = outOfRangeBlock;
                return true;
            }

            outOfRange.clear();
            for (auto *block : loop.blocks())
            {
                if (dt.dominates(outOfRangeBlock, block))
                {
                    outOfRange.insert(block);
                }
            }

            outOfRange.insert(otherGrowth.begin(), otherGrowth.end());
            if (!runsToLatch(check))
            {
                continue;
            }

            reset();
            if (collect(check.len))
            {
                if (auto *inRange = counted(check))
                {
                    return found(check, inRange);
                }
            }

            reset();
            if (auto *inRange = carried(check))
            {
                return found(check, inRange);
            }
        }

        return false;
    }

    // Every iteration that stays in range reaches the latch: the loop leaves only through its latch (or from the
    // out-of-range side, own's failed-growth asserts, or a trap that is never taken in range), and nothing on the
    // in-range side may stop or unwind. So
    // - the latch's exit count is the count of the iterations that run (counted mode's last index), and
    // - the first iteration runs what len (and the latch's bound) is read from, which onEntry runs in the
    //   preheader instead.
    bool runsToLatch(const Check &check)
    {
        traps.clear();
        lowerTraps.clear();
        trapsOfOthers.clear();
        SmallVector<BasicBlock *, 4> exiting;
        loop.getExitingBlocks(exiting);
        for (auto *block : exiting)
        {
            if (block != latch && !outOfRange.count(block) && !trapNotTaken(check, block))
            {
                // (runTogether: a trap on another check's index, which that check answers for)
                auto *branch = together ? dyn_cast<CondBrInst>(block->getTerminator()) : nullptr;
                if (!branch)
                {
                    return false;
                }

                trapsOfOthers.push_back(branch);
            }
        }

        for (auto *block : loop.blocks())
        {
            if (outOfRange.count(block))
            {
                continue;
            }

            for (auto &instruction : *block)
            {
                if (!isGuaranteedToTransferExecutionToSuccessor(&instruction))
                {
                    return false;
                }
            }
        }

        return true;
    }

    // An exit to a block the loop never comes back from (leavesForGood: a store's negative-index test, which
    // fires when an s32 index wraps) on a test of iv plus k against a constant. In range - a signed check - iv
    // goes from its first value up to len - 1 (`iv < len`) or len (`iv <= len`), and len is no more than the
    // type's highest (counted: the last index is checked against len on entry in iv's type; carried: with traps,
    // inRange also holds len on entry and the latch's bound below the value whose next one wraps,
    // "array.no.wrap"), so iv + k goes from its first value up to that highest without wrapping for k from -1 up to 1
    // (`<`) or 0 (`<=`) - and for a lower k under an index that goes up, which stays above its own first value. When the test leaves for none of the values from the lowest the first can be up to that
    // highest, it is not taken in range - nor, whatever the range, in the first iteration, which runs it before
    // what onEntry reads in the preheader.
    bool trapNotTaken(const Check &check, BasicBlock *block)
    {
        auto *branch = dyn_cast<CondBrInst>(block->getTerminator());
        auto *compare = branch ? dyn_cast<ICmpInst>(branch->getCondition()) : nullptr;
        if (!compare || !isSignedPredicate(check.predicate))
        {
            return false;
        }

        unsigned trapIndex = loop.contains(branch->getSuccessor(0)) ? 1 : 0;
        auto *trap = branch->getSuccessor(trapIndex);
        if (loop.contains(trap) || !loop.contains(branch->getSuccessor(1 - trapIndex)) || !leavesForGood(trap))
        {
            return false;
        }

        auto predicate = compare->getPredicate();
        auto *value = se.getSCEV(compare->getOperand(0));
        auto *constant = dyn_cast<SCEVConstant>(se.getSCEV(compare->getOperand(1)));
        if (!constant)
        {
            value = se.getSCEV(compare->getOperand(1));
            constant = dyn_cast<SCEVConstant>(se.getSCEV(compare->getOperand(0)));
            predicate = ICmpInst::getSwappedPredicate(predicate);
        }

        // iv plus k
        auto *index = dyn_cast<SCEVAddRecExpr>(value);
        if (!constant || !index || index->getLoop() != &loop || index->getType() != check.iv->getType())
        {
            return false;
        }

        auto *offset = dyn_cast<SCEVConstant>(se.getMinusSCEV(index, check.iv));
        auto highestOffset = check.predicate == ICmpInst::ICMP_SLT ? 1 : 0;
        // (below the check's index by a constant: `i` under the check of `o[i + 1]` in a loop that steps by two - no
        // lower than the index's first value, which the test of the values below reads)
        auto lowestOffset = check.step > 0 ? -1024 : -1;
        if (!offset || offset->getAPInt().getSignificantBits() > 12 || offset->getAPInt().getSExtValue() < lowestOffset ||
            offset->getAPInt().getSExtValue() > highestOffset)
        {
            return false;
        }

        // the values the test leaves on
        if (trapIndex == 1)
        {
            predicate = ICmpInst::getInversePredicate(predicate);
        }

        auto bits = index->getType()->getIntegerBitWidth();
        if (check.step < 0)
        {
            // An index that counts down goes from its first value to its last, the lowest, which only the count
            // gives: the trap of a negative index, `iv < 0`. It leaves on the values below a constant, and
            // counted asks on entry that the lowest index is not one of them.
            auto leaves = ConstantRange::makeExactICmpRegion(predicate, constant->getAPInt());
            if (leaves.isEmptySet() || leaves.isFullSet() || !leaves.getLower().isMinSignedValue())
            {
                return false;
            }

            lowerTraps.push_back({offset->getAPInt().getSExtValue(), leaves.getUpper()});
            traps.push_back({branch, trapIndex});
            return true;
        }

        auto values = ConstantRange::getNonEmpty(se.getSignedRangeMin(index->getStart()), APInt::getSignedMinValue(bits));
        if (!ConstantRange::makeExactICmpRegion(predicate, constant->getAPInt()).intersectWith(values).isEmptySet())
        {
            return false;
        }

        traps.push_back({branch, trapIndex});
        return true;
    }

    void reset()
    {
        tree.clear();
        inTree.clear();
        sameAs.clear();
        reads.clear();
        entryValues.clear();
    }

    // the loop runs a known number of times: its last index against len on entry
    Value *counted(const Check &check)
    {
        roomStep = nullptr;
        // (an index with no no-wrap flag - `i * m + j`, an s32 sum that may wrap - is one too: the test below that
        // its first value is not above its last holds only if it did not wrap, #1845)
        auto isSigned = isSignedPredicate(check.predicate);

        // the iterations the loop runs before it leaves through its latch: no more than that, whatever other
        // way out it has
        auto *count = se.getExitCount(&loop, latch);
        auto *ivType = check.iv->getType();
        // The latch compares an index of fewer bits than its bound, a value read before the loop (`const n = a.length;
        // for (i < n) a[i] = ...`, #2469): there is a count only while the index does not wrap. The count that holds
        // then, and inRange asks on entry that it does not.
        SmallVector<const SCEVPredicate *, 4> assumed;
        if (isa<SCEVCouldNotCompute>(count))
        {
            count = se.getPredicatedExitCount(&loop, latch, &assumed);
        }

        if (isa<SCEVCouldNotCompute>(count))
        {
            return nullptr;
        }

        // a count of a wider type (the loop counts in i64, the index is an s32 sum: `i * m + j`, #1845) that fits the
        // index's type with room to spare: below 2^N, as the no-wrap test below needs
        const SCEV *wideCount = nullptr;
        if (se.getTypeSizeInBits(count->getType()) > se.getTypeSizeInBits(ivType))
        {
            if (se.getUnsignedRangeMax(count).getActiveBits() >= se.getTypeSizeInBits(ivType))
            {
                // (not known to: asked on entry)
                wideCount = count;
            }

            count = se.getTruncateExpr(count, ivType);
        }

        if (!readsKept())
        {
            return nullptr;
        }

        // (a step of one either way is held in the index's own type; another one in a type of twice the bits)
        auto byOne = check.step == 1 || check.step == -1;
        if (!byOne && (!isSigned || ivType->getIntegerBitWidth() > 32))
        {
            return nullptr;
        }

        auto *lastIndex = check.iv->evaluateAtIteration(se.getNoopOrZeroExtend(count, ivType), se);
        auto *last = expand(byOne ? lastIndex : se.getNoopOrZeroExtend(count, ivType), ivType);
        if (!last)
        {
            return nullptr;
        }

        // the last index did not wrap: the loop runs fewer than 2^N times, so `start <= start + count` exactly when
        // the sum holds in the index's type
        auto *start = expand(check.iv->getStart(), ivType);
        if (!start)
        {
            return nullptr;
        }

        Value *assumedHolds = nullptr;
        Value *wide = nullptr;
        if (wideCount)
        {
            wide = expand(wideCount, wideCount->getType());
            if (!wide)
            {
                return nullptr;
            }
        }

        if (!assumed.empty())
        {
            IRBuilder<> builder(preheader->getTerminator());
            SCEVExpander expander(se, "array.grow");
            for (auto *predicate : assumed)
            {
                // (true when it does not hold)
                auto *holds = builder.CreateNot(expander.expandCodeForPredicate(predicate, preheader->getTerminator()));
                assumedHolds = assumedHolds ? builder.CreateAnd(assumedHolds, holds) : holds;
            }
        }

        if (wide)
        {
            IRBuilder<> builder(preheader->getTerminator());
            auto *wideType = cast<IntegerType>(wide->getType());
            auto highest = APInt::getSignedMaxValue(ivType->getIntegerBitWidth()).zext(wideType->getBitWidth());
            auto *fits = builder.CreateICmpULE(wide, ConstantInt::get(wideType, highest));
            assumedHolds = assumedHolds ? builder.CreateAnd(assumedHolds, fits) : fits;
        }

        IRBuilder<> builder(preheader->getTerminator());
        Value *noWrap;
        if (check.step == 1)
        {
            noWrap = builder.CreateICmp(isSigned ? ICmpInst::ICMP_SLE : ICmpInst::ICMP_ULE, start, last);
        }
        else if (check.step == -1)
        {
            // Going down by one (#2487): the same the other way - the last index is not above the first exactly
            // when the difference holds in the index's type - and the first index is the highest. A trap on the
            // values below a constant is not taken when the last index, the lowest, is not one of them.
            noWrap = builder.CreateICmp(isSigned ? ICmpInst::ICMP_SLE : ICmpInst::ICMP_ULE, last, start);
            for (auto &[offset, below] : lowerTraps)
            {
                auto overflows = false;
                auto lowest = below.ssub_ov(APInt(below.getBitWidth(), offset, /*isSigned=*/true), overflows);
                if (overflows)
                {
                    return nullptr;
                }

                noWrap = builder.CreateAnd(noWrap, builder.CreateICmpSGE(last, ConstantInt::get(ivType, lowest)));
            }

            last = start;
        }
        else
        {
            // Another step (#2487): the first index and the last one in a type of twice the bits, where neither the
            // count times the step nor the sum wraps. The indexes lie between the two, so none wraps when both are
            // values of the index's type, and the highest - the last going up, the first going down - is the one to
            // hold against len. (`last` is the count here.)
            auto bits = ivType->getIntegerBitWidth();
            auto *wideType = IntegerType::get(ivType->getContext(), bits * 2);
            auto *first = builder.CreateSExt(start, wideType);
            auto *end = builder.CreateAdd(
                first, builder.CreateMul(builder.CreateZExt(last, wideType), ConstantInt::getSigned(wideType, check.step)));
            auto *lowest = check.step > 0 ? first : end;
            auto *highest = check.step > 0 ? end : first;
            noWrap = builder.CreateAnd(
                builder.CreateICmpSGE(lowest, ConstantInt::get(wideType, APInt::getSignedMinValue(bits).sext(bits * 2))),
                builder.CreateICmpSLE(highest, ConstantInt::get(wideType, APInt::getSignedMaxValue(bits).sext(bits * 2))));
            for (auto &[offset, below] : lowerTraps)
            {
                noWrap = builder.CreateAnd(noWrap, builder.CreateICmpSGE(
                                                       builder.CreateAdd(lowest, ConstantInt::getSigned(wideType, offset)),
                                                       ConstantInt::get(wideType, below.sext(bits * 2))));
            }

            last = builder.CreateTrunc(highest, ivType);
        }

        if (assumedHolds)
        {
            noWrap = builder.CreateAnd(assumedHolds, noWrap);
        }

        // (an index the check widens, own's: no index wraps between the first and the last, so the last one widened the
        // same way is the highest it compares)
        auto *lastCompared = !check.widened ? last
                             : isSigned     ? builder.CreateSExt(last, check.len->getType())
                                            : builder.CreateZExt(last, check.len->getType());
        return builder.CreateAnd(noWrap, builder.CreateICmp(check.predicate, lastCompared, onEntry(check.len)),
                                 "array.long.enough");
    }

    // len is a header phi, or its truncation, that the latch compares the next index with
    //
    // Or (#2487) len and the latch's bound are each what they were on entry in every iteration in range, and no
    // phi: read again in every iteration - the length after a store that
    // may have grown the array, where GVN carried the length's address round the loop and not the length - and
    // both stay what they were on entry while the loop is in range (collect, readsKept). Then the latch lets in
    // only indexes below the bound on entry, and they are in range when that bound is no more than len on entry.
    // left less right where that is a small constant
    std::optional<int64_t> constantApart(const SCEV *left, const SCEV *right)
    {
        auto *constant = dyn_cast<SCEVConstant>(se.getMinusSCEV(left, right));
        if (!constant || constant->getAPInt().getSignificantBits() > 12)
        {
            return std::nullopt;
        }

        return constant->getAPInt().getSExtValue();
    }

    // the latch's value as `sext(narrow) + constant`: what the check's narrow index is ahead of it
    std::optional<int64_t> aheadOfWidened(const SCEV *nextIv, const SCEV *nextScev)
    {
        int64_t added = 0;
        auto *latchValue = nextScev;
        if (auto *sum = dyn_cast<SCEVAddExpr>(latchValue); sum && sum->getNumOperands() == 2)
        {
            if (auto *constant = dyn_cast<SCEVConstant>(sum->getOperand(0));
                constant && constant->getAPInt().getSignificantBits() <= 12)
            {
                added = constant->getAPInt().getSExtValue();
                latchValue = sum->getOperand(1);
            }
        }

        auto *widened = dyn_cast<SCEVSignExtendExpr>(latchValue);
        if (!widened || widened->getOperand()->getType() != nextIv->getType())
        {
            return std::nullopt;
        }

        if (auto narrowApart = constantApart(nextIv, widened->getOperand()))
        {
            return *narrowApart - added;
        }

        return std::nullopt;
    }

    // What the check's next index is ahead of the value the latch compares, where that is a constant other than
    // none:
    // - both in one type;
    // - both widened as signed values, the latch's with a constant added (`i + 1 < a.length`): what the narrow
    //   values are apart, less that constant - they are that far apart while neither wraps;
    // - (narrowLatch) the latch on a narrower value than the check's count, which does not wrap: IndVarSimplify
    //   widened the count for the check and left the latch on `trunc(count) + k`.
    std::optional<int64_t> aheadOfLatch(const Check &check, const SCEV *nextIndex, const SCEV *nextIv, const SCEV *nextScev,
                                        PHINode *lenPhi, TruncInst *truncated, bool &narrowLatch)
    {
        if (!isSignedPredicate(check.predicate) || check.step < 1)
        {
            return std::nullopt;
        }

        std::optional<int64_t> ahead;
        auto narrow = false;
        // (none ahead is a case of its own where no other form takes the latch)
        auto noneIsOne = false;
        if (nextScev->getType() == nextIndex->getType())
        {
            ahead = constantApart(nextIndex, nextScev);
            if (!ahead && isa<SCEVSignExtendExpr>(nextIndex) && cast<SCEVSignExtendExpr>(nextIndex)->getOperand() == nextIv)
            {
                ahead = aheadOfWidened(nextIv, nextScev);
            }
        }
        else if (nextIndex == nextIv && !truncated && !check.widened &&
                 se.getTypeSizeInBits(nextScev->getType()) > se.getTypeSizeInBits(nextIv->getType()))
        {
            // the check in the index's own type - its length a value another store's growth left in a phi - under
            // the latch's wider comparison
            ahead = aheadOfWidened(nextIv, nextScev);
            noneIsOne = true;
        }
        else if (!truncated && !check.widened && traps.empty() && check.iv->hasNoSignedWrap() &&
                 se.getTypeSizeInBits(nextScev->getType()) < se.getTypeSizeInBits(nextIv->getType()))
        {
            ahead = constantApart(se.getTruncateExpr(nextIv, nextScev->getType()), nextScev);
            narrow = true;
        }

        if (!ahead || (*ahead == 0 && !noneIsOne) || *ahead > 1024 || *ahead < -1024)
        {
            return std::nullopt;
        }

        // The latch's bound is the array's own length (an in-place swap of pairs under `i + 1 < a.length`): the
        // index is in range when it is not ahead of the value the latch let in below that length.
        if (lenPhi && (*ahead > 0 || narrow))
        {
            return std::nullopt;
        }

        narrowLatch |= narrow;
        return ahead;
    }

    Value *carried(const Check &check)
    {
        roomStep = nullptr;
        BinaryOperator *stepOfCounter = nullptr;
        auto *lenPhi = dyn_cast<PHINode>(check.len);
        auto *truncated = dyn_cast<TruncInst>(check.len);
        if (truncated)
        {
            lenPhi = dyn_cast<PHINode>(truncated->getOperand(0));
        }

        if (lenPhi && lenPhi->getParent() != header)
        {
            lenPhi = nullptr;
        }

        if (check.step < 1)
        {
            // (an index going down is highest first: counted)
            return nullptr;
        }

        // the latch goes round again on `next latchPredicate bound`
        auto *latchBranch = dyn_cast<CondBrInst>(latch->getTerminator());
        auto *latchCondition = latchBranch ? latchBranch->getCondition() : nullptr;
        for (auto &[branch, condition] : latchRestore)
        {
            // (as it was before another check of runTogether's gave it a narrow comparison)
            if (branch == latchBranch)
            {
                latchCondition = condition;
            }
        }

        auto *latchCompare = dyn_cast_or_null<ICmpInst>(latchCondition);
        if (!latchCompare)
        {
            return nullptr;
        }

        Value *bound = nullptr;
        if (lenPhi)
        {
            bound = lenPhi->getIncomingValueForBlock(latch);
        }
        else
        {
            // the side that is not the index
            auto isIndex = [&](Value *value) {
                auto *scev = se.getSCEV(value);
                // (`i + 1 < a.length`: the widened index and a constant)
                if (auto *sum = dyn_cast<SCEVAddExpr>(scev); sum && sum->getNumOperands() == 2 && isa<SCEVConstant>(sum->getOperand(0)))
                {
                    scev = sum->getOperand(1);
                }

                if (auto *extended = dyn_cast<SCEVIntegralCastExpr>(scev);
                    extended && isa<SCEVSignExtendExpr, SCEVZeroExtendExpr>(extended))
                {
                    scev = extended->getOperand();
                }

                auto *rec = dyn_cast<SCEVAddRecExpr>(scev);
                return rec && rec->getLoop() == &loop;
            };

            auto firstIsIndex = isIndex(latchCompare->getOperand(0));
            if (firstIsIndex == isIndex(latchCompare->getOperand(1)))
            {
                return nullptr;
            }

            // (or a bound from before the loop that gives the loop no count: an index that goes up by more than
            // one, whose next value ScalarEvolution does not know to stay a signed value where a store may grow
            // the array and not come back)
            bound = latchCompare->getOperand(firstIsIndex ? 1 : 0);
        }

        auto latchPredicate = latchCompare->getPredicate();
        // the latch compares a narrower index than the check's (below)
        auto narrowLatch = false;
        // the check's index is the latch's value and this much (#2525: `o[i + 1]` under a latch on `i`, or `o[i]`
        // under one on `i + 1`)
        int64_t indexAhead = 0;
        auto apartFromLatch = false;
        Value *next = nullptr;
        if (latchCompare->getOperand(1) == bound)
        {
            next = latchCompare->getOperand(0);
        }
        else if (latchCompare->getOperand(0) == bound)
        {
            next = latchCompare->getOperand(1);
            latchPredicate = ICmpInst::getSwappedPredicate(latchPredicate);
        }
        else
        {
            return nullptr;
        }

        if (latchBranch->getSuccessor(0) != header)
        {
            if (latchBranch->getSuccessor(1) != header)
            {
                return nullptr;
            }

            latchPredicate = ICmpInst::getInversePredicate(latchPredicate);
        }

        auto isSigned = isSignedPredicate(check.predicate);
        auto *nextScev = se.getSCEV(next);
        if (latchPredicate == check.predicate)
        {
            if (truncated && check.widened)
            {
                return nullptr;
            }

            // next is the next iteration's index: iv's next value, widened as the check's index is, or as the
            // comparison's kind widens it when len is truncated
            auto *nextIv = check.iv->getPostIncExpr(se);
            const SCEV *nextIndex = nextIv;
            // (a latch that compares in the index's own type - its bound a value from before the loop - widens nothing)
            if ((truncated || check.widened) && next->getType() != nextIv->getType())
            {
                auto *wide = next->getType();
                nextIndex = isSigned ? se.getSignExtendExpr(nextIv, wide) : se.getZeroExtendExpr(nextIv, wide);
            }

            // The check compares the count in a wider type than the latch does (#2518: a step of two, where
            // IndVarSimplify widens the counter for the element's address and for the check, and leaves the latch
            // on its truncation against the s32 bound). The wide count does not wrap and starts as a value of the
            // narrow type with its step's room below that type's highest; under a bound with the same room (asked
            // on entry, below) a count the latch let in is below the bound, the next one is a value of the narrow
            // type, and the latch's comparison of its truncation says what the wide one would.
            auto *narrowNext = dyn_cast<SCEVAddRecExpr>(nextScev);
            if (nextScev != nextIndex && !lenPhi && !truncated && !check.widened && isSigned && traps.empty() && narrowNext &&
                narrowNext->getLoop() == &loop && narrowNext->isAffine() && check.iv->hasNoSignedWrap() && check.step > 0 &&
                se.getTypeSizeInBits(next->getType()) < se.getTypeSizeInBits(nextIv->getType()) &&
                se.getTruncateExpr(nextIv, next->getType()) == nextScev)
            {
                auto narrowBits = se.getTypeSizeInBits(next->getType());
                auto wideBits = se.getTypeSizeInBits(nextIv->getType());
                auto firstRange = se.getSignedRange(check.iv->getStart());
                if (firstRange.getSignedMin().isNegative() ||
                    firstRange.getSignedMax().sgt((APInt::getSignedMaxValue(narrowBits) - check.step).sext(wideBits)))
                {
                    return nullptr;
                }

                narrowLatch = true;
            }
            else if (auto ahead = aheadOfLatch(check, nextIndex, nextIv, nextScev, lenPhi, truncated, narrowLatch))
            {
                // The check's index and the latch's value step together, a constant apart (#2525, #2526): in one
                // type, or the latch on the truncation of a count that does not wrap. The first values are far
                // enough from the ends of the narrower type, and the latch lets in a value below its bound, which
                // leaves that value's step and what the index is ahead their room (both asked on entry, below):
                // the values do not wrap, and the index is below the bound and what it is ahead - no more than
                // len, asked on entry too.
                // (A trap is on an index no more than one above the check's, which len bounds: trapNotTaken.)
                indexAhead = *ahead;
                apartFromLatch = true;
                // the counter's step: the check's next index, or the latch's value
                for (auto &phi : header->phis())
                {
                    auto *step = dyn_cast<BinaryOperator>(phi.getIncomingValueForBlock(latch));
                    if (!step || step->getOpcode() != Instruction::Add || step->getOperand(0) != &phi ||
                        !isa<ConstantInt>(step->getOperand(1)) || step->getType() != nextIv->getType())
                    {
                        continue;
                    }

                    auto *stepped = se.getSCEV(step);
                    if (stepped == nextIv || stepped == se.getMinusSCEV(nextIv, se.getConstant(nextIv->getType(), indexAhead, true)))
                    {
                        stepOfCounter = step;
                    }
                }
            }
            else if (nextScev != nextIndex)
            {
                // The loop counts in a wider type than the check's index, which is the count truncated (#2491: a
                // `number` index made a 64-bit integer, read as an s32 by the store). The count does not wrap, and
                // starts as a value of the narrower type; under a bound that fits that type (asked on entry, below)
                // every count the latch lets in is one too, so its truncation is the count itself.
                auto *wideNext = dyn_cast<SCEVAddRecExpr>(nextScev);
                auto *ivType = check.iv->getType();
                auto narrowBits = se.getTypeSizeInBits(ivType);
                if (!truncated || !isSigned || !wideNext || wideNext->getLoop() != &loop || !wideNext->hasNoSignedWrap() ||
                    se.getTypeSizeInBits(wideNext->getType()) <= narrowBits ||
                    se.getTruncateExpr(wideNext, ivType) != nextIv ||
                    se.getSignedRangeMin(wideNext->getStart())
                        .slt(APInt::getSignedMinValue(narrowBits).sext(se.getTypeSizeInBits(wideNext->getType()))))
                {
                    return nullptr;
                }
            }
        }
        else
        {
            // the latch goes round on `index < bound` and the check is `index <= len`: the next index is one
            // more than this one (a narrow index that wraps widens to the lowest value), so no more than len in
            // the next iteration
            auto strict = isSigned ? ICmpInst::ICMP_SLT : ICmpInst::ICMP_ULT;
            auto nonStrict = isSigned ? ICmpInst::ICMP_SLE : ICmpInst::ICMP_ULE;
            if (truncated || latchPredicate != strict || check.predicate != nonStrict)
            {
                return nullptr;
            }

            if (lenPhi)
            {
                // (#2528, own's in-place swap of pairs under `i + 1 < a.length`: the latch lets in
                // `sext(i + 2) + 1` below the length, and the check holds that value and no more than one)
                auto above = isSigned && check.widened &&
                                     se.getTypeSizeInBits(next->getType()) > se.getTypeSizeInBits(check.iv->getType())
                                 ? aheadOfWidened(check.iv->getPostIncExpr(se), nextScev)
                                 : std::nullopt;
                if (above && *above <= 1 && *above >= -1024 && check.step > 1)
                {
                    indexAhead = *above - 1;
                    apartFromLatch = true;
                }
                else if (check.step != 1 || nextScev != check.index)
                {
                    return nullptr;
                }
            }
            else
            {
                // With len and the bound as they were on entry (#2487, own's `i + 1 <= len` under a latch on
                // `i + k < n`): the latch lets in a value below the bound, in the index's own type, and the check
                // of the next iteration holds that value plus one - no more than the bound, so it does not wrap,
                // and no more than len when the bound is not.
                auto *nextIv = check.iv->getPostIncExpr(se);
                if (next->getType() == nextIv->getType())
                {
                    auto *above = dyn_cast<SCEVConstant>(se.getMinusSCEV(nextIv, nextScev));
                    if (!above || above->getAPInt().abs().ugt(1024))
                    {
                        return nullptr;
                    }

                    if (!above->isOne())
                    {
                        // (#2526, the second store of a pair, `i + 2 <= len` under a latch on `i + 2 < n`, or
                        // the first under one on `i + 3 < n`: the index is the value the latch let in and a
                        // constant, so the bound and that constant, less one, is no more than len - with the
                        // room of an index a constant apart)
                        if (!isSigned)
                        {
                            return nullptr;
                        }

                        indexAhead = above->getAPInt().getSExtValue() - 1;
                        apartFromLatch = true;
                    }
                }
                else if (auto above = isSigned && se.getTypeSizeInBits(next->getType()) > se.getTypeSizeInBits(nextIv->getType())
                                          ? aheadOfWidened(nextIv, nextScev)
                                          : std::nullopt;
                         above && *above >= -1024 && *above <= 1024)
                {
                    // (#2528: under the latch's `sext(i + 2) + 1 < a.length`)
                    indexAhead = *above - 1;
                    apartFromLatch = true;
                }
                else
                {
                    // The check counts in a wider type than the latch (own's `i + 1` as an i64, which never
                    // wraps, under a latch on an s32 `i + k`). The latch's value is the check's next one less one
                    // while it does not wrap, and it does not when the bound leaves its step room below the
                    // type's highest: a value the latch let in is below the bound, so the next one is a value of
                    // the type (asked on entry, below).
                    auto *narrow = dyn_cast<SCEVAddRecExpr>(nextScev);
                    auto *wideType = nextIv->getType();
                    if (!narrow || narrow->getLoop() != &loop || !narrow->isAffine() || !isSigned || !traps.empty() ||
                        se.getTypeSizeInBits(next->getType()) >= se.getTypeSizeInBits(wideType))
                    {
                        return nullptr;
                    }

                    auto *widened = se.getAddRecExpr(se.getSignExtendExpr(narrow->getStart(), wideType),
                                                     se.getSignExtendExpr(narrow->getStepRecurrence(se), wideType), &loop,
                                                     SCEV::FlagAnyWrap);
                    if (!se.getMinusSCEV(nextIv, widened)->isOne())
                    {
                        return nullptr;
                    }

                    narrowLatch = true;
                }
            }
        }

        if (!collect(bound) || (!lenPhi && !collect(check.len)) || !readsKept())
        {
            return nullptr;
        }

        auto *ivType = check.iv->getType();
        const SCEV *firstIndex = check.iv->getStart();
        if (check.widened)
        {
            auto *wide = check.index->getType();
            firstIndex = isSigned ? se.getSignExtendExpr(firstIndex, wide) : se.getZeroExtendExpr(firstIndex, wide);
        }

        auto *start = expand(firstIndex, firstIndex->getType());
        if (!start)
        {
            return nullptr;
        }

        // len in the first iteration: the phi's value from the preheader
        IRBuilder<> builder(preheader->getTerminator());
        Value *lenOnEntry;
        Value *boundCovered = nullptr;
        // apartFromLatch: the bound leaves the counter's step, and what the index is apart from the latch's value
        // (1024 at most), their room in the narrower of the index's type and the latch's, and so does the first index
        auto roomUnder = [&](Value *bound) -> Value * {
            auto *wideType = builder.getInt64Ty();
            auto bits = std::min<unsigned>(ivType->getIntegerBitWidth(), next->getType()->getIntegerBitWidth());
            auto highest = APInt::getSignedMaxValue(bits).getSExtValue() - check.step - 1024;
            auto lowest = APInt::getSignedMinValue(bits).getSExtValue() + 1024;
            auto *wideStart = builder.CreateSExt(start, wideType);
            auto *room = builder.CreateICmpSLE(builder.CreateSExt(bound, wideType), ConstantInt::getSigned(wideType, highest));
            room = builder.CreateAnd(room, builder.CreateICmpSLE(wideStart, ConstantInt::getSigned(wideType, highest)));
            return builder.CreateAnd(room, builder.CreateICmpSGE(wideStart, ConstantInt::getSigned(wideType, lowest)));
        };
        if (lenPhi)
        {
            lenOnEntry = lenPhi->getIncomingValueForBlock(preheader);
            if (truncated)
            {
                lenOnEntry = builder.CreateTrunc(lenOnEntry, ivType);
            }

            if (apartFromLatch)
            {
                boundCovered = roomUnder(lenOnEntry);
            }
        }
        else
        {
            // (the truncation is part of what collect took)
            lenOnEntry = onEntry(check.len);

            // the bound in the type the check compares in: with a narrower one, the bound fits it (below)
            auto *boundOnEntry = onEntry(bound);
            if (boundOnEntry->getType() != lenOnEntry->getType())
            {
                auto boundBits = boundOnEntry->getType()->getIntegerBitWidth();
                if (truncated && boundBits > ivType->getIntegerBitWidth())
                {
                    boundOnEntry = builder.CreateTrunc(boundOnEntry, lenOnEntry->getType());
                }
                else if (narrowLatch)
                {
                    auto narrowBits = boundOnEntry->getType()->getIntegerBitWidth();
                    auto *roomLeft = builder.CreateICmpSLE(
                        boundOnEntry,
                        ConstantInt::get(boundOnEntry->getType(), APInt::getSignedMaxValue(narrowBits) - (check.step - 1)));
                    boundOnEntry = builder.CreateSExt(boundOnEntry, lenOnEntry->getType());
                    boundCovered = roomLeft;
                }
                else if (apartFromLatch)
                {
                    // (compared in 64 bits, below)
                }
                else if (check.widened && !truncated && boundBits == ivType->getIntegerBitWidth())
                {
                    // (own's check widens the index, and the latch compares it as it is: the bound widened the same)
                    boundOnEntry = isSigned ? builder.CreateSExt(boundOnEntry, lenOnEntry->getType())
                                            : builder.CreateZExt(boundOnEntry, lenOnEntry->getType());
                }
                else
                {
                    return nullptr;
                }
            }

            // `next < bound` and `bound <= len`, `next <= bound` and `bound <= len`: the index the latch lets in
            // is in range
            Value *covered;
            if (apartFromLatch)
            {
                // (in 64 bits: the sum does not wrap)
                auto *wideType = builder.getInt64Ty();
                auto *wideBound = builder.CreateSExt(boundOnEntry, wideType);
                covered = builder.CreateICmpSLE(builder.CreateAdd(wideBound, ConstantInt::getSigned(wideType, std::max<int64_t>(indexAhead, 0))),
                                                builder.CreateSExt(lenOnEntry, wideType), "array.bound.covered");
                covered = builder.CreateAnd(covered, roomUnder(boundOnEntry));
            }
            else
            {
                covered = builder.CreateICmp(isSigned ? ICmpInst::ICMP_SLE : ICmpInst::ICMP_ULE, boundOnEntry, lenOnEntry,
                                             "array.bound.covered");
            }

            boundCovered = boundCovered ? builder.CreateAnd(boundCovered, covered) : covered;
        }

        Value *inRange = builder.CreateICmp(check.predicate, start, lenOnEntry, "array.first.in.range");
        if (boundCovered)
        {
            inRange = builder.CreateAnd(inRange, boundCovered);
        }

        if (!traps.empty())
        {
            // A trap is not taken in range while iv does not wrap (trapNotTaken). len on entry bounds the first
            // iteration and the latch's bound the next ones: below iv's highest value (`<`), or the one before it
            // (`<=`), neither lets in the iteration after the highest, which wraps.
            auto belowWrap = [&](Value *bound) {
                auto narrowBits = ivType->getIntegerBitWidth();
                // (and with a step above one, the last one whose next does not wrap)
                auto highest = APInt::getSignedMaxValue(narrowBits) - (check.predicate == ICmpInst::ICMP_SLE ? 1 : 0) -
                               (check.step - 1);
                return builder.CreateICmpSLE(
                    bound, ConstantInt::get(bound->getType(), highest.sext(bound->getType()->getIntegerBitWidth())));
            };
            inRange = builder.CreateAnd(inRange, builder.CreateAnd(belowWrap(lenOnEntry), belowWrap(onEntry(bound))),
                                        "array.no.wrap");
        }
        if (truncated || check.widened)
        {
            // the bound the latch compares with stays as it was on entry (readsKept): it must fit the narrower
            // type for the latch's comparison to say what the check's would, and for the narrow comparison below
            // to say what the latch's does
            auto *boundOnEntry = onEntry(bound);
            auto narrowBits = ivType->getIntegerBitWidth();
            auto wideBits = boundOnEntry->getType()->getIntegerBitWidth();
            auto *wideType = boundOnEntry->getType();
            Value *fits;
            if (isSigned)
            {
                auto *highest = ConstantInt::get(wideType, APInt::getSignedMaxValue(narrowBits).sext(wideBits));
                auto *lowest = ConstantInt::get(wideType, APInt::getSignedMinValue(narrowBits).sext(wideBits));
                fits = builder.CreateAnd(builder.CreateICmpSLE(boundOnEntry, highest),
                                         builder.CreateICmpSGE(boundOnEntry, lowest));
            }
            else
            {
                auto *highest = ConstantInt::get(wideType, APInt::getMaxValue(narrowBits).zext(wideBits));
                fits = builder.CreateICmpULE(boundOnEntry, highest);
            }

            inRange = builder.CreateAnd(inRange, fits, "array.bound.fits");

            // The latch's wide comparison of a narrow index that may wrap gives the loop no count, and the
            // vectorizer none to work with. When the bound fits the narrower type the narrow comparison says the
            // same, so the latch goes round on `inRange ? narrow : wide`, the same value either way; the copy for
            // inRange keeps the narrow one.
            auto *widened = dyn_cast<CastInst>(next);
            if (widened && widened->getOpcode() == (isSigned ? Instruction::SExt : Instruction::ZExt) &&
                widened->getOperand(0)->getType() == ivType)
            {
                IRBuilder<> atLatch(latchBranch);
                auto *narrowBound = atLatch.CreateTrunc(bound, ivType);
                auto *narrowNext = widened->getOperand(0);
                auto *narrow = latchCompare->getOperand(1) == bound
                                   ? atLatch.CreateICmp(latchCompare->getPredicate(), narrowNext, narrowBound)
                                   : atLatch.CreateICmp(latchCompare->getPredicate(), narrowBound, narrowNext);
                if (together && none_of(latchRestore, [&](auto &kept) { return kept.first == latchBranch; }))
                {
                    latchRestore.push_back({latchBranch, latchCompare});
                }

                latchBranch->setCondition(atLatch.CreateSelect(inRange, narrow, latchBranch->getCondition(), "array.latch"));
            }
        }

        roomStep = stepOfCounter;
        return inRange;
    }

    // what `value` is computed from inside the loop: loads, arithmetic on addresses and integers, the header's
    // phis that the in-range side leaves as they came in, and phis off the header with one value on that side
    bool collect(Value *value)
    {
        auto *instruction = dyn_cast<Instruction>(value);
        if (!instruction || !loop.contains(instruction) || inTree.count(value))
        {
            return true;
        }

        if (outOfRange.count(instruction->getParent()))
        {
            return false;
        }

        inTree.insert(value);
        if (auto *phi = dyn_cast<PHINode>(instruction))
        {
            if (phi->getParent() == header)
            {
                SmallPtrSet<PHINode *, 8> visited;
                if (!keptAlongInRange(phi->getIncomingValueForBlock(latch), phi, visited) &&
                    !sameAsOnEntry(phi->getIncomingValueForBlock(latch), phi->getIncomingValueForBlock(preheader)))
                {
                    return false;
                }

                tree.push_back(phi);
                return true;
            }

            Value *only = nullptr;
            for (unsigned index = 0; index < phi->getNumIncomingValues(); index++)
            {
                if (outOfRange.count(phi->getIncomingBlock(index)))
                {
                    continue;
                }

                auto *incoming = phi->getIncomingValue(index);
                if (only && only != incoming)
                {
                    return false;
                }

                only = incoming;
            }

            if (!only || !collect(only))
            {
                return false;
            }

            sameAs[phi] = only;
            tree.push_back(phi);
            return true;
        }

        // onEntry runs these in the preheader: a load only where every iteration runs it (runsToLatch: a block
        // that dominates the latch), and no division, which may trap on values the loop would not divide by
        if (auto *load = dyn_cast<LoadInst>(instruction))
        {
            if (!load->isSimple() || !dt.dominates(load->getParent(), latch))
            {
                return false;
            }

            reads.push_back(MemoryLocation::get(load));
        }
        else if (instruction->isIntDivRem() ||
                 !isa<GetElementPtrInst, SelectInst, CmpInst, CastInst, BinaryOperator>(instruction))
        {
            return false;
        }

        for (auto &operand : instruction->operands())
        {
            if (!collect(operand.get()))
            {
                return false;
            }
        }

        tree.push_back(instruction);
        return true;
    }

    // the value a header phi gets back from the latch is the phi itself on every way round the loop that does not
    // go out of range
    bool keptAlongInRange(Value *value, PHINode *headerPhi, SmallPtrSet<PHINode *, 8> &visited)
    {
        if (value == headerPhi)
        {
            return true;
        }

        auto *phi = dyn_cast<PHINode>(value);
        if (!phi || !loop.contains(phi) || phi->getParent() == header || outOfRange.count(phi->getParent()))
        {
            return false;
        }

        if (!visited.insert(phi).second)
        {
            return true;
        }

        for (unsigned index = 0; index < phi->getNumIncomingValues(); index++)
        {
            if (outOfRange.count(phi->getIncomingBlock(index)))
            {
                continue;
            }

            if (!keptAlongInRange(phi->getIncomingValue(index), headerPhi, visited))
            {
                return false;
            }
        }

        return true;
    }

    // A header phi that is not passed on as it came in but computed again on every way round, from values that are
    // (#2487): the address of an array's length, `&(a ?? empty).length`, that GVN reads again after a growth and
    // carries round the loop. `inLoop`, what the latch gives the phi, computes operation by operation what
    // `entry`, the phi's value from the preheader, computed before the loop, and where that one read a value
    // from before the loop this one reads a header phi that came in with that value and stays it in range.
    bool sameAsOnEntry(Value *inLoop, Value *entry, unsigned depth = 0)
    {
        if (inLoop == entry)
        {
            // (entry is from before the loop)
            return true;
        }

        auto *instruction = dyn_cast<Instruction>(inLoop);
        if (depth > 8 || !instruction || !loop.contains(instruction) || outOfRange.count(instruction->getParent()))
        {
            return false;
        }

        if (auto *phi = dyn_cast<PHINode>(instruction))
        {
            if (phi->getParent() == header)
            {
                SmallPtrSet<PHINode *, 8> visited;
                return phi->getIncomingValueForBlock(preheader) == entry &&
                       keptAlongInRange(phi->getIncomingValueForBlock(latch), phi, visited);
            }

            auto any = false;
            for (unsigned index = 0; index < phi->getNumIncomingValues(); index++)
            {
                if (outOfRange.count(phi->getIncomingBlock(index)))
                {
                    continue;
                }

                if (!sameAsOnEntry(phi->getIncomingValue(index), entry, depth + 1))
                {
                    return false;
                }

                any = true;
            }

            return any;
        }

        auto *entryInstruction = dyn_cast<Instruction>(entry);
        if (!entryInstruction || loop.contains(entryInstruction) || instruction->isIntDivRem() ||
            !isa<GetElementPtrInst, SelectInst, CmpInst, CastInst, BinaryOperator>(instruction) ||
            !instruction->isSameOperationAs(entryInstruction))
        {
            return false;
        }

        for (unsigned index = 0; index < instruction->getNumOperands(); index++)
        {
            if (!sameAsOnEntry(instruction->getOperand(index), entryInstruction->getOperand(index), depth + 1))
            {
                return false;
            }
        }

        return true;
    }

    // No path from `block` comes back to the loop, or to a loop around it: the program stops there, or the
    // function is left - a throw that unwinds to the caller through the function's cleanups.
    bool leavesForGood(BasicBlock *block)
    {
        auto *outermost = &loop;
        while (outermost->getParentLoop())
        {
            outermost = outermost->getParentLoop();
        }

        SmallVector<BasicBlock *, 8> work{block};
        SmallPtrSet<BasicBlock *, 16> seen{block};
        while (!work.empty())
        {
            auto *next = work.pop_back_val();
            if (outermost->contains(next) || seen.size() > 64)
            {
                return false;
            }

            for (auto *successor : successors(next))
            {
                if (seen.insert(successor).second)
                {
                    work.push_back(successor);
                }
            }
        }

        return true;
    }

    // A stack slot whose address the loop cannot read anywhere: besides its lifetime markers it is used only in
    // blocks the loop never comes back from - the exception's slot of an inlined negative-index check, which
    // throws there. Its markers write nothing the loop reads.
    bool slotOfStop(Value *pointer)
    {
        auto *slot = dyn_cast<AllocaInst>(pointer->stripPointerCasts());
        if (!slot)
        {
            return false;
        }

        for (auto *user : slot->users())
        {
            auto *instruction = dyn_cast<Instruction>(user);
            if (!instruction)
            {
                return false;
            }

            if (instruction->isLifetimeStartOrEnd())
            {
                continue;
            }

            if (!leavesForGood(instruction->getParent()))
            {
                return false;
            }
        }

        return true;
    }

    bool writesRead(Instruction &instruction)
    {
        if (!instruction.mayWriteToMemory())
        {
            return false;
        }

        if (auto *marker = dyn_cast<IntrinsicInst>(&instruction);
            marker && marker->isLifetimeStartOrEnd() && slotOfStop(marker->getArgOperand(marker->arg_size() - 1)))
        {
            return false;
        }

        for (auto &read : reads)
        {
            if (isModSet(aa.getModRefInfo(&instruction, read)))
            {
                return true;
            }
        }

        return false;
    }

    // nothing on the in-range side writes what the tree reads, and the out-of-range side does: it grows the array
    bool readsKept()
    {
        // A tree with no loads reads len from a header phi the in-range side passes on as it came in (collect),
        // as GVN leaves the length the store's path reads again after a growth: the phi is what it was on entry
        // in every iteration in range.
        if (reads.empty())
        {
            return llvm::any_of(tree, [&](Instruction *instruction) {
                return isa<PHINode>(instruction) && instruction->getParent() == header;
            });
        }

        auto grows = false;
        for (auto *block : loop.blocks())
        {
            auto inRangeSide = !outOfRange.count(block);
            for (auto &instruction : *block)
            {
                if (!writesRead(instruction))
                {
                    continue;
                }

                if (inRangeSide)
                {
                    return false;
                }

                grows = true;
            }
        }

        return grows;
    }

    Value *expand(const SCEV *value, Type *type)
    {
        auto *insertBefore = preheader->getTerminator();
        SCEVExpander expander(se, "array.grow");
        if (!expander.isSafeToExpandAt(value, insertBefore))
        {
            return nullptr;
        }

        return expander.expandCodeFor(value, type, insertBefore);
    }

    // `value` as it is on entry: the loop's own computation, in the preheader, with each header phi's value from
    // the preheader. Each instruction of the tree runs in the loop's first iteration before anything can change
    // what it reads, so running it in the preheader reads the same.
    DenseMap<Value *, Value *> entryValues;

    Value *onEntry(Value *value)
    {
        IRBuilder<> builder(preheader->getTerminator());
        for (auto *instruction : tree)
        {
            if (entryValues.count(instruction))
            {
                continue;
            }

            if (auto *phi = dyn_cast<PHINode>(instruction))
            {
                entryValues[phi] = phi->getParent() == header ? phi->getIncomingValueForBlock(preheader)
                                                              : entryValueOf(sameAs.lookup(phi));
                continue;
            }

            auto *copy = instruction->clone();
            // what held where the loop ran it (nsw, inbounds, !nonnull, !range) need not hold for entry values
            copy->dropUBImplyingAttrsAndMetadata(
                // (but a load's type: it reads the array's header as the loop did, and a loop around this one asks
                // whether the element writes in range change it - versionNest)
                {LLVMContext::MD_tbaa});
            for (auto &operand : copy->operands())
            {
                operand.set(entryValueOf(operand.get()));
            }

            builder.Insert(copy, instruction->getName() + ".on.entry");
            entryValues[instruction] = copy;
        }

        return entryValueOf(value);
    }

    Value *entryValueOf(Value *value)
    {
        if (auto found = entryValues.find(value); found != entryValues.end())
        {
            return found->second;
        }

        return value;
    }

    bool apply(const Check &check, Value *inRange)
    {
        return applyTo(check, check.compare, inRange);
    }

    // `compare`: the check's condition, when it holds the branch goes to its in-range successor (inRangeIndex 0)
    // (others: with the rest of what runTogether established, each check's own inRange a part of this one)
    bool applyTo(const Check &check, Value *compare, Value *inRange, bool others = false)
    {
        // made in the preheader, which stays before both copies of the loop
        IRBuilder<> inPreheader(preheader->getTerminator());
        Value *notInRange = nullptr;
        auto inRangeIs = [&](bool when) -> Value * {
            if (when)
            {
                return inRange;
            }

            if (!notInRange)
            {
                notInRange = inPreheader.CreateNot(inRange, "array.not.in.range");
            }

            return notInRange;
        };

        // the check goes to its in-range successor, and each trap stays, whenever inRange holds
        IRBuilder<> atBranch(check.branch);
        check.branch->setCondition(check.inRangeIndex == 0 ? atBranch.CreateOr(inRangeIs(true), compare)
                                                           : atBranch.CreateAnd(inRangeIs(false), compare));
        if (others)
        {
            for (auto &each : drop_begin(established))
            {
                IRBuilder<> atOther(each.check.branch);
                each.check.branch->setCondition(each.check.inRangeIndex == 0
                                                    ? atOther.CreateOr(inRangeIs(true), each.check.compare)
                                                    : atOther.CreateAnd(inRangeIs(false), each.check.compare));
            }
        }
        for (auto [branch, trapIndex] : traps)
        {
            IRBuilder<> atTrap(branch);
            branch->setCondition(trapIndex == 0
                                     ? atTrap.CreateAnd(inRangeIs(false), branch->getCondition(), "array.trap")
                                     : atTrap.CreateOr(inRangeIs(true), branch->getCondition(), "array.trap"));
        }

        // The copy for when inRange does not hold: the loop as it was. The loop itself runs when it holds, with the
        // check always in range and no trap taken. Both read inRange's value - the check, the traps, a carried latch
        // - as a constant, and fold what that settles.
        formLCSSARecursively(loop, dt, &loopInfo, &se);
        auto *inRangePreheader =
            SplitBlock(preheader, preheader->getTerminator(), &dt, &loopInfo, nullptr, header->getName() + ".in.range.ph");
        ValueToValueMapTy map;
        auto *copy = ts::copyLoop(loop, preheader, inRangePreheader, ".grows", loopInfo, dt, map);
        IRBuilder<> atEntry(preheader->getTerminator());
        auto *entered = atEntry.CreateFreeze(inRange, "array.in.range.fr");
        ts::enterEither(preheader, entered, inRangePreheader, copy->getLoopPreheader(), dt);
        entryBranch = cast<CondBrInst>(preheader->getTerminator());

        // (after the copy was made: the copy's step may wrap)
        if (others)
        {
            for (auto &each : established)
            {
                if (each.roomStep)
                {
                    each.roomStep->setHasNoSignedWrap(true);
                }
            }
        }
        else if (roomStep)
        {
            roomStep->setHasNoSignedWrap(true);
        }
        entryInRange = inRange;

        SmallSetVector<Instruction *, 8> settled;
        auto settle = [&](Value *value, bool known, Loop &in) {
            if (!value)
            {
                return;
            }

            SmallVector<Use *, 8> uses;
            for (auto &use : value->uses())
            {
                if (auto *user = dyn_cast<Instruction>(use.getUser()); user && in.contains(user))
                {
                    uses.push_back(&use);
                }
            }

            for (auto *use : uses)
            {
                use->set(ConstantInt::getBool(value->getType(), known));
                settled.insert(cast<Instruction>(use->getUser()));
            }
        };
        settle(inRange, true, loop);
        settle(notInRange, false, loop);
        settle(inRange, false, *copy);
        settle(notInRange, true, *copy);
        if (others)
        {
            // what a latch reads of one check's inRange (carried): held in the loop for all of them; in the copy the
            // comparison as it was, which is right whatever the others let the loop do
            for (auto &each : established)
            {
                if (each.inRange != inRange)
                {
                    settle(each.inRange, true, loop);
                    settle(each.inRange, false, *copy);
                }
            }
        }

        const SimplifyQuery query(header->getDataLayout());
        for (auto *user : settled)
        {
            if (auto *simpler = simplifyInstruction(user, query))
            {
                user->replaceAllUsesWith(simpler);
                if (isInstructionTriviallyDead(user))
                {
                    user->eraseFromParent();
                }
            }
        }

        // The lifetime markers of a slot only the stopping paths use (slotOfStop) are writes to LICM and the
        // vectorizer, which then keep the array's loads in the copy for inRange. All of them go, wherever they
        // are - one left elsewhere (a copy of this loop that is not split) would leave the slot dead on this
        // loop's stopping path - and the slot lives for the whole function.
        SmallPtrSet<AllocaInst *, 2> slots;
        for (auto *block : loop.blocks())
        {
            for (auto &instruction : *block)
            {
                if (auto *marker = dyn_cast<IntrinsicInst>(&instruction);
                    marker && marker->isLifetimeStartOrEnd() && slotOfStop(marker->getArgOperand(marker->arg_size() - 1)))
                {
                    slots.insert(cast<AllocaInst>(marker->getArgOperand(marker->arg_size() - 1)->stripPointerCasts()));
                }
            }
        }

        for (auto *slot : slots)
        {
            SmallVector<Instruction *, 4> markers;
            for (auto *user : slot->users())
            {
                if (auto *marker = dyn_cast<Instruction>(user); marker && marker->isLifetimeStartOrEnd())
                {
                    markers.push_back(marker);
                }
            }

            for (auto *marker : markers)
            {
                marker->eraseFromParent();
            }
        }

        se.forgetTopmostLoop(&loop);
        return true;
    }
};

} // namespace

// Phis that are one value under two names (#2487): an array kept in a local variable that a growth may write
// (`.array_grow` is given its address) is read again after each place that may grow it, and the passes before
// this one leave two phis for it in a loop's header and two more where its ways meet, each pair fed by the other.
// No one of them is the other to a pass that compares operands, so a loop over the array reads the block through
// one name and stores through the other, and what the store may alias is not known. Found as value numbering
// finds them: phis of one block and type are taken to be the same, and a class is split while two of its phis
// get, from some block, values that are not the same nor of one class.
bool mergeCongruentPhis(Function &F)
{
    SmallVector<PHINode *, 32> phis;
    DenseMap<PHINode *, unsigned> classOf;
    unsigned classes = 0;
    {
        DenseMap<std::pair<BasicBlock *, Type *>, unsigned> initial;
        for (auto &block : F)
        {
            for (auto &phi : block.phis())
            {
                phis.push_back(&phi);
                classOf[&phi] = initial.try_emplace({&block, phi.getType()}, static_cast<unsigned>(initial.size())).first->second;
            }
        }

        classes = static_cast<unsigned>(initial.size());
    }

    if (classes == phis.size())
    {
        return false;
    }

    // what a phi gets from each block before its own, a phi named by its class
    auto signatureOf = [&](PHINode *phi) {
        SmallVector<std::pair<BasicBlock *, uintptr_t>, 4> signature;
        for (unsigned index = 0; index < phi->getNumIncomingValues(); index++)
        {
            auto *value = phi->getIncomingValue(index);
            auto *incomingPhi = dyn_cast<PHINode>(value);
            signature.push_back({phi->getIncomingBlock(index),
                                 incomingPhi ? (static_cast<uintptr_t>(classOf[incomingPhi]) << 1) | 1
                                             : reinterpret_cast<uintptr_t>(value)});
        }

        llvm::sort(signature);
        return signature;
    };

    for (auto changed = true; changed;)
    {
        changed = false;
        std::map<std::pair<unsigned, SmallVector<std::pair<BasicBlock *, uintptr_t>, 4>>, unsigned> split;
        DenseMap<PHINode *, unsigned> next;
        for (auto *phi : phis)
        {
            next[phi] = split.try_emplace({classOf[phi], signatureOf(phi)}, static_cast<unsigned>(split.size())).first->second;
        }

        changed = split.size() != classes;
        classes = static_cast<unsigned>(split.size());
        classOf = std::move(next);
    }

    DenseMap<unsigned, PHINode *> first;
    auto merged = false;
    for (auto *phi : phis)
    {
        auto [found, isFirst] = first.try_emplace(classOf[phi], phi);
        if (!isFirst)
        {
            phi->replaceAllUsesWith(found->second);
            phi->eraseFromParent();
            merged = true;
        }
    }

    return merged;
}

PreservedAnalyses ts::ArrayGrowVersioningPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto merged = mergeCongruentPhis(F);
    if (merged)
    {
        // (no block changed)
        auto kept = PreservedAnalyses::none();
        kept.preserveSet<CFGAnalyses>();
        FAM.invalidate(F, kept);
    }

    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);
    auto &aa = FAM.getResult<AAManager>(F);
    auto &ac = FAM.getResult<AssumptionAnalysis>(F);

    // the loops there are now: the copies made below are not looked at again
    SmallVector<Loop *, 8> innermost;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        if (loop->isInnermost())
        {
            innermost.push_back(loop);
        }
    }

    auto changed = false;
    for (auto *loop : innermost)
    {
        // the function passes before this one may have folded a loop's preheader into the block before it - a
        // loop entered from both copies of the one before it, say (TSLANG_ISSUES 273)
        changed |= simplifyLoop(loop, &dt, &loopInfo, &se, &ac, nullptr, /*PreserveLCSSA=*/false);
        LoopGrowChecks checks(*loop, loopInfo, dt, se, aa);
        if (!checks.run())
        {
            continue;
        }

        changed = true;

        // the loops around it, while what chose between it and its copy is the same in each of their iterations
        // that stays in range (#1845)
        auto *entry = checks.entryBranch;
        auto *inRange = checks.entryInRange;
        for (auto *outer = loop->getParentLoop(); outer && entry; outer = outer->getParentLoop())
        {
            simplifyLoop(outer, &dt, &loopInfo, &se, &ac, nullptr, /*PreserveLCSSA=*/false);
            LoopGrowChecks nest(*outer, loopInfo, dt, se, aa);
            if (!nest.versionNest(entry, inRange))
            {
                break;
            }

            entry = nest.entryBranch;
            inRange = nest.entryInRange;
        }
    }

    return changed || merged ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
