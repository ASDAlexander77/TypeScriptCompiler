#include "TypeScript/Pass/CountersMeetPass.h"

#include "LoopCopy.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/SimplifyIndVar.h"

#include <optional>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// The latch goes round on `up + 1 < down - 1`: up an s32, down an s32 or an s64 (then up + 1 is widened).
struct Counters
{
    Loop *loop;
    CondBrInst *latchBranch;
    PHINode *up;
    BinaryOperator *upNext;
    PHINode *down;
    BinaryOperator *downNext;
};

// `phi` of the header comes round as itself and `step`
BinaryOperator *nextOf(Value *value, int step, Loop &loop, PHINode *&phi)
{
    auto *next = dyn_cast<BinaryOperator>(value);
    if (!next || next->getOpcode() != Instruction::Add || !loop.contains(next))
    {
        return nullptr;
    }

    auto *by = dyn_cast<ConstantInt>(next->getOperand(1));
    phi = dyn_cast<PHINode>(next->getOperand(0));
    if (!by || by->getSExtValue() != step || !phi || phi->getParent() != loop.getHeader() || phi->getNumIncomingValues() != 2 ||
        phi->getIncomingValueForBlock(loop.getLoopLatch()) != next)
    {
        return nullptr;
    }

    return next;
}

std::optional<Counters> findCounters(Loop &loop)
{
    auto *latch = loop.getLoopLatch();
    auto *branch = latch ? dyn_cast<CondBrInst>(latch->getTerminator()) : nullptr;
    auto *test = branch ? dyn_cast<ICmpInst>(branch->getCondition()) : nullptr;
    if (!test || !loop.isInnermost() || !loop.isSafeToClone())
    {
        return std::nullopt;
    }

    // the test that goes round, as `left < right`
    auto predicate = branch->getSuccessor(0) == loop.getHeader() ? test->getPredicate() : test->getInversePredicate();
    auto *left = test->getOperand(0);
    auto *right = test->getOperand(1);
    if (predicate == CmpInst::ICMP_SGT)
    {
        std::swap(left, right);
        predicate = CmpInst::ICMP_SLT;
    }

    if (predicate != CmpInst::ICMP_SLT)
    {
        return std::nullopt;
    }

    auto bits = right->getType()->getIntegerBitWidth();
    if (bits == 64)
    {
        if (!match(left, m_SExt(m_Value(left))))
        {
            return std::nullopt;
        }
    }
    else if (bits != 32)
    {
        return std::nullopt;
    }

    Counters found{&loop, branch, nullptr, nullptr, nullptr, nullptr};
    found.upNext = left->getType()->isIntegerTy(32) ? nextOf(left, 1, loop, found.up) : nullptr;
    found.downNext = nextOf(right, -1, loop, found.down);
    if (!found.upNext || !found.downNext)
    {
        return std::nullopt;
    }

    // as SimpleLoopUnswitch asks before it copies a loop
    for (auto *block : loop.blocks())
    {
        if (block->isEHPad())
        {
            return std::nullopt;
        }

        for (auto &instruction : *block)
        {
            if (instruction.getType()->isTokenTy() && instruction.isUsedOutsideOfBlock(block))
            {
                return std::nullopt;
            }

            if (auto *call = dyn_cast<CallBase>(&instruction); call && call->isConvergent())
            {
                return std::nullopt;
            }
        }
    }

    SmallVector<BasicBlock *, 4> exits;
    loop.getUniqueExitBlocks(exits);
    if (any_of(exits, [](BasicBlock *exit) { return exit->isEHPad(); }))
    {
        return std::nullopt;
    }

    return found;
}

bool version(const Counters &found, Function &function, LoopInfo &loopInfo, DominatorTree &dt, ScalarEvolution &se,
             AssumptionCache &ac, const TargetTransformInfo &tti)
{
    auto &loop = *found.loop;
    auto wide = found.down->getType()->isIntegerTy(64);
    auto *intType = found.up->getType();

    // a counter as the loop's tests read it: itself, or the s64 one cut to an s32
    auto isCounter = [&](Value *value) {
        return value == found.up || (wide ? match(value, m_Trunc(m_Specific(found.down))) && value->getType() == intType
                                          : value == found.down);
    };

    // The tests the copy knows the answer of: a counter below a bound the loop does not change, and - with the one
    // that goes up started at no less than 0 - a counter below 0, or at the lowest s32 (the trap of its step).
    auto *upStart = dyn_cast<ConstantInt>(found.up->getIncomingValue(found.up->getIncomingBlock(0) == loop.getLoopLatch() ? 1 : 0));
    auto fromZero = upStart && !upStart->isNegative();
    SmallVector<std::pair<ICmpInst *, bool>, 8> known;
    SmallSetVector<Value *, 2> bounds;
    for (auto *block : loop.blocks())
    {
        for (auto &instruction : *block)
        {
            auto *test = dyn_cast<ICmpInst>(&instruction);
            if (!test || test == found.latchBranch->getCondition() || !test->getOperand(0)->getType()->isIntegerTy(32))
            {
                continue;
            }

            auto predicate = test->getPredicate();
            auto *left = test->getOperand(0);
            auto *right = test->getOperand(1);
            if (fromZero && left == found.up && predicate == CmpInst::ICMP_EQ && match(right, m_SignMask()))
            {
                known.push_back({test, false});
                continue;
            }

            if (!isCounter(left))
            {
                std::swap(left, right);
                predicate = CmpInst::getSwappedPredicate(predicate);
            }

            // `counter < bound` and `counter >= bound`, as written or with the bound less by one
            auto holds = predicate == CmpInst::ICMP_SLT || predicate == CmpInst::ICMP_SLE;
            if (!isCounter(left) || (!holds && predicate != CmpInst::ICMP_SGE && predicate != CmpInst::ICMP_SGT))
            {
                continue;
            }

            auto strict = predicate == CmpInst::ICMP_SLT || predicate == CmpInst::ICMP_SGE;
            if (auto *constant = dyn_cast<ConstantInt>(right))
            {
                // below 0 (`< 0`, `<= -1`) never; (`>= 0`, `> -1`) always
                if (fromZero && (strict ? constant->isZero() : constant->isMinusOne()))
                {
                    known.push_back({test, !holds});
                }

                continue;
            }

            if (strict && loop.isLoopInvariant(right))
            {
                bounds.insert(right);
                known.push_back({test, holds});
            }
        }
    }

    if (!wide && bounds.empty())
    {
        return false;
    }

    // the function passes before this one may have folded the loop's preheader into the block before it
    simplifyLoop(&loop, &dt, &loopInfo, &se, &ac, nullptr, /*PreserveLCSSA=*/false);
    if (!loop.isLoopSimplifyForm())
    {
        return true;
    }

    formLCSSARecursively(loop, dt, &loopInfo, &se);

    auto *check = loop.getLoopPreheader();
    auto *preheader = SplitBlock(check, check->getTerminator(), &dt, &loopInfo, nullptr, loop.getHeader()->getName() + ".meet.ph");
    auto *latch = loop.getLoopLatch();
    auto *upFrom = found.up->getIncomingValueForBlock(preheader);
    auto *downFrom = found.down->getIncomingValueForBlock(preheader);

    // entered below the one that goes down, which is an s32 below every bound
    IRBuilder<> atCheck(check->getTerminator());
    auto *meets = atCheck.CreateICmpSLT(wide ? atCheck.CreateSExt(upFrom, downFrom->getType()) : upFrom, downFrom, "counters.meet");
    auto *downFromInt = downFrom;
    if (wide)
    {
        meets = atCheck.CreateAnd(meets, atCheck.CreateICmpSLE(downFrom, ConstantInt::get(downFrom->getType(), INT32_MAX)));
        downFromInt = atCheck.CreateTrunc(downFrom, intType, "counter.down.from");
    }

    for (auto *bound : bounds)
    {
        meets = atCheck.CreateAnd(meets, atCheck.CreateICmpSLT(downFromInt, bound));
    }

    // the loop as it was, for every other start
    ValueToValueMapTy map;
    auto *original = ts::copyLoop(loop, check, preheader, ".apart", loopInfo, dt, map);
    ts::enterEither(check, meets, preheader, original->getLoopPreheader(), dt);

    // The copy: up < down from the first iteration to the last, and down no more than where it started - an s32. So
    // down is one, and neither step wraps.
    auto *downNext = found.downNext;
    if (wide)
    {
        auto *header = loop.getHeader();
        auto *down = PHINode::Create(intType, 2, "counter.down", header->begin());
        auto *next = BinaryOperator::CreateAdd(down, ConstantInt::getAllOnesValue(intType), "counter.down.next", found.downNext->getIterator());
        down->addIncoming(downFromInt, preheader);
        down->addIncoming(next, latch);

        auto widen = [&](Instruction *counter, Instruction *narrow, BasicBlock::iterator at) {
            Value *widened = nullptr;
            for (auto &use : make_early_inc_range(counter->uses()))
            {
                auto *user = cast<Instruction>(use.getUser());
                if (isa<TruncInst>(user) && user->getType() == intType)
                {
                    user->replaceAllUsesWith(narrow);
                    user->eraseFromParent();
                    continue;
                }

                if (!widened)
                {
                    widened = new SExtInst(narrow, counter->getType(), narrow->getName() + ".wide", at);
                }

                // `(counter << 32) >> (32 - k)`, the s32 of it times 2^k - an element's offset: of the s32 one, which
                // steps without wrapping, so that the offset is a counter of its own
                if (match(user, m_Shl(m_Specific(counter), m_SpecificInt(32))))
                {
                    for (auto &shifted : make_early_inc_range(user->uses()))
                    {
                        auto *offset = cast<Instruction>(shifted.getUser());
                        const APInt *by;
                        if (match(offset, m_AShr(m_Specific(user), m_APInt(by))) && by->ule(32))
                        {
                            auto *scaled = BinaryOperator::CreateNSWShl(widened, ConstantInt::get(counter->getType(), 32 - by->getZExtValue()),
                                                                        "", offset->getIterator());
                            scaled->takeName(offset);
                            offset->replaceAllUsesWith(scaled);
                            offset->eraseFromParent();
                        }
                    }
                }

                use.set(widened);
            }
        };

        // (the latch's test first: it reads the s32 ones)
        IRBuilder<> atLatch(found.latchBranch);
        auto *old = cast<Instruction>(found.latchBranch->getCondition());
        found.latchBranch->setCondition(atLatch.CreateICmpSLT(found.upNext, next, "counters.round"));
        if (found.latchBranch->getSuccessor(0) != header)
        {
            found.latchBranch->swapSuccessors();
        }

        RecursivelyDeleteTriviallyDeadInstructions(old);
        found.downNext->replaceUsesOfWith(found.down, PoisonValue::get(found.down->getType()));
        widen(found.down, down, header->getFirstInsertionPt());
        widen(found.downNext, next, std::next(next->getIterator()));
        found.down->eraseFromParent();
        found.downNext->eraseFromParent();
        downNext = next;
    }

    found.upNext->setHasNoSignedWrap(true);
    downNext->setHasNoSignedWrap(true);

    for (auto &[test, holds] : known)
    {
        test->replaceAllUsesWith(ConstantInt::getBool(test->getType(), holds));
        test->eraseFromParent();
    }

    dt.recalculate(function);
    se.forgetLoop(&loop);

    SmallVector<WeakTrackingVH, 8> dead;
    simplifyLoopIVs(&loop, &se, &dt, &loopInfo, &tti, dead);
    RecursivelyDeleteTriviallyDeadInstructionsPermissive(dead);
    ts::foldKnownBranches(loop, loopInfo);
    dt.recalculate(function);
    se.forgetLoop(&loop);
    return true;
}

} // namespace

PreservedAnalyses ts::CountersMeetPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    SmallVector<Counters, 4> all;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        if (auto found = findCounters(*loop))
        {
            all.push_back(*found);
        }
    }

    if (all.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);
    auto &ac = FAM.getResult<AssumptionAnalysis>(F);
    auto &tti = FAM.getResult<TargetIRAnalysis>(F);
    auto changed = false;
    for (auto &found : all)
    {
        changed |= version(found, F, loopInfo, dt, se, ac, tti);
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
