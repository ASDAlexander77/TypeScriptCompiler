#include "TypeScript/Pass/ScaledIndexWindowPass.h"

#include "LoopCopy.h"

#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"

using namespace llvm;

namespace
{

// the longest loop copied, and the largest step of an index
const unsigned MaxInstructions = 96;
const int64_t MaxStep = 64;

// A test of an index in the loop: `index < 0` (lower) or `index < count` (upper), with what the test is when the
// index is inside the window.
struct WindowTest
{
    ICmpInst *test;
    const SCEVAddRecExpr *index;
    // null for the test against 0
    Value *count;
    bool whenInside;
};

struct Scaled
{
    Loop *loop;
    SmallVector<WindowTest, 4> tests;
};

// `test` as a window test of an s32 index that steps by a constant in `loop`
bool asWindowTest(ICmpInst *test, Loop &loop, ScalarEvolution &se, WindowTest &found)
{
    auto *left = test->getOperand(0);
    auto *right = test->getOperand(1);
    auto predicate = test->getPredicate();
    if (!left->getType()->isIntegerTy(32) || !test->isSigned())
    {
        return false;
    }

    auto stepped = [&](Value *value) -> const SCEVAddRecExpr * {
        auto *recurrence = loop.isLoopInvariant(value) ? nullptr : dyn_cast<SCEVAddRecExpr>(se.getSCEV(value));
        auto *step = recurrence && recurrence->getLoop() == &loop && recurrence->isAffine()
                         ? dyn_cast<SCEVConstant>(recurrence->getStepRecurrence(se))
                         : nullptr;
        return step && step->getAPInt().sge(1) && step->getAPInt().sle(MaxStep) ? recurrence : nullptr;
    };

    auto *index = stepped(left);
    if (!index)
    {
        index = stepped(right);
        std::swap(left, right);
        predicate = ICmpInst::getSwappedPredicate(predicate);
    }

    if (!index || !loop.isLoopInvariant(right))
    {
        return false;
    }

    found.test = test;
    found.index = index;
    auto *constant = dyn_cast<ConstantInt>(right);
    // index < 0, index <= -1: outside; index > -1, index >= 0: inside
    if (constant && ((constant->isZero() && (predicate == CmpInst::ICMP_SLT || predicate == CmpInst::ICMP_SGE)) ||
                     (constant->isMinusOne() && (predicate == CmpInst::ICMP_SLE || predicate == CmpInst::ICMP_SGT))))
    {
        found.count = nullptr;
        found.whenInside = predicate == CmpInst::ICMP_SGE || predicate == CmpInst::ICMP_SGT;
        return true;
    }

    // index < count: inside; index >= count: outside
    if (!constant && (predicate == CmpInst::ICMP_SLT || predicate == CmpInst::ICMP_SGE))
    {
        found.count = right;
        found.whenInside = predicate == CmpInst::ICMP_SLT;
        return true;
    }

    return false;
}

bool findScaled(Loop &loop, ScalarEvolution &se, Scaled &found)
{
    if (!loop.isInnermost() || !loop.getLoopPredecessor() || isa<SCEVCouldNotCompute>(se.getBackedgeTakenCount(&loop)) ||
        !ts::safeToCopy(loop))
    {
        return false;
    }

    unsigned size = 0;
    auto wide = false;
    for (auto *block : loop.blocks())
    {
        size += block->size();
        for (auto &instruction : *block)
        {
            WindowTest test;
            auto *compare = dyn_cast<ICmpInst>(&instruction);
            // (a test the loop leaves by is false in its last round: with it the copy would never be run)
            auto leaves = compare && any_of(compare->users(), [&](User *user) {
                auto *terminator = dyn_cast<Instruction>(user);
                return terminator && terminator->isTerminator() && loop.isLoopExiting(terminator->getParent());
            });
            if (compare && !leaves && asWindowTest(compare, loop, se, test))
            {
                found.tests.push_back(test);
                // (a step of one is IRCE's; such a test goes with the others once the loop is copied anyway)
                wide |= !cast<SCEVConstant>(test.index->getStepRecurrence(se))->getAPInt().isOne();
            }
        }
    }

    found.loop = &loop;
    return wide && size <= MaxInstructions;
}

void version(Scaled &found, Function &function, LoopInfo &loopInfo, DominatorTree &dt, ScalarEvolution &se, AssumptionCache &ac)
{
    auto &loop = *found.loop;
    simplifyLoop(&loop, &dt, &loopInfo, &se, &ac, nullptr, /*PreserveLCSSA=*/false);
    if (!loop.isLoopSimplifyForm())
    {
        return;
    }

    formLCSSARecursively(loop, dt, &loopInfo, &se);

    // what the loop's count and each index's start are, before the loop
    const SCEV *count = se.getBackedgeTakenCount(&loop);
    SCEVExpander expander(se, "scaled.index");
    auto *check = loop.getLoopPreheader();
    if (isa<SCEVCouldNotCompute>(count) || count->getType()->getScalarSizeInBits() > 64 ||
        !expander.isSafeToExpandAt(count, check->getTerminator()))
    {
        return;
    }

    for (auto &test : found.tests)
    {
        if (!expander.isSafeToExpandAt(test.index->getStart(), check->getTerminator()))
        {
            return;
        }
    }

    auto *preheader = SplitBlock(check, check->getTerminator(), &dt, &loopInfo, nullptr, loop.getHeader()->getName() + ".scaled.ph");

    // In 64 bits: the loop goes round no more than 2^31 times, and each index starts at 0 or more and ends, after
    // the last round, below its count (below 2^31 for a test against 0 alone). Then no index wraps as an s32 on
    // the way, and each is inside its window at every round.
    IRBuilder<> atCheck(check->getTerminator());
    auto *wideType = atCheck.getInt64Ty();
    auto *rounds = atCheck.CreateZExt(expander.expandCodeFor(count, count->getType(), check->getTerminator()), wideType);
    Value *inside = atCheck.CreateICmpULE(rounds, ConstantInt::get(wideType, static_cast<int64_t>(INT32_MAX)));
    for (auto &test : found.tests)
    {
        const SCEV *start = test.index->getStart();
        auto *first = atCheck.CreateSExt(expander.expandCodeFor(start, start->getType(), check->getTerminator()), wideType);
        auto step = cast<SCEVConstant>(test.index->getStepRecurrence(se))->getAPInt().getSExtValue();
        auto *last = atCheck.CreateAdd(first, atCheck.CreateMul(rounds, ConstantInt::get(wideType, step)));
        auto *limit = test.count ? atCheck.CreateSExt(test.count, wideType)
                                 : ConstantInt::get(wideType, static_cast<int64_t>(INT32_MAX) + 1);
        inside = atCheck.CreateAnd(inside, atCheck.CreateICmpSGE(first, ConstantInt::get(wideType, 0)));
        inside = atCheck.CreateAnd(inside, atCheck.CreateICmpSLT(last, limit));
    }

    inside->setName("scaled.index.inside");

    // the loop as it was, for any other count
    ValueToValueMapTy map;
    auto *original = ts::copyLoop(loop, check, preheader, ".tested", loopInfo, dt, map);
    ts::enterEither(check, inside, preheader, original->getLoopPreheader(), dt);

    for (auto &test : found.tests)
    {
        test.test->replaceAllUsesWith(ConstantInt::getBool(test.test->getContext(), test.whenInside));
        test.test->eraseFromParent();
    }

    // (a name the loop is known by in the IR, for the tests)
    loop.getHeader()->setName("scaled.index.loop");
    ts::foldKnownBranches(loop, loopInfo);
    dt.recalculate(function);
    se.forgetLoop(&loop);
}

} // namespace

PreservedAnalyses ts::ScaledIndexWindowPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);
    SmallVector<Scaled, 4> all;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        Scaled found;
        if (findScaled(*loop, se, found))
        {
            all.push_back(std::move(found));
        }
    }

    if (all.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &ac = FAM.getResult<AssumptionAnalysis>(F);
    for (auto &found : all)
    {
        version(found, F, loopInfo, dt, se, ac);
    }

    return PreservedAnalyses::none();
}
