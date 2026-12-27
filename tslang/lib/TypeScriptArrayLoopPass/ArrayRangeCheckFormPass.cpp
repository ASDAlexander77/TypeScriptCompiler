#include "TypeScript/Pass/ArrayRangeCheckFormPass.h"

#include "LoopCopy.h"

#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/PatternMatch.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// what LoopConstrainer, IRCE's loop splitting, puts on the latch of a loop it made (its ClonedLoopTag)
const char *SplitLoopTag = "loop_constrainer.loop.clone";

// a comparison of an induction of `loop` with a value the loop does not change
bool comparesInduction(ICmpInst *compare, Loop &loop, ScalarEvolution &se)
{
    for (unsigned side = 0; side < 2; side++)
    {
        auto *rec = dyn_cast<SCEVAddRecExpr>(se.getSCEV(compare->getOperand(side)));
        if (rec && rec->getLoop() == &loop && loop.isLoopInvariant(compare->getOperand(1 - side)))
        {
            return true;
        }
    }

    return false;
}

// Whether the body of `br (index > count), skip, body` reaches memory through `index - 1` computed with no signed
// wrap, before anything that may not go on: then `index` is not the lowest integer wherever the body runs (that
// would be undefined), and it is not where the skip is taken either (the lowest is above no count).
bool bodyReadsOneBelow(Value *index, CondBrInst *branch)
{
    auto *body = branch->getSuccessor(1);
    if (body->getSinglePredecessor() != branch->getParent())
    {
        return false;
    }

    SmallPtrSet<const Value *, 8> fromBelow;
    for (auto *user : index->users())
    {
        auto *below = dyn_cast<BinaryOperator>(user);
        if (below && below->hasNoSignedWrap() && match(below, m_Add(m_Specific(index), m_AllOnes())))
        {
            fromBelow.insert(below);
        }
    }

    if (fromBelow.empty())
    {
        return false;
    }

    // what is computed of it in the body: sums, widenings, addresses; an address so made that is read or written
    for (auto &instruction : *body)
    {
        if (auto *load = dyn_cast<LoadInst>(&instruction); load && fromBelow.count(load->getPointerOperand()))
        {
            return true;
        }

        if (auto *store = dyn_cast<StoreInst>(&instruction); store && fromBelow.count(store->getPointerOperand()))
        {
            return true;
        }

        if (!isGuaranteedToTransferExecutionToSuccessor(&instruction))
        {
            return false;
        }

        // (each of these is poison when an operand is)
        if ((isa<BinaryOperator>(instruction) || isa<CastInst>(instruction) || isa<GetElementPtrInst>(instruction)) &&
            any_of(instruction.operands(), [&](const Use &operand) { return fromBelow.count(operand.get()) != 0; }))
        {
            fromBelow.insert(&instruction);
        }
    }

    return false;
}

// `br (index > count), skip, body` - what InstCombine makes of `index - 1 < count`, the test of `a[i - 1]` - as
// `br (index - 1 < count), body, skip`; `index >= count` as `index < count`. IRCE reads the test under which a
// loop goes on into its body from the branch's first successor, and of the tests "above" only one against -1.
// The index is the loop's induction on either side; `index - 1` is written only where it cannot wrap.
bool rewriteAbove(CondBrInst *branch, Loop &loop, ScalarEvolution &se)
{
    auto *compare = dyn_cast<ICmpInst>(branch->getCondition());
    if (!compare || !compare->hasOneUse() || !loop.contains(branch->getSuccessor(0)) ||
        !compare->getOperand(0)->getType()->isIntegerTy())
    {
        return false;
    }

    auto *index = compare->getOperand(0);
    auto *count = compare->getOperand(1);
    auto predicate = compare->getPredicate();
    if (loop.isLoopInvariant(index))
    {
        std::swap(index, count);
        predicate = compare->getSwappedPredicate();
    }

    auto *rec = dyn_cast<SCEVAddRecExpr>(se.getSCEV(index));
    if (!rec || rec->getLoop() != &loop || !rec->isAffine() || !loop.isLoopInvariant(count))
    {
        return false;
    }

    IRBuilder<> atBranch(branch);
    Value *inRange = nullptr;
    switch (predicate)
    {
    case ICmpInst::ICMP_SGE:
    case ICmpInst::ICMP_UGE:
        inRange = atBranch.CreateICmp(ICmpInst::getInversePredicate(predicate), index, count, "range.in");
        break;
    case ICmpInst::ICMP_SGT:
        // (a counter that goes down has no lowest value by its range: the loop's entry and its latch may say it,
        // or the body does - it reads the element at `index - 1`, computed with no wrap)
        if (se.getSignedRangeMin(rec).isMinSignedValue() &&
            !se.isKnownOnEveryIteration(ICmpInst::ICMP_SGT, rec,
                                        se.getConstant(APInt::getSignedMinValue(se.getTypeSizeInBits(rec->getType())))) &&
            !bodyReadsOneBelow(index, branch))
        {
            return false;
        }

        inRange = atBranch.CreateICmpSLT(atBranch.CreateNSWAdd(index, Constant::getAllOnesValue(index->getType())),
                                         count, "range.in");
        break;
    case ICmpInst::ICMP_UGT:
        if (se.getUnsignedRangeMin(rec).isZero())
        {
            return false;
        }

        inRange = atBranch.CreateICmpULT(atBranch.CreateAdd(index, Constant::getAllOnesValue(index->getType())),
                                         count, "range.in");
        break;
    default:
        return false;
    }

    branch->setCondition(inRange);
    branch->swapSuccessors();
    compare->eraseFromParent();
    return true;
}

// The latch of a loop that counts down, `for (i = n - 1; i >= 0; i--)`: InstCombine writes its test on the counter
// before the step, `i > 0`, where IRCE takes the counter's start from what the test reads and then wants the
// loop's entry to say `n > 0` - the entry says `n - 1 > -1`, which is not the same once `n - 1` wraps. On the
// stepped counter, `i - 1 > -1`, the start IRCE works out is `n - 1` itself and the entry says what it asks.
// Only where the step does not wrap (nsw) and the constant has one below it.
bool rewriteLatchDown(CondBrInst *branch, Loop &loop)
{
    auto *compare = dyn_cast<ICmpInst>(branch->getCondition());
    Value *counter = nullptr;
    const APInt *limit = nullptr;
    if (!compare || !compare->hasOneUse() || !match(compare, m_ICmp(m_Value(counter), m_APInt(limit))) ||
        compare->getPredicate() != ICmpInst::ICMP_SGT || limit->isMinSignedValue() ||
        !loop.contains(branch->getSuccessor(0)) || loop.contains(branch->getSuccessor(1)))
    {
        return false;
    }

    auto *phi = dyn_cast<PHINode>(counter);
    if (!phi || phi->getParent() != loop.getHeader())
    {
        return false;
    }

    auto *stepped = dyn_cast<BinaryOperator>(phi->getIncomingValueForBlock(branch->getParent()));
    if (!stepped || !stepped->hasNoSignedWrap() || !match(stepped, m_Add(m_Specific(phi), m_AllOnes())))
    {
        return false;
    }

    IRBuilder<> atBranch(branch);
    branch->setCondition(atBranch.CreateICmpSGT(stepped, ConstantInt::get(stepped->getType(), *limit - 1), "latch.stepped"));
    compare->eraseFromParent();
    return true;
}

bool rewrite(CondBrInst *branch, Loop &loop, ScalarEvolution &se)
{
    // the body - where both tests fail - is the second successor, in the loop
    if (!loop.contains(branch->getSuccessor(1)))
    {
        return false;
    }

    Value *first;
    Value *second;
    auto *condition = branch->getCondition();
    auto logical = match(condition, m_LogicalOr(m_Value(first), m_Value(second)));
    if (!logical)
    {
        return false;
    }

    // a test already known to fail - `index < 0` for an index from 0 with no wrap - leaves the other one alone:
    // `false || b` is b, and `a || false` is a
    IRBuilder<> atBranch(branch);
    auto inverted = [&](ICmpInst *compare) {
        return atBranch.CreateICmp(compare->getInversePredicate(), compare->getOperand(0), compare->getOperand(1),
                                   "range.in");
    };
    Value *inRange = nullptr;
    if (match(first, m_ZeroInt()) || match(second, m_ZeroInt()))
    {
        auto *only = dyn_cast<ICmpInst>(match(first, m_ZeroInt()) ? second : first);
        if (!only || !comparesInduction(only, loop, se))
        {
            return false;
        }

        inRange = inverted(only);
    }
    else
    {
        auto *a = dyn_cast<ICmpInst>(first);
        auto *b = dyn_cast<ICmpInst>(second);
        if (!a || !b || (!comparesInduction(a, loop, se) && !comparesInduction(b, loop, se)))
        {
            return false;
        }

        // `a || b` as a select ignores b when a holds (b may be poison then): `!a && !b`, as a select, ignores b
        // when !a fails - the same
        auto *notA = inverted(a);
        auto *notB = inverted(b);
        inRange = isa<SelectInst>(condition) ? atBranch.CreateLogicalAnd(notA, notB, "range.in")
                                             : atBranch.CreateAnd(notA, notB, "range.in");
    }

    branch->setCondition(inRange);
    branch->swapSuccessors();
    if (condition->use_empty())
    {
        cast<Instruction>(condition)->eraseFromParent();
    }

    return true;
}

} // namespace

PreservedAnalyses ts::ArrayRangeCheckFormPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);

    auto changed = false;
    for (auto *loop : loopInfo.getLoopsInPreorder())
    {
        // A loop with an exception pad in it - a `try` with its `catch` in the body - is not one to copy. IRCE, which
        // runs next, does not ask: where it found a check to take out of such a loop its copy of the pads was no
        // valid code ("A single unwind edge may only enter one EH pad"). It leaves alone a loop that says it is
        // one of its own copies, so such a loop says so.
        if (auto *latch = loop->getLoopLatch();
            latch && !latch->getTerminator()->getMetadata(SplitLoopTag) && !ts::safeToCopy(*loop))
        {
            latch->getTerminator()->setMetadata(SplitLoopTag, MDNode::get(F.getContext(), {}));
        }

        if (!loop->isInnermost())
        {
            continue;
        }

        for (auto *block : loop->blocks())
        {
            if (auto *branch = dyn_cast<CondBrInst>(block->getTerminator()); branch && block != loop->getLoopLatch())
            {
                changed |= rewrite(branch, *loop, se) || rewriteAbove(branch, *loop, se);
            }
            else if (branch)
            {
                changed |= rewriteLatchDown(branch, *loop);
            }
        }

        if (changed)
        {
            se.forgetLoop(loop);
        }
    }

    if (!changed)
    {
        return PreservedAnalyses::all();
    }

    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
}
