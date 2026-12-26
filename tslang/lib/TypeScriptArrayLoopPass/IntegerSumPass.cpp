#include "TypeScript/Pass/IntegerSumPass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <optional>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// the whole numbers a double holds exactly, every one of them: 2^53 either way
const int64_t Exact = int64_t(1) << 53;

// A `number` that is a whole number, and between which two: where it is made of integers - a constant, an integer
// made a double, a sum, difference or product of such, one of two of them, a value that comes round a loop as one
// of them. Its arithmetic is exact while it stays inside 2^53, so the same arithmetic on 64-bit integers gives the
// same number.
struct Bounds
{
    int64_t low;
    int64_t high;
};

class WholeNumbers
{
  public:
    WholeNumbers(Function &function, FunctionAnalysisManager &fam, AssumptionCache &ac, DominatorTree &dt)
        : function(function), fam(fam), ac(ac), dt(dt)
    {
    }

    // A count (#2495): `let c: number = 0; ... c++`, `sum += a.length`. A `number` that comes round its loops as
    // itself, or itself and a whole number more or less, has no bound in its own test, but one in how many times
    // its sums can run: the passes of the loops they are in, where those are known. Its values, when it is one:
    // what comes round (`members`) is then known as whole numbers between the bounds.
    // (The same for a value that comes round with no sum: the most of several, the last one.)
    bool isCount(PHINode *root)
    {
        auto &loops = fam.getResult<LoopAnalysis>(function);
        if (!root->getType()->isDoubleTy() || !loops.isLoopHeader(root->getParent()) || known.count(root) ||
            !counting.insert(root).second)
        {
            return false;
        }

        SmallVector<Instruction *, 16> members;
        auto counted = count(root, loops, members);
        counting.erase(root);
        if (!counted)
        {
            return false;
        }

        for (auto *member : members)
        {
            known[member] = counted;
        }

        counts.push_back(std::move(members));
        return true;
    }

    // the counts found, each with the values it comes round as
    SmallVector<SmallVector<Instruction *, 16>, 4> counts;

    std::optional<Bounds> boundsOf(Value *number, unsigned depth = 0)
    {
        if (auto found = known.find(number); found != known.end())
        {
            return found->second;
        }

        // (a value that comes round a loop to itself has no bounds of its own: a count that goes up by one)
        if (depth > 12 || ++asked > 4096 || !number->getType()->isDoubleTy() || !inProgress.insert(number).second)
        {
            return std::nullopt;
        }

        auto bounds = compute(number, depth);
        inProgress.erase(number);
        // (what failed on the way round a value in progress may hold when asked from elsewhere: only what holds is kept)
        if (bounds)
        {
            known[number] = bounds;
        }

        return bounds;
    }

    // the same number as a 64-bit integer, made where the double is
    Value *integerOf(Value *number)
    {
        if (auto found = integers.find(number); found != integers.end())
        {
            return found->second;
        }

        auto *int64 = Type::getInt64Ty(function.getContext());
        if (auto *constant = dyn_cast<ConstantFP>(number))
        {
            return ConstantInt::getSigned(int64, *wholeConstant(constant));
        }

        auto *instruction = cast<Instruction>(number);
        if (auto *phi = dyn_cast<PHINode>(instruction))
        {
            auto *whole = PHINode::Create(int64, phi->getNumIncomingValues(), phi->getName() + ".whole", phi->getIterator());
            integers[number] = whole;
            numbers[whole] = number;
            for (unsigned index = 0; index < phi->getNumIncomingValues(); index++)
            {
                whole->addIncoming(integerOf(phi->getIncomingValue(index)), phi->getIncomingBlock(index));
            }

            return whole;
        }

        IRBuilder<> builder(instruction);
        Value *whole = nullptr;
        if (isa<SIToFPInst>(instruction))
        {
            whole = builder.CreateSExt(instruction->getOperand(0), int64);
        }
        else if (isa<UIToFPInst>(instruction))
        {
            whole = builder.CreateZExt(instruction->getOperand(0), int64);
        }
        else if (auto *select = dyn_cast<SelectInst>(instruction))
        {
            whole = builder.CreateSelect(select->getCondition(), integerOf(select->getTrueValue()),
                                         integerOf(select->getFalseValue()));
        }
        else if (match(instruction, m_FAbs(m_Value())))
        {
            whole = builder.CreateBinaryIntrinsic(Intrinsic::abs, integerOf(instruction->getOperand(0)), builder.getFalse());
        }
        else if (instruction->getOpcode() == Instruction::FNeg)
        {
            whole = builder.CreateNSWNeg(integerOf(instruction->getOperand(0)));
        }
        else
        {
            auto *left = integerOf(instruction->getOperand(0));
            auto *right = integerOf(instruction->getOperand(1));
            whole = instruction->getOpcode() == Instruction::FAdd   ? builder.CreateNSWAdd(left, right)
                    : instruction->getOpcode() == Instruction::FSub ? builder.CreateNSWSub(left, right)
                                                                    : builder.CreateNSWMul(left, right);
        }

        integers[number] = whole;
        numbers[whole] = number;
        return whole;
    }

    static std::optional<int64_t> wholeConstant(const ConstantFP *constant)
    {
        // (-0 is the 0 of no integer, but as an integer it is 0, and so is every sum and product it is part of)
        APSInt whole(64, /*isUnsigned=*/false);
        bool isExact = false;
        if (constant->getValueAPF().convertToInteger(whole, APFloat::rmTowardZero, &isExact) != APFloat::opOK ||
            whole.getExtValue() > Exact || whole.getExtValue() < -Exact)
        {
            return std::nullopt;
        }

        return whole.getExtValue();
    }

  private:
    // (bounds inside 2^53 add up without leaving 64 bits)
    static std::optional<Bounds> inside(int64_t low, int64_t high)
    {
        if (low < -Exact || high > Exact)
        {
            return std::nullopt;
        }

        return Bounds{low, high};
    }

    std::optional<Bounds> compute(Value *number, unsigned depth)
    {
        if (auto *constant = dyn_cast<ConstantFP>(number))
        {
            auto whole = wholeConstant(constant);
            return whole ? std::optional<Bounds>(Bounds{*whole, *whole}) : std::nullopt;
        }

        auto *instruction = dyn_cast<Instruction>(number);
        if (!instruction)
        {
            return std::nullopt;
        }

        if (isa<SIToFPInst>(instruction) || isa<UIToFPInst>(instruction))
        {
            auto *integer = instruction->getOperand(0);
            if (!integer->getType()->isIntegerTy() || integer->getType()->getIntegerBitWidth() > 64)
            {
                return std::nullopt;
            }

            // (the integer made here of a whole number, made a double again: `x == Math.trunc(x)` before x is printed)
            if (auto found = numbers.find(integer); found != numbers.end())
            {
                return boundsOf(found->second, depth + 1);
            }

            // (an array's length, and its capacity: no more than 2^32 - 1 and twice that, ArrayLayout)
            if (isHeaderRead(integer))
            {
                return Bounds{0, int64_t(1) << 34};
            }

            // (a length and a counter added up, `(a.length + i) / 2`: no range of its own, but one of its parts)
            if (auto sum = boundsOfSum(integer); sum && (sum->low >= 0 || isa<SIToFPInst>(instruction)))
            {
                return inside(sum->low, sum->high);
            }

            auto isSigned = isa<SIToFPInst>(instruction);
            // (with what its bits are known to be: an integer under a mask, `& 0xffffff`, through the loop it comes round)
            SimplifyQuery query(function.getDataLayout(), &dt, &ac, instruction);
            auto range = computeConstantRangeIncludingKnownBits(integer, isSigned, query);
            if (range.isEmptySet())
            {
                return std::nullopt;
            }

            auto bits = integer->getType()->getIntegerBitWidth();
            if (isSigned)
            {
                return inside(range.getSignedMin().getSExtValue(), range.getSignedMax().getSExtValue());
            }

            auto highest = range.getUnsignedMax();
            if (bits == 64 && highest.isNegative())
            {
                return std::nullopt;
            }

            return inside(static_cast<int64_t>(range.getUnsignedMin().getZExtValue()), static_cast<int64_t>(highest.getZExtValue()));
        }

        if (auto *phi = dyn_cast<PHINode>(instruction))
        {
            if (auto counted = boundsOfCounter(phi, depth))
            {
                return counted;
            }

            if (isCount(phi))
            {
                return known[phi];
            }

            std::optional<Bounds> all;
            for (auto &incoming : phi->incoming_values())
            {
                auto one = boundsOf(incoming.get(), depth + 1);
                if (!one)
                {
                    return std::nullopt;
                }

                all = all ? Bounds{std::min(all->low, one->low), std::max(all->high, one->high)} : *one;
            }

            return all;
        }

        if (auto *select = dyn_cast<SelectInst>(instruction))
        {
            auto left = boundsOf(select->getTrueValue(), depth + 1);
            auto right = left ? boundsOf(select->getFalseValue(), depth + 1) : std::nullopt;
            if (!right)
            {
                return std::nullopt;
            }

            return Bounds{std::min(left->low, right->low), std::max(left->high, right->high)};
        }

        if (match(instruction, m_FAbs(m_Value())))
        {
            auto of = boundsOf(instruction->getOperand(0), depth + 1);
            if (!of)
            {
                return std::nullopt;
            }

            auto highest = std::max(of->high < 0 ? -of->high : of->high, of->low < 0 ? -of->low : of->low);
            auto lowest = of->low > 0 ? of->low : of->high < 0 ? -of->high : 0;
            return Bounds{lowest, highest};
        }

        if (instruction->getOpcode() == Instruction::FNeg)
        {
            auto of = boundsOf(instruction->getOperand(0), depth + 1);
            return of ? std::optional<Bounds>(Bounds{-of->high, -of->low}) : std::nullopt;
        }

        auto opcode = instruction->getOpcode();
        if (opcode != Instruction::FAdd && opcode != Instruction::FSub && opcode != Instruction::FMul)
        {
            return std::nullopt;
        }

        auto left = boundsOf(instruction->getOperand(0), depth + 1);
        auto right = left ? boundsOf(instruction->getOperand(1), depth + 1) : std::nullopt;
        if (!right)
        {
            return std::nullopt;
        }

        if (opcode == Instruction::FAdd)
        {
            return inside(left->low + right->low, left->high + right->high);
        }

        if (opcode == Instruction::FSub)
        {
            return inside(left->low - right->high, left->high - right->low);
        }

        int64_t products[4];
        if (MulOverflow(left->low, right->low, products[0]) || MulOverflow(left->low, right->high, products[1]) ||
            MulOverflow(left->high, right->low, products[2]) || MulOverflow(left->high, right->high, products[3]))
        {
            return std::nullopt;
        }

        return inside(*std::min_element(std::begin(products), std::end(products)),
                      *std::max_element(std::begin(products), std::end(products)));
    }

    // an integer read from an array's header, or one of several such that meet (a length read again after a store
    // that may have grown the array)
    static bool isHeaderRead(Value *integer, unsigned depth = 0)
    {
        if (auto *load = dyn_cast<LoadInst>(integer))
        {
            auto *tag = load->getMetadata(LLVMContext::MD_tbaa);
            auto *type = tag && tag->getNumOperands() >= 2 ? dyn_cast_or_null<MDNode>(tag->getOperand(0)) : nullptr;
            auto *name = type && type->getNumOperands() >= 1 ? dyn_cast_or_null<MDString>(type->getOperand(0)) : nullptr;
            return name && name->getString() == "array header";
        }

        auto *phi = dyn_cast<PHINode>(integer);
        return phi && depth < 3 && all_of(phi->incoming_values(), [&](Use &incoming) {
            return incoming.get() == phi || isHeaderRead(incoming.get(), depth + 1);
        });
    }

    // a 64-bit sum or difference of lengths, integers of 32 bits made wider, and constants: it cannot leave 64 bits
    static std::optional<Bounds> boundsOfSum(Value *integer, unsigned depth = 0)
    {
        if (!integer->getType()->isIntegerTy(64) || depth > 4)
        {
            return std::nullopt;
        }

        if (auto *constant = dyn_cast<ConstantInt>(integer))
        {
            auto value = constant->getSExtValue();
            return value >= -Exact && value <= Exact ? std::optional<Bounds>(Bounds{value, value}) : std::nullopt;
        }

        if (isHeaderRead(integer))
        {
            return Bounds{0, int64_t(1) << 34};
        }

        if (auto *wider = dyn_cast<CastInst>(integer); wider && (isa<SExtInst>(wider) || isa<ZExtInst>(wider)))
        {
            auto bits = wider->getSrcTy()->getScalarSizeInBits();
            if (bits > 32 || !wider->getSrcTy()->isIntegerTy())
            {
                return std::nullopt;
            }

            return isa<SExtInst>(wider) ? Bounds{-(int64_t(1) << (bits - 1)), (int64_t(1) << (bits - 1)) - 1}
                                        : Bounds{0, (int64_t(1) << bits) - 1};
        }

        // (not the top of the search: an integer alone is left to its known range)
        auto *sum = dyn_cast<BinaryOperator>(integer);
        if (!sum || (sum->getOpcode() != Instruction::Add && sum->getOpcode() != Instruction::Sub))
        {
            return std::nullopt;
        }

        auto left = boundsOfSum(sum->getOperand(0), depth + 1);
        auto right = left ? boundsOfSum(sum->getOperand(1), depth + 1) : std::nullopt;
        if (!right)
        {
            return std::nullopt;
        }

        return sum->getOpcode() == Instruction::Add ? inside(left->low + right->low, left->high + right->high)
                                                    : inside(left->low - right->high, left->high - right->low);
    }

    // `for (let i: number = 0; i < a.length; i++)` (#2491): a `number` that goes up by a whole step each time round
    // a loop, whose latch goes round only while the next value is below (or no more than) a whole number with
    // bounds. It starts at its first value and comes round as a value the latch let in: between the two, whole.
    std::optional<Bounds> boundsOfCounter(PHINode *phi, unsigned depth)
    {
        if (phi->getNumIncomingValues() != 2)
        {
            return std::nullopt;
        }

        for (unsigned index = 0; index < 2; index++)
        {
            auto *next = dyn_cast<BinaryOperator>(phi->getIncomingValue(index));
            const APFloat *step = nullptr;
            if (!next || next->getOpcode() != Instruction::FAdd ||
                !match(next, m_c_FAdd(m_Specific(phi), m_APFloat(step))))
            {
                continue;
            }

            auto stepBy = wholeConstant(cast<ConstantFP>(next->getOperand(next->getOperand(0) == phi ? 1 : 0)));
            auto *latch = phi->getIncomingBlock(index);
            auto *branch = dyn_cast<CondBrInst>(latch->getTerminator());
            auto *test = branch ? dyn_cast<FCmpInst>(branch->getCondition()) : nullptr;
            if (!stepBy || *stepBy < 1 || !test || branch->getSuccessor(0) == branch->getSuccessor(1))
            {
                return std::nullopt;
            }

            // `next < bound` goes round
            auto predicate = test->getPredicate();
            Value *bound = nullptr;
            if (test->getOperand(0) == next)
            {
                bound = test->getOperand(1);
            }
            else if (test->getOperand(1) == next)
            {
                bound = test->getOperand(0);
                predicate = test->getSwappedPredicate();
            }
            else
            {
                return std::nullopt;
            }

            if (branch->getSuccessor(0) != phi->getParent())
            {
                if (branch->getSuccessor(1) != phi->getParent())
                {
                    return std::nullopt;
                }

                predicate = CmpInst::getInversePredicate(predicate);
            }

            // (a NaN bound lets nothing in under an ordered test)
            if (predicate != FCmpInst::FCMP_OLT && predicate != FCmpInst::FCMP_OLE)
            {
                return std::nullopt;
            }

            // (a sum past 2^53 is rounded, to 2^53 at the least: no bound below that lets it in, so what comes round
            // is a sum that was exact)
            auto first = boundsOf(phi->getIncomingValue(1 - index), depth + 1);
            auto last = first ? boundsOf(bound, depth + 1) : std::nullopt;
            if (!last || (predicate == FCmpInst::FCMP_OLE && last->high >= Exact))
            {
                return std::nullopt;
            }

            return inside(first->low, std::max(first->high, last->high));
        }

        return std::nullopt;
    }

    static bool isCarrier(Value *value)
    {
        auto *instruction = dyn_cast<Instruction>(value);
        return instruction && instruction->getType()->isDoubleTy() &&
               (isa<PHINode>(instruction) || isa<SelectInst>(instruction) || instruction->getOpcode() == Instruction::FAdd ||
                instruction->getOpcode() == Instruction::FSub);
    }

    // (the values of a carrier that may be the count itself: a select's condition is not one)
    static iterator_range<User::op_iterator> carried(Instruction *carrier)
    {
        return isa<SelectInst>(carrier) ? make_range(carrier->op_begin() + 1, carrier->op_end()) : carrier->operands();
    }

    std::optional<Bounds> count(PHINode *root, LoopInfo &loops, SmallVectorImpl<Instruction *> &members)
    {
        // what the count is made of, and of that what the count comes back to
        SmallVector<Instruction *, 16> reached{root};
        SmallPtrSet<Instruction *, 16> seen{root};
        for (unsigned index = 0; index < reached.size(); index++)
        {
            for (auto &operand : carried(reached[index]))
            {
                if (isCarrier(operand.get()) && seen.insert(cast<Instruction>(operand.get())).second)
                {
                    if (reached.size() >= 48)
                    {
                        return std::nullopt;
                    }

                    reached.push_back(cast<Instruction>(operand.get()));
                }
            }
        }

        SmallPtrSet<Instruction *, 16> in{root};
        for (auto changed = true; changed;)
        {
            changed = false;
            for (auto *carrier : reached)
            {
                if (!in.count(carrier) && any_of(carried(carrier), [&](Use &operand) {
                        auto *instruction = dyn_cast<Instruction>(operand.get());
                        return instruction && in.count(instruction);
                    }))
                {
                    in.insert(carrier);
                    changed = true;
                }
            }
        }

        // (the root is in: it must come back to itself through one of the others)
        auto isIn = [&](Value *value) {
            auto *instruction = dyn_cast<Instruction>(value);
            return instruction && in.count(instruction);
        };
        if (none_of(root->incoming_values(), [&](Use &incoming) { return isIn(incoming.get()); }))
        {
            return std::nullopt;
        }

        // the loops the count comes round: each has a value of it that meets in its header
        SmallPtrSet<Loop *, 4> round;
        for (auto *carrier : reached)
        {
            if (in.count(carrier) && isa<PHINode>(carrier) && loops.isLoopHeader(carrier->getParent()))
            {
                round.insert(loops.getLoopFor(carrier->getParent()));
            }
        }

        // Nothing comes round but through a header: with the headers' values out, no value of the count is made of
        // itself (a way round that LoopInfo knows no loop for has no number of passes).
        SmallPtrSet<Instruction *, 16> done;
        SmallPtrSet<Instruction *, 16> open;
        std::function<bool(Instruction *)> isRound = [&](Instruction *carrier) {
            if (done.count(carrier) || (isa<PHINode>(carrier) && loops.isLoopHeader(carrier->getParent())))
            {
                return false;
            }

            if (!open.insert(carrier).second)
            {
                return true;
            }

            for (auto &operand : carried(carrier))
            {
                if (isIn(operand.get()) && isRound(cast<Instruction>(operand.get())))
                {
                    return true;
                }
            }

            open.erase(carrier);
            done.insert(carrier);
            return false;
        };

        auto &se = fam.getResult<ScalarEvolutionAnalysis>(function);
        // `for (let i = 0; i < a.length; i++)`: an `int` counter may wrap, so the loop has no most passes. But its one
        // way out is a test of the counter against what the loop does not change, which says the same again
        // every 2^32 passes: the loop is left within those, or never. A count read only after such a loop is
        // read after no more than those passes.
        SmallPtrSet<Loop *, 4> orNever;
        auto passesOrNever = [&](Loop *loop) -> std::optional<int64_t> {
            auto *exiting = loop->getExitingBlock();
            auto *branch = exiting ? dyn_cast<CondBrInst>(exiting->getTerminator()) : nullptr;
            auto *test = branch ? dyn_cast<ICmpInst>(branch->getCondition()) : nullptr;
            if (!test || !test->getOperand(0)->getType()->isIntegerTy())
            {
                return std::nullopt;
            }

            for (unsigned index = 0; index < 2; index++)
            {
                auto *counter = se.getSCEV(test->getOperand(index));
                while (auto *cast = dyn_cast<SCEVCastExpr>(counter))
                {
                    counter = cast->getOperand();
                }

                auto *steps = dyn_cast<SCEVAddRecExpr>(counter);
                if (steps && steps->getLoop() == loop && steps->isAffine() && isa<SCEVConstant>(steps->getStepRecurrence(se)) &&
                    se.isLoopInvariant(steps->getStart(), loop) && se.getTypeSizeInBits(steps->getType()) <= 32 &&
                    se.isLoopInvariant(se.getSCEV(test->getOperand(1 - index)), loop))
                {
                    orNever.insert(loop);
                    return int64_t(1) << se.getTypeSizeInBits(steps->getType());
                }
            }

            return std::nullopt;
        };

        // how many times a block of the count's runs for one entry to the outermost loop the count comes round
        auto runsOf = [&](BasicBlock *block) -> std::optional<int64_t> {
            SmallVector<Loop *, 4> around;
            auto last = 0u;
            for (auto *loop = loops.getLoopFor(block); loop; loop = loop->getParentLoop())
            {
                around.push_back(loop);
                if (round.count(loop))
                {
                    last = around.size();
                }
            }

            if (last == 0)
            {
                return std::nullopt;
            }

            int64_t runs = 1;
            for (auto *loop : make_range(around.begin(), around.begin() + last))
            {
                auto *known = dyn_cast<SCEVConstant>(se.getConstantMaxBackedgeTakenCount(loop));
                auto passes = known && known->getAPInt().getActiveBits() <= 53
                                  ? std::optional<int64_t>(static_cast<int64_t>(known->getAPInt().getZExtValue()) + 1)
                                  : passesOrNever(loop);
                if (!passes || MulOverflow(runs, *passes, runs) || runs > Exact)
                {
                    return std::nullopt;
                }
            }

            return runs;
        };

        std::optional<Bounds> first;
        int64_t down = 0;
        int64_t up = 0;
        auto endless = false;
        for (auto *carrier : reached)
        {
            if (!in.count(carrier))
            {
                continue;
            }

            if (isRound(carrier))
            {
                return std::nullopt;
            }

            if (isa<PHINode>(carrier) || isa<SelectInst>(carrier))
            {
                // one of several: the count, or a value it starts from
                for (auto &operand : carried(carrier))
                {
                    if (isIn(operand.get()))
                    {
                        continue;
                    }

                    auto from = boundsOf(operand.get(), 1);
                    if (!from)
                    {
                        return std::nullopt;
                    }

                    first = first ? Bounds{std::min(first->low, from->low), std::max(first->high, from->high)} : *from;
                }

                continue;
            }

            // the count and a whole number more (or less), each time this runs
            auto isSum = carrier->getOpcode() == Instruction::FAdd;
            auto countFirst = isIn(carrier->getOperand(0));
            if (isIn(carrier->getOperand(countFirst ? 1 : 0)) || (!isSum && !countFirst))
            {
                return std::nullopt;
            }

            auto step = boundsOf(carrier->getOperand(countFirst ? 1 : 0), 1);
            if (!step)
            {
                return std::nullopt;
            }

            auto low = isSum ? step->low : -step->high;
            auto high = isSum ? step->high : -step->low;
            auto runs = runsOf(carrier->getParent());
            int64_t most;
            if (!runs || MulOverflow(std::min<int64_t>(low, 0), *runs, most) || AddOverflow(down, most, down) ||
                down < -Exact || MulOverflow(std::max<int64_t>(high, 0), *runs, most) || AddOverflow(up, most, up) ||
                up > Exact)
            {
                endless = true;
            }
        }

        if (!first)
        {
            return std::nullopt;
        }

        // (read only after a loop that is left within its passes or never)
        for (auto *carrier : reached)
        {
            if (!in.count(carrier) || orNever.empty())
            {
                continue;
            }

            for (auto *user : carrier->users())
            {
                auto *reader = dyn_cast<Instruction>(user);
                if (!reader || (!in.count(reader) && any_of(orNever, [&](Loop *loop) { return loop->contains(reader); })))
                {
                    return std::nullopt;
                }
            }
        }

        auto counted = endless ? std::nullopt : inside(first->low + down, first->high + up);
        if (counted)
        {
            for (auto *carrier : reached)
            {
                if (in.count(carrier))
                {
                    members.push_back(carrier);
                }
            }
        }

        return counted;
    }

    Function &function;
    FunctionAnalysisManager &fam;
    SmallPtrSet<PHINode *, 4> counting;
    AssumptionCache &ac;
    DominatorTree &dt;
    DenseMap<Value *, std::optional<Bounds>> known;
    SmallPtrSet<Value *, 16> inProgress;
    // (what does not hold is worked out again from each place that asks: no more than this much of it)
    unsigned asked = 0;
    DenseMap<Value *, Value *> integers;
    DenseMap<Value *, Value *> numbers;
};

// arithmetic, or a value that comes from two places: what InstCombine does not make an integer by itself
bool isWorked(Value *number)
{
    auto *instruction = dyn_cast<Instruction>(number);
    if (!instruction)
    {
        return false;
    }

    auto opcode = instruction->getOpcode();
    return opcode == Instruction::FAdd || opcode == Instruction::FSub || opcode == Instruction::FMul ||
           opcode == Instruction::FNeg || isa<PHINode>(instruction) || isa<SelectInst>(instruction) ||
           match(instruction, m_FAbs(m_Value()));
}

// `(a / 10) | 0`, `(lo + hi) / 2 | 0` (#2531): a number divided by a whole constant that is not 0 - or multiplied by
// one over a power of two, which is how a division by one is written by then.
struct Quotient
{
    Value *of = nullptr;
    int64_t by = 0;
};

std::optional<Quotient> quotientOf(Value *number)
{
    Value *of = nullptr;
    const APFloat *by = nullptr;
    if (!number->getType()->isDoubleTy())
    {
        return std::nullopt;
    }

    APFloat divisor(0.0);
    if (match(number, m_FDiv(m_Value(of), m_APFloat(by))))
    {
        divisor = *by;
    }
    else if (!match(number, m_FMul(m_Value(of), m_APFloat(by))) || !by->getExactInverse(&divisor))
    {
        return std::nullopt;
    }

    APSInt whole(64, /*isUnsigned=*/false);
    bool isExact = false;
    if (divisor.convertToInteger(whole, APFloat::rmTowardZero, &isExact) != APFloat::opOK || whole.isZero() ||
        whole.getExtValue() > (int64_t(1) << 31) || whole.getExtValue() < -(int64_t(1) << 31))
    {
        return std::nullopt;
    }

    return Quotient{of, whole.getExtValue()};
}

// the quotient itself, or its size: what is tested before it is made an integer
std::optional<Quotient> sizedQuotientOf(Value *number)
{
    Value *of = nullptr;
    return match(number, m_FAbs(m_Value(of))) ? quotientOf(of) : quotientOf(number);
}

// (a whole number is no NaN: the ordered and the unordered test say the same)
std::optional<ICmpInst::Predicate> integerPredicateOf(FCmpInst::Predicate predicate)
{
    switch (predicate)
    {
    case FCmpInst::FCMP_OEQ:
    case FCmpInst::FCMP_UEQ:
        return ICmpInst::ICMP_EQ;
    case FCmpInst::FCMP_ONE:
    case FCmpInst::FCMP_UNE:
        return ICmpInst::ICMP_NE;
    case FCmpInst::FCMP_OLT:
    case FCmpInst::FCMP_ULT:
        return ICmpInst::ICMP_SLT;
    case FCmpInst::FCMP_OLE:
    case FCmpInst::FCMP_ULE:
        return ICmpInst::ICMP_SLE;
    case FCmpInst::FCMP_OGT:
    case FCmpInst::FCMP_UGT:
        return ICmpInst::ICMP_SGT;
    case FCmpInst::FCMP_OGE:
    case FCmpInst::FCMP_UGE:
        return ICmpInst::ICMP_SGE;
    default:
        return std::nullopt;
    }
}

// A test of a whole number against a constant, as one of integers; null where the constant is no whole number
// inside 2^53 and the bounds do not settle the test.
Value *testOf(WholeNumbers &whole, FCmpInst *test, Value *number, const Bounds &bounds, bool numberFirst)
{
    auto *constant = dyn_cast<ConstantFP>(test->getOperand(numberFirst ? 1 : 0));
    if (!constant || constant->isNaN())
    {
        return nullptr;
    }

    // (`x != x`, the test for a NaN before a number is printed: a whole number is none)
    if (test->getPredicate() == FCmpInst::FCMP_UNO || test->getPredicate() == FCmpInst::FCMP_ORD)
    {
        return ConstantInt::getBool(test->getContext(), test->getPredicate() == FCmpInst::FCMP_ORD);
    }

    auto predicate = integerPredicateOf(numberFirst ? test->getPredicate() : test->getSwappedPredicate());
    if (!predicate)
    {
        return nullptr;
    }

    auto integerPredicate = *predicate;
    auto &context = test->getContext();
    if (auto wholeConstant = WholeNumbers::wholeConstant(constant))
    {
        IRBuilder<> builder(test);
        return builder.CreateICmp(integerPredicate, whole.integerOf(number),
                                  ConstantInt::getSigned(Type::getInt64Ty(context), *wholeConstant));
    }

    // a constant above every value, or below every one (`|sum| < 2^63`, the test before a number is made an integer)
    auto &value = constant->getValueAPF();
    auto above = value > APFloat(static_cast<double>(bounds.high));
    auto below = value < APFloat(static_cast<double>(bounds.low));
    if (!above && !below)
    {
        return nullptr;
    }

    switch (integerPredicate)
    {
    case ICmpInst::ICMP_EQ:
        return ConstantInt::getFalse(context);
    case ICmpInst::ICMP_NE:
        return ConstantInt::getTrue(context);
    case ICmpInst::ICMP_SLT:
    case ICmpInst::ICMP_SLE:
        return ConstantInt::getBool(context, above);
    default:
        return ConstantInt::getBool(context, below);
    }
}

// `x % 4 == 0`, `x % 2 != 1` (#2491): the remainder of a `number` by a power of two held against a whole constant. No
// remainder is taken: x is tested for a whole number, and its low bits.
struct Remainder
{
    Value *of;
    uint64_t by;
};

std::optional<Remainder> remainderOf(Value *number)
{
    Value *of = nullptr;
    const APFloat *by = nullptr;
    if (!number->getType()->isDoubleTy() || !match(number, m_FRem(m_Value(of), m_APFloat(by))))
    {
        return std::nullopt;
    }

    // (the divisor's sign does not matter to the remainder)
    APSInt divisor(32, /*isUnsigned=*/true);
    bool isExact = false;
    auto size = *by;
    size.clearSign();
    if (size.convertToInteger(divisor, APFloat::rmTowardZero, &isExact) != APFloat::opOK || !isExact ||
        !divisor.isPowerOf2() || divisor.ult(2))
    {
        return std::nullopt;
    }

    return Remainder{of, divisor.getZExtValue()};
}

// (`split`: a test was given two ways, so the function's blocks are not what they were)
bool testRemainders(Function &function, bool &split)
{
    SmallVector<std::pair<FCmpInst *, Remainder>, 4> tests;
    for (auto &instruction : instructions(function))
    {
        auto *test = dyn_cast<FCmpInst>(&instruction);
        // (`==` and `!=` as JavaScript's: a NaN remainder is equal to nothing)
        if (!test || (test->getPredicate() != FCmpInst::FCMP_OEQ && test->getPredicate() != FCmpInst::FCMP_UNE))
        {
            continue;
        }

        // (a whole constant: the remainder of a fraction is a fraction, and that one is taken)
        auto *constant = dyn_cast<ConstantFP>(test->getOperand(1));
        APSInt wanted(64, /*isUnsigned=*/false);
        bool isExact = false;
        if (!constant || constant->getValueAPF().convertToInteger(wanted, APFloat::rmTowardZero, &isExact) != APFloat::opOK ||
            !isExact)
        {
            continue;
        }

        if (auto remainder = remainderOf(test->getOperand(0)))
        {
            tests.push_back({test, *remainder});
        }
    }

    for (auto &[test, remainder] : tests)
    {
        auto *constant = cast<ConstantFP>(test->getOperand(1));
        IRBuilder<> builder(test);
        auto *int64 = builder.getInt64Ty();
        auto *of = remainder.of;
        Value *equal;
        APSInt wanted(64, /*isUnsigned=*/false);
        bool isExact = false;
        constant->getValueAPF().convertToInteger(wanted, APFloat::rmTowardZero, &isExact);
        if (wanted.getExtValue() >= static_cast<int64_t>(remainder.by) || wanted.getExtValue() <= -static_cast<int64_t>(remainder.by))
        {
            // no remainder by this divisor
            equal = builder.getFalse();
        }
        else
        {
            auto want = wanted.getExtValue();
            // the low bits of a whole number, with the sign the remainder has
            auto lowOf = [&](IRBuilder<> &at, Value *integer) -> Value * {
                auto *type = integer->getType();
                auto *mask = ConstantInt::get(type, remainder.by - 1);
                if (want == 0)
                {
                    return at.CreateICmpEQ(at.CreateAnd(integer, mask), ConstantInt::get(type, 0));
                }

                if (want > 0)
                {
                    return at.CreateAnd(at.CreateICmpSGT(integer, ConstantInt::get(type, 0)),
                                        at.CreateICmpEQ(at.CreateAnd(integer, mask), ConstantInt::get(type, want)));
                }

                return at.CreateAnd(at.CreateICmpSLT(integer, ConstantInt::get(type, 0)),
                                    at.CreateICmpEQ(at.CreateAnd(at.CreateNeg(integer), mask), ConstantInt::get(type, -want)));
            };

            // The way most numbers go (#2498): x as a 32-bit integer (any value where it is none), which is x when
            // made a double again - a whole number of 32 bits - and then its low bits. One conversion each way and
            // a test, where the full test below is some twelve operations.
            auto *int32 = builder.getInt32Ty();
            auto *small = builder.CreateFreeze(builder.CreateFPToSI(of, int32));
            auto *isSmall = builder.CreateFCmpOEQ(builder.CreateSIToFP(small, of->getType()), of);
            Instruction *whenSmall = nullptr;
            Instruction *whenNot = nullptr;
            SplitBlockAndInsertIfThenElse(isSmall, test->getIterator(), &whenSmall, &whenNot);
            split = true;
            IRBuilder<> smallBuilder(whenSmall);
            auto *lowSmall = lowOf(smallBuilder, small);

            // Any other, below 2^63: x as an integer (any value for a NaN, which is equal to no integer): a whole
            // number when the integer is x, and its remainder has the sign of x and the low bits of its size. From
            // 2^63 on every double is a multiple of the divisor, an infinity has no remainder.
            IRBuilder<> wide(whenNot);
            auto *size = wide.CreateUnaryIntrinsic(Intrinsic::fabs, of);
            auto *large = wide.CreateFCmpOGE(size, ConstantFP::get(of->getType(), 0x1p63));
            auto *integer = wide.CreateFreeze(wide.CreateFPToSI(of, int64));
            auto *isWhole = wide.CreateFCmpOEQ(wide.CreateSIToFP(integer, of->getType()), of);
            auto *low = lowOf(wide, integer);
            Value *whenLarge = want == 0 ? wide.CreateFCmpONE(size, ConstantFP::getInfinity(of->getType()))
                                         : static_cast<Value *>(wide.getFalse());
            auto *wideEqual = wide.CreateSelect(large, whenLarge, wide.CreateAnd(isWhole, low));

            builder.SetInsertPoint(test);
            auto *either = builder.CreatePHI(builder.getInt1Ty(), 2);
            either->addIncoming(lowSmall, whenSmall->getParent());
            either->addIncoming(wideEqual, whenNot->getParent());
            equal = either;
        }

        test->replaceAllUsesWith(test->getPredicate() == FCmpInst::FCMP_OEQ ? equal : builder.CreateNot(equal));
        auto *taken = cast<Instruction>(test->getOperand(0));
        test->eraseFromParent();
        RecursivelyDeleteTriviallyDeadInstructions(taken);
    }

    return !tests.empty();
}

} // namespace

PreservedAnalyses ts::IntegerSumPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto split = false;
    auto changed = testRemainders(F, split);
    if (split)
    {
        FAM.invalidate(F, PreservedAnalyses::none());
    }

    // (what is kept when the function is changed)
    auto kept = [&]() {
        PreservedAnalyses preserved;
        if (!split)
        {
            preserved.preserveSet<CFGAnalyses>();
        }

        return preserved;
    };

    // what reads a worked whole number as an integer, or tests it against a constant
    SmallVector<Instruction *, 8> reads;
    // a `number` that comes round a loop
    SmallVector<PHINode *, 8> rounds;
    for (auto &instruction : instructions(F))
    {
        if ((isa<FPToSIInst>(instruction) || isa<FPToUIInst>(instruction)) && instruction.getType()->isIntegerTy() &&
            instruction.getType()->getIntegerBitWidth() <= 64 &&
            (isWorked(instruction.getOperand(0)) || quotientOf(instruction.getOperand(0))))
        {
            reads.push_back(&instruction);
        }
        else if (auto *test = dyn_cast<FCmpInst>(&instruction);
                 test && test->getOperand(0)->getType()->isDoubleTy() &&
                 (isWorked(test->getOperand(0)) || isWorked(test->getOperand(1)) ||
                  (isa<ConstantFP>(test->getOperand(1)) && sizedQuotientOf(test->getOperand(0)))))
        {
            reads.push_back(&instruction);
        }
        else if (auto *phi = dyn_cast<PHINode>(&instruction); phi && phi->getType()->isDoubleTy() &&
                                                              any_of(phi->incoming_values(), [](Use &incoming) {
                                                                  auto *from = dyn_cast<Instruction>(incoming.get());
                                                                  return from && isWorked(from);
                                                              }))
        {
            rounds.push_back(phi);
        }
    }

    if (reads.empty() && rounds.empty())
    {
        if (!changed)
        {
            return PreservedAnalyses::all();
        }

        return kept();
    }

    auto &ac = FAM.getResult<AssumptionAnalysis>(F);
    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    WholeNumbers whole(F, FAM, ac, dt);
    SmallVector<WeakTrackingVH, 8> dead;
    SmallPtrSet<Instruction *, 8> taken;
    auto read = [&](Instruction *read) {
        if (auto *test = dyn_cast<FCmpInst>(read); test && !isa<ConstantFP>(test->getOperand(0)) && !isa<ConstantFP>(test->getOperand(1)))
        {
            // two whole numbers, one of them worked: `i < a.length` of a `number` i
            auto left = whole.boundsOf(test->getOperand(0));
            auto right = left ? whole.boundsOf(test->getOperand(1)) : std::nullopt;
            auto predicate = right ? integerPredicateOf(test->getPredicate()) : std::nullopt;
            if (right && (test->getPredicate() == FCmpInst::FCMP_UNO || test->getPredicate() == FCmpInst::FCMP_ORD))
            {
                test->replaceAllUsesWith(ConstantInt::getBool(test->getContext(), test->getPredicate() == FCmpInst::FCMP_ORD));
                dead.push_back(test);
                taken.insert(test);
            }
            else if (predicate)
            {
                IRBuilder<> builder(test);
                test->replaceAllUsesWith(
                    builder.CreateICmp(*predicate, whole.integerOf(test->getOperand(0)), whole.integerOf(test->getOperand(1))));
                dead.push_back(test);
                taken.insert(test);
            }

            return;
        }

        // The size of a quotient of a whole number, held below 2^63 before the quotient is made an integer: the
        // quotient is no further from 0 than the whole number, and no NaN.
        if (auto *test = dyn_cast<FCmpInst>(read); test && isa<ConstantFP>(test->getOperand(1)))
        {
            if (auto quotient = sizedQuotientOf(test->getOperand(0)))
            {
                auto bounds = whole.boundsOf(quotient->of);
                auto &limit = cast<ConstantFP>(test->getOperand(1))->getValueAPF();
                if (bounds && test->getPredicate() == FCmpInst::FCMP_OLT && !limit.isNaN() &&
                    limit > APFloat(static_cast<double>(std::max(bounds->high, -bounds->low))))
                {
                    test->replaceAllUsesWith(ConstantInt::getTrue(test->getContext()));
                    dead.push_back(test);
                    taken.insert(test);
                }

                return;
            }
        }

        if (auto *test = dyn_cast<FCmpInst>(read))
        {
            auto numberFirst = isWorked(test->getOperand(0)) && isa<ConstantFP>(test->getOperand(1));
            auto *number = test->getOperand(numberFirst ? 0 : 1);
            if (!isWorked(number) || !isa<ConstantFP>(test->getOperand(numberFirst ? 1 : 0)))
            {
                return;
            }

            auto bounds = whole.boundsOf(number);
            auto *integerTest = bounds ? testOf(whole, test, number, *bounds, numberFirst) : nullptr;
            if (integerTest)
            {
                test->replaceAllUsesWith(integerTest);
                dead.push_back(test);
                taken.insert(test);
            }

            return;
        }

        auto *number = read->getOperand(0);
        // The quotient of a whole number by a whole constant, cut to an integer: the integers' quotient. The double
        // is the nearest to the true one, which - when not whole - is 1/divisor or more from a whole number, and
        // that is further than a double of this size is from the true one: inside 2^52, nothing rounds across.
        if (auto quotient = quotientOf(number))
        {
            auto bounds = whole.boundsOf(quotient->of);
            if (!bounds || bounds->low < -(Exact >> 1) || bounds->high > (Exact >> 1) ||
                (isa<FPToUIInst>(read) && (bounds->low < 0 || quotient->by < 0)))
            {
                return;
            }

            IRBuilder<> builder(read);
            auto *dividend = whole.integerOf(quotient->of);
            Value *result = nullptr;
            // (in 32 bits where both are: a multiplication and a shift there, and one a loop is vectorized with)
            auto fits = [](int64_t value) {
                return value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max();
            };
            if (fits(bounds->low) && fits(bounds->high) && fits(quotient->by) &&
                !(quotient->by == -1 && bounds->low == std::numeric_limits<int32_t>::min()))
            {
                auto *narrow = builder.CreateSDiv(builder.CreateTrunc(dividend, builder.getInt32Ty()),
                                                  builder.getInt32(static_cast<uint32_t>(quotient->by)));
                result = builder.CreateSExt(narrow, builder.getInt64Ty());
            }
            else
            {
                result = builder.CreateSDiv(dividend, builder.getInt64(static_cast<uint64_t>(quotient->by)));
            }

            read->replaceAllUsesWith(builder.CreateTrunc(result, read->getType()));
            dead.push_back(read);
            taken.insert(read);
            return;
        }

        auto bounds = whole.boundsOf(number);
        // (an unsigned integer of a negative number is no value: left as it is)
        if (!bounds || (isa<FPToUIInst>(read) && bounds->low < 0))
        {
            return;
        }

        IRBuilder<> builder(read);
        read->replaceAllUsesWith(builder.CreateTrunc(whole.integerOf(number), read->getType()));
        dead.push_back(read);
        taken.insert(read);
    };

    for (auto *one : reads)
    {
        read(one);
    }

    // The counts, after the tests: a loop of a `number` counter has its passes counted once its test is one of
    // integers. A count is kept as an integer, and is a double where something else reads it.
    for (auto *root : rounds)
    {
        whole.boundsOf(root);
    }

    auto counted = !whole.counts.empty();
    // (by index: no count is found while these are rewritten, but a bound may be asked)
    for (unsigned index = 0; index < whole.counts.size(); index++)
    {
        auto members = whole.counts[index];
        SmallPtrSet<Instruction *, 16> in(members.begin(), members.end());
        for (auto *member : members)
        {
            SmallVector<Use *, 8> uses;
            for (auto &use : member->uses())
            {
                auto *user = dyn_cast<Instruction>(use.getUser());
                if (user && !in.count(user) && !taken.count(user))
                {
                    uses.push_back(&use);
                }
            }

            for (auto *use : uses)
            {
                auto *user = cast<Instruction>(use->getUser());
                // (a test or an integer of it is read as one below)
                if (isa<FCmpInst>(user) || isa<FPToSIInst>(user) || isa<FPToUIInst>(user))
                {
                    continue;
                }

                auto *phi = dyn_cast<PHINode>(user);
                IRBuilder<> builder(phi ? phi->getIncomingBlock(*use)->getTerminator() : user);
                use->set(builder.CreateSIToFP(whole.integerOf(member), member->getType()));
                changed = true;
            }
        }
    }

    if (counted)
    {
        for (auto *one : reads)
        {
            if (!taken.count(one))
            {
                read(one);
            }
        }
    }

    for (auto &read : dead)
    {
        if (read)
        {
            RecursivelyDeleteTriviallyDeadInstructions(read);
        }
    }

    if (dead.empty() && !changed)
    {
        return PreservedAnalyses::all();
    }

    // (a value that came round a loop as a double and has no reader left goes with its loop's other dead values)
    return kept();
}
