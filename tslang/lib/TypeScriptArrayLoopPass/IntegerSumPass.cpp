#include "TypeScript/Pass/IntegerSumPass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/AssumptionCache.h"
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
#include "llvm/Transforms/Utils/Local.h"

#include <algorithm>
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
    WholeNumbers(Function &function, AssumptionCache &ac, DominatorTree &dt) : function(function), ac(ac), dt(dt)
    {
    }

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

            // (an array's length, and its capacity: no more than 2^32 - 1 and twice that, ArrayLayout)
            if (isHeaderRead(integer))
            {
                return Bounds{0, int64_t(1) << 34};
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

    Function &function;
    AssumptionCache &ac;
    DominatorTree &dt;
    DenseMap<Value *, std::optional<Bounds>> known;
    SmallPtrSet<Value *, 16> inProgress;
    // (what does not hold is worked out again from each place that asks: no more than this much of it)
    unsigned asked = 0;
    DenseMap<Value *, Value *> integers;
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

bool testRemainders(Function &function)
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
            // Below 2^63, x as an integer (any value for a NaN, which is equal to no integer): a whole number when
            // the integer is x, and its remainder has the sign of x and the low bits of its size. From 2^63 on every
            // double is a multiple of the divisor, an infinity has no remainder.
            auto *size = builder.CreateUnaryIntrinsic(Intrinsic::fabs, of);
            auto *large = builder.CreateFCmpOGE(size, ConstantFP::get(of->getType(), 0x1p63));
            auto *integer = builder.CreateFreeze(builder.CreateFPToSI(of, int64));
            auto *isWhole = builder.CreateFCmpOEQ(builder.CreateSIToFP(integer, of->getType()), of);
            auto *mask = ConstantInt::get(int64, remainder.by - 1);
            auto want = wanted.getExtValue();
            Value *low;
            if (want == 0)
            {
                low = builder.CreateICmpEQ(builder.CreateAnd(integer, mask), ConstantInt::get(int64, 0));
            }
            else if (want > 0)
            {
                low = builder.CreateAnd(builder.CreateICmpSGT(integer, ConstantInt::get(int64, 0)),
                                        builder.CreateICmpEQ(builder.CreateAnd(integer, mask), ConstantInt::get(int64, want)));
            }
            else
            {
                low = builder.CreateAnd(
                    builder.CreateICmpSLT(integer, ConstantInt::get(int64, 0)),
                    builder.CreateICmpEQ(builder.CreateAnd(builder.CreateNeg(integer), mask), ConstantInt::get(int64, -want)));
            }

            Value *whenLarge = want == 0 ? builder.CreateFCmpONE(size, ConstantFP::getInfinity(of->getType()))
                                         : static_cast<Value *>(builder.getFalse());
            equal = builder.CreateSelect(large, whenLarge, builder.CreateAnd(isWhole, low));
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
    auto changed = testRemainders(F);

    // what reads a worked whole number as an integer, or tests it against a constant
    SmallVector<Instruction *, 8> reads;
    for (auto &instruction : instructions(F))
    {
        if ((isa<FPToSIInst>(instruction) || isa<FPToUIInst>(instruction)) && instruction.getType()->isIntegerTy() &&
            instruction.getType()->getIntegerBitWidth() <= 64 && isWorked(instruction.getOperand(0)))
        {
            reads.push_back(&instruction);
        }
        else if (auto *test = dyn_cast<FCmpInst>(&instruction);
                 test && test->getOperand(0)->getType()->isDoubleTy() &&
                 (isWorked(test->getOperand(0)) || isWorked(test->getOperand(1))))
        {
            reads.push_back(&instruction);
        }
    }

    if (reads.empty())
    {
        if (!changed)
        {
            return PreservedAnalyses::all();
        }

        PreservedAnalyses preserved;
        preserved.preserveSet<CFGAnalyses>();
        return preserved;
    }

    auto &ac = FAM.getResult<AssumptionAnalysis>(F);
    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    WholeNumbers whole(F, ac, dt);
    SmallVector<WeakTrackingVH, 8> dead;
    for (auto *read : reads)
    {
        if (auto *test = dyn_cast<FCmpInst>(read); test && !isa<ConstantFP>(test->getOperand(0)) && !isa<ConstantFP>(test->getOperand(1)))
        {
            // two whole numbers, one of them worked: `i < a.length` of a `number` i
            auto left = whole.boundsOf(test->getOperand(0));
            auto right = left ? whole.boundsOf(test->getOperand(1)) : std::nullopt;
            auto predicate = right ? integerPredicateOf(test->getPredicate()) : std::nullopt;
            if (predicate)
            {
                IRBuilder<> builder(test);
                test->replaceAllUsesWith(
                    builder.CreateICmp(*predicate, whole.integerOf(test->getOperand(0)), whole.integerOf(test->getOperand(1))));
                dead.push_back(test);
            }

            continue;
        }

        if (auto *test = dyn_cast<FCmpInst>(read))
        {
            auto numberFirst = isWorked(test->getOperand(0)) && isa<ConstantFP>(test->getOperand(1));
            auto *number = test->getOperand(numberFirst ? 0 : 1);
            if (!isWorked(number) || !isa<ConstantFP>(test->getOperand(numberFirst ? 1 : 0)))
            {
                continue;
            }

            auto bounds = whole.boundsOf(number);
            auto *integerTest = bounds ? testOf(whole, test, number, *bounds, numberFirst) : nullptr;
            if (integerTest)
            {
                test->replaceAllUsesWith(integerTest);
                dead.push_back(test);
            }

            continue;
        }

        auto *number = read->getOperand(0);
        auto bounds = whole.boundsOf(number);
        // (an unsigned integer of a negative number is no value: left as it is)
        if (!bounds || (isa<FPToUIInst>(read) && bounds->low < 0))
        {
            continue;
        }

        IRBuilder<> builder(read);
        read->replaceAllUsesWith(builder.CreateTrunc(whole.integerOf(number), read->getType()));
        dead.push_back(read);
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
    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
}
