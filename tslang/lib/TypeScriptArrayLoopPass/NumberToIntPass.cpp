#include "TypeScript/Pass/NumberToIntPass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"

#include <string>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

// what is done to the number before it is made an integer
enum class Rounding
{
    None,
    Floor,
    Ceil
};

struct Form
{
    Rounding rounding;
    const char *name;
};

const Form Forms[] = {
    {Rounding::None, "__ts_number_to_int32"},
    {Rounding::Floor, "__ts_number_floor_to_int32"},
    {Rounding::Ceil, "__ts_number_ceil_to_int32"},
};

// the vectors a form is declared for
const unsigned Widths[] = {2, 4, 8, 16};

std::string vectorNameOf(const Form &form, unsigned width)
{
    return (Twine(form.name) + "_v" + Twine(width)).str();
}

// the conversion's function, declared with nothing but its result to it
Function *declarationOf(Module &module, const Form &form)
{
    auto &context = module.getContext();
    auto *int32 = Type::getInt32Ty(context);
    auto *number = Type::getDoubleTy(context);
    auto declare = [&](StringRef name, Type *result, Type *parameter) {
        auto *function = cast<Function>(module.getOrInsertFunction(name, FunctionType::get(result, {parameter}, false)).getCallee());
        function->setDoesNotThrow();
        function->setWillReturn();
        function->setDoesNotAccessMemory();
        function->setDoesNotFreeMemory();
        function->setNoSync();
        return function;
    };

    for (auto width : Widths)
    {
        declare(vectorNameOf(form, width), FixedVectorType::get(int32, width), FixedVectorType::get(number, width));
    }

    return declare(form.name, int32, number);
}

// the vector forms of a call, as the vectorizer reads them
std::string variantsOf(const Form &form)
{
    std::string variants;
    for (auto width : Widths)
    {
        if (!variants.empty())
        {
            variants += ",";
        }

        variants += (Twine("_ZGV_LLVM_N") + Twine(width) + "v_" + form.name + "(" + vectorNameOf(form, width) + ")").str();
    }

    return variants;
}

const double TwoTo63 = 9223372036854775808.0;
const double TwoTo31 = 2147483648.0;

// `fabs(number) < 2^63`, the test a conversion is under
bool isSizeTest(Value *test, Value *number)
{
    auto *compare = dyn_cast<FCmpInst>(test);
    const APFloat *limit = nullptr;
    return compare && compare->getPredicate() == FCmpInst::FCMP_OLT && match(compare->getOperand(0), m_FAbs(m_Specific(number))) &&
           match(compare->getOperand(1), m_APFloat(limit)) && limit->isExactlyValue(TwoTo63);
}

// The conversion as it is written with no vector: through 64 bits, 0 for what does not fit them
Value *exact(IRBuilder<> &builder, const Form &form, Value *number)
{
    if (form.rounding != Rounding::None)
    {
        number = builder.CreateUnaryIntrinsic(form.rounding == Rounding::Floor ? Intrinsic::floor : Intrinsic::ceil, number);
    }

    auto *wide = builder.CreateFPToSI(number, builder.getInt64Ty());
    auto *fits = builder.CreateFCmpOLT(builder.CreateUnaryIntrinsic(Intrinsic::fabs, number),
                                       ConstantFP::get(number->getType(), TwoTo63));
    auto *module = builder.GetInsertBlock()->getModule();
    auto wrap = module->getOrInsertFunction(ts::NumberWrapPass::Name, FunctionType::get(builder.getInt32Ty(), {number->getType()}, false));
    ts::NumberWrapPass::declare(*module);
    return builder.CreateSelect(fits, builder.CreateTrunc(wide, builder.getInt32Ty()), builder.CreateCall(wrap, {number}));
}

// the call that gives a number of 2^63 or more as an integer
bool isWrapOf(Value *value, Value *number)
{
    auto *call = dyn_cast<CallInst>(value);
    return call && call->getCalledFunction() && call->getCalledFunction()->getName() == ts::NumberWrapPass::Name &&
           call->getArgOperand(0) == number;
}

// what is read where the number does not fit, for a part of the 64-bit integer: the same part of the wrapped one
// (or 0, as a conversion written before #2532 has it)
bool isOtherSideOf(Value *other, Instruction *part, Value *number)
{
    if (match(other, m_Zero()) || match(other, m_PosZeroFP()))
    {
        return true;
    }

    if (isa<TruncInst>(part))
    {
        Value *narrowed = nullptr;
        return part->getType()->isIntegerTy(32) ? isWrapOf(other, number)
                                                : match(other, m_Trunc(m_Value(narrowed))) && other->getType() == part->getType() &&
                                                      isWrapOf(narrowed, number);
    }

    Value *widened = nullptr;
    return match(other, m_SExt(m_Value(widened))) && other->getType() == part->getType() && isWrapOf(widened, number);
}

// A conversion found in a loop: the 64-bit integer, and what of it is read under the test of its size
struct Conversion
{
    FPToSIInst *wide;
    Value *number;
    const Form *form;
    SmallVector<std::pair<SelectInst *, Instruction *>, 2> reads;
};

// A part of the 64-bit integer that the 32-bit one gives: its low bits, or its low 32 with their sign (an index);
// null for anything else
Instruction *partOf(Instruction *wide, User *user)
{
    auto *part = dyn_cast<Instruction>(user);
    if (!part)
    {
        return nullptr;
    }

    if (isa<TruncInst>(part))
    {
        return part->getType()->getIntegerBitWidth() <= 32 ? part : nullptr;
    }

    if (!match(part, m_Shl(m_Specific(wide), m_SpecificInt(32))) || !part->hasOneUse())
    {
        return nullptr;
    }

    auto *withSign = dyn_cast<Instruction>(*part->user_begin());
    return withSign && match(withSign, m_AShr(m_Specific(part), m_SpecificInt(32))) ? withSign : nullptr;
}

bool write(Function &function, LoopInfo &loops)
{
    SmallVector<Conversion, 8> found;
    for (auto &instruction : instructions(function))
    {
        auto *wide = dyn_cast<FPToSIInst>(&instruction);
        auto *loop = wide ? loops.getLoopFor(wide->getParent()) : nullptr;
        if (!loop || !loop->isInnermost() || !wide->getType()->isIntegerTy(64) || !wide->getOperand(0)->getType()->isDoubleTy())
        {
            continue;
        }

        Conversion conversion{wide, wide->getOperand(0), &Forms[0], {}};
        // every read of it: a part of the integer, under the test of the number's size, 0 otherwise
        auto isRead = [&](User *user, Instruction *value, Instruction *part) {
            auto *read = dyn_cast<SelectInst>(user);
            if (!read || read->getTrueValue() != value || read->getCondition() == value ||
                !isSizeTest(read->getCondition(), conversion.number))
            {
                return false;
            }

            auto *other = read->getFalseValue();
            if (value == part)
            {
                return isOtherSideOf(other, part, conversion.number);
            }

            // (the part made a number again or wider: the other side the same way)
            auto *carried = dyn_cast<CastInst>(other);
            return match(other, m_Zero()) || match(other, m_PosZeroFP()) ||
                   (carried && carried->getOpcode() == cast<CastInst>(value)->getOpcode() && carried->getType() == value->getType() &&
                    isOtherSideOf(carried->getOperand(0), part, conversion.number));
        };
        auto all = true;
        for (auto *user : wide->users())
        {
            auto *part = partOf(wide, user);
            if (!part)
            {
                all = false;
                break;
            }

            // (or the part made a number again, or wider: `o[i] = a[i] | 0` of a number[] - 0 stays 0 through it)
            for (auto *partUser : part->users())
            {
                if (isRead(partUser, part, part))
                {
                    conversion.reads.emplace_back(cast<SelectInst>(partUser), part);
                    continue;
                }

                auto *carried = dyn_cast<CastInst>(partUser);
                if (!carried || !(isa<SIToFPInst>(carried) || isa<UIToFPInst>(carried) || isa<SExtInst>(carried) ||
                                  isa<ZExtInst>(carried) || isa<TruncInst>(carried)) ||
                    !all_of(carried->users(), [&](User *user) { return isRead(user, carried, part); }))
                {
                    all = false;
                    break;
                }

                for (auto *user : carried->users())
                {
                    conversion.reads.emplace_back(cast<SelectInst>(user), part);
                }
            }

            if (!all)
            {
                break;
            }
        }

        if (!all || conversion.reads.empty())
        {
            continue;
        }

        // `Math.floor(x)` made an integer, the floor read by nothing else (but the test of its size)
        if (auto *rounded = dyn_cast<IntrinsicInst>(conversion.number))
        {
            auto id = rounded->getIntrinsicID();
            auto onlyHere = all_of(rounded->users(), [&](User *user) {
                return user == wide || isWrapOf(user, rounded) || (match(user, m_FAbs(m_Specific(rounded))) &&
                                        all_of(user->users(), [&](User *test) { return isSizeTest(test, rounded); }));
            });
            if (onlyHere && (id == Intrinsic::floor || id == Intrinsic::ceil || id == Intrinsic::trunc) &&
                loop->contains(rounded->getParent()))
            {
                conversion.form = &Forms[id == Intrinsic::floor ? 1 : id == Intrinsic::ceil ? 2 : 0];
                conversion.number = rounded->getArgOperand(0);
            }
        }

        found.push_back(std::move(conversion));
    }

    SmallVector<WeakTrackingVH, 8> dead;
    for (auto &conversion : found)
    {
        IRBuilder<> builder(conversion.wide);
        auto *call = builder.CreateCall(declarationOf(*function.getParent(), *conversion.form), {conversion.number});
        call->addFnAttr(Attribute::get(function.getContext(), "vector-function-abi-variant", variantsOf(*conversion.form)));
        for (auto &[read, part] : conversion.reads)
        {
            builder.SetInsertPoint(read);
            auto *value = cast<Instruction>(read->getTrueValue());
            Value *same = isa<TruncInst>(part) ? builder.CreateTrunc(call, part->getType()) : builder.CreateSExt(call, part->getType());
            read->replaceAllUsesWith(value == part ? same : builder.CreateCast(cast<CastInst>(value)->getOpcode(), same, value->getType()));
        }

        // (what was read is gone now, and the 64-bit conversion with it: nothing of it is left for the vectorizer)
        for (auto &[read, part] : conversion.reads)
        {
            dead.push_back(read);
        }
    }

    RecursivelyDeleteTriviallyDeadInstructionsPermissive(dead);
    return !found.empty();
}

// A vector of numbers made integers: all at once when each is inside 32 bits, each by itself when one is not
void expandVector(CallInst *call, const Form &form)
{
    auto *numbers = call->getArgOperand(0);
    auto *type = cast<FixedVectorType>(call->getType());
    IRBuilder<> builder(call);
    auto *inside = builder.CreateFCmpOLT(builder.CreateUnaryIntrinsic(Intrinsic::fabs, numbers),
                                         ConstantFP::get(numbers->getType(), TwoTo31));
    auto *all = builder.CreateAndReduce(inside);
    // (of a number outside 32 bits this is no value: not read then)
    Value *fast = builder.CreateFPToSI(numbers, type);
    if (form.rounding != Rounding::None)
    {
        // the integer towards 0, and one down where the number is below it (one up where above): the wrap of
        // the step from 2^31 - 1 up is the wrap of 2^31 made an integer
        auto *back = builder.CreateSIToFP(fast, numbers->getType());
        auto *step = builder.CreateSExt(form.rounding == Rounding::Floor ? builder.CreateFCmpOLT(numbers, back)
                                                                         : builder.CreateFCmpOGT(numbers, back),
                                        type);
        fast = form.rounding == Rounding::Floor ? builder.CreateAdd(fast, step) : builder.CreateSub(fast, step);
    }

    auto *before = call->getParent();
    auto *each = SplitBlockAndInsertIfThen(builder.CreateNot(all), call->getIterator(), /*Unreachable=*/false,
                                           MDBuilder(call->getContext()).createUnlikelyBranchWeights());
    IRBuilder<> slow(each);
    slow.SetCurrentDebugLocation(call->getDebugLoc());
    Value *exactOnes = PoisonValue::get(type);
    for (unsigned index = 0; index < type->getNumElements(); index++)
    {
        exactOnes = slow.CreateInsertElement(exactOnes, exact(slow, form, slow.CreateExtractElement(numbers, index)), index);
    }

    auto *result = PHINode::Create(type, 2, "integers", call->getIterator());
    result->addIncoming(fast, before);
    result->addIncoming(exactOnes, each->getParent());
    call->replaceAllUsesWith(result);
    call->eraseFromParent();
}

bool expandAll(Function &function)
{
    SmallVector<std::pair<CallInst *, const Form *>, 8> calls;
    for (auto &instruction : instructions(function))
    {
        auto *call = dyn_cast<CallInst>(&instruction);
        auto *callee = call ? call->getCalledFunction() : nullptr;
        if (!callee || !callee->getName().starts_with("__ts_number_"))
        {
            continue;
        }

        for (auto &form : Forms)
        {
            if (callee->getName() == form.name || callee->getName().starts_with((Twine(form.name) + "_v").str()))
            {
                calls.emplace_back(call, &form);
                break;
            }
        }
    }

    for (auto &[call, form] : calls)
    {
        if (call->getType()->isVectorTy())
        {
            expandVector(call, *form);
            continue;
        }

        IRBuilder<> builder(call);
        call->replaceAllUsesWith(exact(builder, *form, call->getArgOperand(0)));
        call->eraseFromParent();
    }

    return !calls.empty();
}

} // namespace

PreservedAnalyses ts::NumberToIntPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    if (expand)
    {
        return expandAll(F) ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }

    // (more code than a conversion)
    if (F.hasOptSize())
    {
        return PreservedAnalyses::all();
    }

    if (!write(F, FAM.getResult<LoopAnalysis>(F)))
    {
        return PreservedAnalyses::all();
    }

    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
}

void ts::NumberWrapPass::declare(Module &module)
{
    if (auto *function = module.getFunction(Name))
    {
        function->setDoesNotThrow();
        function->setWillReturn();
        function->setDoesNotAccessMemory();
        function->setDoesNotFreeMemory();
        function->setNoSync();
        function->addFnAttr(Attribute::Speculatable);
    }
}

namespace
{

// The low 32 bits of the whole number a double of 2^63 or more is: its 53 bits moved up by what its exponent
// says, which leaves nothing in the low 32 from 2^84 on - and for an infinity and a NaN, whose exponent is the largest.
Value *wrapOf(IRBuilder<> &builder, Value *number)
{
    auto *int64 = builder.getInt64Ty();
    auto *bits = builder.CreateBitCast(number, int64);
    auto *exponent = builder.CreateAnd(builder.CreateLShr(bits, 52), 0x7ff);
    // (the number is its 53 bits times 2^(exponent - 1075))
    auto *shift = builder.CreateSub(exponent, ConstantInt::get(int64, 1075));
    auto *digits = builder.CreateOr(builder.CreateAnd(bits, (uint64_t(1) << 52) - 1), uint64_t(1) << 52);
    auto *inside = builder.CreateICmpULT(shift, ConstantInt::get(int64, 32));
    auto *low = builder.CreateTrunc(builder.CreateShl(digits, builder.CreateSelect(inside, shift, ConstantInt::get(int64, 0))),
                                    builder.getInt32Ty());
    low = builder.CreateSelect(inside, low, builder.getInt32(0));
    return builder.CreateSelect(builder.CreateICmpSLT(bits, ConstantInt::get(int64, 0)), builder.CreateNeg(low), low);
}

} // namespace

PreservedAnalyses ts::NumberWrapPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    return writeOut(F) ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

void ts::NumberWrapPass::writeOut(Module &module)
{
    for (auto &function : module)
    {
        writeOut(function);
    }

    if (auto *declared = module.getFunction(Name); declared && declared->use_empty())
    {
        declared->eraseFromParent();
    }
}

bool ts::NumberWrapPass::writeOut(Function &F)
{
    SmallVector<CallInst *, 8> calls;
    for (auto &instruction : instructions(F))
    {
        auto *call = dyn_cast<CallInst>(&instruction);
        auto *callee = call ? call->getCalledFunction() : nullptr;
        if (callee && callee->getName() == Name)
        {
            calls.push_back(call);
        }
    }

    for (auto *call : calls)
    {
        // One side of a choice (as it is, or made narrower or wider on the way), taken when the number does not
        // fit: worked out only then
        SmallVector<CastInst *, 2> casts;
        Instruction *side = call;
        while (side->hasOneUse() && isa<CastInst>(*side->user_begin()) &&
               cast<Instruction>(*side->user_begin())->getParent() == call->getParent())
        {
            side = cast<Instruction>(*side->user_begin());
            casts.push_back(cast<CastInst>(side));
        }

        auto *choice = side->hasOneUse() ? dyn_cast<SelectInst>(*side->user_begin()) : nullptr;
        if (choice && choice->getFalseValue() == side && choice->getTrueValue() != side && choice->getCondition() != side &&
            choice->getParent() == call->getParent() && !choice->getType()->isVectorTy() && !F.hasOptNone() && !F.hasMinSize())
        {
            auto *before = choice->getParent();
            auto *large = SplitBlockAndInsertIfThen(BinaryOperator::CreateNot(choice->getCondition(), "", choice->getIterator()),
                                                    choice->getIterator(), /*Unreachable=*/false,
                                                    MDBuilder(F.getContext()).createUnlikelyBranchWeights());
            IRBuilder<> builder(large);
            builder.SetCurrentDebugLocation(call->getDebugLoc());
            auto *wrapped = wrapOf(builder, call->getArgOperand(0));
            for (auto *made : casts)
            {
                wrapped = builder.CreateCast(made->getOpcode(), wrapped, made->getType());
            }

            auto *result = PHINode::Create(choice->getType(), 2, "", choice->getIterator());
            result->addIncoming(choice->getTrueValue(), before);
            result->addIncoming(wrapped, large->getParent());
            choice->replaceAllUsesWith(result);
            choice->eraseFromParent();
            for (auto *made : reverse(casts))
            {
                made->eraseFromParent();
            }

            call->eraseFromParent();
            continue;
        }

        IRBuilder<> builder(call);
        call->replaceAllUsesWith(wrapOf(builder, call->getArgOperand(0)));
        call->eraseFromParent();
    }

    return !calls.empty();
}

PreservedAnalyses ts::RoundingPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    SmallVector<IntrinsicInst *, 8> calls;
    for (auto &instruction : instructions(F))
    {
        if (auto *call = dyn_cast<IntrinsicInst>(&instruction))
        {
            auto id = call->getIntrinsicID();
            auto *vector = dyn_cast<FixedVectorType>(call->getType());
            if ((id == Intrinsic::trunc || id == Intrinsic::floor || id == Intrinsic::ceil) && vector
                && (vector->getElementType()->isDoubleTy() || vector->getElementType()->isFloatTy()))
            {
                // Math.round is `floor(x)` and a step where `x - floor(x)` is a half or more: there the call
                // measured faster than this form (59 against 76 ms), so it stays
                auto inRound = id == Intrinsic::floor && any_of(call->users(), [&](User *user) {
                    return match(user, m_FSub(m_Specific(call->getArgOperand(0)), m_Specific(call)));
                });
                if (!inRound)
                {
                    calls.push_back(call);
                }
            }
        }
    }

    for (auto *call : calls)
    {
        auto *number = call->getArgOperand(0);
        auto *type = cast<FixedVectorType>(number->getType());
        auto *one = ConstantFP::get(type, 1.0);
        auto *zero = ConstantFP::get(type, 0.0);

        IRBuilder<> builder(call);
        builder.setFastMathFlags(FastMathFlags());
        auto *size = builder.CreateUnaryIntrinsic(Intrinsic::fabs, number);
        // (a NaN is not inside)
        auto *inside = builder.CreateFCmpOLT(size, ConstantFP::get(type, 2147483648.0));
        auto *all = builder.CreateAndReduce(inside);

        Instruction *fastEnd = nullptr;
        Instruction *slowEnd = nullptr;
        SplitBlockAndInsertIfThenElse(all, call->getIterator(), &fastEnd, &slowEnd,
                                      MDBuilder(F.getContext()).createLikelyBranchWeights());
        auto *tail = call->getParent();

        IRBuilder<> fast(fastEnd);
        fast.setFastMathFlags(FastMathFlags());
        auto *integers = fast.CreateFPToSI(number, VectorType::getInteger(type)->getWithNewBitWidth(32));
        // (a number in (-1, 0) is cut to -0)
        Value *result = fast.CreateBinaryIntrinsic(Intrinsic::copysign, fast.CreateSIToFP(integers, type), number);
        if (call->getIntrinsicID() == Intrinsic::floor)
        {
            result = fast.CreateFSub(result, fast.CreateSelect(fast.CreateFCmpOGT(result, number), one, zero));
        }
        else if (call->getIntrinsicID() == Intrinsic::ceil)
        {
            // (-0 - 0 stays -0 where -0 + 0 would not)
            result = fast.CreateFSub(result,
                                     fast.CreateSelect(fast.CreateFCmpOLT(result, number), ConstantFP::get(type, -1.0), zero));
        }

        auto *joined = PHINode::Create(type, 2, "", tail->begin());
        joined->takeName(call);
        call->replaceAllUsesWith(joined);
        call->moveBefore(slowEnd->getIterator());
        joined->addIncoming(result, fastEnd->getParent());
        joined->addIncoming(call, slowEnd->getParent());
    }

    return calls.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
}
