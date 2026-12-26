#include "TypeScript/Pass/LibraryMathPass.h"
#include "TypeScript/Pass/NumberToIntPass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

namespace
{

using Expansion = Value *(*)(IRBuilder<> &, ArrayRef<Value *>);

template <Intrinsic::ID id> Value *unary(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    return builder.CreateUnaryIntrinsic(id, args[0]);
}

template <Intrinsic::ID id> Value *binary(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    return builder.CreateBinaryIntrinsic(id, args[0], args[1]);
}

// JavaScript's ToInt32, as `x | 0` is: the low 32 bits of the whole part; 0 for NaN, the infinities and what no 64 bits hold
Value *toInt32(IRBuilder<> &builder, Value *number)
{
    auto *i32 = builder.getInt32Ty();
    if (auto *cast = dyn_cast<CastInst>(number); cast && (isa<SIToFPInst>(cast) || isa<UIToFPInst>(cast)))
    {
        auto *whole = cast->getOperand(0);
        if (whole->getType()->isIntegerTy() && whole->getType()->getIntegerBitWidth() <= 32)
        {
            return isa<SIToFPInst>(cast) ? builder.CreateSExtOrTrunc(whole, i32) : builder.CreateZExtOrTrunc(whole, i32);
        }
    }

    auto *size = builder.CreateUnaryIntrinsic(Intrinsic::fabs, number);
    auto *held = builder.CreateFCmpOLT(size, ConstantFP::get(number->getType(), 0x1p63));
    auto *whole = builder.CreateTrunc(builder.CreateFPToSI(number, builder.getInt64Ty()), i32);
    // (a number of 2^63 or more wraps round too, #2532)
    auto *module = builder.GetInsertBlock()->getModule();
    auto wrap = module->getOrInsertFunction(ts::NumberWrapPass::Name, FunctionType::get(i32, {number->getType()}, false));
    ts::NumberWrapPass::declare(*module);
    return builder.CreateSelect(held, whole, builder.CreateCall(wrap, {number}));
}

Value *imul(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    auto *left = toInt32(builder, args[0]);
    auto *right = toInt32(builder, args[1]);
    return builder.CreateSIToFP(builder.CreateMul(left, right), args[0]->getType());
}

Value *clz32(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    auto *zeros = builder.CreateBinaryIntrinsic(Intrinsic::ctlz, toInt32(builder, args[0]), builder.getFalse());
    return builder.CreateUIToFP(zeros, args[0]->getType());
}

// a half goes up; -0 for a number in [-0.5, -0]. NaN and the infinities are themselves
Value *roundHalfUp(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    auto *number = args[0];
    auto *type = number->getType();
    auto *down = builder.CreateUnaryIntrinsic(Intrinsic::floor, number);
    auto *up = builder.CreateFCmpOGE(builder.CreateFSub(number, down), ConstantFP::get(type, 0.5));
    auto *rounded = builder.CreateSelect(up, builder.CreateFAdd(down, ConstantFP::get(type, 1.0)), down);
    // (only a 0 can have another sign than the number)
    return builder.CreateBinaryIntrinsic(Intrinsic::copysign, rounded, number);
}

// 1, -1, or the number itself: 0, -0, NaN
Value *sign(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    auto *type = args[0]->getType();
    auto *zero = ConstantFP::get(type, 0.0);
    auto *negative = builder.CreateSelect(builder.CreateFCmpOLT(args[0], zero), ConstantFP::get(type, -1.0), args[0]);
    return builder.CreateSelect(builder.CreateFCmpOGT(args[0], zero), ConstantFP::get(type, 1.0), negative);
}

Value *fround(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    return builder.CreateFPExt(builder.CreateFPTrunc(args[0], builder.getFloatTy()), args[0]->getType());
}

Value *isNaN(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    return builder.CreateFCmpUNO(args[0], args[0]);
}

Value *isFinite(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    auto *size = builder.CreateUnaryIntrinsic(Intrinsic::fabs, args[0]);
    return builder.CreateFCmpOLT(size, ConstantFP::getInfinity(args[0]->getType()));
}

Value *isInteger(IRBuilder<> &builder, ArrayRef<Value *> args)
{
    auto *whole = builder.CreateFCmpOEQ(builder.CreateUnaryIntrinsic(Intrinsic::trunc, args[0]), args[0]);
    return builder.CreateAnd(isFinite(builder, args), whole);
}

struct LibraryFunction
{
    Expansion expand;
    unsigned arguments;
    bool isTest;
};

const StringMap<LibraryFunction> &libraryFunctions()
{
    static const StringMap<LibraryFunction> functions{
        {"Math.sqrt", {unary<Intrinsic::sqrt>, 1, false}},
        {"Math.abs", {unary<Intrinsic::fabs>, 1, false}},
        {"Math.floor", {unary<Intrinsic::floor>, 1, false}},
        {"Math.ceil", {unary<Intrinsic::ceil>, 1, false}},
        {"Math.trunc", {unary<Intrinsic::trunc>, 1, false}},
        {"Math.round", {roundHalfUp, 1, false}},
        {"Math.sign", {sign, 1, false}},
        {"Math.fround", {fround, 1, false}},
        {"Math.imul", {imul, 2, false}},
        {"Math.clz32", {clz32, 1, false}},
        // what the library calls C for: as the intrinsic `**` is, `Math.pow(x, 2)` is a multiplication, and a call
        // of constants is folded (#2490)
        {"Math.pow", {binary<Intrinsic::pow>, 2, false}},
        {"Math.sin", {unary<Intrinsic::sin>, 1, false}},
        {"Math.cos", {unary<Intrinsic::cos>, 1, false}},
        {"Math.exp", {unary<Intrinsic::exp>, 1, false}},
        {"Math.log", {unary<Intrinsic::log>, 1, false}},
        {"Number.isNaN", {isNaN, 1, true}},
        {"isNaN", {isNaN, 1, true}},
        {"Number.isFinite", {isFinite, 1, true}},
        {"isFinite", {isFinite, 1, true}},
        {"Number.isInteger", {isInteger, 1, true}},
    };

    return functions;
}

// the library's own, of numbers: not one the program defines
const LibraryFunction *libraryFunctionOf(const CallBase &call)
{
    auto *callee = call.getCalledFunction();
    if (!callee || !callee->isDeclaration())
    {
        return nullptr;
    }

    auto found = libraryFunctions().find(callee->getName());
    if (found == libraryFunctions().end())
    {
        return nullptr;
    }

    auto &function = found->second;
    auto rightResult = function.isTest ? call.getType()->isIntegerTy(1) : call.getType()->isDoubleTy();
    return rightResult && call.arg_size() == function.arguments &&
                   all_of(call.args(), [](const Use &arg) { return arg->getType()->isDoubleTy(); })
               ? &function
               : nullptr;
}

} // namespace

PreservedAnalyses ts::LibraryMathPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    SmallVector<CallBase *, 8> calls;
    for (auto &instruction : instructions(F))
    {
        if (auto *call = dyn_cast<CallBase>(&instruction); call && libraryFunctionOf(*call))
        {
            calls.push_back(call);
        }
    }

    if (calls.empty())
    {
        return PreservedAnalyses::all();
    }

    for (auto *call : calls)
    {
        auto *function = libraryFunctionOf(*call);
        // in a function that lets go of something when a call throws
        if (auto *invoke = dyn_cast<InvokeInst>(call))
        {
            call = changeToCall(invoke);
        }

        IRBuilder<> builder(call);
        SmallVector<Value *, 2> args(call->args());
        call->replaceAllUsesWith(function->expand(builder, args));
        call->eraseFromParent();
    }

    return PreservedAnalyses::none();
}
