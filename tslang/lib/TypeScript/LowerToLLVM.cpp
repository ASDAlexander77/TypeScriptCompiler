#include "TypeScript/Config.h"
#include "TypeScript/DataStructs.h"
#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "mlir/Analysis/DataLayoutAnalysis.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"

#ifdef ENABLE_ASYNC
#include "mlir/Conversion/AsyncToLLVM/AsyncToLLVM.h"
#endif
#include "mlir/Pass/Pass.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/xxhash.h"
#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/IR/DIBuilder.h"

#include "TypeScript/TypeScriptPassContext.h"
#include "TypeScript/LowerToLLVMLogic.h"
#include "TypeScript/LowerToLLVM/LLVMDebugInfo.h"
#include "TypeScript/LowerToLLVM/LLVMDebugInfoFixer.h"
#include "TypeScript/LowerToLLVM/ArrayLayout.h"
#include "TypeScript/LowerToLLVM/AliasTags.h"

// OWN_IMMORTAL_GLOBAL_ATTR_NAME, own_facts::regionYieldsDefault
#include "OwnershipFacts.h"

#include "scanner_enums.h"

#define DISABLE_SWITCH_STATE_PASS 1
#define ENABLE_MLIR_INIT

#define DEBUG_TYPE "llvm"

using namespace mlir;
using namespace ::typescript;
namespace mlir_ts = mlir::typescript;

//===----------------------------------------------------------------------===//
// TypeScriptToLLVM RewritePatterns
//===----------------------------------------------------------------------===//

namespace
{
struct TsLlvmContext
{
    TsLlvmContext(CompileOptions& compileOptions) : compileOptions(compileOptions) {};

    CompileOptions& compileOptions;

    // the priority of the next global's own constructor, above every one MLIRGen made: LLVM leaves
    // the order of equal priorities undefined, and a global may read one made before it (#446)
    int64_t nextGlobalConstructorPriority = LAST_GLOBAL_CONSTRUCTOR_PRIORITY;

    // the calls put into __mlir_gctors so far, with their priorities, to keep them in that order
    std::vector<std::pair<int64_t, mlir::Operation *>> globalConstructorCalls;

    // the module launches GPU kernels (a `__tslang_gpu_launch...` stub): -mm=own's growth of an array on a write past
    // its end is then a call of a function of its own, `.array_grow.own.<type>`, which tslang/gpu.cpp makes the
    // GPU's trap in what a kernel runs, as the other models' `.array_grow.<type>`
    bool launchesGpuKernels = false;
};

template <typename OpTy> class TsLlvmPattern : public OpConversionPattern<OpTy>
{
  public:
    using Adaptor = typename OpTy::Adaptor;

    TsLlvmPattern<OpTy>(mlir::LLVMTypeConverter &llvmTypeConverter, MLIRContext *context, TsLlvmContext *tsLlvmContext,
                        PatternBenefit benefit = 1)
        : OpConversionPattern<OpTy>::OpConversionPattern(llvmTypeConverter, context, benefit),
          tsLlvmContext(tsLlvmContext)
    {
    }

  protected:
    TsLlvmContext *tsLlvmContext;
};

class ConvertFOpLowering : public TsLlvmPattern<mlir_ts::ConvertFOp>
{
  public:
    using TsLlvmPattern<mlir_ts::ConvertFOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ConvertFOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto loc = op->getLoc();

        auto i8PtrTy = th.getPtrType();
        auto llvmI32Type = tch.convertType(th.getI32Type());
        auto llvmIndexType = tch.convertType(rewriter.getIndexType());

        // the target's CRT, not the host's: sprintf_s is MSVC only
        auto sprintfFuncOp = ch.getOrInsertFunction(
            tsLlvmContext->compileOptions.isWindows ? "sprintf_s" : "snprintf",
            th.getFunctionType(rewriter.getI32Type(), {th.getPtrType(), llvmIndexType, th.getPtrType()}, true));

        auto bufferSizeValue = transformed.getBufferSize();
        auto newStringValue = ch.StringAlloc(bufferSizeValue);

        auto formatSpecifierValue = transformed.getFormat();

        SmallVector<mlir::Value> values;
        values.push_back(newStringValue);
        values.push_back(bufferSizeValue);
        values.push_back(formatSpecifierValue);
        for (auto inputVal : transformed.getInputs()) values.push_back(inputVal);

        rewriter.create<LLVM::CallOp>(loc, sprintfFuncOp, values);
        ch.setStringLength(loc, newStringValue, ch.measureText(loc, newStringValue));

        // Notify the rewriter that this operation has been removed.
        rewriter.replaceOp(op, newStringValue);

        return success();
    }
};

class AssertOpLowering : public TsLlvmPattern<mlir_ts::AssertOp>
{
  public:
    using TsLlvmPattern<mlir_ts::AssertOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AssertOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeConverterHelper tch(getTypeConverter());
        AssertLogic al(op, rewriter, tch, op->getLoc(), tsLlvmContext->compileOptions);
        return al.logic(transformed.getArg(), op.getMsg().str(), transformed.getMessage());
    }
};

// A string that is null reads as "null" where its text is used, as it prints and concatenates in
// JS; handed to puts/strlen as it is, it was a crash. The conversion to string keeps it null, so
// `let s: string = maybeNull` is still null afterwards.
static mlir::Value nullStringAsText(mlir::Location loc, mlir::Value text, ConversionPatternRewriter &rewriter,
                                    TypeConverterHelper &tch)
{
    auto ptrType = text.getType();
    auto strType = mlir_ts::StringType::get(rewriter.getContext());
    mlir::Value nullText = rewriter.create<mlir_ts::DialectCastOp>(
        loc, tch.convertType(strType), rewriter.create<mlir_ts::ConstantOp>(loc, strType, rewriter.getStringAttr(NULL_NAME)));
    auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, ptrType);
    auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, text, nullPtr);
    return rewriter.create<LLVM::SelectOp>(loc, isNull, nullText, text);
}

static bool isInsidePresplitCoroutine(mlir::Operation *op);

// A function with Windows exception funclets: a variable-size alloca in it moves the stack, and an exception
// thrown by a call in a catch and caught by a typed catch of the same function then has the CRT write its catch
// object at the wrong address (a crash, or the wrong value).
static bool isInsideFunctionWithFunclets(mlir::Operation *op, const CompileOptions &compileOptions)
{
    if (!compileOptions.isWindows)
    {
        return false;
    }

    if (auto llvmFuncOp = op->getParentOfType<LLVM::LLVMFuncOp>())
    {
        return llvmFuncOp.getPersonality().has_value();
    }

    auto funcOp = op->getParentOfType<mlir_ts::FuncOp>();
    return funcOp && funcOp.getPersonality().value_or(false);
}

class PrintOpLowering : public TsLlvmPattern<mlir_ts::PrintOp>
{
  public:
    using TsLlvmPattern<mlir_ts::PrintOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::PrintOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        CastLogicHelper castLogic(op, rewriter, tch, tsLlvmContext->compileOptions);

        auto loc = op->getLoc();

        auto i8PtrType = th.getPtrType();
        auto ptrType = th.getPtrType();

        // Get a symbol reference to the puts function, inserting it if necessary.
        // Note: declared as returning void (not the libc i32) to match the signature MLIR's
        // cf.assert-to-LLVM lowering expects when it reserves/looks up "puts" for its own use.
        // A library on Windows writes with the program's stdout, not with the one of the CRT it carries, which
        // left its lines behind the program's in an executable and lost them under the JIT (#1997,
        // TypeScriptAsyncRuntime/ProgramOutput.cpp).
        auto &compileOptions = tsLlvmContext->compileOptions;
        auto putsName = compileOptions.isDLL && compileOptions.isWindows && !compileOptions.isWasm
                            ? "__tslang_library_puts"
                            : "puts";
        auto putsFuncOp = ch.getOrInsertFunction(putsName, th.getFunctionType(th.getVoidType(), ptrType, false));

        auto strType = mlir_ts::StringType::get(rewriter.getContext());

        SmallVector<mlir::Value> values;
        mlir::Value spaceString;
        for (auto item : transformed.getInputs())
        {
            assert(item.getType() == i8PtrType);
            if (values.size() > 0)
            {
                if (!spaceString)
                {
                    spaceString = rewriter.create<mlir_ts::ConstantOp>(loc, strType, rewriter.getStringAttr(" "));
                }

                values.push_back(spaceString);
            }

            values.push_back(item);
        }

        auto size = values.size();
        if (size > 1 && (isInsidePresplitCoroutine(op) || isInsideFunctionWithFunclets(op, tsLlvmContext->compileOptions)))
        {
            // the line on the heap, let go once written: no variable-size alloca where one breaks (see above)
            mlir::Value result =
                rewriter.create<mlir_ts::StringConcatOp>(loc, strType, values, rewriter.getBoolAttr(false));

            mlir::Value valueAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(strType), result);
            mlir::Value valueAsPtr = rewriter.create<LLVM::BitcastOp>(loc, ptrType, valueAsLLVMType);

            rewriter.create<LLVM::CallOp>(loc, putsFuncOp, valueAsPtr);

            ch.MemoryFree(valueAsPtr);
        }
        else if (size > 1)
        {
            // TODO: review, why we need stack recovery here
            auto stack = rewriter.create<LLVM::StackSaveOp>(loc, i8PtrType);

            mlir::Value result =
                rewriter.create<mlir_ts::StringConcatOp>(loc, strType, values, rewriter.getBoolAttr(true));

            mlir::Value valueAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(strType), result);
            mlir::Value valueAsPtr = rewriter.create<LLVM::BitcastOp>(loc, ptrType, valueAsLLVMType);

            rewriter.create<LLVM::CallOp>(loc, putsFuncOp, valueAsPtr);

            rewriter.create<LLVM::StackRestoreOp>(loc, stack);
        }
        else if (size == 0)
        {
            mlir::Value valueAsPtr = rewriter.create<mlir_ts::ConstantOp>(loc, strType, rewriter.getStringAttr(""));
            mlir::Value valueAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(strType), valueAsPtr);
            rewriter.create<LLVM::CallOp>(loc, putsFuncOp, valueAsLLVMType);
        }
        else
        {
            mlir::Value valueAsPtr = rewriter.create<LLVM::BitcastOp>(loc, ptrType, values.front());
            rewriter.create<LLVM::CallOp>(loc, putsFuncOp, nullStringAsText(loc, valueAsPtr, rewriter, tch));
        }

        // Notify the rewriter that this operation has been removed.
        rewriter.eraseOp(op);

        return success();
    }
};

class ParseIntOpLowering : public TsLlvmPattern<mlir_ts::ParseIntOp>
{
  public:
    using TsLlvmPattern<mlir_ts::ParseIntOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ParseIntOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        CodeLogicHelper clh(op, rewriter);

        auto loc = op->getLoc();

        // Always `strtoll`, base 10 unless one is given: `long long` is 64 bits on every target,
        // while `strtol` returns a `long`, 64 bits on Linux and 32 on Windows, and `atoi` leaves a
        // value out of range undefined. strtoll saturates at the i64 range.
        auto i8PtrTy = th.getPtrType();
        auto i64Type = rewriter.getI64Type();
        auto parseIntFuncOp = ch.getOrInsertFunction(
            "strtoll", th.getFunctionType(i64Type, {i8PtrTy, th.getPtrType(), rewriter.getI32Type()}));
        auto nullOp = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        mlir::Value base = transformed.getBase() ? transformed.getBase() : clh.createI32ConstantOf(10);
        mlir::Value text = transformed.getArg();
        // BigInt("0x1f"), BigInt("0b101"), BigInt("0o7"): the digits after the prefix in its base, as JavaScript reads them
        // (#1900: they were 0, base 10 reading the "0"). Past the white space strspn measures; "010" stays 10
        if (!transformed.getBase() && isa<mlir_ts::BigIntType>(op.getType()))
        {
            auto i8Ty = rewriter.getI8Type();
            auto spaces = ch.getOrCreateGlobalString(std::string(" \t\n\r\v\f"));
            auto strspnType = th.getFunctionType(getTypeConverter()->convertType(rewriter.getIndexType()), {i8PtrTy, i8PtrTy});
            mlir::Value skipped = ch.callOrInsertFunction(loc, "strspn", strspnType, ValueRange{text, spaces}).getResult();
            mlir::Value start = rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, i8Ty, text, ValueRange{skipped});
            mlir::Value first = rewriter.create<LLVM::LoadOp>(loc, i8Ty, start);
            auto isZero = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, first, clh.createI8ConstantOf('0'));
            // (the second character read only after a "0": else the first again, never past the end)
            mlir::Value secondAt = rewriter.create<LLVM::SelectOp>(
                loc, isZero, rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, i8Ty, start, ArrayRef<LLVM::GEPArg>{1}), start);
            mlir::Value second = rewriter.create<LLVM::OrOp>(loc, rewriter.create<LLVM::LoadOp>(loc, i8Ty, secondAt),
                                                              clh.createI8ConstantOf(0x20));
            auto is = [&](char c) {
                return rewriter.create<LLVM::AndOp>(
                    loc, isZero, rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, second, clh.createI8ConstantOf(c)));
            };
            auto isHex = is('x');
            auto isBinary = is('b');
            auto isOctal = is('o');
            mlir::Value prefixed = rewriter.create<LLVM::OrOp>(loc, rewriter.create<LLVM::OrOp>(loc, isHex, isBinary), isOctal);
            base = rewriter.create<LLVM::SelectOp>(loc, isHex, clh.createI32ConstantOf(16), base);
            base = rewriter.create<LLVM::SelectOp>(loc, isBinary, clh.createI32ConstantOf(2), base);
            base = rewriter.create<LLVM::SelectOp>(loc, isOctal, clh.createI32ConstantOf(8), base);
            text = rewriter.create<LLVM::SelectOp>(
                loc, prefixed, rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, i8Ty, start, ArrayRef<LLVM::GEPArg>{2}), text);
        }

        mlir::Value parsed =
            rewriter.create<LLVM::CallOp>(loc, parseIntFuncOp, ValueRange{text, nullOp, base}).getResult();

        // A result narrower than 64 bits saturates at its own range, as strtoll does at i64's
        auto resultType = getTypeConverter()->convertType(op.getType());
        auto width = resultType.isIntOrFloat() ? resultType.getIntOrFloatBitWidth() : 64;
        if (width < 64)
        {
            auto maxValue = rewriter.create<LLVM::ConstantOp>(
                loc, i64Type, rewriter.getI64IntegerAttr(llvm::APInt::getSignedMaxValue(width).getSExtValue()));
            auto minValue = rewriter.create<LLVM::ConstantOp>(
                loc, i64Type, rewriter.getI64IntegerAttr(llvm::APInt::getSignedMinValue(width).getSExtValue()));
            parsed = rewriter.create<LLVM::SMinOp>(loc, parsed, maxValue);
            parsed = rewriter.create<LLVM::SMaxOp>(loc, parsed, minValue);
            parsed = rewriter.create<LLVM::TruncOp>(loc, resultType, parsed);
        }

        rewriter.replaceOp(op, parsed);

        return success();
    }
};

// `f64 __ts_string_to_number(ptr s, i1 whole)`, internal to the module: a string read as a number, as JavaScript
// reads one. `whole` (Number(s), +s, a cast): white space around it is skipped, "" is 0, and anything left
// over is NaN (`Number("12px")`). Else (parseFloat): the longest number at its start, NaN where there is none
// (`parseFloat("abc")`; strtod gave 0 for both). A null string is NaN, or 0 when whole (Number(null)). The
// reading itself is strtod's (hexadecimal, "Infinity", an exponent, more than 15 digits).
//
// The numbers most strings hold, a sign, up to 15 digits and a point among them ("42", "-3.25", "0.001"), are read here
// (#2480): the digits as an integer, divided by the power of ten of those after the point. Both are below 2^53, so
// each is exactly a double and the one division rounds as strtod does: the same double, a fifth of the time (strtod
// takes the locale, and its lock, on each call).
static LLVM::LLVMFuncOp getOrCreateStringToNumberRoutine(Operation *op, ConversionPatternRewriter &rewriter,
                                                        const TypeConverter *typeConverter, CompileOptions &compileOptions)
{
    constexpr auto name = "__ts_string_to_number";
    auto parentModule = op->getParentOfType<ModuleOp>();
    if (auto existing = LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
    {
        return existing;
    }

    TypeHelper th(rewriter);
    LLVMCodeHelper ch(op, rewriter, typeConverter, compileOptions);
    CodeLogicHelper clh(op, rewriter);
    auto ptrTy = th.getPtrType();
    auto i8Ty = th.getI8Type();
    auto i1Ty = rewriter.getI1Type();
    auto f64Ty = rewriter.getF64Type();
    auto noLoc = mlir::UnknownLoc::get(rewriter.getContext());
    auto strtodType = th.getFunctionType(f64Ty, {ptrTy, ptrTy});

    OpBuilder::InsertionGuard insertGuard(rewriter);
    rewriter.setInsertionPointToStart(parentModule.getBody());

    auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, noLoc, name,
        th.getFunctionType(f64Ty, {ptrTy, i1Ty}), LLVM::Linkage::Internal);

    auto *entry = funcOp.addEntryBlock(rewriter);
    auto &body = funcOp.getBody();
    auto str = entry->getArgument(0);
    auto whole = entry->getArgument(1);

    auto newBlock = [&](TypeRange types = {}) {
        SmallVector<mlir::Location> locs(types.size(), noLoc);
        return rewriter.createBlock(&body, body.end(), types, locs);
    };
    auto icmp = [&](LLVM::ICmpPredicate predicate, mlir::Value l, mlir::Value r) -> mlir::Value {
        return rewriter.create<LLVM::ICmpOp>(noLoc, predicate, l, r);
    };
    auto charAt = [&](mlir::Value p) -> mlir::Value { return rewriter.create<LLVM::LoadOp>(noLoc, i8Ty, p); };
    auto next = [&](mlir::Value p) -> mlir::Value {
        return rewriter.create<LLVM::GEPOp>(noLoc, ptrTy, i8Ty, p, ArrayRef<LLVM::GEPArg>{1});
    };
    // ' ', and '\t' to '\r'
    auto isSpace = [&](mlir::Value c) -> mlir::Value {
        auto space = icmp(LLVM::ICmpPredicate::eq, c, clh.createI8ConstantOf(' '));
        auto fromTab = icmp(LLVM::ICmpPredicate::uge, c, clh.createI8ConstantOf('\t'));
        auto toCr = icmp(LLVM::ICmpPredicate::ule, c, clh.createI8ConstantOf('\r'));
        mlir::Value control = rewriter.create<LLVM::AndOp>(noLoc, fromTab, toCr);
        return rewriter.create<LLVM::OrOp>(noLoc, space, control);
    };
    auto nan = [&]() { return clh.createF64ConstantOf(std::numeric_limits<double>::quiet_NaN()); };
    auto zeroOrNaN = [&]() -> mlir::Value {
        return rewriter.create<LLVM::SelectOp>(noLoc, whole, clh.createF64ConstantOf(0.0), nan());
    };

    auto *nullBlock = newBlock();
    auto *notNullBlock = newBlock();
    auto *skipBlock = newBlock({ptrTy});
    auto *skipNextBlock = newBlock();
    auto *startBlock = newBlock();
    auto *readBlock = newBlock();
    auto *nothingBlock = newBlock();
    auto *readSomethingBlock = newBlock();
    auto *returnValueBlock = newBlock({f64Ty});
    auto *trailBlock = newBlock({ptrTy, f64Ty});
    auto *strtodBlock = newBlock();
    auto *plainBlock = newBlock();
    auto *wholeDigitBlock = newBlock({ptrTy, rewriter.getI64Type(), rewriter.getI64Type()});
    auto *wholeNextBlock = newBlock();
    auto *wholeEndBlock = newBlock();
    auto *fractionDigitBlock = newBlock({ptrTy, rewriter.getI64Type(), rewriter.getI64Type(), rewriter.getI64Type()});
    auto *fractionNextBlock = newBlock();
    auto *plainEndBlock = newBlock({ptrTy, rewriter.getI64Type(), rewriter.getI64Type(), rewriter.getI64Type()});
    auto *plainValueBlock = newBlock();
    auto *radixBlock = newBlock();
    auto *radixReadBlock = newBlock();
    auto *trailNextBlock = newBlock();
    auto *trailEndBlock = newBlock();
    auto *nanBlock = newBlock();

    // entry: the end strtod reports, then a null string
    rewriter.setInsertionPointToEnd(entry);
    auto endSlot = rewriter.create<LLVM::AllocaOp>(noLoc, ptrTy, ptrTy, clh.createI32ConstantOf(1));
    auto nullPtr = rewriter.create<LLVM::ZeroOp>(noLoc, ptrTy);
    rewriter.create<LLVM::CondBrOp>(noLoc, icmp(LLVM::ICmpPredicate::eq, str, nullPtr), nullBlock, notNullBlock);

    rewriter.setInsertionPointToEnd(nullBlock);
    rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{zeroOrNaN()});

    rewriter.setInsertionPointToEnd(notNullBlock);
    rewriter.create<LLVM::BrOp>(noLoc, ValueRange{str}, skipBlock);

    // the white space before it
    rewriter.setInsertionPointToEnd(skipBlock);
    mlir::Value p = skipBlock->getArgument(0);
    auto pChar = charAt(p);
    rewriter.create<LLVM::CondBrOp>(noLoc, isSpace(pChar), skipNextBlock, startBlock);

    rewriter.setInsertionPointToEnd(skipNextBlock);
    rewriter.create<LLVM::BrOp>(noLoc, ValueRange{next(p)}, skipBlock);

    // nothing but white space: 0 when whole ("" and "  "), else NaN
    rewriter.setInsertionPointToEnd(startBlock);
    rewriter.create<LLVM::CondBrOp>(noLoc, icmp(LLVM::ICmpPredicate::eq, pChar, clh.createI8ConstantOf(0)), nothingBlock,
                                    readBlock);

    rewriter.setInsertionPointToEnd(nothingBlock);
    rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{zeroOrNaN()});

    // "0b101", "0o17" (whole only: parseFloat reads the "0"): the digits in base 2 or 8, as JavaScript reads them; they
    // were NaN, strtod reading only hexadecimal (#1854)
    rewriter.setInsertionPointToEnd(readBlock);
    auto lowerSecond = rewriter.create<LLVM::OrOp>(noLoc, charAt(next(p)), clh.createI8ConstantOf(0x20));
    auto isBinary = icmp(LLVM::ICmpPredicate::eq, lowerSecond, clh.createI8ConstantOf('b'));
    auto isOctal = icmp(LLVM::ICmpPredicate::eq, lowerSecond, clh.createI8ConstantOf('o'));
    mlir::Value radixPrefix = rewriter.create<LLVM::AndOp>(
        noLoc, icmp(LLVM::ICmpPredicate::eq, pChar, clh.createI8ConstantOf('0')), rewriter.create<LLVM::OrOp>(noLoc, isBinary, isOctal));
    radixPrefix = rewriter.create<LLVM::AndOp>(noLoc, radixPrefix, whole);
    rewriter.create<LLVM::CondBrOp>(noLoc, radixPrefix, radixBlock, plainBlock);

    // a sign, digits, a point, digits
    {
        auto i64 = rewriter.getI64Type();
        rewriter.setInsertionPointToEnd(plainBlock);
        auto ten = clh.createI64ConstantOf(10);
        auto one = clh.createI64ConstantOf(1);
        // the digit a character is, and whether it is one
        auto digitOf = [&](mlir::Value c, mlir::Value &isDigit) -> mlir::Value {
            mlir::Value digit = rewriter.create<LLVM::SubOp>(noLoc, c, clh.createI8ConstantOf('0'));
            isDigit = icmp(LLVM::ICmpPredicate::ult, digit, clh.createI8ConstantOf(10));
            return rewriter.create<LLVM::ZExtOp>(noLoc, i64, digit);
        };
        auto appended = [&](mlir::Value digits, mlir::Value digit) -> mlir::Value {
            mlir::Value shifted = rewriter.create<LLVM::MulOp>(noLoc, digits, ten);
            return rewriter.create<LLVM::AddOp>(noLoc, shifted, digit);
        };

        auto isNegative = icmp(LLVM::ICmpPredicate::eq, pChar, clh.createI8ConstantOf('-'));
        mlir::Value isSigned = rewriter.create<LLVM::OrOp>(noLoc, isNegative,
                                                           icmp(LLVM::ICmpPredicate::eq, pChar, clh.createI8ConstantOf('+')));
        mlir::Value firstDigitAt = rewriter.create<LLVM::SelectOp>(noLoc, isSigned, next(p), p);
        auto zero = clh.createI64ConstantOf(0);
        rewriter.create<LLVM::BrOp>(noLoc, ValueRange{firstDigitAt, zero, zero}, wholeDigitBlock);

        // (digits, and how many: more than 15 are no longer exact, and are left to strtod below - the integer may have
        // wrapped by then, and is not used)
        rewriter.setInsertionPointToEnd(wholeDigitBlock);
        mlir::Value at = wholeDigitBlock->getArgument(0);
        mlir::Value digits = wholeDigitBlock->getArgument(1);
        mlir::Value count = wholeDigitBlock->getArgument(2);
        auto wholeChar = charAt(at);
        mlir::Value isDigit;
        auto digit = digitOf(wholeChar, isDigit);
        rewriter.create<LLVM::CondBrOp>(noLoc, isDigit, wholeNextBlock, wholeEndBlock);

        rewriter.setInsertionPointToEnd(wholeNextBlock);
        mlir::Value nextCount = rewriter.create<LLVM::AddOp>(noLoc, count, one);
        rewriter.create<LLVM::BrOp>(noLoc, ValueRange{next(at), appended(digits, digit), nextCount}, wholeDigitBlock);

        rewriter.setInsertionPointToEnd(wholeEndBlock);
        rewriter.create<LLVM::CondBrOp>(noLoc, icmp(LLVM::ICmpPredicate::eq, wholeChar, clh.createI8ConstantOf('.')),
                                        fractionDigitBlock, ValueRange{next(at), digits, count, one},
                                        plainEndBlock, ValueRange{at, digits, count, one});

        // (the power of ten of the digits after the point, beside them)
        rewriter.setInsertionPointToEnd(fractionDigitBlock);
        at = fractionDigitBlock->getArgument(0);
        digits = fractionDigitBlock->getArgument(1);
        count = fractionDigitBlock->getArgument(2);
        mlir::Value scale = fractionDigitBlock->getArgument(3);
        digit = digitOf(charAt(at), isDigit);
        rewriter.create<LLVM::CondBrOp>(noLoc, isDigit, fractionNextBlock, ValueRange{}, plainEndBlock,
                                        ValueRange{at, digits, count, scale});

        rewriter.setInsertionPointToEnd(fractionNextBlock);
        nextCount = rewriter.create<LLVM::AddOp>(noLoc, count, one);
        mlir::Value nextScale = rewriter.create<LLVM::MulOp>(noLoc, scale, ten);
        rewriter.create<LLVM::BrOp>(noLoc, ValueRange{next(at), appended(digits, digit), nextCount, nextScale},
                                    fractionDigitBlock);

        // no digit ("abc", "Infinity", "."), too many, or more of a number after them ("1e5", "0x10"): strtod's
        rewriter.setInsertionPointToEnd(plainEndBlock);
        at = plainEndBlock->getArgument(0);
        digits = plainEndBlock->getArgument(1);
        count = plainEndBlock->getArgument(2);
        scale = plainEndBlock->getArgument(3);
        mlir::Value lowerNext = rewriter.create<LLVM::OrOp>(noLoc, charAt(at), clh.createI8ConstantOf(0x20));
        mlir::Value notPlain = rewriter.create<LLVM::OrOp>(noLoc, icmp(LLVM::ICmpPredicate::eq, count, zero),
                                                           icmp(LLVM::ICmpPredicate::ugt, count, clh.createI64ConstantOf(15)));
        notPlain = rewriter.create<LLVM::OrOp>(noLoc, notPlain, icmp(LLVM::ICmpPredicate::eq, lowerNext, clh.createI8ConstantOf('e')));
        notPlain = rewriter.create<LLVM::OrOp>(noLoc, notPlain, icmp(LLVM::ICmpPredicate::eq, lowerNext, clh.createI8ConstantOf('x')));
        rewriter.create<LLVM::CondBrOp>(noLoc, notPlain, strtodBlock, plainValueBlock);

        rewriter.setInsertionPointToEnd(plainValueBlock);
        mlir::Value digitsValue = rewriter.create<LLVM::UIToFPOp>(noLoc, f64Ty, digits);
        mlir::Value scaleValue = rewriter.create<LLVM::UIToFPOp>(noLoc, f64Ty, scale);
        mlir::Value plain = rewriter.create<LLVM::FDivOp>(noLoc, digitsValue, scaleValue);
        mlir::Value negated = rewriter.create<LLVM::FNegOp>(noLoc, plain);
        plain = rewriter.create<LLVM::SelectOp>(noLoc, isNegative, negated, plain);
        rewriter.create<LLVM::CondBrOp>(noLoc, whole, trailBlock, ValueRange{at, plain}, returnValueBlock, ValueRange{plain});
    }

    // a digit must follow the prefix (strtoull would take white space and a sign there)
    rewriter.setInsertionPointToEnd(radixBlock);
    mlir::Value digits = rewriter.create<LLVM::GEPOp>(noLoc, ptrTy, i8Ty, p, ArrayRef<LLVM::GEPArg>{2});
    auto firstDigit = charAt(digits);
    mlir::Value isDigit = rewriter.create<LLVM::AndOp>(noLoc, icmp(LLVM::ICmpPredicate::uge, firstDigit, clh.createI8ConstantOf('0')),
                                                       icmp(LLVM::ICmpPredicate::ule, firstDigit, clh.createI8ConstantOf('9')));
    rewriter.create<LLVM::CondBrOp>(noLoc, isDigit, radixReadBlock, nanBlock);

    rewriter.setInsertionPointToEnd(radixReadBlock);
    auto i32Ty = rewriter.getI32Type();
    auto i64Ty = rewriter.getI64Type();
    mlir::Value base = rewriter.create<LLVM::SelectOp>(noLoc, isBinary, clh.createI32ConstantOf(2), clh.createI32ConstantOf(8));
    auto strtoullType = th.getFunctionType(i64Ty, {ptrTy, ptrTy, i32Ty});
    mlir::Value radixInteger = ch.callOrInsertFunction(noLoc, "strtoull", strtoullType, ValueRange{digits, endSlot, base}).getResult();
    mlir::Value radixValue = rewriter.create<LLVM::UIToFPOp>(noLoc, f64Ty, radixInteger);
    mlir::Value radixEnd = rewriter.create<LLVM::LoadOp>(noLoc, ptrTy, endSlot);
    rewriter.create<LLVM::CondBrOp>(noLoc, icmp(LLVM::ICmpPredicate::eq, radixEnd, digits), nanBlock, ValueRange{},
                                    trailBlock, ValueRange{radixEnd, radixValue});

    rewriter.setInsertionPointToEnd(strtodBlock);
    mlir::Value value = ch.callOrInsertFunction(noLoc, "strtod", strtodType, ValueRange{p, endSlot}).getResult();
    mlir::Value end = rewriter.create<LLVM::LoadOp>(noLoc, ptrTy, endSlot);
    rewriter.create<LLVM::CondBrOp>(noLoc, icmp(LLVM::ICmpPredicate::eq, end, p), nanBlock, readSomethingBlock);

    // parseFloat: what follows the number does not matter
    rewriter.setInsertionPointToEnd(readSomethingBlock);
    rewriter.create<LLVM::CondBrOp>(noLoc, whole, trailBlock, ValueRange{end, value}, returnValueBlock, ValueRange{value});

    rewriter.setInsertionPointToEnd(returnValueBlock);
    rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{returnValueBlock->getArgument(0)});

    // whole: only white space may follow it
    rewriter.setInsertionPointToEnd(trailBlock);
    mlir::Value q = trailBlock->getArgument(0);
    mlir::Value read = trailBlock->getArgument(1);
    auto qChar = charAt(q);
    rewriter.create<LLVM::CondBrOp>(noLoc, isSpace(qChar), trailNextBlock, trailEndBlock);

    rewriter.setInsertionPointToEnd(trailNextBlock);
    rewriter.create<LLVM::BrOp>(noLoc, ValueRange{next(q), read}, trailBlock);

    rewriter.setInsertionPointToEnd(trailEndBlock);
    rewriter.create<LLVM::CondBrOp>(noLoc, icmp(LLVM::ICmpPredicate::eq, qChar, clh.createI8ConstantOf(0)),
                                    returnValueBlock, ValueRange{read}, nanBlock, ValueRange{});

    rewriter.setInsertionPointToEnd(nanBlock);
    rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{nan()});

    return funcOp;
}

class ParseFloatOpLowering : public TsLlvmPattern<mlir_ts::ParseFloatOp>
{
  public:
    using TsLlvmPattern<mlir_ts::ParseFloatOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ParseFloatOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();

        // parseFloat reads the number at the start (PARSE_FLOAT_PREFIX_ATTR_NAME); a conversion reads the whole string
        auto whole = !op->hasAttr(PARSE_FLOAT_PREFIX_ATTR_NAME);
        auto routine = getOrCreateStringToNumberRoutine(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto wholeValue = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI1Type(), rewriter.getBoolAttr(whole));
        auto funcCall = rewriter.create<LLVM::CallOp>(loc, routine, ValueRange{transformed.getArg(), wholeValue});

        // a double whatever the result is: `<f32>"2.5"` wants a float
        auto resultType = getTypeConverter()->convertType(op.getType());
        if (resultType == rewriter.getF64Type())
        {
            rewriter.replaceOp(op, funcCall.getResult());
        }
        else
        {
            rewriter.replaceOpWithNewOp<LLVM::FPTruncOp>(op, resultType, funcCall.getResult());
        }

        return success();
    }
};

class LoadLibraryPermanentlyOpLowering : public TsLlvmPattern<mlir_ts::LoadLibraryPermanentlyOp>
{
  public:
    using TsLlvmPattern<mlir_ts::LoadLibraryPermanentlyOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::LoadLibraryPermanentlyOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto i8PtrTy = th.getPtrType();

        auto loadLibraryPermanentlyFuncOp = ch.getOrInsertFunction(
            op.getNative() ? "tslang_load_native_library" : "tslang_load_library_permanently",
            th.getFunctionType(rewriter.getI32Type(), {i8PtrTy}));
        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, loadLibraryPermanentlyFuncOp, ValueRange{transformed.getFilename()});

        return success();
    }
};

class SearchForAddressOfSymbolOpLowering : public TsLlvmPattern<mlir_ts::SearchForAddressOfSymbolOp>
{
  public:
    using TsLlvmPattern<mlir_ts::SearchForAddressOfSymbolOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SearchForAddressOfSymbolOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto i8PtrTy = th.getPtrType();

        auto searchForAddressOfSymbolFuncOp = ch.getOrInsertFunction("tslang_search_for_address_of_symbol", th.getFunctionType(i8PtrTy, {i8PtrTy}));
        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, searchForAddressOfSymbolFuncOp, ValueRange{transformed.getSymbolName()});

        return success();
    }
};

// the runtime's tslang_check_members (MemberTableCheck.h): a library class's layout against an importer's
class CheckMembersOpLowering : public TsLlvmPattern<mlir_ts::CheckMembersOp>
{
  public:
    using TsLlvmPattern<mlir_ts::CheckMembersOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CheckMembersOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto i8PtrTy = th.getPtrType();
        auto indexType = transformed.getExpectedSize().getType();
        auto checkFuncOp = ch.getOrInsertFunction(
            "tslang_check_members",
            th.getFunctionType(th.getVoidType(), {i8PtrTy, i8PtrTy, i8PtrTy, i8PtrTy, indexType, i8PtrTy}));
        rewriter.create<LLVM::CallOp>(op->getLoc(), checkFuncOp,
                                      ValueRange{transformed.getExpected(), transformed.getActual(), transformed.getLibrary(),
                                                 transformed.getClassName(), transformed.getExpectedSize(),
                                                 transformed.getActualSize()});
        rewriter.eraseOp(op);
        return success();
    }
};

class IsNaNOpLowering : public TsLlvmPattern<mlir_ts::IsNaNOp>
{
  public:
    using TsLlvmPattern<mlir_ts::IsNaNOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::IsNaNOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();

        TypeHelper th(rewriter.getContext());

        // uno (unordered) self-compare is true iff the value is NaN; `one` here would
        // be constant false (ordered && x != x can never hold for a self-compare).
        auto cmpValue = rewriter.create<LLVM::FCmpOp>(loc, th.getLLVMBoolType(), LLVM::FCmpPredicate::uno,
                                                      transformed.getArg(), transformed.getArg());
        rewriter.replaceOp(op, ValueRange{cmpValue});
        return success();
    }
};

// a type's adapter for calls through `any` (TYPE_DESCR_CALL, ANY_CALL_ADAPTERS_ATTR_NAME) or for reading its keys
// (TYPE_DESCR_KEYS, ANY_KEYS_ADAPTERS_ATTR_NAME), when MLIRGen made one and it is still in the module; else empty
static std::string anyAdapterNameOf(mlir::Operation *op, StringRef adaptersAttrName, mlir::Type descriptorType)
{
    if (auto parentModule = op->getParentOfType<mlir::ModuleOp>())
    {
        if (auto adapters = parentModule->getAttrOfType<mlir::DictionaryAttr>(adaptersAttrName))
        {
            if (auto adapterName = adapters.getAs<mlir::StringAttr>(std::to_string(MLIRHelper::hashOfType(descriptorType)));
                adapterName && parentModule.lookupSymbol(adapterName.getValue()))
            {
                return adapterName.getValue().str();
            }
        }
    }

    return std::string();
}

// a type's keys adapter (TYPE_DESCR_KEYS): the module's own, or the default library's (ANY_KEYS_LIBRARY_ADAPTERS_ATTR_NAME),
// declared here as nothing before the lowering names it. Only its address is taken, so its type says nothing.
static std::string keysAdapterNameOf(LLVMCodeHelper &ch, mlir::Operation *op, mlir::Type descriptorType)
{
    auto name = anyAdapterNameOf(op, ANY_KEYS_ADAPTERS_ATTR_NAME, descriptorType);
    auto parentModule = op->getParentOfType<mlir::ModuleOp>();
    if (!name.empty() || !parentModule)
    {
        return name;
    }

    auto adapters = parentModule->getAttrOfType<mlir::DictionaryAttr>(ANY_KEYS_LIBRARY_ADAPTERS_ATTR_NAME);
    auto adapterName = adapters ? adapters.getAs<mlir::StringAttr>(std::to_string(MLIRHelper::hashOfType(descriptorType)))
                                : mlir::StringAttr();
    if (!adapterName)
    {
        return name;
    }

    ch.getOrInsertFunction(adapterName.getValue(),
                           LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(op->getContext()), {}, false));
    return adapterName.getValue().str();
}

class TypeDescriptorOpLowering : public TsLlvmPattern<mlir_ts::TypeDescriptorOp>
{
  public:
    using TsLlvmPattern<mlir_ts::TypeDescriptorOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::TypeDescriptorOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeOfOpHelper toh(rewriter);

        auto descriptorType = op.getDescriptorType();
        auto name = toh.typeOfAsString(descriptorType);
        if (name.empty())
        {
            // TypeOfOpHelper::typeDescriptorValue only builds this op when the type has a
            // name, so an empty one here means a type grew a descriptor without growing a
            // typeOf name.
            op.emitError() << TSLANG_CODE(20060) << "no 'typeof' name for type: " << descriptorType;
            return mlir::failure();
        }

        // -mm=own: a borrowing record's box (own spec 32) has a routine, and so a descriptor, of its
        // own, which leaves the fields it borrows to their owners: the tag of the vtable it is seen
        // through as an interface (OwnershipSignaturePass::giveBorrowingRecordsTheirVTables)
        llvm::ArrayRef<int32_t> borrowed;
        if (auto attr = op->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME);
            attr && tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn)
        {
            borrowed = attr.asArrayRef();
        }

        std::string variant;
        for (auto index : borrowed)
        {
            variant += "r" + std::to_string(index);
        }

        // generated first: the descriptor's initializer takes the routine's address, so the
        // symbol has to exist before the global is built
        OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto releaseRoutineName = borrowed.empty() ? orl.getOrCreateReleaseRoutine(descriptorType)
                                                   : orl.getOrCreateRecordReleaseRoutine(descriptorType, borrowed);
        // Under own nothing retains: the descriptor's retain slot is read only from inside
        // retain routines (retainViaDescriptor), none of which can run, and building one would
        // bring `__tslang_inc_ref` into a model that promises it is never referenced. A Shared<T>
        // handle is the exception: own counts it (spec 23.2), so its retain is kept.
        auto retainRoutineName =
            tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn &&
                    !MLIRTypeHelper::isSharedHandleType(descriptorType)
                ? std::string()
                : orl.getOrCreateRetainRoutine(descriptorType);
        // empty but under rc and own (OwnershipRoutineLogic::sharesBlocks)
        auto shareRoutineName = orl.getOrCreateShareRoutine(descriptorType);

        auto callRoutineName = anyAdapterNameOf(op, ANY_CALL_ADAPTERS_ATTR_NAME, descriptorType);
        auto keysRoutineName = keysAdapterNameOf(ch, op, descriptorType);

        rewriter.replaceOp(op, ch.getOrCreateTypeDescriptorName(descriptorType, name,
                                                               TypeOfOpHelper::typeKindFromName(name),
                                                               releaseRoutineName, retainRoutineName,
                                                               shareRoutineName, variant,
                                                               TypeOfOpHelper::layoutIdOf(descriptorType),
                                                               callRoutineName, keysRoutineName));

        return success();
    }
};

// Retain and Release lower to nothing at all unless the memory model is reference
// counting. That is what lets MLIRGen state ownership unconditionally: the ops carry the
// intent, and the model decides whether it costs anything. It also means the collected
// builds cannot be broken by where the ops are placed, only the counted ones can.
class RetainOpLowering : public TsLlvmPattern<mlir_ts::RetainOp>
{
  public:
    using TsLlvmPattern<mlir_ts::RetainOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::RetainOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        // A handle is counted under own too, and inference leaves its retains (spec 23.2).
        auto counted = MLIRTypeHelper::isSharedHandleType(op.getReference().getType());

        // Under own, ownership inference erased every retain it could prove, and reported the
        // rest; one that reaches here was neither, and erasing it would ship a double free. Unless
        // --own-fallback=count kept it (`__own_counted`): one more owner in the header word.
        if (tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn && !counted)
        {
            if (!op->hasAttr(OWN_COUNTED_ATTR_NAME))
            {
                return op.emitError() << TSLANG_CODE(20061) << "ownership inference left a retain behind";
            }

            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            if (!orl.emitCountedRetainValue(op.getReference().getType(), transformed.getReference()))
            {
                return op.emitError() << TSLANG_CODE(20062) << "-mm=own cannot count a value of type "
                       << op.getReference().getType()
                       << " yet (--own-fallback=count): its payload is reached through a type descriptor";
            }

            rewriter.eraseOp(op);
            return mlir::success();
        }

        if (tsLlvmContext->compileOptions.isRefCounted() || (tsLlvmContext->compileOptions.tracksOwnership() && counted))
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            orl.emitRetainValue(op.getReference().getType(), transformed.getReference());
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }
};

// `Shared.share(v)`: the share routine of v's type (OwnershipRoutineLogic::getOrCreateShareRoutine)
// under rc, and under own, where a block may hold extra owners (--own-fallback=count, in any module);
// nothing under gc and none.
class MarkSharedOpLowering : public TsLlvmPattern<mlir_ts::MarkSharedOp>
{
  public:
    using TsLlvmPattern<mlir_ts::MarkSharedOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::MarkSharedOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        if (orl.sharesBlocks())
        {
            orl.emitShareValue(op.getValue().getType(), transformed.getValue());
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }
};

// A promoted object's fields given back without freeing the object, and with `reset` the object
// zeroed - a fresh one where its allocation was.
class ReleaseContentsOpLowering : public TsLlvmPattern<mlir_ts::ReleaseContentsOp>
{
  public:
    using TsLlvmPattern<mlir_ts::ReleaseContentsOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ReleaseContentsOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeConverterHelper tch(getTypeConverter());

        auto instanceType = op.getInstance().getType();
        mlir::Type storageType;
        if (auto classType = dyn_cast<mlir_ts::ClassType>(instanceType))
        {
            storageType = classType.getStorageType();
        }
        else if (auto valueRefType = dyn_cast<mlir_ts::ValueRefType>(instanceType))
        {
            storageType = valueRefType.getElementType();
        }
        else
        {
            return op.emitError() << TSLANG_CODE(20063) << "ts.ReleaseContents of a type with no storage: " << instanceType;
        }

        if (tsLlvmContext->compileOptions.tracksOwnership())
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            orl.emitReleaseContents(storageType, transformed.getInstance());
        }

        if (op.getReset())
        {
            auto llvmStorageType = tch.convertType(storageType);
            rewriter.create<LLVM::StoreOp>(op.getLoc(), rewriter.create<LLVM::ZeroOp>(op.getLoc(), llvmStorageType),
                                           transformed.getInstance());
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }
};

// A load or a store through an interface's field (not optional, not function-typed): the slot may name a cell
// of accessors instead of an offset (INTERFACE_ACCESSOR_CELL_TAG). Read the slot again, and tell which.
// A numeric `any` as an f64, whatever width and signedness it was boxed with. Its tag names
// the type ("number", "f32", "s64", "u8", "index", ...): the first letter says float ("f" and
// "number"), unsigned ("u") or signed (the rest), and the box's data size says the width.
static mlir::Value unboxAnyNumberAsF64(mlir::Value anyValue, mlir::Value tag, mlir::Location loc, AnyLogic &al,
                              CodeLogicHelper &clh, TypeHelper &th, LLVMTypeConverterHelper &llvmtch,
                              ConversionPatternRewriter &rewriter)
{
    auto f64Type = th.getF64Type();
    auto llvmIndexType = llvmtch.typeConverter->convertType(th.getIndexType());

    auto firstLetter = rewriter.create<LLVM::LoadOp>(loc, th.getI8Type(), tag);
    auto size = al.getDataSizeOfAny(anyValue);

    auto letterIs = [&](char letter) {
        return (mlir::Value)rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, firstLetter,
                                                          clh.createI8ConstantOf(letter));
    };
    auto sizeIs = [&](int64_t bytes) {
        return (mlir::Value)rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, size,
                                                          clh.createIndexConstantOf(llvmIndexType, bytes));
    };

    auto readInteger = [&](bool isSigned) {
        auto read = [&](unsigned bits) -> mlir::Value {
            auto raw = al.UnboxAny(anyValue, rewriter.getIntegerType(bits));
            return isSigned ? (mlir::Value)rewriter.create<LLVM::SIToFPOp>(loc, f64Type, raw)
                            : (mlir::Value)rewriter.create<LLVM::UIToFPOp>(loc, f64Type, raw);
        };

        return clh.conditionalExpressionLowering(
            loc, f64Type, sizeIs(8), [&](OpBuilder &, Location) { return read(64); },
            [&](OpBuilder &, Location) {
                return clh.conditionalExpressionLowering(
                    loc, f64Type, sizeIs(4), [&](OpBuilder &, Location) { return read(32); },
                    [&](OpBuilder &, Location) {
                        return clh.conditionalExpressionLowering(
                            loc, f64Type, sizeIs(2), [&](OpBuilder &, Location) { return read(16); },
                            [&](OpBuilder &, Location) { return read(8); });
                    });
            });
    };

    auto isFloat = rewriter.create<LLVM::OrOp>(loc, letterIs('f'), letterIs('n'));
    return clh.conditionalExpressionLowering(
        loc, f64Type, isFloat,
        [&](OpBuilder &, Location) {
            return clh.conditionalExpressionLowering(
                loc, f64Type, sizeIs(4),
                [&](OpBuilder &, Location) {
                    return (mlir::Value)rewriter.create<LLVM::FPExtOp>(loc, f64Type,
                                                                       al.UnboxAny(anyValue, th.getF32Type()));
                },
                [&](OpBuilder &, Location) { return al.UnboxAny(anyValue, f64Type); });
        },
        [&](OpBuilder &, Location) {
            return clh.conditionalExpressionLowering(
                loc, f64Type, letterIs('u'), [&](OpBuilder &, Location) { return readInteger(false); },
                [&](OpBuilder &, Location) { return readInteger(true); });
        });
}

struct InterfaceAccessorCell
{
    mlir::Value isCell;
    mlir::Value thisVal;
    mlir::Value slotValue;
    mlir::Type intPtrType;
    llvm::APInt tag;

    static std::optional<InterfaceAccessorCell> of(mlir::Value reference, ConversionPatternRewriter &rewriter,
                                                   const CompileOptions &compileOptions)
    {
        if (!isInterfaceAccessorCellRef(reference))
        {
            return std::nullopt;
        }

        auto interfaceSymbolRefOp = reference.getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
        TypeHelper th(rewriter);
        auto loc = interfaceSymbolRefOp.getLoc();
        auto interfaceVal = rewriter.getRemappedValue(interfaceSymbolRefOp.getInterfaceVal());
        auto vtable = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), interfaceVal,
                                                            MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));
        auto thisVal = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), interfaceVal,
                                                             MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));
        auto slotPtr = rewriter.create<mlir_ts::VTableOffsetRefOp>(
            loc, th.getPtrType(), vtable, interfaceSymbolRefOp.getIndex() + INTERFACE_VTABLE_HEADER_SLOTS);

        auto sizeBits = compileOptions.sizeBits();
        auto intPtrType = rewriter.getIntegerType(sizeBits);
        auto slotValue = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, slotPtr);
        // tagged: the tag bit set (on most targets the sign bit, so this is `slot < 0`)
        auto isOptional = interfaceSymbolRefOp.getOptional().value_or(false);
        auto tag = llvm::APInt(sizeBits, isOptional ? INTERFACE_OPTIONAL_ACCESSOR_CELL_TAG(sizeBits, compileOptions.isWasm)
                                                    : INTERFACE_ACCESSOR_CELL_TAG(sizeBits, compileOptions.isWasm));
        auto tagValue = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, tag));
        auto zero = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, 0));
        auto tagBit = rewriter.create<LLVM::AndOp>(loc, intPtrType, slotValue, tagValue);
        mlir::Value isCell;
        if (isOptional)
        {
            // (a missing member's slot is -1, which has every bit)
            auto missing = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, -1));
            auto isTagged = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, tagBit, tagValue);
            auto isPresent = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, slotValue, missing);
            isCell = rewriter.create<LLVM::AndOp>(loc, isTagged, isPresent);
        }
        else
        {
            isCell = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, tagBit, zero);
        }

        return InterfaceAccessorCell{isCell, thisVal, slotValue, intPtrType, tag};
    }

    // the block a load or a store in a `try` unwinds to: the AccessorUnwindEdgeOp after it says
    static mlir::Block *unwindBlockOf(mlir::Operation *op)
    {
        auto edgeOp = dyn_cast_or_null<mlir_ts::AccessorUnwindEdgeOp>(op->getNextNode());
        return edgeOp ? edgeOp.getUnwindDest() : nullptr;
    }

    // a call of the getter or the setter, as an invoke unwinding to `unwindBlock` in a `try`
    static mlir::Value call(mlir::Location loc, ConversionPatternRewriter &rewriter, mlir::Type resultType,
                            ValueRange operands, mlir::Block *unwindBlock)
    {
        TypeHelper th(rewriter);
        auto isVoid = isa<LLVM::LLVMVoidType>(resultType);
        if (!unwindBlock)
        {
            SmallVector<mlir::Type> argTypes;
            for (auto operand : operands.drop_front())
            {
                argTypes.push_back(operand.getType());
            }

            auto callOp = rewriter.create<LLVM::CallOp>(loc, LLVM::LLVMFunctionType::get(resultType, argTypes), operands);
            return isVoid ? mlir::Value() : callOp.getResult();
        }

        auto *block = rewriter.getInsertionBlock();
        auto *normalBlock = rewriter.splitBlock(block, rewriter.getInsertionPoint());
        rewriter.setInsertionPointToEnd(block);
        auto invokeOp = rewriter.create<LLVM::InvokeOp>(loc, isVoid ? TypeRange{} : TypeRange{resultType},
                                                        mlir::FlatSymbolRefAttr(), operands, normalBlock, ValueRange{},
                                                        unwindBlock, ValueRange{});
        rewriter.setInsertionPointToStart(normalBlock);
        return isVoid ? mlir::Value() : invokeOp.getResult();
    }

    // the getter (index 0) or the setter (1) out of the cell
    mlir::Value accessor(mlir::Location loc, ConversionPatternRewriter &rewriter, int index)
    {
        TypeHelper th(rewriter);
        auto tagValue = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, tag));
        auto cellInt = rewriter.create<LLVM::SubOp>(loc, intPtrType, slotValue, tagValue);
        auto cellAddr = rewriter.create<LLVM::IntToPtrOp>(loc, th.getPtrType(), cellInt.getResult());
        auto cellLLVMType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {th.getPtrType(), th.getPtrType()}, false);
        auto accessorPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), cellLLVMType, cellAddr,
                                                        ArrayRef<LLVM::GEPArg>{0, index});
        return rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), accessorPtr);
    }
};

class ReleaseOpLowering : public TsLlvmPattern<mlir_ts::ReleaseOp>
{
  public:
    using TsLlvmPattern<mlir_ts::ReleaseOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ReleaseOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        if (tsLlvmContext->compileOptions.tracksOwnership())
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            // an array that only borrowed its elements (-mm=own's classifyArgumentArrays)
            auto arrayType = dyn_cast<mlir_ts::ArrayType>(op.getReference().getType());
            if (arrayType && op->hasAttr(OWN_SHALLOW_RELEASE_ATTR_NAME))
            {
                orl.emitReleaseArrayShallow(arrayType, transformed.getReference());
            }
            else if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(op.getReference().getType()) && op->hasAttr(OWN_SHALLOW_RELEASE_ATTR_NAME))
            {
                // an `any` box that only borrowed what it holds (-mm=own's classifyBorrowingBoxes)
                orl.emitReleaseAnyShallow(transformed.getReference());
            }
            else if (op->hasAttr(OWN_CELL_READ_ATTR_NAME))
            {
                // -mm=own: a read through an interface's field is freed only when a getter made it
                auto loadOp = op.getReference().getDefiningOp<mlir_ts::LoadOp>();
                if (auto accessorCell = loadOp ? InterfaceAccessorCell::of(loadOp.getReference(), rewriter,
                                                                           tsLlvmContext->compileOptions)
                                               : std::nullopt)
                {
                    CodeLogicHelper clh(op, rewriter);
                    clh.conditionalBlocksLowering(
                        accessorCell->isCell,
                        [&](OpBuilder &, Location) -> ValueRange {
                            orl.emitReleaseValue(op.getReference().getType(), transformed.getReference());
                            return ValueRange{};
                        },
                        [&](OpBuilder &, Location) -> ValueRange { return ValueRange{}; });
                }
            }
            else if (auto borrowed = recordBorrowedFieldsOf(op.getReference());
                     !borrowed.empty() && isa<mlir_ts::ObjectType>(op.getReference().getType()))
            {
                // -mm=own: a borrowing record's box seen as its object type (spec 32): its routine leaves the fields
                // it borrows to their owners
                orl.emitReleaseRecordValue(op.getReference().getType(), transformed.getReference(), borrowed);
            }
            else
            {
                orl.emitReleaseValue(op.getReference().getType(), transformed.getReference());
            }
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }

    // The fields a borrowing record's box borrows (OWN_RECORD_BORROWED_FIELDS_ATTR_NAME on the cast that sees the
    // box as its object type), for a value read out of it through views or a `const` it was declared into; empty
    // for any other value
    static llvm::ArrayRef<int32_t> recordBorrowedFieldsOf(mlir::Value value)
    {
        for (auto depth = 0; value && depth < 16; depth++)
        {
            auto *def = value.getDefiningOp();
            if (!def)
            {
                return {};
            }

            if (auto attr = def->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME))
            {
                return attr.asArrayRef();
            }

            if (auto castOp = dyn_cast<mlir_ts::CastOp>(def))
            {
                value = castOp.getIn();
                continue;
            }

            auto loadOp = dyn_cast<mlir_ts::LoadOp>(def);
            auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            value = varOp ? varOp.getInitializer() : mlir::Value();
        }

        return {};
    }
};


// The slot-addressed forms. Same erasure rule, and erasing one of these takes the whole
// access with it - there is no load to leave behind in a collected build.
class RetainSlotOpLowering : public TsLlvmPattern<mlir_ts::RetainSlotOp>
{
  public:
    using TsLlvmPattern<mlir_ts::RetainSlotOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::RetainSlotOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        // A slot holding a handle is counted under own too, and inference leaves its retains
        // (spec 23.2).
        auto counted =
            MLIRTypeHelper::isSharedHandleType(cast<mlir_ts::RefType>(op.getSlot().getType()).getElementType());

        // Under own, ownership inference erased every retain it could prove, and reported the
        // rest; one that reaches here was neither, and erasing it would ship a double free. Unless
        // --own-fallback=count kept it (`__own_counted`): one more owner of the value the slot holds.
        auto ownCounted = false;
        if (tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn && !counted)
        {
            if (!op->hasAttr(OWN_COUNTED_ATTR_NAME))
            {
                return op.emitError() << TSLANG_CODE(20061) << "ownership inference left a retain behind";
            }

            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            auto elementType = cast<mlir_ts::RefType>(op.getSlot().getType()).getElementType();
            if (!orl.canCountRetainOf(elementType))
            {
                return op.emitError() << TSLANG_CODE(20062) << "-mm=own cannot count a value of type "
                       << elementType << " yet (--own-fallback=count): its payload is reached through a type descriptor";
            }

            ownCounted = true;
        }

        if (tsLlvmContext->compileOptions.isRefCounted() || (tsLlvmContext->compileOptions.tracksOwnership() && counted) ||
            ownCounted)
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            auto retainSlot = [&]() {
                auto elementType = cast<mlir_ts::RefType>(op.getSlot().getType()).getElementType();
                if (ownCounted)
                {
                    orl.emitCountedRetainSlot(elementType, transformed.getSlot());
                    return;
                }

                orl.emitRetainSlot(elementType, transformed.getSlot());
            };

            // an interface's field filled by a getter has no slot: the getter gives its result owned
            if (auto accessorCell = InterfaceAccessorCell::of(op.getSlot(), rewriter, tsLlvmContext->compileOptions))
            {
                CodeLogicHelper clh(op, rewriter);
                clh.conditionalBlocksLowering(
                    accessorCell->isCell, [&](OpBuilder &, Location) -> ValueRange { return ValueRange{}; },
                    [&](OpBuilder &, Location) -> ValueRange { retainSlot(); return ValueRange{}; });
            }
            else
            {
                retainSlot();
            }
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }
};

class ReleaseSlotOpLowering : public TsLlvmPattern<mlir_ts::ReleaseSlotOp>
{
  public:
    using TsLlvmPattern<mlir_ts::ReleaseSlotOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ReleaseSlotOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        if (tsLlvmContext->compileOptions.tracksOwnership())
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            auto releaseSlot = [&]() {
                auto elementType = cast<mlir_ts::RefType>(op.getSlot().getType()).getElementType();
                // a local array literal that only borrowed its elements (-mm=own's
                // classifyLocalBorrowingArrays): the array goes, its elements stay with their owners
                if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(elementType); arrayType && op->hasAttr(OWN_SHALLOW_RELEASE_ATTR_NAME))
                {
                    TypeHelper th(rewriter);
                    auto header = rewriter.create<LLVM::LoadOp>(op->getLoc(), th.getPtrType(), transformed.getSlot());
                    orl.emitReleaseArrayShallow(arrayType, header);
                    return;
                }

                // a local `any` box that only borrowed what it holds (classifyBorrowingBoxes)
                if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(elementType) && op->hasAttr(OWN_SHALLOW_RELEASE_ATTR_NAME))
                {
                    TypeHelper th(rewriter);
                    auto box = rewriter.create<LLVM::LoadOp>(op->getLoc(), th.getPtrType(), transformed.getSlot());
                    orl.emitReleaseAnyShallow(box);
                    return;
                }

                // (a field written over: not one that holds a function bound to the object itself)
                auto fieldRef = op.getSlot().getDefiningOp<mlir_ts::PropertyRefOp>();
                auto object = fieldRef && isa<mlir_ts::ObjectType>(fieldRef.getObjectRef().getType())
                                  ? rewriter.getRemappedValue(fieldRef.getObjectRef()) : mlir::Value();
                orl.emitIfNotBoundTo(object, elementType, transformed.getSlot(),
                                     [&]() { orl.emitReleaseSlot(elementType, transformed.getSlot()); });
            };

            // an interface's field filled by a setter has no slot: the setter lets go of what it held
            if (auto accessorCell = InterfaceAccessorCell::of(op.getSlot(), rewriter, tsLlvmContext->compileOptions))
            {
                CodeLogicHelper clh(op, rewriter);
                clh.conditionalBlocksLowering(
                    accessorCell->isCell, [&](OpBuilder &, Location) -> ValueRange { return ValueRange{}; },
                    [&](OpBuilder &, Location) -> ValueRange { releaseSlot(); return ValueRange{}; });
            }
            else
            {
                releaseSlot();
            }
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }
};

// The cell-addressed forms. The slot is itself a heap block - a captured variable's storage -
// so these count owners of that block, where the two above count owners of the value in it.
class RetainCellOpLowering : public TsLlvmPattern<mlir_ts::RetainCellOp>
{
  public:
    using TsLlvmPattern<mlir_ts::RetainCellOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::RetainCellOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        // Under own, ownership inference erased every retain it could prove, and reported the
        // rest; one that reaches here was neither, and erasing it would ship a double free.
        // (--own-fallback=count: a cell an escaping closure shares with its function, counted as rc counts it - one
        // more owner of the cell, which its box's release gives back)
        if (tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn)
        {
            if (!op->hasAttr(OWN_COUNTED_ATTR_NAME))
            {
                return op.emitError() << TSLANG_CODE(20061) << "ownership inference left a retain behind";
            }

            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            orl.emitExtraIncRef(transformed.getSlot());
            rewriter.eraseOp(op);
            return mlir::success();
        }

        if (tsLlvmContext->compileOptions.isRefCounted())
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            orl.emitRetainCell(transformed.getSlot());
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }
};

class ReleaseCellOpLowering : public TsLlvmPattern<mlir_ts::ReleaseCellOp>
{
  public:
    using TsLlvmPattern<mlir_ts::ReleaseCellOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ReleaseCellOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        if (tsLlvmContext->compileOptions.tracksOwnership())
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            orl.emitReleaseCell(cast<mlir_ts::RefType>(op.getSlot().getType()).getElementType(),
                                transformed.getSlot(),
                                tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn &&
                                    op->hasAttr(OWN_CELL_BORROWS_ATTR_NAME));
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }
};

// -mm=own's keepers (docs/superpowers/specs/2026-10-25-own-immortal-keepers-design.md): the block a
// value kept for good relies on is marked immortal, so every release skips it.
class MakeImmortalOpLowering : public TsLlvmPattern<mlir_ts::MakeImmortalOp>
{
  public:
    using TsLlvmPattern<mlir_ts::MakeImmortalOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::MakeImmortalOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto value = transformed.getValue();
        if (tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn && !op.getAssumed())
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            auto type = op.getValue().getType();
            if (auto boundFuncType = dyn_cast<mlir_ts::BoundFunctionType>(type))
            {
                // a bound method's object, which it does not own, or a closure's box
                TypeHelper th(rewriter);
                auto thisValue = rewriter.create<LLVM::ExtractValueOp>(op->getLoc(), th.getPtrType(), value,
                                                                       ArrayRef<int64_t>{THIS_VALUE_INDEX});
                orl.emitMarkImmortalIfMortal(thisValue);
            }
            else if (isa<mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::StringType, mlir_ts::ArrayType>(type))
            {
                // the instance, the string, the array's header
                orl.emitMarkImmortalIfMortal(value);
            }
            else
            {
                return op.emitError() << TSLANG_CODE(20064) << "-mm=own cannot make a value of this type immortal";
            }
        }

        rewriter.replaceOp(op, value);
        return mlir::success();
    }
};

class MarkImmortalCellOpLowering : public TsLlvmPattern<mlir_ts::MarkImmortalCellOp>
{
  public:
    using TsLlvmPattern<mlir_ts::MarkImmortalCellOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::MarkImmortalCellOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        if (tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn)
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            orl.emitMarkImmortalIfMortal(transformed.getSlot());
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }
};

// -mm=own: a field's value handed over to the place that holds its object, right before that place
// releases the object (TypeScriptOps.td). An object that release frees has its field emptied; an
// immortal one keeps it, and what it holds is made immortal; one with extra owners keeps it, and
// what it holds gains an owner (OwnershipRoutineLogic::emitTakeOutOfField). Any field type.
class TakeOutOfFieldOpLowering : public TsLlvmPattern<mlir_ts::TakeOutOfFieldOp>
{
  public:
    using TsLlvmPattern<mlir_ts::TakeOutOfFieldOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::TakeOutOfFieldOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        if (tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn)
        {
            auto fieldType = cast<mlir_ts::RefType>(op.getField().getType()).getElementType();
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            if (isa<mlir_ts::ArrayType>(op.getObject().getType()))
            {
                // an element, given another value next: whoever else holds the array sees that one
                rewriter.create<LLVM::StoreOp>(op->getLoc(),
                                               rewriter.create<LLVM::ZeroOp>(op->getLoc(), getTypeConverter()->convertType(fieldType)),
                                               transformed.getField());
                rewriter.eraseOp(op);
                return mlir::success();
            }

            // an interface's optional field, which the object may be without: nothing is taken then
            if (op->hasAttr(OWN_FIELD_MAY_BE_MISSING_ATTR_NAME))
            {
                auto loc = op->getLoc();
                auto *currentBlock = rewriter.getInsertionBlock();
                auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
                auto *takeBlock = rewriter.createBlock(continuationBlock);
                rewriter.setInsertionPointToEnd(currentBlock);
                auto noPlace = rewriter.create<LLVM::ZeroOp>(loc, transformed.getField().getType());
                auto isMissing = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, transformed.getField(), noPlace);
                rewriter.create<LLVM::CondBrOp>(loc, isMissing, continuationBlock, takeBlock);
                rewriter.setInsertionPointToEnd(takeBlock);
                rewriter.setInsertionPoint(rewriter.create<LLVM::BrOp>(loc, ValueRange{}, continuationBlock));
            }

            if (op->hasAttr(OWN_FIELD_KEEPS_VALUE_ATTR_NAME))
            {
                orl.emitCountedRetainSlot(fieldType, transformed.getField());
            }
            else
            {
                orl.emitTakeOutOfField(transformed.getObject(), transformed.getField(), fieldType);
            }
        }

        rewriter.eraseOp(op);
        return mlir::success();
    }
};

class SizeOfOpLowering : public TsLlvmPattern<mlir_ts::SizeOfOp>
{
  public:
    using TsLlvmPattern<mlir_ts::SizeOfOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SizeOfOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());

        auto loc = op->getLoc();

        auto storageType = op.getType();
        // TODO: review usage SizeOf as for example when we allocate Array<Class1>  we use size of element but element is Pointer
        // if (auto classType = dyn_cast<mlir_ts::ClassType>(storageType))
        // {
        //     storageType = classType.getStorageType();
        // }
        // else if (auto valueRefType = dyn_cast<mlir_ts::ValueRefType>(storageType))
        // {
        //     storageType = valueRefType.getElementType();
        // }        
        // else if (auto objectType = dyn_cast<mlir_ts::ObjectType>(storageType))
        // {
        //     storageType = objectType.getStorageType();
        // }

        auto llvmStorageType = tch.convertType(storageType);
        mlir::Type llvmStorageTypePtr = th.getPtrType();
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto nullPtrToTypeValue = rewriter.create<LLVM::ZeroOp>(loc, llvmStorageTypePtr);

        LLVM_DEBUG(llvm::dbgs() << "\n!! size of - storage type: [" << storageType << "] llvm storage type: ["
                                << llvmStorageType << "] llvm ptr: [" << llvmStorageTypePtr << "]\n";);

        auto sizeOfSetAddr =
            rewriter.create<LLVM::GEPOp>(loc, llvmStorageTypePtr, llvmStorageType, nullPtrToTypeValue, ArrayRef<LLVM::GEPArg>{1});

        rewriter.replaceOpWithNewOp<LLVM::PtrToIntOp>(op, llvmIndexType, sizeOfSetAddr);

        return success();
    }
};

class LengthOfOpLowering : public TsLlvmPattern<mlir_ts::LengthOfOp>
{
  public:
    using TsLlvmPattern<mlir_ts::LengthOfOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::LengthOfOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(op.getOp().getType()))
        {
            ArrayLayout layout(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            rewriter.replaceOp(op, layout.length(arrayType, transformed.getOp()));
            return success();
        }

        // MLIRGen emits LengthOf only on an array (a ConstArray's length is a constant, a string's
        // is StringLength). The op's ArrayLike operand also admits ConstArray, String,
        // ConstArrayValueRef and Ref, none of which lowers to a { data, length } struct any more,
        // so there is no length to extract from one: refuse it rather than read a struct field
        // that is not there.
        return op.emitError() << TSLANG_CODE(20065) << "length of a value of type " << op.getOp().getType() << " is not supported";
    }
};

class SetLengthOfOpLowering : public TsLlvmPattern<mlir_ts::SetLengthOfOp>
{
  public:
    using TsLlvmPattern<mlir_ts::SetLengthOfOp>::TsLlvmPattern;

    // `.array_grow.own.<type>(slot, length)`: an only-growing SetLengthOf's growth (the header given to a slot that
    // holds null, the capacity, the new slots zeroed, the length), one function for each array type, made where the
    // module launches GPU kernels (TsLlvmContext::launchesGpuKernels); null elsewhere, where it stays in place
    LLVM::LLVMFuncOp growFunctionOf(mlir_ts::SetLengthOfOp op, mlir_ts::ArrayType arrayType,
                                    ConversionPatternRewriter &rewriter) const
    {
        if (!tsLlvmContext->launchesGpuKernels)
        {
            return LLVM::LLVMFuncOp();
        }

        std::string typeText;
        llvm::raw_string_ostream typeStream(typeText);
        typeStream << arrayType;
        auto name = ".array_grow.own." + llvm::utohexstr(llvm::xxh3_64bits(typeText));
        auto module = op->getParentOfType<mlir::ModuleOp>();
        if (auto existing = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
        {
            return existing;
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        auto ptrType = th.getPtrType();
        auto llvmIndexType = tch.convertType(th.getIndexType());
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(module.getBody());
        // (compiler glue: no place of the program's, as MLIRGen's `.array_grow.<type>` has none under --di)
        auto noLocation = rewriter.getUnknownLoc();
        auto funcOp = rewriter.create<LLVM::LLVMFuncOp>(
            noLocation, name,
            LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(rewriter.getContext()), {ptrType, llvmIndexType}),
            LLVM::Linkage::Internal);
        auto *entry = rewriter.createBlock(&funcOp.getBody(), {}, {ptrType, llvmIndexType}, {noLocation, noLocation});
        rewriter.setInsertionPointToStart(entry);
        auto slot = entry->getArgument(0);
        auto newCount = entry->getArgument(1);

        ArrayLayout layout(funcOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto header = layout.headerForUpdate(arrayType, slot);
        auto countPtr = layout.lengthAddress(arrayType, header);
        mlir::Value count = rewriter.create<LLVM::LoadOp>(noLocation, llvmIndexType, countPtr);
        auto allocated = layout.ensureCapacity(arrayType, header, newCount);
        auto added = rewriter.create<LLVM::SubOp>(noLocation, llvmIndexType, ValueRange{newCount, count});
        layout.zeroElements(arrayType, allocated, count, added);
        rewriter.create<LLVM::StoreOp>(noLocation, newCount, countPtr);
        rewriter.create<LLVM::ReturnOp>(noLocation, ValueRange{});
        return funcOp;
    }

    LogicalResult matchAndRewrite(mlir_ts::SetLengthOfOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        CodeLogicHelper clh(op, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = op.getLoc();

        auto arrayType = cast<mlir_ts::ArrayType>(cast<mlir_ts::RefType>(op.getOp().getType()).getElementType());
        auto elementType = arrayType.getElementType();

        auto llvmIndexType = tch.convertType(th.getIndexType());

        LLVM_DEBUG(llvm::dbgs() << "arrayType: elementType: " << elementType << "\n";);
        LLVM_DEBUG(llvm::dbgs() << "arrayType: llvm: " << tch.convertType(arrayType) << "\n";);

        ArrayLayout layout(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        mlir::Value newCountAsLLVMType =
            rewriter.create<mlir::index::CastUOp>(loc, llvmIndexType, op.getNewLength());

        // room for what fills an array literal with a spread, before any of it is there (ARRAY_ROOM_ONLY_ATTR_NAME)
        if (op->hasAttr(ARRAY_ROOM_ONLY_ATTR_NAME))
        {
            auto header = layout.headerForUpdate(arrayType, transformed.getOp());
            mlir::Value count = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, layout.lengthAddress(arrayType, header));
            auto needed = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{count, newCountAsLLVMType});
            layout.ensureCapacity(arrayType, header, needed);
            rewriter.eraseOp(op);
            return success();
        }

        // a spread's elements in such a literal: longer than it was, by slots that are zero
        if (op->hasAttr(ARRAY_ZEROED_PAST_LENGTH_ATTR_NAME))
        {
            auto header = layout.headerForUpdate(arrayType, transformed.getOp());
            layout.ensureCapacity(arrayType, header, newCountAsLLVMType);
            rewriter.create<LLVM::StoreOp>(loc, newCountAsLLVMType, layout.lengthAddress(arrayType, header));
            rewriter.eraseOp(op);
            return success();
        }

        // only growing (`a[i] = v` under -mm=own, mlirGenGrowArrayForWrite): nothing at all unless the length asked
        // for is longer, compared signed - the length a negative index asks for never is. A write inside the array
        // is then its store alone: before, every write gave a slot holding null an empty header, checked the
        // capacity, zeroed the (empty) range between the two lengths and stored the length again, and an own loop
        // over a number[] ran 3x as long as rc's (GitHub #1144 item 6). The length is read as an array value's is (a
        // null header's is 0, and any index that is not negative grows it), and only a growth takes the header for
        // the update. Growing releases nothing, and the slots past the old length are zeroed.
        if (op->hasAttr(ARRAY_GROWS_ONLY_ATTR_NAME))
        {
            auto held = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), transformed.getOp());
            mlir::Value heldCount = layout.length(arrayType, held);
            auto longer = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt, newCountAsLLVMType, heldCount);
            // (in a program that launches GPU kernels: a call of `.array_grow.own.<type>(slot, length)`, below)
            auto growFunction = growFunctionOf(op, arrayType, rewriter);
            auto result = clh.conditionalBlocksLowering(
                longer,
                [&](OpBuilder &, Location) -> ValueRange {
                    if (growFunction)
                    {
                        rewriter.create<LLVM::CallOp>(loc, growFunction,
                                                      ValueRange{transformed.getOp(), newCountAsLLVMType});
                        return ValueRange{};
                    }

                    auto header = layout.headerForUpdate(arrayType, transformed.getOp());
                    auto countPtr = layout.lengthAddress(arrayType, header);
                    mlir::Value count = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, countPtr);
                    // (what lies past the capacity it had is zeroed by the growth: see below)
                    auto capacityBefore = layout.capacityOf(arrayType, header);
                    auto allocated = layout.ensureCapacity(arrayType, header, newCountAsLLVMType);
                    auto zeroedTo = rewriter.create<LLVM::UMinOp>(loc, llvmIndexType, newCountAsLLVMType, capacityBefore);
                    auto added = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{zeroedTo, count});
                    layout.zeroElements(arrayType, allocated, count, added);
                    rewriter.create<LLVM::StoreOp>(loc, newCountAsLLVMType, countPtr);
                    return ValueRange{};
                },
                [&](OpBuilder &, Location) -> ValueRange { return ValueRange{}; });
            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            rewriter.eraseOp(op);
            return success();
        }

        auto header = layout.headerForUpdate(arrayType, transformed.getOp());
        auto countAsIndexTypePtr = layout.lengthAddress(arrayType, header);
        mlir::Value countAsLLVMType = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, countAsIndexTypePtr);

        // A longer array grows its block by doubling (a no-op while the capacity suffices), and a
        // shorter one keeps it (spec section 6).
        auto capacityBefore = layout.capacityOf(arrayType, header);
        auto allocated = layout.ensureCapacity(arrayType, header, newCountAsLLVMType);

        // The slots between the old and the new length are zeroed, whichever way the length went.
        //
        // Growing: `arr.length = n` exposes slots past the old length, and they read as zero: the
        // default library's Set and Map grow their `int[]` buckets this way and take an unwritten
        // bucket for an empty one, and under rc and own a store into a slot gives up what the slot
        // held first (`isOwnedElementSlot`), so the release would read whatever was last in that
        // memory - `result.length = this.length` followed by `result[i] = ..` is the default
        // library's `Array.map`, and `arrS.map(e => e + "_")` crashed about one run in three
        // (§9.37). This holds in every model, gc included: the block is no longer reallocated to
        // the exact length, so after a `pop` or a shrink the slots past `length` are not fresh
        // memory from the allocator but slots the array used before.
        //
        // Shrinking: the elements in the slots given up, [new length, old length), are released
        // first - under rc and own each slot held a reference, and zeroing it dropped that
        // reference on the floor: 200k rounds of ten pushed strings and `length = 0` peaked at
        // 65.9 MB against 4.4 for the same loop with `splice(0, 10)`, which releases the same way
        // (emitReleaseArrayElements emits nothing under gc and none). The slots are then zeroed,
        // so gc does not keep what they held alive and a later growth reads zero. Growing
        // releases nothing (the count is 0), and on this branch `allocated` is the block the
        // elements are in: a shorter length never grows it.
        auto grows = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ugt, newCountAsLLVMType, countAsLLVMType);
        auto low = rewriter.create<LLVM::SelectOp>(loc, grows, countAsLLVMType, newCountAsLLVMType);
        auto high = rewriter.create<LLVM::SelectOp>(loc, grows, newCountAsLLVMType, countAsLLVMType);
        auto changed = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{high, low});
        {
            auto released = rewriter.create<LLVM::SelectOp>(loc, grows, clh.createIndexConstantOf(llvmIndexType, 0), changed);
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            orl.emitReleaseArrayElements(elementType, allocated, low, released);
        }

        // ...up to the capacity the array had: what lies past it the growth has zeroed already (ensureCapacity), and a
        // new array given its length (`result.length = n`, the default library's slice, map, concat) was zeroed twice
        // before its elements were written (#2591). The length never was past that capacity, so a shorter array's
        // slots are all below it.
        auto zeroedTo = rewriter.create<LLVM::UMinOp>(loc, llvmIndexType, high, capacityBefore);
        auto zeroed = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{zeroedTo, low});
        layout.zeroElements(arrayType, allocated, low, zeroed);

        rewriter.create<LLVM::StoreOp>(loc, newCountAsLLVMType, countAsIndexTypePtr);

        rewriter.eraseOp(op);

        return success();
    }
};

class StringLengthOpLowering : public TsLlvmPattern<mlir_ts::StringLengthOp>
{
  public:
    using TsLlvmPattern<mlir_ts::StringLengthOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::StringLengthOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        rewriter.replaceOp(op, ch.getStringLength(op->getLoc(), transformed.getOp()));
        return success();
    }
};

// A new string of `size` bytes, its terminator included, with as much of the source as fits: its length is
// `size - 1`, whatever the source's was - who made it longer fills it. The source is read and nothing else.
// A null source is copied as the empty string.
class StringResizeOpLowering : public TsLlvmPattern<mlir_ts::StringResizeOp>
{
  public:
    using TsLlvmPattern<mlir_ts::StringResizeOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::StringResizeOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto loc = op->getLoc();
        auto i8PtrTy = th.getPtrType();
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto strType = mlir_ts::StringType::get(rewriter.getContext());
        mlir::Value source = transformed.getOp();
        mlir::Value emptyText = rewriter.create<mlir_ts::DialectCastOp>(
            loc, tch.convertType(strType), rewriter.create<mlir_ts::ConstantOp>(loc, strType, rewriter.getStringAttr("")));
        auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, source,
                                                    rewriter.create<LLVM::ZeroOp>(loc, i8PtrTy));
        source = rewriter.create<LLVM::SelectOp>(loc, isNull, emptyText, source);

        // (room for the terminator at least)
        auto one = rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, 1));
        mlir::Value size = rewriter.create<LLVM::UMaxOp>(loc, llvmIndexType, transformed.getSize(), one);
        auto newStringValue = ch.StringAlloc(size);

        mlir::Value sourceBytes =
            rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{ch.getStringLength(loc, source), one});
        auto copyBytes = rewriter.create<LLVM::UMinOp>(loc, llvmIndexType, sourceBytes, size);

        ch.MemoryCopy(newStringValue, size, source, copyBytes);

        // what is not filled is no text: two strings made longer are equal as their texts are (StringsEqual)
        auto rest = rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, th.getI8Type(), newStringValue, ValueRange{copyBytes});
        rewriter.create<LLVM::MemsetOp>(loc, rest, rewriter.create<LLVM::ConstantOp>(loc, th.getI8Type(), rewriter.getI8IntegerAttr(0)),
                                        rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{size, copyBytes}),
                                        /*isVolatile=*/false);

        mlir::Value length = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{size, one});
        auto end = rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, th.getI8Type(), newStringValue, ValueRange{length});
        rewriter.create<LLVM::StoreOp>(
            loc, rewriter.create<LLVM::ConstantOp>(loc, th.getI8Type(), rewriter.getI8IntegerAttr(0)), end);
        ch.setStringLength(loc, newStringValue, length);

        rewriter.replaceOp(op, ValueRange{newStringValue});
        return success();
    }
};

// LLVM's CoroSplit cannot spill variable-size allocas into the coroutine frame
// ("Coroutines cannot handle non static allocas yet"), so buffers inside a
// not-yet-split coroutine (async_execute_fn marked by the MLIR async lowering)
// must be heap-allocated instead.
static bool isInsidePresplitCoroutine(mlir::Operation *op)
{
    for (auto *parent = op->getParentOp(); parent; parent = parent->getParentOp())
    {
        // a func.func carries it as the discardable `llvm.passthrough` (LLVM 23 drops an
        // unprefixed one); an llvm.func has it as its own `passthrough` property
        auto passthrough = parent->getAttrOfType<mlir::ArrayAttr>("llvm.passthrough");
        if (!passthrough)
        {
            passthrough = parent->getAttrOfType<mlir::ArrayAttr>("passthrough");
        }

        if (passthrough)
        {
            for (auto attr : passthrough)
            {
                if (auto strAttr = dyn_cast<mlir::StringAttr>(attr))
                {
                    if (strAttr.getValue() == "presplitcoroutine")
                    {
                        return true;
                    }
                }
            }
        }
    }

    return false;
}

class StringConcatOpLowering : public TsLlvmPattern<mlir_ts::StringConcatOp>
{
  public:
    using TsLlvmPattern<mlir_ts::StringConcatOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::StringConcatOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        TypeHelper th(rewriter);
        CodeLogicHelper clh(op, rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto loc = op->getLoc();

        // TODO implement str concat
        auto i8PtrTy = th.getPtrType();
        auto llvmIndexType = tch.convertType(th.getIndexType());

        SmallVector<mlir::Value> opers;
        for (auto oper : transformed.getOps())
        {
            opers.push_back(nullStringAsText(loc, oper, rewriter, tch));
        }

        // each operand is measured once: the lengths size the buffer and bound every copy into it
        SmallVector<mlir::Value> lengths;
        mlir::Value size = clh.createIndexConstantOf(llvmIndexType, 1);
        for (auto oper : opers)
        {
            auto length = ch.getStringLength(loc, oper);
            lengths.push_back(length);
            size = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{size, length});
        }

        auto allocInStack = op.getAllocInStack().has_value() && op.getAllocInStack().value()
                            && !isInsidePresplitCoroutine(op);

        mlir::Value newStringValue = allocInStack ? ch.Alloca(th.getI8Type(), size, true)
                                                  : ch.StringAlloc(size);

        // copy: each operand at its offset, without its terminator, then one terminator at the end
        mlir::Value offset = clh.createIndexConstantOf(llvmIndexType, 0);
        for (auto [oper, length] : llvm::zip(opers, lengths))
        {
            auto dest = rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, th.getI8Type(), newStringValue, ValueRange{offset});
            auto left = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{size, offset});
            ch.MemoryCopy(dest, left, oper, length);
            offset = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{offset, length});
        }

        auto end = rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, th.getI8Type(), newStringValue, ValueRange{offset});
        rewriter.create<LLVM::StoreOp>(loc, clh.createI8ConstantOf(0), end);
        // (the one in the frame is text for a C function, ts.Print's, with nothing in front of it)
        if (!allocInStack)
        {
            ch.setStringLength(loc, newStringValue, offset);
        }

        rewriter.replaceOp(op, ValueRange{newStringValue});

        return success();
    }
};

// `s += parts` in place (see TypeScript_StringAppendOp; StringAppendBuilderPass). The text and its buffer's size
// are the builder's two hidden variables; the capacity is 0 while the buffer is not the builder's - it is then
// copied into one that is. The old value goes only after every part is copied: a part may be that very text
// (`s += s`), read from where the buffer is now.
// The size of a marked variable's buffer (TEXT_MARK_ATTR_NAME) that needs `needed` bytes: rounded up to a quarter of its
// highest bit. The size is the same for every length it has room for, so the text's length tells how large its buffer is.
static mlir::Value markedTextSize(mlir::Location loc, mlir::Value needed, ConversionPatternRewriter &rewriter)
{
    auto type = mlir::cast<mlir::IntegerType>(needed.getType());
    auto constant = [&](int64_t value) -> mlir::Value {
        return rewriter.create<LLVM::ConstantOp>(loc, type, rewriter.getIntegerAttr(type, value));
    };
    mlir::Value leading = rewriter.create<LLVM::CountLeadingZerosOp>(loc, type, needed, false);
    mlir::Value top = rewriter.create<LLVM::LShrOp>(loc, constant(static_cast<int64_t>(1) << (type.getWidth() - 2)), leading);
    // a quarter of the highest bit, and 32 bytes at least
    mlir::Value quarter = rewriter.create<LLVM::LShrOp>(loc, top, constant(1));
    mlir::Value isMore = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ugt, quarter, constant(32));
    mlir::Value step = rewriter.create<LLVM::SelectOp>(loc, isMore, quarter, constant(32));
    mlir::Value up = rewriter.create<LLVM::AddOp>(loc, needed, rewriter.create<LLVM::SubOp>(loc, step, constant(1)));
    return rewriter.create<LLVM::AndOp>(loc, up, rewriter.create<LLVM::SubOp>(loc, constant(0), step));
}

class StringAppendOpLowering : public TsLlvmPattern<mlir_ts::StringAppendOp>
{
  public:
    using TsLlvmPattern<mlir_ts::StringAppendOp>::TsLlvmPattern;

    // the length of a part that is a literal, known here; -1 when it is not
    static int64_t literalLength(mlir::Value part)
    {
        if (auto cast = part.getDefiningOp<mlir_ts::CastOp>())
        {
            part = cast.getIn();
        }

        if (auto constant = part.getDefiningOp<mlir_ts::ConstantOp>())
        {
            // up to a NUL, as strlen would read it
            if (auto text = dyn_cast<mlir::StringAttr>(constant.getValue()); text && !text.getValue().contains('\0'))
            {
                return static_cast<int64_t>(text.getValue().size());
            }
        }

        return -1;
    }

    LogicalResult matchAndRewrite(mlir_ts::StringAppendOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        CodeLogicHelper clh(op, rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto loc = op->getLoc();
        auto i8PtrTy = th.getPtrType();
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto constant = [&](int64_t value) { return clh.createIndexConstantOf(llvmIndexType, value); };
        auto maxOf = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
            auto greater = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ugt, a, b);
            return rewriter.create<LLVM::SelectOp>(loc, greater, a, b);
        };
        auto add = [&](mlir::Value a, mlir::Value b) -> mlir::Value {
            return rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{a, b});
        };

        auto slot = transformed.getSlot();
        auto lengthSlot = transformed.getLengthSlot();
        auto capacitySlot = transformed.getCapacitySlot();

        mlir::Value text = rewriter.create<LLVM::LoadOp>(loc, i8PtrTy, slot);
        mlir::Value length = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, lengthSlot);
        mlir::Value capacity = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, capacitySlot);

        // the parts, a null one as "null" (as ts.StringConcat takes it), and their lengths
        SmallVector<mlir::Value> parts;
        SmallVector<mlir::Value> partLengths;
        mlir::Value added = constant(0);
        for (auto [part, original] : llvm::zip(transformed.getParts(), op.getParts()))
        {
            auto partText = nullStringAsText(loc, part, rewriter, tch);
            auto known = literalLength(original);
            mlir::Value partLength = known >= 0 ? constant(known)
                                                : ch.getStringLength(loc, partText);
            parts.push_back(partText);
            partLengths.push_back(partLength);
            added = add(added, partLength);
        }

        auto zero = constant(0);
        auto fresh = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, capacity, zero);

        // Where the slot's is the text's one reference (#2488), a text that is not the builder's is grown where it
        // is in place of being copied: the append that copies would let go of the last reference, and free the
        // block, at once. So `this.text += x` in a method, whose builder starts anew at each call, does not copy
        // the text each time. The header word says so: under rc a count of 1 (HEAP_BLOCK_IMMORTAL, a shared block
        // and a second reference are other values), under own one owner and no extra (0).
        auto &options = tsLlvmContext->compileOptions;
        auto growsUnique = op.getReleaseOld() &&
                           (options.memoryModel == MemoryModelOwn || (options.isRefCounted() && op.getRetainNew()));
        mlir::Type i1Type = th.getLLVMBoolType();
        auto flag = [&](bool value) -> mlir::Value { return clh.createI1ConstantOf(value); };

        // the buffer to append into, the text's length in it, its size, and whether the text was copied into it
        // (kept here: a ValueRange the branch builders return must outlive them)
        SmallVector<mlir::Value, 4> freshValues, uniqueValues, copiedValues, grownValues, keptValues;
        auto copied = [&]() -> ValueRange {
            // a buffer of its own, of just what is needed - a value handed off after every append
            // (`s += x; f(s)`) costs one copy, as without the builder; growth doubles
            auto oldText = nullStringAsText(loc, text, rewriter, tch);
            mlir::Value oldLength = ch.getStringLength(loc, oldText);
            mlir::Value size = add(add(oldLength, added), constant(1));
            mlir::Value newBuffer = ch.StringAlloc(size);
            ch.MemoryCopy(newBuffer, size, oldText, oldLength);
            // the slot's reference, as the ts.Retain of the `+` result the builder replaced took it
            if (op.getRetainNew() && options.isRefCounted())
            {
                OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), options);
                orl.emitRetainValue(mlir_ts::StringType::get(rewriter.getContext()), newBuffer);
            }

            copiedValues = {newBuffer, oldLength, size, flag(true)};
            return ValueRange(copiedValues);
        };

        auto bufferTypes = SmallVector<mlir::Type, 4>{i8PtrTy, llvmIndexType, llvmIndexType, i1Type};
        auto buffer = clh.conditionalBlocksLowering(
            TypeRange(bufferTypes), fresh,
            [&](OpBuilder &, Location) -> ValueRange {
                // the module's variable: its buffer when nobody else has seen it, else one with room
                if (auto mark = transformed.getMark())
                {
                    mlir::Value none = rewriter.create<LLVM::ZeroOp>(loc, i8PtrTy);
                    mlir::Value marked = rewriter.create<LLVM::AtomicRMWOp>(loc, LLVM::AtomicBinOp::xchg, mark, none,
                                                                            LLVM::AtomicOrdering::acq_rel);
                    auto oldText = nullStringAsText(loc, text, rewriter, tch);
                    mlir::Value oldLength = ch.getStringLength(loc, oldText);
                    mlir::Value used = add(oldLength, constant(1));
                    mlir::Value needed = add(used, added);
                    mlir::Value room = markedTextSize(loc, used, rewriter);
                    auto isMarked = rewriter.create<LLVM::AndOp>(
                        loc, rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, text, none),
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, text, marked));
                    mlir::Value fits = rewriter.create<LLVM::AndOp>(
                        loc, isMarked, rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ule, needed, room));
                    return clh.conditionalBlocksLowering(
                        TypeRange(bufferTypes), fits,
                        [&](OpBuilder &, Location) -> ValueRange {
                            uniqueValues = {text, oldLength, room, flag(false)};
                            return ValueRange(uniqueValues);
                        },
                        [&](OpBuilder &, Location) -> ValueRange {
                            // (a new block, the old one left to the collector: another thread may read it)
                            mlir::Value size = markedTextSize(loc, needed, rewriter);
                            mlir::Value newBuffer = ch.StringAlloc(size);
                            ch.MemoryCopy(newBuffer, size, oldText, oldLength);
                            copiedValues = {newBuffer, oldLength, size, flag(true)};
                            return ValueRange(copiedValues);
                        });
                }

                // not the builder's
                if (!growsUnique)
                {
                    return copied();
                }

                auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, text,
                                                            rewriter.create<LLVM::ZeroOp>(loc, i8PtrTy));
                SmallVector<mlir::Value, 1> wordValues;
                mlir::Value isUnique = clh.conditionalBlocksLowering(
                    TypeRange{i1Type}, isNull,
                    [&](OpBuilder &, Location) -> ValueRange {
                        wordValues = {flag(false)};
                        return ValueRange(wordValues);
                    },
                    [&](OpBuilder &, Location) -> ValueRange {
                        mlir::Value word = rewriter.create<LLVM::LoadOp>(loc, th.getI32Type(), ch.getCountPtr(loc, text));
                        wordValues = {rewriter.create<LLVM::ICmpOp>(
                            loc, LLVM::ICmpPredicate::eq, word,
                            clh.createI32ConstantOf(options.memoryModel == MemoryModelOwn ? 0 : 1))};
                        return ValueRange(wordValues);
                    })[0];

                return clh.conditionalBlocksLowering(
                    TypeRange(bufferTypes), isUnique,
                    [&](OpBuilder &, Location) -> ValueRange {
                        // A size that is the same from one append to the next while the text grows a little: the
                        // needed one rounded up to an eighth of its highest bit, so the allocator is asked to move
                        // the block once in an eighth of its size, and the spare room is less than what a reset
                        // gives back.
                        mlir::Value oldLength = ch.getStringLength(loc, text);
                        mlir::Value needed = add(add(oldLength, added), constant(1));
                        auto bits = static_cast<int64_t>(mlir::cast<mlir::IntegerType>(llvmIndexType).getWidth());
                        mlir::Value leading = rewriter.create<LLVM::CountLeadingZerosOp>(loc, llvmIndexType, needed, false);
                        mlir::Value shift = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{constant(bits - 1), leading});
                        mlir::Value top = rewriter.create<LLVM::ShlOp>(loc, llvmIndexType, ValueRange{constant(1), shift});
                        mlir::Value step = maxOf(rewriter.create<LLVM::LShrOp>(loc, llvmIndexType, ValueRange{top, constant(3)}), constant(16));
                        mlir::Value size = rewriter.create<LLVM::AndOp>(
                            loc, llvmIndexType,
                            ValueRange{add(needed, rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{step, constant(1)})),
                                       rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{constant(0), step})});
                        mlir::Value grown = ch.StringRealloc(text, size);
                        uniqueValues = {grown, oldLength, size, flag(false)};
                        return ValueRange(uniqueValues);
                    },
                    [&](OpBuilder &, Location) -> ValueRange { return copied(); });
            },
            [&](OpBuilder &, Location) -> ValueRange {
                auto needed = add(add(length, added), constant(1));
                auto full = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ugt, needed, capacity);
                return clh.conditionalBlocksLowering(
                    TypeRange(bufferTypes), full,
                    [&](OpBuilder &, Location) -> ValueRange {
                        auto size = maxOf(rewriter.create<LLVM::MulOp>(loc, llvmIndexType, ValueRange{capacity, constant(2)}), needed);
                        mlir::Value grown = ch.StringRealloc(text, size);
                        grownValues = {grown, length, size, flag(false)};
                        return ValueRange(grownValues);
                    },
                    [&](OpBuilder &, Location) -> ValueRange {
                        keptValues = {text, length, capacity, flag(false)};
                        return ValueRange(keptValues);
                    });
            });

        mlir::Value newText = buffer[0];
        mlir::Value offset = buffer[1];
        mlir::Value size = buffer[2];

        for (auto [part, partLength] : llvm::zip(parts, partLengths))
        {
            // the text itself (`s += s`) is read from where it is now: the buffer may have moved or been copied
            auto isText = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, part, text);
            mlir::Value source = rewriter.create<LLVM::SelectOp>(loc, isText, newText, part);
            auto dest = rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, th.getI8Type(), newText, ValueRange{offset});
            auto left = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{size, offset});
            ch.MemoryCopy(dest, left, source, partLength);
            offset = add(offset, partLength);
        }

        auto end = rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, th.getI8Type(), newText, ValueRange{offset});
        rewriter.create<LLVM::StoreOp>(loc, clh.createI8ConstantOf(0), end);
        ch.setStringLength(loc, newText, offset);

        // the old value, copied from, goes as the ts.ReleaseSlot the builder replaced would have let it go
        if (op.getReleaseOld() && tsLlvmContext->compileOptions.tracksOwnership())
        {
            clh.conditionalBlocksLowering(
                buffer[3],
                [&](OpBuilder &, Location) -> ValueRange {
                    OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
                    orl.emitReleaseSlot(mlir_ts::StringType::get(rewriter.getContext()), slot);
                    return ValueRange{};
                },
                [&](OpBuilder &, Location) -> ValueRange { return ValueRange{}; });
        }

        rewriter.create<LLVM::StoreOp>(loc, newText, slot);
        rewriter.create<LLVM::StoreOp>(loc, offset, lengthSlot);
        rewriter.create<LLVM::StoreOp>(loc, size, capacitySlot);

        rewriter.eraseOp(op);
        return success();
    }
};

// Before a read that may keep the builder's buffer (TypeScript_StringAppendResetOp): shrink it when more than 4096
// bytes and more than a quarter of the text's length are spare (growth doubles, so up to the text's length may be),
// then capacity 0.
class StringAppendResetOpLowering : public TsLlvmPattern<mlir_ts::StringAppendResetOp>
{
  public:
    using TsLlvmPattern<mlir_ts::StringAppendResetOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::StringAppendResetOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        CodeLogicHelper clh(op, rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto loc = op->getLoc();
        auto llvmIndexType = tch.convertType(th.getIndexType());
        auto slot = transformed.getSlot();
        auto capacitySlot = transformed.getCapacitySlot();

        mlir::Value capacity = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, capacitySlot);
        mlir::Value length = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, transformed.getLengthSlot());
        auto used = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{length, clh.createIndexConstantOf(llvmIndexType, 1)});
        // capacity 0 (not the builder's) gives a spare of 0 - 1 - len: compared signed, never shrunk
        auto spare = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{capacity, used});
        auto quarter = rewriter.create<LLVM::UDivOp>(loc, llvmIndexType, ValueRange{used, clh.createIndexConstantOf(llvmIndexType, 4)});
        auto overQuarter = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt, spare, quarter);
        auto overPage = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt, spare, clh.createIndexConstantOf(llvmIndexType, 4096));
        auto shrink = rewriter.create<LLVM::AndOp>(loc, overQuarter, overPage);

        if (auto mark = transformed.getMark())
        {
            // given back for the next append, when it has the room a marked one's length tells (capacity 0 has not)
            mlir::Value hasRoom = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::uge, capacity, markedTextSize(loc, used, rewriter));
            clh.conditionalBlocksLowering(
                hasRoom,
                [&](OpBuilder &, Location) -> ValueRange {
                    mlir::Value text = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), slot);
                    rewriter.create<LLVM::StoreOp>(loc, text, mark);
                    return ValueRange{};
                },
                [&](OpBuilder &, Location) -> ValueRange { return ValueRange{}; });

            rewriter.create<LLVM::StoreOp>(loc, clh.createIndexConstantOf(llvmIndexType, 0), capacitySlot);
            rewriter.eraseOp(op);
            return success();
        }

        clh.conditionalBlocksLowering(
            shrink,
            [&](OpBuilder &, Location) -> ValueRange {
                // a new block of the text's size: an allocator keeps a block shrunk by less than half where it is
                // (realloc gives nothing back); the header word (an rc count) goes with the text
                mlir::Value text = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), slot);
                mlir::Value shrunk = ch.StringAlloc(used);
                mlir::Value word = rewriter.create<LLVM::LoadOp>(loc, th.getI32Type(), ch.getCountPtr(loc, text));
                rewriter.create<LLVM::StoreOp>(loc, word, ch.getCountPtr(loc, shrunk));
                ch.MemoryCopy(shrunk, used, text, used);
                ch.setStringLength(loc, shrunk, length);
                ch.MemoryFree(text);
                rewriter.create<LLVM::StoreOp>(loc, shrunk, slot);
                return ValueRange{};
            },
            [&](OpBuilder &, Location) -> ValueRange { return ValueRange{}; });

        rewriter.create<LLVM::StoreOp>(loc, clh.createIndexConstantOf(llvmIndexType, 0), capacitySlot);
        rewriter.eraseOp(op);
        return success();
    }
};

// A copy of a string: `length + 1` bytes, from the allocator `ts.StringConcat` uses. C's text (C_TEXT_ATTR_NAME)
// has no length in front of it, and is measured. A null string
// stays null and allocates nothing. An optional `{ptr, i1}` is copied only when it holds a value:
// a pointer whose flag says "none" may be anything.
class StringCopyOpLowering : public TsLlvmPattern<mlir_ts::StringCopyOp>
{
  public:
    using TsLlvmPattern<mlir_ts::StringCopyOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::StringCopyOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(op, rewriter);

        auto loc = op->getLoc();
        auto i8PtrTy = th.getPtrType();
        auto llvmIndexType = tch.convertType(th.getIndexType());
        auto llvmBoolType = th.getLLVMBoolType();
        auto isCText = op->hasAttr(C_TEXT_ATTR_NAME);

        auto copyOf = [&](mlir::Value source, mlir::Value copyIt) {
            return clh.conditionalExpressionLowering(
                loc, i8PtrTy, copyIt,
                [&](OpBuilder &, Location) -> mlir::Value {
                    auto length = isCText ? ch.measureText(loc, source) : ch.getStringLength(loc, source);
                    mlir::Value bytes = rewriter.create<LLVM::AddOp>(
                        loc, llvmIndexType,
                        ValueRange{length, rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, 1))});
                    auto copy = ch.StringAlloc(bytes);
                    ch.MemoryCopy(copy, bytes, source, bytes);
                    ch.setStringLength(loc, copy, length);
                    return copy;
                },
                [&](OpBuilder &, Location) -> mlir::Value { return source; });
        };

        mlir::Value in = transformed.getIn();
        auto isSet = [&](mlir::Value pointer) -> mlir::Value {
            return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, pointer, rewriter.create<LLVM::ZeroOp>(loc, i8PtrTy));
        };

        // An `any` box: a new box of the same bytes. A payload that owns nothing (its descriptor has
        // no release routine) is copied with them; a string payload is copied in turn, as above.
        if (mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(op.getIn().getType()))
        {
            AnyLogic al(op, rewriter, tch, loc, tsLlvmContext->compileOptions);
            TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
            auto boxCopy = clh.conditionalExpressionLowering(
                loc, i8PtrTy, isSet(in),
                [&](OpBuilder &, Location) -> mlir::Value {
                    auto dataOffset = rewriter.create<LLVM::PtrToIntOp>(loc, llvmIndexType, al.getDataPtrOfAny(rewriter.create<LLVM::ZeroOp>(loc, i8PtrTy), /*raw=*/true));
                    mlir::Value bytes = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{dataOffset, al.getDataSizeOfAny(in)});
                    auto copy = ch.MemoryAlloc(bytes);
                    ch.MemoryCopy(copy, bytes, in, bytes);

                    auto tag = al.getTypeOfAny(in);
                    auto releasePtr = rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, tdl.getRecordType(), tdl.getRecordPtrFromTag(tag),
                                                                   ArrayRef<LLVM::GEPArg>{0, TYPE_DESCR_RELEASE});
                    auto release = rewriter.create<LLVM::LoadOp>(loc, i8PtrTy, releasePtr);
                    return clh.conditionalExpressionLowering(
                        loc, i8PtrTy, isSet(release),
                        [&](OpBuilder &, Location) -> mlir::Value {
                            return clh.conditionalExpressionLowering(
                                loc, i8PtrTy, tdl.isKind(tag, TYPE_KIND_STRING),
                                [&](OpBuilder &, Location) -> mlir::Value {
                                    auto dataSlot = al.getDataPtrOfAny(copy);
                                    auto text = rewriter.create<LLVM::LoadOp>(loc, i8PtrTy, dataSlot);
                                    rewriter.create<LLVM::StoreOp>(loc, copyOf(text, isSet(text)), dataSlot);
                                    return copy;
                                },
                                [&](OpBuilder &, Location) -> mlir::Value {
                                    // an object payload has one owner, and the box being copied is it: the
                                    // program stops, as a failed assert does (spec 71)
                                    AssertLogic(op, rewriter, tch, loc, tsLlvmContext->compileOptions)
                                        .check(rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI1Type(), rewriter.getBoolAttr(false)),
                                               "-mm=own cannot copy an 'any' that holds an object; give the object a Shared<T>");
                                    return copy;
                                });
                        },
                        [&](OpBuilder &, Location) -> mlir::Value { return copy; });
                },
                [&](OpBuilder &, Location) -> mlir::Value { return in; });
            rewriter.replaceOp(op, ValueRange{boxCopy});
            return success();
        }

        // An array whose elements own nothing: a new header over a copy of the data block. A null
        // array reads as an empty one, and its copy is an empty array.
        if (auto arrayType = mlir::dyn_cast<mlir_ts::ArrayType>(op.getIn().getType()))
        {
            ArrayLayout al(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            auto length = al.length(arrayType, in);
            auto bytes = al.bytesFor(arrayType, length);
            auto data = al.allocateData(arrayType, bytes);
            ch.MemoryCopy(data, bytes, al.data(arrayType, in), bytes);
            rewriter.replaceOp(op, ValueRange{al.make(arrayType, data, length)});
            return success();
        }

        // A tagged union of a string and data nothing owns (`number | string`, isCopyableString):
        // `{tag, payload}`, its payload a copy of the string when the tag says string, and the union
        // itself when it holds anything else
        auto copyTaggedUnion = [&](mlir::Value tagged) -> mlir::Value {
            TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
            CastLogicHelper castLogic(op, rewriter, tch, tsLlvmContext->compileOptions);

            // the union seen as {tag, string pointer}, as GetValueFromUnionOp reads a member
            auto taggedType = tagged.getType();
            auto partialType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {i8PtrTy, i8PtrTy}, UNION_TYPE_PACKED);
            auto tag = rewriter.create<LLVM::ExtractValueOp>(loc, i8PtrTy, tagged, MLIRHelper::getStructIndex(rewriter, UNION_TAG_INDEX));
            // a union that holds nothing has no tag (the zero one `ts.ValueOrDefault` gives for an optional
            // without a value - a dictionary's read of a key it does not hold): there is no descriptor to read
            return clh.conditionalExpressionLowering(
                loc, taggedType, isSet(tag),
                [&](OpBuilder &, Location) -> mlir::Value {
                    return clh.conditionalExpressionLowering(
                        loc, taggedType, tdl.isKind(tag, TYPE_KIND_STRING),
                        [&](OpBuilder &, Location) -> mlir::Value {
                            auto asText = castLogic.castLLVMTypes(tagged, taggedType, partialType, partialType, /*sizesMayDiffer=*/true);
                            auto text = rewriter.create<LLVM::ExtractValueOp>(loc, i8PtrTy, asText,
                                                                              MLIRHelper::getStructIndex(rewriter, UNION_VALUE_INDEX));
                            auto withCopy = rewriter.create<LLVM::InsertValueOp>(loc, asText, copyOf(text, isSet(text)),
                                                                                 MLIRHelper::getStructIndex(rewriter, UNION_VALUE_INDEX));
                            return castLogic.castLLVMTypes(withCopy, partialType, taggedType, taggedType, /*sizesMayDiffer=*/true);
                        },
                        [&](OpBuilder &, Location) -> mlir::Value { return tagged; });
                },
                [&](OpBuilder &, Location) -> mlir::Value { return tagged; });
        };

        auto isTaggedUnion = [&](mlir::Type type) {
            auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type);
            return unionType && MLIRTypeHelper(rewriter.getContext(), tsLlvmContext->compileOptions).isUnionTypeNeedsTag(loc, unionType)
                && !MLIRTypeHelper::isTaglessUnion(unionType, op);
        };

        if (isTaggedUnion(op.getIn().getType()))
        {
            rewriter.replaceOp(op, ValueRange{copyTaggedUnion(in)});
            return success();
        }

        // an optional of such a union (`T | undefined` of a dictionary read): `{union, i1}`, its union
        // copied as above when the flag says it holds one - one that holds none may be anything
        if (auto optionalOfUnion = mlir::dyn_cast<mlir_ts::OptionalType>(op.getIn().getType());
            optionalOfUnion && isTaggedUnion(optionalOfUnion.getElementType()))
        {
            auto tagged = rewriter.create<LLVM::ExtractValueOp>(loc, in, ArrayRef<int64_t>{0});
            auto hasValue = rewriter.create<LLVM::ExtractValueOp>(loc, in, ArrayRef<int64_t>{1});
            auto copied = clh.conditionalExpressionLowering(
                loc, tagged.getType(), hasValue,
                [&](OpBuilder &, Location) -> mlir::Value { return copyTaggedUnion(tagged); },
                [&](OpBuilder &, Location) -> mlir::Value { return tagged; });
            rewriter.replaceOp(op, ValueRange{rewriter.create<LLVM::InsertValueOp>(loc, in, copied, ArrayRef<int64_t>{0})});
            return success();
        }

        if (mlir::isa<LLVM::LLVMPointerType>(in.getType()))
        {
            rewriter.replaceOp(op, ValueRange{copyOf(in, isSet(in))});
            return success();
        }

        // an optional: `{ptr, i1}`
        auto optionalType = mlir::dyn_cast<LLVM::LLVMStructType>(in.getType());
        if (!optionalType || optionalType.getBody().size() != 2 ||
            !mlir::isa<LLVM::LLVMPointerType>(optionalType.getBody()[0]) || !optionalType.getBody()[1].isInteger(1))
        {
            return rewriter.notifyMatchFailure(op, "ts.StringCopy takes a pointer or a { ptr, i1 } optional");
        }

        auto pointer = rewriter.create<LLVM::ExtractValueOp>(loc, in, ArrayRef<int64_t>{0});
        auto hasValue = rewriter.create<LLVM::ExtractValueOp>(loc, in, ArrayRef<int64_t>{1});
        auto copyIt = rewriter.create<LLVM::AndOp>(loc, llvmBoolType, hasValue, isSet(pointer));
        auto copied = copyOf(pointer, copyIt);
        rewriter.replaceOp(op, ValueRange{rewriter.create<LLVM::InsertValueOp>(loc, in, copied, ArrayRef<int64_t>{0})});
        return success();
    }
};

// `new Shared(x)` (own spec 23): a heap block with the header every block has (a count under rc
// and own, born 0 like any block), whose payload is the value.
class SharedNewOpLowering : public TsLlvmPattern<mlir_ts::SharedNewOp>
{
  public:
    using TsLlvmPattern<mlir_ts::SharedNewOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SharedNewOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto elementType = mlir::cast<mlir_ts::SharedType>(op.getType()).getElementType();
        auto handle = ch.MemoryAlloc(elementType, MemoryAllocSet::Zero);
        rewriter.create<LLVM::StoreOp>(op->getLoc(), transformed.getValue(), handle);
        rewriter.replaceOp(op, ValueRange{handle});
        return success();
    }
};

// `s.value`: the payload starts at the handle.
class SharedValueRefOpLowering : public TsLlvmPattern<mlir_ts::SharedValueRefOp>
{
  public:
    using TsLlvmPattern<mlir_ts::SharedValueRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SharedValueRefOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        rewriter.replaceOp(op, ValueRange{transformed.getShared()});
        return success();
    }
};

// `Shared.count(s)`: the header word under rc and own; gc and none never write it.
class SharedCountOpLowering : public TsLlvmPattern<mlir_ts::SharedCountOp>
{
  public:
    using TsLlvmPattern<mlir_ts::SharedCountOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SharedCountOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();
        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto numberType = tch.convertType(op.getType());
        if (!tsLlvmContext->compileOptions.tracksOwnership())
        {
            rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(op, numberType, rewriter.getFloatAttr(numberType, -1.0));
            return success();
        }

        auto wordType = th.getI32Type();
        auto word = rewriter.create<LLVM::LoadOp>(loc, wordType, ch.getCountPtr(loc, transformed.getShared()));
        // the count without the shared bit (Defines.h, beside HEAP_BLOCK_IMMORTAL)
        auto mask = rewriter.create<LLVM::ConstantOp>(
            loc, wordType, rewriter.getIntegerAttr(wordType, llvm::APInt::getLowBitsSet(HEAP_BLOCK_WORD_BITS, HEAP_BLOCK_WORD_BITS - 1)));
        auto count = rewriter.create<LLVM::AndOp>(loc, wordType, word, mask);
        rewriter.replaceOpWithNewOp<LLVM::SIToFPOp>(op, numberType, count);
        return success();
    }
};

// `new WeakRef(x)` (own spec 84). none: x's own pointer, never freed. gc: a block holding x's
// address complemented, which the collector does not take for a pointer to x, registered as a
// disappearing link so that the collector zeroes it when x goes (gc.h's GC_HIDE_POINTER).
class WeakRefNewOpLowering : public TsLlvmPattern<mlir_ts::WeakRefNewOp>
{
  public:
    using TsLlvmPattern<mlir_ts::WeakRefNewOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::WeakRefNewOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();
        auto &compileOptions = tsLlvmContext->compileOptions;
        // own: the target's pointer, counted by the retains own leaves for it (MLIRGen's first);
        // none: the target's pointer, never freed
        if (!compileOptions.needsGCRuntime())
        {
            rewriter.replaceOp(op, ValueRange{transformed.getTarget()});
            return success();
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), compileOptions);

        auto llvmIndexType = tch.convertType(th.getIndexType());
        auto link = ch.MemoryAlloc(th.getIndexType(), MemoryAllocSet::Zero);
        auto address = rewriter.create<LLVM::PtrToIntOp>(loc, llvmIndexType, transformed.getTarget());
        auto allBits = rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, -1));
        auto hidden = rewriter.create<LLVM::XOrOp>(loc, llvmIndexType, address, allBits);
        rewriter.create<LLVM::StoreOp>(loc, hidden, link);

        auto registerLink = ch.getOrInsertFunction(
            "GC_general_register_disappearing_link",
            th.getFunctionType(rewriter.getI32Type(), {th.getPtrType(), th.getPtrType()}));
        rewriter.create<LLVM::CallOp>(loc, registerLink, ValueRange{link, transformed.getTarget()});
        rewriter.replaceOp(op, ValueRange{link});
        return success();
    }
};

// `w.deref()`: an optional holding the target, empty once it is gone. none: always the target.
// gc: the link's word, which the collector zeroed if the target went.
class WeakRefDerefOpLowering : public TsLlvmPattern<mlir_ts::WeakRefDerefOp>
{
  public:
    using TsLlvmPattern<mlir_ts::WeakRefDerefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::WeakRefDerefOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();
        auto &compileOptions = tsLlvmContext->compileOptions;
        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());

        mlir::Value target = transformed.getWeakRef();

        // a read of a @weak field (own spec 93): the class pointer itself. `raw` leaves it untested;
        // `checked` stops the program when it points at a tombstone (a null pointer is null)
        if (op.getChecked() || op.getRaw())
        {
            if (op.getChecked() && compileOptions.memoryModel == MemoryModelOwn)
            {
                OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), compileOptions);
                auto alive = orl.emitWeakTargetAliveOrNull(target);
                auto null = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
                auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, target, null);
                auto readable = rewriter.create<LLVM::OrOp>(loc, isNull, alive);
                AssertLogic al(op, rewriter, getTypeConverter(), loc, compileOptions);
                al.check(readable, "the @weak field '" + op.getWeakField().value_or("").str() +
                                       "' was read after its object was freed");
            }

            rewriter.replaceOp(op, target);
            return success();
        }

        // own: the target, unless its block is a tombstone (Defines.h, beside HEAP_BLOCK_IMMORTAL)
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), compileOptions);
            auto alive = orl.emitWeakTargetAliveOrNull(target);
            auto null = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
            target = rewriter.create<LLVM::SelectOp>(loc, alive, target, null);
        }
        if (compileOptions.needsGCRuntime())
        {
            auto llvmIndexType = tch.convertType(th.getIndexType());
            auto hidden = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, transformed.getWeakRef());
            auto zero = rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, 0));
            auto allBits = rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, -1));
            auto cleared = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, hidden, zero);
            auto address = rewriter.create<LLVM::XOrOp>(loc, llvmIndexType, hidden, allBits);
            auto revealed = rewriter.create<LLVM::IntToPtrOp>(loc, th.getPtrType(), address.getResult());
            auto null = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
            target = rewriter.create<LLVM::SelectOp>(loc, cleared, null, revealed);
        }

        auto null = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        auto alive = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, target, null);
        auto llvmOptType = tch.convertType(op.getType());
        mlir::Value optional = rewriter.create<LLVM::UndefOp>(loc, llvmOptType);
        optional = rewriter.create<LLVM::InsertValueOp>(loc, llvmOptType, optional, target,
                                                        MLIRHelper::getStructIndex(rewriter, OPTIONAL_VALUE_INDEX));
        rewriter.replaceOpWithNewOp<LLVM::InsertValueOp>(op, llvmOptType, optional, alive,
                                                         MLIRHelper::getStructIndex(rewriter, OPTIONAL_HASVALUE_INDEX));
        return success();
    }
};

static mlir::Value negate(ConversionPatternRewriter &rewriter, mlir::Location loc, mlir::Value flag)
{
    auto isTrue = rewriter.create<LLVM::ConstantOp>(loc, flag.getType(), rewriter.getIntegerAttr(flag.getType(), 1));
    return rewriter.create<LLVM::XOrOp>(loc, flag, isTrue);
}

class StringCompareOpLowering : public TsLlvmPattern<mlir_ts::StringCompareOp>
{
  public:
    using TsLlvmPattern<mlir_ts::StringCompareOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::StringCompareOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        TypeHelper th(rewriter);
        CodeLogicHelper clh(op, rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));

        auto loc = op->getLoc();

        auto i8PtrTy = th.getPtrType();

        auto code = (SyntaxKind)op.getCode();
        auto isNotEquals = code == SyntaxKind::ExclamationEqualsToken || code == SyntaxKind::ExclamationEqualsEqualsToken;
        auto isEquality = isNotEquals || code == SyntaxKind::EqualsEqualsToken || code == SyntaxKind::EqualsEqualsEqualsToken;

        // compare ptrs first
        auto intPtrType = llvmtch.getIntPtrType(0);
        auto const0 = clh.createIConstantOf(llvmtch.getPointerBitwidth(0), 0);
        auto leftPtrValue = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, transformed.getOp1());
        auto rightPtrValue = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, transformed.getOp2());
        auto ptrCmpResult1 = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, leftPtrValue, const0);
        auto ptrCmpResult2 = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, rightPtrValue, const0);
        auto cmp32Result1 = rewriter.create<mlir_ts::CastOp>(loc, th.getI32Type(), ptrCmpResult1);
        auto cmp32Result2 = rewriter.create<mlir_ts::CastOp>(loc, th.getI32Type(), ptrCmpResult2);
        auto cmpResult = rewriter.create<LLVM::AndOp>(loc, cmp32Result1, cmp32Result2);
        auto const0I32 = clh.createI32ConstantOf(0);
        auto ptrCmpResult = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, cmpResult, const0I32);

        auto result = clh.conditionalExpressionLowering(
            loc, th.getLLVMBoolType(), ptrCmpResult,
            [&](OpBuilder &builder, Location loc) {
                // both not null
                if (isEquality && !op->hasAttr(C_TEXT_ATTR_NAME))
                {
                    auto equal = ch.StringsEqual(loc, transformed.getOp1(), transformed.getOp2());
                    return isNotEquals ? negate(rewriter, loc, equal) : equal;
                }

                auto const0 = clh.createI32ConstantOf(0);
                auto strcmpFuncOp = ch.getOrInsertFunction("strcmp", th.getFunctionType(th.getI32Type(), {i8PtrTy, i8PtrTy}));
                auto compareResult =
                    rewriter.create<LLVM::CallOp>(loc, strcmpFuncOp, ValueRange{transformed.getOp1(), transformed.getOp2()});

                // else compare body
                mlir::Value bodyCmpResult;
                switch ((SyntaxKind)op.getCode())
                {
                case SyntaxKind::EqualsEqualsToken:
                case SyntaxKind::EqualsEqualsEqualsToken:
                    bodyCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, compareResult.getResult(), const0);
                    break;
                case SyntaxKind::ExclamationEqualsToken:
                case SyntaxKind::ExclamationEqualsEqualsToken:
                    bodyCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, compareResult.getResult(), const0);
                    break;
                case SyntaxKind::GreaterThanToken:
                    bodyCmpResult = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt,
                                                                  compareResult.getResult(), const0);
                    break;
                case SyntaxKind::GreaterThanEqualsToken:
                    bodyCmpResult = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sge,
                                                                  compareResult.getResult(), const0);
                    break;
                case SyntaxKind::LessThanToken:
                    bodyCmpResult = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt,
                                                                  compareResult.getResult(), const0);
                    break;
                case SyntaxKind::LessThanEqualsToken:
                    bodyCmpResult = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sle,
                                                                  compareResult.getResult(), const0);
                    break;
                default:
                    // op's opcode always comes from LogicalBinaryOp, whose only construction
                    // sites (traced across the whole codebase) use one of the 8 relational
                    // operators handled above.
                    op->emitError() << TSLANG_CODE(20066) << "unsupported string comparison operator";
                    return mlir::Value();
                }

                return bodyCmpResult;
            },
            [&](OpBuilder &builder, Location loc) {
                // else compare body
                mlir::Value ptrCmpResult;
                switch ((SyntaxKind)op.getCode())
                {
                case SyntaxKind::EqualsEqualsToken:
                case SyntaxKind::EqualsEqualsEqualsToken:
                    ptrCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, leftPtrValue, rightPtrValue);
                    break;
                case SyntaxKind::ExclamationEqualsToken:
                case SyntaxKind::ExclamationEqualsEqualsToken:
                    ptrCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, leftPtrValue, rightPtrValue);
                    break;
                case SyntaxKind::GreaterThanToken:
                    ptrCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt, leftPtrValue, rightPtrValue);
                    break;
                case SyntaxKind::GreaterThanEqualsToken:
                    ptrCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sge, leftPtrValue, rightPtrValue);
                    break;
                case SyntaxKind::LessThanToken:
                    ptrCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, leftPtrValue, rightPtrValue);
                    break;
                case SyntaxKind::LessThanEqualsToken:
                    ptrCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sle, leftPtrValue, rightPtrValue);
                    break;
                default:
                    // op's opcode always comes from LogicalBinaryOp, whose only construction
                    // sites (traced across the whole codebase) use one of the 8 relational
                    // operators handled above.
                    op->emitError() << TSLANG_CODE(20066) << "unsupported string comparison operator";
                    return mlir::Value();
                }

                return ptrCmpResult;
            });

        rewriter.replaceOp(op, result);

        return success();
    }
};

class AnyCompareOpLowering : public TsLlvmPattern<mlir_ts::AnyCompareOp>
{
  public:
    using TsLlvmPattern<mlir_ts::AnyCompareOp>::TsLlvmPattern;

    // same-representation compare: valid when both operands are known to hold the
    // same underlying kind (used both when the loose == / != tags actually match, and
    // for ===/!==/relational ops, which never coerce across kinds).
    mlir::Value sameKindCompare(mlir_ts::AnyCompareOp op, mlir::Value op1, mlir::Value op2, SyntaxKind code,
                                mlir::Location loc, AnyLogic &al, CodeLogicHelper &clh, TypeHelper &th,
                                LLVMCodeHelper &ch, LLVMTypeConverterHelper &llvmtch,
                                ConversionPatternRewriter &rewriter) const
    {
        auto i8PtrTy = th.getPtrType();

        auto compareResultWith0 = [&](mlir::Value compareResult) -> mlir::Value {
            auto const0 = clh.createI32ConstantOf(0);
            switch (code)
            {
            case SyntaxKind::EqualsEqualsToken:
            case SyntaxKind::EqualsEqualsEqualsToken:
                return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, compareResult, const0);
            case SyntaxKind::ExclamationEqualsToken:
            case SyntaxKind::ExclamationEqualsEqualsToken:
                return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, compareResult, const0);
            case SyntaxKind::GreaterThanToken:
                return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt, compareResult, const0);
            case SyntaxKind::GreaterThanEqualsToken:
                return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sge, compareResult, const0);
            case SyntaxKind::LessThanToken:
                return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, compareResult, const0);
            case SyntaxKind::LessThanEqualsToken:
                return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sle, compareResult, const0);
            default:
                op->emitError() << TSLANG_CODE(20067) << "unsupported 'any' comparison operator";
                return mlir::Value();
            }
        };

        // two strings compare by their text: their payload is a pointer, and comparing its bytes
        // made two equal strings unequal unless they were the same literal
        TypeConverterHelper tch(getTypeConverter());
        TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
        auto tag1 = al.getTypeOfAny(op1);
        auto tag2 = al.getTypeOfAny(op2);
        auto bothStrings = rewriter.create<LLVM::AndOp>(loc, tdl.isKind(tag1, TYPE_KIND_STRING), tdl.isKind(tag2, TYPE_KIND_STRING));
        auto isNotEquals = code == SyntaxKind::ExclamationEqualsToken || code == SyntaxKind::ExclamationEqualsEqualsToken;
        auto isEquality = isNotEquals || code == SyntaxKind::EqualsEqualsToken || code == SyntaxKind::EqualsEqualsEqualsToken;
        auto compareOthers = [&](OpBuilder &, Location) -> mlir::Value {
            if (!isEquality)
            {
                return compareBytes(op, op1, op2, code, loc, al, clh, th, ch, llvmtch, rewriter);
            }

            // an object literal held in the box itself is that box: `f({ a: 1 }, { a: 1 })` gives two objects, and they were
            // the same one by their bytes (#1746). And a value of another kind is another value, whatever its bytes
            // (`{ a: 1 }` and 1)
            auto kind1 = tdl.getKindFromTag(tag1);
            auto kind2 = tdl.getKindFromTag(tag2);
            auto isOf = [&](mlir::Value kind, int expected) {
                return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, kind, clh.createI32ConstantOf(expected));
            };
            auto isAnyOf = [&](mlir::Value kind) {
                return rewriter.create<LLVM::OrOp>(
                    loc, isOf(kind, TYPE_KIND_TUPLE), rewriter.create<LLVM::OrOp>(loc, isOf(kind, TYPE_KIND_NUMBER), isOf(kind, TYPE_KIND_STRING)));
            };
            auto otherKind = rewriter.create<LLVM::AndOp>(loc, rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, kind1, kind2),
                                                          rewriter.create<LLVM::OrOp>(loc, isAnyOf(kind1), isAnyOf(kind2)));
            auto names = rewriter.create<LLVM::AndOp>(loc, tdl.getLayoutFromTag(tag1), clh.createI32ConstantOf(LAYOUT_HAS_NAMES));
            auto isObject = rewriter.create<LLVM::AndOp>(loc, isOf(kind1, TYPE_KIND_TUPLE),
                                                         rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, names, clh.createI32ConstantOf(0)));
            auto byReference = rewriter.create<LLVM::OrOp>(loc, otherKind, isObject);
            return clh.conditionalExpressionLowering(
                loc, th.getLLVMBoolType(), byReference,
                [&](OpBuilder &, Location) -> mlir::Value {
                    return rewriter.create<LLVM::ICmpOp>(loc, isNotEquals ? LLVM::ICmpPredicate::ne : LLVM::ICmpPredicate::eq, op1, op2);
                },
                [&](OpBuilder &, Location) { return compareBytes(op, op1, op2, code, loc, al, clh, th, ch, llvmtch, rewriter); });
        };
        return clh.conditionalExpressionLowering(
            loc, th.getLLVMBoolType(), bothStrings,
            [&](OpBuilder &, Location) -> mlir::Value {
                if (isEquality)
                {
                    auto equal = ch.StringsEqual(loc, al.UnboxAny(op1, i8PtrTy), al.UnboxAny(op2, i8PtrTy));
                    return isNotEquals ? negate(rewriter, loc, equal) : equal;
                }

                auto strcmpFuncOp = ch.getOrInsertFunction("strcmp", th.getFunctionType(th.getI32Type(), {i8PtrTy, i8PtrTy}));
                auto compareResult = rewriter.create<LLVM::CallOp>(
                    loc, strcmpFuncOp, ValueRange{al.UnboxAny(op1, i8PtrTy), al.UnboxAny(op2, i8PtrTy)});
                return compareResultWith0(compareResult.getResult());
            },
            compareOthers);
    }

    // the payloads' bytes: for everything but a string, whose payload is a pointer
    mlir::Value compareBytes(mlir_ts::AnyCompareOp op, mlir::Value op1, mlir::Value op2, SyntaxKind code,
                             mlir::Location loc, AnyLogic &al, CodeLogicHelper &clh, TypeHelper &th,
                             LLVMCodeHelper &ch, LLVMTypeConverterHelper &llvmtch,
                             ConversionPatternRewriter &rewriter) const
    {
        auto i8PtrTy = th.getPtrType();
        auto llvmIndexType = llvmtch.typeConverter->convertType(th.getIndexType());

        // the default library declares memcmp itself (lib.native.d.ts): where its declaration is not lowered yet (a
        // module variable's initializer), it is called by its name - one declared here as well was "redefinition of
        // symbol named 'memcmp'"
        auto memcmpType = th.getFunctionType(th.getI32Type(), {i8PtrTy, i8PtrTy, llvmIndexType});
        auto *declaredMemcmp = op->getParentOfType<ModuleOp>().lookupSymbol("memcmp");
        auto callMemcmp = [&](ValueRange args) -> LLVM::CallOp {
            if (declaredMemcmp && !isa<LLVM::LLVMFuncOp>(declaredMemcmp))
            {
                return rewriter.create<LLVM::CallOp>(loc, memcmpType, FlatSymbolRefAttr::get(rewriter.getContext(), "memcmp"), args);
            }

            return rewriter.create<LLVM::CallOp>(loc, ch.getOrInsertFunction("memcmp", memcmpType), args);
        };

        auto sizeAny1 = al.getDataSizeOfAny(op1);
        auto sizeAny2 = al.getDataSizeOfAny(op2);

        auto sizesEqual = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, sizeAny1, sizeAny2);

        auto dataPtr1 = al.getDataPtrOfAny(op1);
        auto dataPtr2 = al.getDataPtrOfAny(op2);

        return clh.conditionalExpressionLowering(
            loc, th.getLLVMBoolType(), sizesEqual,
            [&](OpBuilder &builder, Location loc) {
                auto const0 = clh.createI32ConstantOf(0);
                // sizeAny1 equals sizeAny2
                auto compareResult = callMemcmp(ValueRange{dataPtr1, dataPtr2, sizeAny1});

                // else compare body
                mlir::Value bodyCmpResult;
                switch (code)
                {
                case SyntaxKind::EqualsEqualsToken:
                case SyntaxKind::EqualsEqualsEqualsToken:
                    bodyCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, compareResult.getResult(), const0);
                    break;
                case SyntaxKind::ExclamationEqualsToken:
                case SyntaxKind::ExclamationEqualsEqualsToken:
                    bodyCmpResult =
                        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, compareResult.getResult(), const0);
                    break;
                case SyntaxKind::GreaterThanToken:
                    bodyCmpResult = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt,
                                                                  compareResult.getResult(), const0);
                    break;
                case SyntaxKind::GreaterThanEqualsToken:
                    bodyCmpResult = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sge,
                                                                  compareResult.getResult(), const0);
                    break;
                case SyntaxKind::LessThanToken:
                    bodyCmpResult = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt,
                                                                  compareResult.getResult(), const0);
                    break;
                case SyntaxKind::LessThanEqualsToken:
                    bodyCmpResult = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sle,
                                                                  compareResult.getResult(), const0);
                    break;
                default:
                    // code always comes from LogicalBinaryOp's opcode, whose only construction
                    // sites (traced across the whole codebase) use one of the 8 relational
                    // operators handled above.
                    op->emitError() << TSLANG_CODE(20067) << "unsupported 'any' comparison operator";
                    return mlir::Value();
                }

                return bodyCmpResult;
            },
            [&](OpBuilder &builder, Location loc) {
                // sizes (and therefore kinds) differ: == and === are false, != and !== are true,
                // and an ordering is false
                return (mlir::Value)clh.createI1ConstantOf(code == SyntaxKind::ExclamationEqualsToken ||
                                                           code == SyntaxKind::ExclamationEqualsEqualsToken);
            });
    }

    // Two numeric `any`s compare by value, as JavaScript numbers: `1.0 === 1`, whatever widths they
    // were boxed with. Comparing their bytes made a number and an integer never equal - and never
    // unequal either, `!==` included - and ordered them by their bytes.
    mlir::Value compareNumbers(mlir::Value op1, mlir::Value tag1, mlir::Value op2, mlir::Value tag2, SyntaxKind code,
                               mlir::Location loc, AnyLogic &al, CodeLogicHelper &clh, TypeHelper &th,
                               LLVMTypeConverterHelper &llvmtch, ConversionPatternRewriter &rewriter) const
    {
        auto value1 = unboxAnyNumberAsF64(op1, tag1, loc, al, clh, th, llvmtch, rewriter);
        auto value2 = unboxAnyNumberAsF64(op2, tag2, loc, al, clh, th, llvmtch, rewriter);

        LLVM::FCmpPredicate predicate;
        switch (code)
        {
        case SyntaxKind::EqualsEqualsToken:
        case SyntaxKind::EqualsEqualsEqualsToken:
            predicate = LLVM::FCmpPredicate::oeq;
            break;
        case SyntaxKind::ExclamationEqualsToken:
        case SyntaxKind::ExclamationEqualsEqualsToken:
            predicate = LLVM::FCmpPredicate::une;
            break;
        case SyntaxKind::GreaterThanToken:
            predicate = LLVM::FCmpPredicate::ogt;
            break;
        case SyntaxKind::GreaterThanEqualsToken:
            predicate = LLVM::FCmpPredicate::oge;
            break;
        case SyntaxKind::LessThanToken:
            predicate = LLVM::FCmpPredicate::olt;
            break;
        case SyntaxKind::LessThanEqualsToken:
            predicate = LLVM::FCmpPredicate::ole;
            break;
        default:
            emitError(loc) << TSLANG_CODE(20067) << "unsupported 'any' comparison operator";
            return mlir::Value();
        }

        return rewriter.create<LLVM::FCmpOp>(loc, predicate, value1, value2);
    }

    // JS loose equality across differing `any` payload kinds: number<->string,
    // number<->boolean, string<->boolean each coerce (number.toString()/parseFloat(),
    // boolean->0|1, boolean->"true"|"false") rather than comparing raw bytes. Only
    // reached for ==/!= once the runtime type tags are known to differ.
    mlir::Value coerceAndCompareMixedKinds(mlir::Value op1, mlir::Value op2, mlir::Value tag1, mlir::Value tag2,
                                           SyntaxKind code, mlir::Location loc, AnyLogic &al, CastLogicHelper &castLogic,
                                           CodeLogicHelper &clh, TypeHelper &th, LLVMCodeHelper &ch, TypeConverterHelper &tch,
                                           ConversionPatternRewriter &rewriter) const
    {
        auto isEquals = code == SyntaxKind::EqualsEqualsToken;

        auto numberTy = mlir_ts::NumberType::get(rewriter.getContext());
        auto stringTy = mlir_ts::StringType::get(rewriter.getContext());
        auto booleanTy = mlir_ts::BooleanType::get(rewriter.getContext());

        // typeOfAsString reports concrete-width tags ("s32"/"s64"/...) for integer
        // literals and only uses "number" for float-typed values (see
        // TypeOfOpHelper::typeOfAsString), so "is this any numeric" cannot just test the
        // name "number". The descriptor behind every tag carries the category directly, so
        // this is one load and one compare rather than a chain of strcmps -- and it covers
        // every numeric width rather than the nine that were spelled out here before.
        TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
        auto isKind = [&](mlir::Value tag, int kind) { return tdl.isKind(tag, kind); };

        LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));
        auto unboxNumericAsF64 = [&](mlir::Value numberSideAny, mlir::Value numberTag) {
            return unboxAnyNumberAsF64(numberSideAny, numberTag, loc, al, clh, th, llvmtch, rewriter);
        };

        auto compareAsNumber = [&](mlir::Value numVal1, mlir::Value numVal2) {
            return (mlir::Value)rewriter.create<LLVM::FCmpOp>(
                loc, isEquals ? LLVM::FCmpPredicate::oeq : LLVM::FCmpPredicate::une, numVal1, numVal2);
        };

        auto compareAsString = [&](mlir::Value strVal1, mlir::Value strVal2) {
            auto equal = ch.StringsEqual(loc, strVal1, strVal2);
            return isEquals ? equal : negate(rewriter, loc, equal);
        };

        // number <-> string: coerce the string side with parseFloat
        auto numberStringCase = [&](mlir::Value numberSideAny, mlir::Value numberTag, mlir::Value stringSideAny) {
            auto numVal = unboxNumericAsF64(numberSideAny, numberTag);
            auto strVal = al.UnboxAny(stringSideAny, th.getPtrType());
            auto coercedNum = castLogic.cast(strVal, stringTy, numberTy);
            return compareAsNumber(numVal, coercedNum);
        };

        // boolean <-> number: coerce the boolean side to 0.0/1.0
        auto booleanNumberCase = [&](mlir::Value booleanSideAny, mlir::Value numberSideAny, mlir::Value numberTag) {
            auto boolVal = al.UnboxAny(booleanSideAny, th.getLLVMBoolType());
            auto numVal = unboxNumericAsF64(numberSideAny, numberTag);
            auto coercedNum = castLogic.cast(boolVal, booleanTy, numberTy);
            return compareAsNumber(coercedNum, numVal);
        };

        // boolean <-> string: coerce the boolean side to "true"/"false"
        auto booleanStringCase = [&](mlir::Value booleanSideAny, mlir::Value stringSideAny) {
            auto boolVal = al.UnboxAny(booleanSideAny, th.getLLVMBoolType());
            auto strVal = al.UnboxAny(stringSideAny, th.getPtrType());
            auto coercedStr = castLogic.cast(boolVal, booleanTy, stringTy);
            return compareAsString(coercedStr, strVal);
        };

        // (a bigint is compared by its value too, `5n == "5"`)
        auto isNumeric = [&](mlir::Value tag) {
            return (mlir::Value)rewriter.create<LLVM::OrOp>(loc, isKind(tag, TYPE_KIND_NUMBER), isKind(tag, TYPE_KIND_BIGINT));
        };

        auto tag1IsNumber = isNumeric(tag1);
        auto tag1IsString = isKind(tag1, TYPE_KIND_STRING);
        auto tag1IsBoolean = isKind(tag1, TYPE_KIND_BOOLEAN);
        auto tag2IsNumber = isNumeric(tag2);
        auto tag2IsString = isKind(tag2, TYPE_KIND_STRING);
        auto tag2IsBoolean = isKind(tag2, TYPE_KIND_BOOLEAN);

        auto op1IsNumberOp2IsString = rewriter.create<LLVM::AndOp>(loc, tag1IsNumber, tag2IsString);
        auto op1IsStringOp2IsNumber = rewriter.create<LLVM::AndOp>(loc, tag1IsString, tag2IsNumber);
        auto op1IsBooleanOp2IsNumber = rewriter.create<LLVM::AndOp>(loc, tag1IsBoolean, tag2IsNumber);
        auto op1IsNumberOp2IsBoolean = rewriter.create<LLVM::AndOp>(loc, tag1IsNumber, tag2IsBoolean);
        auto op1IsBooleanOp2IsString = rewriter.create<LLVM::AndOp>(loc, tag1IsBoolean, tag2IsString);
        auto op1IsStringOp2IsBoolean = rewriter.create<LLVM::AndOp>(loc, tag1IsString, tag2IsBoolean);

        return clh.conditionalExpressionLowering(
            loc, th.getLLVMBoolType(), op1IsNumberOp2IsString,
            [&](OpBuilder &, Location loc) { return numberStringCase(op1, tag1, op2); },
            [&](OpBuilder &builder, Location loc) {
                return clh.conditionalExpressionLowering(
                    loc, th.getLLVMBoolType(), op1IsStringOp2IsNumber,
                    [&](OpBuilder &, Location loc) { return numberStringCase(op2, tag2, op1); },
                    [&](OpBuilder &builder, Location loc) {
                        return clh.conditionalExpressionLowering(
                            loc, th.getLLVMBoolType(), op1IsBooleanOp2IsNumber,
                            [&](OpBuilder &, Location loc) { return booleanNumberCase(op1, op2, tag2); },
                            [&](OpBuilder &builder, Location loc) {
                                return clh.conditionalExpressionLowering(
                                    loc, th.getLLVMBoolType(), op1IsNumberOp2IsBoolean,
                                    [&](OpBuilder &, Location loc) { return booleanNumberCase(op2, op1, tag1); },
                                    [&](OpBuilder &builder, Location loc) {
                                        return clh.conditionalExpressionLowering(
                                            loc, th.getLLVMBoolType(), op1IsBooleanOp2IsString,
                                            [&](OpBuilder &, Location loc) { return booleanStringCase(op1, op2); },
                                            [&](OpBuilder &builder, Location loc) {
                                                return clh.conditionalExpressionLowering(
                                                    loc, th.getLLVMBoolType(), op1IsStringOp2IsBoolean,
                                                    [&](OpBuilder &, Location loc) { return booleanStringCase(op2, op1); },
                                                    [&](OpBuilder &builder, Location loc) {
                                                        // no known coercion: kinds differ and are unequal
                                                        return (mlir::Value)clh.createI1ConstantOf(!isEquals);
                                                    });
                                            });
                                    });
                            });
                    });
            });
    }

    LogicalResult matchAndRewrite(mlir_ts::AnyCompareOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter);
        CodeLogicHelper clh(op, rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());
        LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));
        CastLogicHelper castLogic(op, rewriter, tch, tsLlvmContext->compileOptions);

        auto loc = op->getLoc();
        auto code = (SyntaxKind)op.getCode();

        AnyLogic al(op, rewriter, tch, loc, tsLlvmContext->compileOptions);

        auto op1 = transformed.getOp1();
        auto op2 = transformed.getOp2();

        auto compareOtherBoxes = [&](mlir::Value tag1, mlir::Value tag2) -> mlir::Value {
            // only loose equality (==/!=) coerces across differing payload kinds; strict
            // equality and ordering compare the underlying bytes.
            if (code != SyntaxKind::EqualsEqualsToken && code != SyntaxKind::ExclamationEqualsToken)
            {
                return sameKindCompare(op, op1, op2, code, loc, al, clh, th, ch, llvmtch, rewriter);
            }

            auto tagsEqual = ch.StringsEqual(loc, tag1, tag2);

            return clh.conditionalExpressionLowering(
                loc, th.getLLVMBoolType(), tagsEqual,
                [&](OpBuilder &builder, Location loc) { return sameKindCompare(op, op1, op2, code, loc, al, clh, th, ch, llvmtch, rewriter); },
                [&](OpBuilder &builder, Location loc) { return coerceAndCompareMixedKinds(op1, op2, tag1, tag2, code, loc, al, castLogic, clh, th, ch, tch, rewriter); });
        };

        auto compareBoxes = [&]() -> mlir::Value {
            auto tag1 = al.getTypeOfAny(op1);
            auto tag2 = al.getTypeOfAny(op2);

            // two numbers compare by value for every operator, whichever widths they were boxed with
            TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
            auto isNumber1 = tdl.isKind(tag1, TYPE_KIND_NUMBER);
            auto isNumber2 = tdl.isKind(tag2, TYPE_KIND_NUMBER);
            mlir::Value bothNumbers = rewriter.create<LLVM::AndOp>(loc, isNumber1, isNumber2);
            // ...and a number and a bigint, for every operator but === and !==: `5n == 5` is true (it was false, their
            // kinds differ, #2189)
            if (code != SyntaxKind::EqualsEqualsEqualsToken && code != SyntaxKind::ExclamationEqualsEqualsToken)
            {
                auto numberAndBigint = rewriter.create<LLVM::AndOp>(loc, isNumber1, tdl.isKind(tag2, TYPE_KIND_BIGINT));
                auto bigintAndNumber = rewriter.create<LLVM::AndOp>(loc, tdl.isKind(tag1, TYPE_KIND_BIGINT), isNumber2);
                bothNumbers = rewriter.create<LLVM::OrOp>(loc, bothNumbers,
                                                          rewriter.create<LLVM::OrOp>(loc, numberAndBigint, bigintAndNumber));
            }
            return clh.conditionalExpressionLowering(
                loc, th.getLLVMBoolType(), bothNumbers,
                [&](OpBuilder &, Location loc) {
                    return compareNumbers(op1, tag1, op2, tag2, code, loc, al, clh, th, llvmtch, rewriter);
                },
                [&](OpBuilder &, Location loc) { return compareOtherBoxes(tag1, tag2); });
        };

        // `undefined` and `null` in an `any`, answered before any box is opened: `u == undefined`
        // of an `any` holding undefined was false - the box's tag and bytes were compared against
        // `undefined` or `null` turned into an `any`, which is a null pointer rather than a box,
        // so its tag was read from address 8 - and a zeroed `any` slot is a null pointer too. A
        // null pointer is undefined; otherwise the tag's kind says. Loosely, undefined and null
        // equal each other and nothing else; strictly, each equals only itself.
        auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
        auto kindOf = [&](mlir::Value anyValue) {
            auto isNullPtr = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, anyValue, nullPtr);
            return clh.conditionalExpressionLowering(
                loc, th.getI32Type(), isNullPtr,
                [&](OpBuilder &, Location) { return (mlir::Value)clh.createI32ConstantOf(TYPE_KIND_UNDEFINED); },
                [&](OpBuilder &, Location) { return tdl.getKindFromTag(al.getTypeOfAny(anyValue)); });
        };

        auto isNullish = [&](mlir::Value kind) {
            auto isUndefined = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, kind, clh.createI32ConstantOf(TYPE_KIND_UNDEFINED));
            auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, kind, clh.createI32ConstantOf(TYPE_KIND_NULL));
            return (mlir::Value)rewriter.create<LLVM::OrOp>(loc, isUndefined, isNull);
        };

        auto kind1 = kindOf(op1);
        auto kind2 = kindOf(op2);
        auto nullish1 = isNullish(kind1);
        auto nullish2 = isNullish(kind2);
        auto eitherNullish = rewriter.create<LLVM::OrOp>(loc, nullish1, nullish2);

        auto result = clh.conditionalExpressionLowering(
            loc, th.getLLVMBoolType(), eitherNullish,
            [&](OpBuilder &, Location) -> mlir::Value {
                switch (code)
                {
                case SyntaxKind::EqualsEqualsToken:
                    return rewriter.create<LLVM::AndOp>(loc, nullish1, nullish2);
                case SyntaxKind::ExclamationEqualsToken:
                    return rewriter.create<LLVM::XOrOp>(loc, rewriter.create<LLVM::AndOp>(loc, nullish1, nullish2),
                                                        clh.createI1ConstantOf(true));
                case SyntaxKind::EqualsEqualsEqualsToken:
                    return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, kind1, kind2);
                case SyntaxKind::ExclamationEqualsEqualsToken:
                    return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, kind1, kind2);
                default:
                    // an ordering against undefined or null: false, as before, without reading a box
                    return clh.createI1ConstantOf(false);
                }
            },
            [&](OpBuilder &, Location) { return compareBoxes(); });

        rewriter.replaceOp(op, result);

        return success();
    }
};

class CharToStringOpLowering : public TsLlvmPattern<mlir_ts::CharToStringOp>
{
  public:
    using TsLlvmPattern<mlir_ts::CharToStringOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CharToStringOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(op, rewriter, typeConverter, tsLlvmContext->compileOptions);
        rewriter.replaceOp(op, ch.getCharacterText(op->getLoc(), transformed.getOp()));
        return success();
    }
};

struct ConstantOpLowering : public TsLlvmPattern<mlir_ts::ConstantOp>
{
    using TsLlvmPattern<mlir_ts::ConstantOp>::TsLlvmPattern;

    template <typename T, typename TOp>
    void getArrayValue(TOp constantOp, T type, ConversionPatternRewriter &rewriter) const
    {
        LLVMCodeHelper ch(constantOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto elementType = cast<T>(type).getElementType();
        auto llvmElementType = tch.convertType(elementType);
        auto arrayAttr = dyn_cast_or_null<ArrayAttr>(constantOp.getValue());

        auto arrayValue =
            ch.getArrayValue(elementType, llvmElementType, arrayAttr.size(), arrayAttr);

        rewriter.replaceOp(constantOp, arrayValue);
    }

    template <typename T, typename TOp>
    void getOrCreateGlobalArray(TOp constantOp, T type, ConversionPatternRewriter &rewriter) const
    {
        LLVMCodeHelper ch(constantOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto elementType = cast<T>(type).getElementType();

        LLVM_DEBUG(llvm::dbgs() << "constArrayType: elementType: "; elementType.dump(); llvm::dbgs() << "\n";);

        auto llvmElementType = tch.convertType(elementType);

        LLVM_DEBUG(llvm::dbgs() << "constArrayType: llvmElementType: "; llvmElementType.dump(); llvm::dbgs() << "\n";);

        auto arrayAttr = dyn_cast_or_null<ArrayAttr>(constantOp.getValue());

        LLVM_DEBUG(llvm::dbgs() << "constArrayType: arrayAttr: "; arrayAttr.dump(); llvm::dbgs() << "\n";);

        auto arrayFirstElementAddrCst =
            ch.getOrCreateGlobalArray(elementType, arrayAttr.size(), arrayAttr);

        rewriter.replaceOp(constantOp, arrayFirstElementAddrCst);
    }

    template <typename TOp>
    void getOrCreateGlobalTuple(TOp constantOp, mlir::Type type, ConversionPatternRewriter &rewriter) const
    {
        auto location = constantOp->getLoc();

        LLVMCodeHelper ch(constantOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto arrayAttr = dyn_cast_or_null<ArrayAttr>(constantOp.getValue());

        auto convertedTupleType = tch.convertType(type);
        /*
        auto tupleConstPtr = ch.getOrCreateGlobalTuple(cast<mlir_ts::ConstTupleType>(type),
                                                       cast<LLVM::LLVMStructType>(convertedTupleType),
        arrayAttr);

        // optimize it and replace it with copy memory. (use canon. pass) check  "EraseRedundantAssertions"
        auto loadedValue = rewriter.create<LLVM::LoadOp>(constantOp->getLoc(), tupleConstPtr);
        */

        auto tupleVal = ch.getTupleFromArrayAttr(location, dyn_cast<mlir_ts::ConstTupleType>(type),
                                                 mlir::cast<LLVM::LLVMStructType>(convertedTupleType), arrayAttr);

        // rewriter.replaceOp(constantOp, ValueRange{loadedValue});
        rewriter.replaceOp(constantOp, ValueRange{tupleVal});
    }

    LogicalResult matchAndRewrite(mlir_ts::ConstantOp constantOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        // load address of const string
        auto type = constantOp.getType();
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            type = literalType.getElementType();
        }

        // a symbol is the address of a constant string that reads what String(symbol) gives: `Symbol(d)` for
        // `Symbol("d")` (named `Symbol(d)@<where>`, MLIRGenImpl::mlirGenSymbolCall), `Symbol(Symbol.iterator)`
        // for a well-known one (named `iterator`). The name follows the text's end: it is what tells two symbols
        // apart (LogicOp compares it), the same for `Symbol.for("d")` in every module and library
        if (isa<mlir_ts::SymbolType>(type))
        {
            LLVMCodeHelper ch(constantOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

            rewriter.replaceOp(constantOp, ch.getOrCreateGlobalSymbol(cast<StringAttr>(constantOp.getValue()).getValue()));
            return success();
        }

        if (isa<mlir_ts::StringType>(type))
        {
            LLVMCodeHelper ch(constantOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

            auto strValue = cast<StringAttr>(constantOp.getValue()).getValue().str();
            auto txtCst = ch.getOrCreateGlobalString(strValue);

            rewriter.replaceOp(constantOp, txtCst);

            return success();
        }

        TypeConverterHelper tch(getTypeConverter());
        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
        {
            LLVM_DEBUG(llvm::dbgs() << "constArrayType: type: "; type.dump(); llvm::dbgs() << "\n";);

            getOrCreateGlobalArray(constantOp, constArrayType, rewriter);
            return success();
        }

        if (auto constArrayValueType = dyn_cast<mlir_ts::ConstArrayValueType>(type))
        {
            if (auto arrayAttr = dyn_cast_or_null<ArrayAttr>(constantOp.getValue()))
            {
                getArrayValue(constantOp, constArrayValueType, rewriter);
                return success();
            }
        }

        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            // an array value is a header pointer: a static header over the static data
            LLVMCodeHelper ch(constantOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            rewriter.replaceOp(constantOp, ch.getReadOnlyRTArray(constantOp->getLoc(), arrayType,
                                                                 cast<ArrayAttr>(constantOp.getValue())));
            return success();
        }

        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            getOrCreateGlobalTuple(constantOp, constTupleType, rewriter);
            return success();
        }

        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            getOrCreateGlobalTuple(constantOp, tupleType, rewriter);
            return success();
        }

        if (auto enumType = dyn_cast<mlir_ts::EnumType>(type))
        {
            rewriter.eraseOp(constantOp);
            return success();
        }

        if (auto valAttr = dyn_cast<mlir::FlatSymbolRefAttr>(constantOp.getValue()))
        {
            rewriter.replaceOpWithNewOp<LLVM::AddressOfOp>(constantOp, tch.convertType(type), valAttr);
            return success();
        }

        rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(constantOp, tch.convertType(type), constantOp.getValue());
        return success();
    }
};

static bool isCDeclaration(Operation *op);
static bool hasRecord(mlir::TypeRange types);

struct SymbolRefOpLowering : public TsLlvmPattern<mlir_ts::SymbolRefOp>
{
    using TsLlvmPattern<mlir_ts::SymbolRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SymbolRefOp symbolRefOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        // a declared C function taking or returning a record takes them as the C ABI passes them
        // (CFunctionAbi), which only its direct calls do: a call through its value would pass them
        // as tslang does
        if (auto funcType = dyn_cast<mlir_ts::FunctionType>(symbolRefOp.getType());
            funcType && (hasRecord(funcType.getInputs()) || hasRecord(funcType.getResults())) &&
            isCDeclaration(symbolRefOp->getParentOfType<mlir::ModuleOp>().lookupSymbol(symbolRefOp.getIdentifierAttr().getValue())))
        {
            return symbolRefOp.emitError() << TSLANG_CODE(20068) << "a C function taking or returning a record by value can only be called, not used as a value: '"
                   << symbolRefOp.getIdentifierAttr().getValue() << "'";
        }

        TypeConverterHelper tch(getTypeConverter());
        rewriter.replaceOpWithNewOp<LLVM::AddressOfOp>(symbolRefOp, tch.convertType(symbolRefOp.getType()),
                                                      symbolRefOp.getIdentifierAttr());
        return success();
    }
};

struct NullOpLowering : public TsLlvmPattern<mlir_ts::NullOp>
{
    using TsLlvmPattern<mlir_ts::NullOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::NullOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeConverterHelper tch(getTypeConverter());
        rewriter.replaceOpWithNewOp<LLVM::ZeroOp>(op, tch.convertType(op.getType()));
        return success();
    }
};

class UndefOpLowering : public TsLlvmPattern<mlir_ts::UndefOp>
{
  public:
    using TsLlvmPattern<mlir_ts::UndefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::UndefOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        if (isa<mlir_ts::OptionalType>(op.getType()))
        {
            rewriter.replaceOpWithNewOp<mlir_ts::OptionalUndefOp>(op, op.getType());
            return success();
        }

        TypeConverterHelper tch(getTypeConverter());

        // a `never` (a value narrowed to nothing, the argument for a `never` parameter) is a byte holding
        // the place of a value that does not exist, as a `never` parameter is (FuncOpLowering)
        if (isa<mlir_ts::NeverType>(op.getType()))
        {
            rewriter.replaceOpWithNewOp<LLVM::ZeroOp>(op, rewriter.getI8Type());
            return success();
        }

        // `undefined` materialised as a value of a type that cannot hold it is zero, not undef.
        // It is read: an iterator's final `{ value: undefined, done: true }` is built exactly
        // this way, and an undef `value` printed whatever the register held (a Set<si32>'s
        // `values().drop(4).next()` gave `{ value: -971415704, done: true }`). Under reference
        // counting it matters twice over - whoever receives an owning value retains it, and
        // reaching an undef pointer's block header is undefined behaviour.
        rewriter.replaceOpWithNewOp<LLVM::ZeroOp>(op, tch.convertType(op.getType()));
        return success();
    }
};

struct ReturnInternalOpLowering : public TsLlvmPattern<mlir_ts::ReturnInternalOp>
{
    using TsLlvmPattern<mlir_ts::ReturnInternalOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ReturnInternalOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(op, ValueRange{transformed.getRetOperands()});
        return success();
    }
};

// `llvm.signext` for s8/s16, `llvm.zeroext` for u8/u16 and boolean; empty for anything else,
// including signless i8/i16, whose extension no type says.
static StringRef getIntegerExtensionAttrName(mlir::Type type)
{
    if (isa<mlir_ts::BooleanType>(type))
    {
        return LLVM::LLVMDialect::getZExtAttrName();
    }

    if (auto intType = dyn_cast<mlir::IntegerType>(type); intType && intType.getWidth() < 32)
    {
        if (intType.isSigned())
        {
            return LLVM::LLVMDialect::getSExtAttrName();
        }

        if (intType.isUnsigned())
        {
            return LLVM::LLVMDialect::getZExtAttrName();
        }
    }

    return {};
}

// A comdat selector named `name` for a function or a global, and the reference to it that goes
// in their `comdat` attribute.
//
// The selectors live in comdat tables at the start of the module: "__llvm_comdat", then
// "__llvm_comdat_1" and so on, each holding at most COMDAT_TABLE_SELECTORS. MLIR's verifier and its
// translation to LLVM IR find a selector by name for every function and global that has one,
// scanning the module's operations for the table and then the table for the selector. With one
// table for the module that was a scan of every selector for each of them: the translation of a
// module with 2,000 instances of a generic class took 1.8 s, and four times that for twice as
// many. In LLVM IR a comdat is named by its selector alone, so which table holds it changes
// nothing there.
constexpr unsigned COMDAT_TABLE_SELECTORS = 128;

static mlir::SymbolRefAttr addComdatSelector(mlir::ModuleOp module, StringRef name, mlir::LLVM::comdat::Comdat comdat,
                                             mlir::ConversionPatternRewriter &rewriter, CompileOptions &compileOptions)
{
    auto *index = LLVMGlobalsIndex::of(compileOptions);
    if (index && !index->isFor(module))
    {
        index = nullptr;
    }

    mlir::LLVM::ComdatOp comdatOp;
    unsigned selectors = 0;
    unsigned number = 0;
    auto haveTable = false;
    if (index)
    {
        if (auto *table = index->comdatTable(selectors, number))
        {
            comdatOp = cast<mlir::LLVM::ComdatOp>(table);
            haveTable = true;
        }
    }
    else if ((comdatOp = module.lookupSymbol<mlir::LLVM::ComdatOp>("__llvm_comdat")))
    {
        // outside the LLVM lowering pass nothing counts the selectors: the one table takes them all
        haveTable = true;
    }

    if (!haveTable || (index && selectors >= COMDAT_TABLE_SELECTORS))
    {
        auto newNumber = haveTable ? number + 1 : 0;
        auto tableName = newNumber == 0 ? std::string("__llvm_comdat") : "__llvm_comdat_" + std::to_string(newNumber);

        // at the start of the module, where a lookup by name finds it soonest: see moveComdatsFirst
        mlir::OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(module.getBody());
        comdatOp = rewriter.create<mlir::LLVM::ComdatOp>(module.getLoc(), tableName);
        if (index)
        {
            index->comdatTableCreated(comdatOp, newNumber);
        }
    }

    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(&comdatOp.getBody().back());
    auto selectorOp = rewriter.create<mlir::LLVM::ComdatSelectorOp>(comdatOp.getLoc(), name, comdat);
    if (index)
    {
        index->comdatSelectorAdded();
    }

    return mlir::SymbolRefAttr::get(rewriter.getContext(), comdatOp.getSymName(),
                                    mlir::FlatSymbolRefAttr::get(selectorOp.getSymNameAttr()));
}

// A declared C function (`declare function`, no body; not a TypeScript module's function, which
// its .d.ts imports, nor a C++ method) takes and returns records (tuples) by value as the target's
// C ABI does, which is not LLVM's passing of an aggregate: CFunctionAbi says how, after clang's
// classifications (WinX86_64ABIInfo, X86_64ABIInfo, AArch64ABIInfo, WebAssemblyABIInfo):
// - MSVC x64: a record of 1, 2, 4 or 8 bytes as an integer of its size (floats too), argument and
//   result; any other by a pointer to a copy, and returned through a hidden pointer (`sret`);
// - SysV x86-64: one of up to 16 bytes in one or two eightbytes, each in a general purpose register
//   (any integer or pointer in it) or an SSE one (`float`, `<2 x float>`, `double`), if all of them
//   still fit (6 and 8 registers), else on the stack (`byval`); a bigger one on the stack, and
//   returned through a hidden pointer;
// - AAPCS64: a homogeneous record of 1 to 4 floats or doubles in floating-point registers
//   ([N x float] as an argument, {float, ...} as a result); any other of up to 16 bytes in one or
//   two 64-bit registers; a bigger one by a pointer to a copy, returned through X8 (`sret`);
// - WebAssembly (Emscripten): a record of a single field as that field; any other by a pointer to
//   a copy (`byval`), returned through a hidden pointer (`sret`);
// - 32-bit x86 (X86_32ABIInfo): every record argument whole on the stack (`byval`, aligned to 4: clang's
//   pieces of one are the same words there); a result of 1, 2, 4 or 8 bytes as an integer of its size
//   (EAX, EDX) under MSVC, any other - and on Linux every one - through a hidden pointer (`sret`).
// The call copies a record into a zeroed slot and loads its pieces from there, and reads a result
// back the same way (lowerCCallArgs, cCallResult). Any other target is an error, not a wrong call.
struct CValueAbi
{
    enum class Kind
    {
        // not a record: as it is
        Plain,
        // in registers: the pieces, each an argument, or together the result
        Pieces,
        // a pointer to a copy, marked `byval` (the stack, or WebAssembly's copy)
        ByVal,
        // a pointer to a copy (MSVC x64, AAPCS64)
        CopyPointer,
        // the result, returned through a hidden pointer, the first argument (`sret`)
        SRet
    };

    Kind kind = Kind::Plain;
    // the record's LLVM type, its size and alignment
    mlir::Type recordType;
    uint64_t size = 0;
    uint64_t align = 0;
    SmallVector<mlir::Type> pieces;
    // AAPCS64: a floating-point record's argument on the stack is aligned to 8
    bool alignStack8 = false;
};

struct CFunctionAbi
{
    SmallVector<CValueAbi> params;
    CValueAbi result;
    // the LLVM function type, and its parameters' attributes
    LLVM::LLVMFunctionType llvmType;
    SmallVector<mlir::Attribute> argAttrs;
};

// Whether a function-like op is a declared C function, whose records CFunctionAbi passes: no body,
// not imported from a TypeScript module (its .d.ts says @dllimport), not a C++ method, and declared
// at the top level - one in a `declare namespace` or a `declare class` (`N.f`: a name no C symbol
// has) is TypeScript compiled elsewhere, as MLIRGen's isForeignCall says
static bool isCDeclaration(Operation *op)
{
    auto funcLike = dyn_cast_or_null<mlir::FunctionOpInterface>(op);
    if (!funcLike || !funcLike.isExternal() || funcLike.getName().contains('.'))
    {
        return false;
    }

    return !op->hasAttr("import") && !op->hasAttr(DLL_IMPORT) && !op->hasAttr(CPP_METHOD_ATTR_NAME);
}

static bool hasRecord(mlir::TypeRange types)
{
    return llvm::any_of(types, [](mlir::Type type) { return isa<mlir_ts::TupleType>(type); });
}

// A record's scalar fields (integers, pointers, floats, doubles) at their byte offsets; false for
// any other (a vector, a half, an integer wider than 64 bits)
static bool flattenRecord(mlir::Type type, uint64_t offset, LLVMTypeConverterHelper &llvmtch,
                          SmallVectorImpl<std::pair<mlir::Type, uint64_t>> &fields)
{
    if (auto structType = dyn_cast<LLVM::LLVMStructType>(type))
    {
        auto layout = llvmtch.getStructLayout(structType);
        for (auto [index, fieldType] : llvm::enumerate(structType.getBody()))
        {
            if (!flattenRecord(fieldType, offset + layout->getElementOffset(index), llvmtch, fields))
            {
                return false;
            }
        }

        return true;
    }

    if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type))
    {
        auto elementSize = llvmtch.getTypeAllocSizeInBytes(arrayType.getElementType());
        for (unsigned index = 0; index < arrayType.getNumElements(); index++)
        {
            if (!flattenRecord(arrayType.getElementType(), offset + index * elementSize, llvmtch, fields))
            {
                return false;
            }
        }

        return true;
    }

    if (auto intType = dyn_cast<mlir::IntegerType>(type); (intType && intType.getWidth() <= 64) || isa<LLVM::LLVMPointerType>(type) ||
                                                          type.isF32() || type.isF64())
    {
        fields.push_back({type, offset});
        return true;
    }

    return false;
}

static mlir::LogicalResult classifyCRecord(Operation *op, mlir::Type tsType, bool isResult, TypeConverterHelper &tch,
                                           LLVMTypeConverterHelper &llvmtch, TargetInfo::CRecordAbi abi, unsigned &gprs,
                                           unsigned &sses, CValueAbi &out)
{
    auto *context = op->getContext();
    auto llvmType = tch.convertType(tsType);
    out.recordType = llvmType;
    out.size = llvmtch.getTypeAllocSizeInBytes(llvmType);
    out.align = llvmtch.getTypeAlignSizeInBits(llvmType) / 8;

    SmallVector<std::pair<mlir::Type, uint64_t>> fields;
    if (!flattenRecord(llvmType, 0, llvmtch, fields) || fields.empty())
    {
        return op->emitError() << TSLANG_CODE(20069) << "a record passed by value to or returned from a C function can hold integers, pointers, floats "
                             "and doubles only: "
               << tsType;
    }

    auto isFloat = [](mlir::Type type) { return type.isF32() || type.isF64(); };
    auto i64 = mlir::IntegerType::get(context, 64);
    auto inMemory = [&]() {
        out.kind = isResult ? CValueAbi::Kind::SRet : CValueAbi::Kind::ByVal;
        return mlir::success();
    };

    switch (abi)
    {
    case TargetInfo::CRecordAbi::MicrosoftX64:
        if (out.size == 1 || out.size == 2 || out.size == 4 || out.size == 8)
        {
            out.kind = CValueAbi::Kind::Pieces;
            out.pieces.push_back(mlir::IntegerType::get(context, out.size * 8));
        }
        else
        {
            out.kind = isResult ? CValueAbi::Kind::SRet : CValueAbi::Kind::CopyPointer;
        }

        return mlir::success();
    case TargetInfo::CRecordAbi::SysVX86_64:
    {
        if (out.size > 16)
        {
            return inMemory();
        }

        unsigned needGprs = 0;
        unsigned needSses = 0;
        for (uint64_t eightbyte = 0; eightbyte * 8 < out.size; eightbyte++)
        {
            auto begin = eightbyte * 8;
            auto end = begin + 8;
            auto anyInteger = false;
            auto anyDouble = false;
            auto floatAt4 = false;
            for (auto [fieldType, offset] : fields)
            {
                if (offset < begin || offset >= end)
                {
                    continue;
                }

                anyInteger |= !isFloat(fieldType);
                anyDouble |= fieldType.isF64();
                floatAt4 |= fieldType.isF32() && offset == begin + 4;
            }

            if (anyInteger)
            {
                // the last eightbyte: an integer of the bytes left, as clang's GetINTEGERTypeAtOffset
                out.pieces.push_back(mlir::IntegerType::get(context, std::min<uint64_t>(8, out.size - begin) * 8));
                needGprs++;
            }
            else
            {
                auto f32 = mlir::Float32Type::get(context);
                out.pieces.push_back(anyDouble ? mlir::Type(mlir::Float64Type::get(context))
                                     : floatAt4 ? mlir::Type(mlir::VectorType::get({2}, f32))
                                                : mlir::Type(f32));
                needSses++;
            }
        }

        // an argument goes on the stack whole if its registers don't all remain
        if (!isResult)
        {
            if (gprs + needGprs > 6 || sses + needSses > 8)
            {
                out.pieces.clear();
                return inMemory();
            }

            gprs += needGprs;
            sses += needSses;
        }

        out.kind = CValueAbi::Kind::Pieces;
        return mlir::success();
    }
    case TargetInfo::CRecordAbi::AAPCS64:
    {
        auto first = fields.front().first;
        auto homogeneous = isFloat(first) && fields.size() <= 4 &&
                           llvm::all_of(fields, [&](auto field) { return field.first == first; }) &&
                           out.size == fields.size() * llvmtch.getTypeAllocSizeInBytes(first);
        if (homogeneous)
        {
            out.kind = CValueAbi::Kind::Pieces;
            if (isResult)
            {
                out.pieces.append(fields.size(), first);
            }
            else
            {
                out.pieces.push_back(LLVM::LLVMArrayType::get(first, fields.size()));
                out.alignStack8 = true;
            }

            return mlir::success();
        }

        if (out.size > 16)
        {
            out.kind = isResult ? CValueAbi::Kind::SRet : CValueAbi::Kind::CopyPointer;
            return mlir::success();
        }

        out.kind = CValueAbi::Kind::Pieces;
        out.pieces.push_back(out.size <= 8 ? mlir::Type(i64) : mlir::Type(LLVM::LLVMArrayType::get(i64, 2)));
        return mlir::success();
    }
    case TargetInfo::CRecordAbi::AAPCS32:
        // 32-bit ARM with the base (soft-float) procedure call standard, as clang's ARMABIInfo has it:
        // a result of up to 4 bytes comes back in r0, a larger one through the hidden pointer; an
        // argument of up to 64 bytes goes in core registers and the stack as words (doublewords
        // when it is 8-aligned), a larger one as a byval copy. Floats and doubles are words like any
        // other field here, which is why a hard-float target (AAPCS-VFP) has no ABI of this kind.
        if (isResult)
        {
            if (out.size > 4)
            {
                out.kind = CValueAbi::Kind::SRet;
                return mlir::success();
            }

            // as an integer of its size, a byte or two narrower than r0 (little-endian)
            out.kind = CValueAbi::Kind::Pieces;
            out.pieces.push_back(mlir::IntegerType::get(context, out.size <= 1 ? 8 : out.size <= 2 ? 16 : 32));
            return mlir::success();
        }

        if (out.size > 64)
        {
            return inMemory();
        }

        {
            auto unit = out.align >= 8 ? 8u : 4u;
            out.kind = CValueAbi::Kind::Pieces;
            out.pieces.push_back(
                LLVM::LLVMArrayType::get(mlir::IntegerType::get(context, unit * 8), (out.size + unit - 1) / unit));
        }

        return mlir::success();
    case TargetInfo::CRecordAbi::WebAssembly:
        if (fields.size() == 1 && llvmtch.getTypeAllocSizeInBytes(fields.front().first) == out.size)
        {
            out.kind = CValueAbi::Kind::Pieces;
            out.pieces.push_back(fields.front().first);
            return mlir::success();
        }

        return inMemory();
    case TargetInfo::CRecordAbi::MicrosoftX86:
        if (isResult && (out.size == 1 || out.size == 2 || out.size == 4 || out.size == 8))
        {
            out.kind = CValueAbi::Kind::Pieces;
            out.pieces.push_back(mlir::IntegerType::get(context, out.size * 8));
            return mlir::success();
        }

        return inMemory();
    case TargetInfo::CRecordAbi::SysVX86:
        return inMemory();
    case TargetInfo::CRecordAbi::None:
        break;
    }

    return op->emitError() << TSLANG_CODE(20070) << "a record passed by value to or returned from a C function isn't supported on this target yet";
}

// How a declared C function of these parameter and result types takes and returns its records
// (`op`, the function or a call of it, for errors)
static mlir::LogicalResult classifyCFunctionAbi(Operation *op, mlir::TypeRange tsInputs, mlir::TypeRange tsResults, bool isCVarArg,
                                                TypeConverterHelper &tch, LLVMTypeConverterHelper &llvmtch,
                                                const CompileOptions &compileOptions, CFunctionAbi &out)
{
    auto *context = op->getContext();
    auto abi = compileOptions.targetInfo.cRecordAbi;
    auto name = [&](StringRef attrName) { return mlir::StringAttr::get(context, attrName); };
    unsigned gprs = 0;
    unsigned sses = 0;

    if (isCVarArg)
    {
        return op->emitError() << TSLANG_CODE(20071) << "a C function with variable arguments can't take or return a record by value";
    }

    SmallVector<mlir::Type> llvmParams;
    mlir::Type llvmResult = LLVM::LLVMVoidType::get(context);
    auto tsResult = tsResults.empty() || isa<mlir_ts::VoidType>(tsResults.front()) ? mlir::Type() : tsResults.front();
    if (tsResult && isa<mlir_ts::TupleType>(tsResult))
    {
        if (failed(classifyCRecord(op, tsResult, true, tch, llvmtch, abi, gprs, sses, out.result)))
        {
            return mlir::failure();
        }

        if (out.result.kind == CValueAbi::Kind::SRet)
        {
            llvmParams.push_back(LLVM::LLVMPointerType::get(context));
            out.argAttrs.push_back(mlir::DictionaryAttr::get(
                context, {mlir::NamedAttribute(name(LLVM::LLVMDialect::getStructRetAttrName()), mlir::TypeAttr::get(out.result.recordType)),
                          mlir::NamedAttribute(name(LLVM::LLVMDialect::getAlignAttrName()),
                                               mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), out.result.align))}));
            // the hidden pointer takes a general purpose register
            gprs++;
        }
        else
        {
            llvmResult = out.result.pieces.size() == 1 ? out.result.pieces.front()
                                                       : mlir::Type(LLVM::LLVMStructType::getLiteral(context, out.result.pieces));
        }
    }
    else if (tsResult)
    {
        llvmResult = tch.convertType(tsResult);
    }

    for (auto tsInput : tsInputs)
    {
        CValueAbi param;
        if (isa<mlir_ts::TupleType>(tsInput))
        {
            if (failed(classifyCRecord(op, tsInput, false, tch, llvmtch, abi, gprs, sses, param)))
            {
                return mlir::failure();
            }

            switch (param.kind)
            {
            case CValueAbi::Kind::Pieces:
                for (auto piece : param.pieces)
                {
                    llvmParams.push_back(piece);
                    SmallVector<mlir::NamedAttribute> attrs;
                    if (param.alignStack8)
                    {
                        attrs.push_back(mlir::NamedAttribute(name(LLVM::LLVMDialect::getStackAlignmentAttrName()),
                                                             mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), 8)));
                    }

                    out.argAttrs.push_back(mlir::DictionaryAttr::get(context, attrs));
                }
                break;
            case CValueAbi::Kind::ByVal:
                llvmParams.push_back(LLVM::LLVMPointerType::get(context));
                out.argAttrs.push_back(mlir::DictionaryAttr::get(
                    context,
                    {mlir::NamedAttribute(name(LLVM::LLVMDialect::getByValAttrName()), mlir::TypeAttr::get(param.recordType)),
                     mlir::NamedAttribute(name(LLVM::LLVMDialect::getAlignAttrName()),
                                          mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64),
                                                                 abi == TargetInfo::CRecordAbi::SysVX86_64 ? std::max<uint64_t>(8, param.align)
                                                                 : abi == TargetInfo::CRecordAbi::MicrosoftX86 || abi == TargetInfo::CRecordAbi::SysVX86
                                                                     ? uint64_t(4)
                                                                 : abi == TargetInfo::CRecordAbi::AAPCS32
                                                                     ? std::clamp<uint64_t>(param.align, 4, 8)
                                                                     : param.align))}));
                break;
            case CValueAbi::Kind::CopyPointer:
                llvmParams.push_back(LLVM::LLVMPointerType::get(context));
                out.argAttrs.push_back(mlir::DictionaryAttr::get(context, {}));
                break;
            default:
                llvm_unreachable("a record argument is in registers or memory");
            }

            out.params.push_back(param);
            continue;
        }

        // the byte holding a `never` parameter's place (FuncOpLowering)
        auto llvmInput = isa<mlir_ts::NeverType>(tsInput) ? mlir::Type(mlir::IntegerType::get(context, 8)) : tch.convertType(tsInput);
        if (llvmInput.isF32() || llvmInput.isF64())
        {
            sses++;
        }
        else
        {
            gprs++;
        }

        SmallVector<mlir::NamedAttribute> attrs;
        if (auto extension = getIntegerExtensionAttrName(tsInput); !extension.empty())
        {
            attrs.push_back(mlir::NamedAttribute(name(extension), mlir::UnitAttr::get(context)));
        }

        llvmParams.push_back(llvmInput);
        out.argAttrs.push_back(mlir::DictionaryAttr::get(context, attrs));
        out.params.push_back(param);
    }

    out.llvmType = LLVM::LLVMFunctionType::get(llvmResult, llvmParams);
    return mlir::success();
}

struct FuncOpLowering : public TsLlvmPattern<mlir_ts::FuncOp>
{
    using TsLlvmPattern<mlir_ts::FuncOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::FuncOp funcOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto location = funcOp.getLoc();

        auto typeConverter = getTypeConverter();
        auto fnType = funcOp.getFunctionType();

        // `function f(): never { }` does come back, where its callers end in `unreachable` (a call of a
        // `never` function does not return): it traps at its end instead, which is defined
        if (llvm::any_of(fnType.getResults(), [](mlir::Type type) { return isa<mlir_ts::NeverType>(type); }))
        {
            funcOp.walk([&](mlir_ts::ReturnInternalOp returnOp) {
                OpBuilder::InsertionGuard guard(rewriter);
                rewriter.setInsertionPoint(returnOp);
                rewriter.create<LLVM::Trap>(returnOp.getLoc());
            });
        }

        TypeConverter::SignatureConversion signatureInputsConverter(fnType.getNumInputs());
        for (auto argType : enumerate(funcOp.getFunctionType().getInputs()))
        {
            auto convertedType = typeConverter->convertType(argType.value());
            // `function assertNever(x: never)`: no value is ever given for it, a byte holds its place
            if (isa<mlir_ts::NeverType>(argType.value()))
            {
                convertedType = rewriter.getI8Type();
            }

            // a parameter type with no machine type (SignatureConversion asserted on it)
            if (!convertedType)
            {
                return funcOp.emitError() << TSLANG_CODE(20072) << "parameter " << argType.index() << " of type " << argType.value()
                                          << " has no machine type";
            }

            signatureInputsConverter.addInputs(argType.index(), convertedType);
        }

        TypeConverter::SignatureConversion signatureResultsConverter(fnType.getNumResults());
        for (auto argType : enumerate(funcOp.getFunctionType().getResults()))
        {
            auto convertedType = typeConverter->convertType(argType.value());
            signatureResultsConverter.addInputs(argType.index(), convertedType);
        }

        SmallVector<DictionaryAttr> argDictAttrs;
        if (ArrayAttr argAttrs = funcOp.getAllArgAttrs())
        {
            auto argAttrRange = argAttrs.template getAsRange<DictionaryAttr>();
            argDictAttrs.append(argAttrRange.begin(), argAttrRange.end());
        }

        auto convertedFuncType = rewriter.getFunctionType(signatureInputsConverter.getConvertedTypes(), signatureResultsConverter.getConvertedTypes());

        // a declared C function taking or returning a record: its type as the C ABI passes them
        // (CFunctionAbi), the arguments' attributes with it
        auto isDeclaration = funcOp.getBody().empty();
        auto cRecordAbi = isDeclaration && isCDeclaration(funcOp) && (hasRecord(fnType.getInputs()) || hasRecord(fnType.getResults()));
        if (cRecordAbi)
        {
            TypeConverterHelper tch(typeConverter);
            LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(typeConverter));
            CFunctionAbi abi;
            if (failed(classifyCFunctionAbi(funcOp, fnType.getInputs(), fnType.getResults(), fnType.isCVarArg(), tch, llvmtch,
                                            tsLlvmContext->compileOptions, abi)))
            {
                return failure();
            }

            SmallVector<mlir::Type> results;
            if (!isa<LLVM::LLVMVoidType>(abi.llvmType.getReturnType()))
            {
                results.push_back(abi.llvmType.getReturnType());
            }

            convertedFuncType = rewriter.getFunctionType(abi.llvmType.getParams(), results);
            argDictAttrs.clear();
            for (auto attr : abi.argAttrs)
            {
                argDictAttrs.push_back(cast<mlir::DictionaryAttr>(attr));
            }
        }

        auto newFuncOp = LLVMGlobalsIndex::createSymbol<mlir::func::FuncOp>(
            tsLlvmContext->compileOptions, rewriter, location, funcOp.getName(), convertedFuncType, ArrayRef<NamedAttribute>{},
            argDictAttrs);

        // C expects an 8- or 16-bit integer or a bool extended to 32 bits by whoever hands it
        // over: the caller for an argument, the callee for a result, and clang-compiled code
        // relies on it (x86-64 SysV). A declaration - implemented elsewhere, usually in C - says
        // so. A definition does not: a `signext` parameter makes the callee trust its caller, and
        // tslang's indirect calls carry no call-site attributes.
        // A C++ method implemented here (CPP_METHOD_ATTR_NAME) is called by C++ code, which takes
        // a narrow result as extended by the callee: so it extends its results.
        if (isDeclaration && !cRecordAbi)
        {
            for (auto [index, type] : llvm::enumerate(fnType.getInputs()))
            {
                if (auto extension = getIntegerExtensionAttrName(type); !extension.empty())
                {
                    newFuncOp.setArgAttr(index, extension, rewriter.getUnitAttr());
                }
            }
        }

        if (isDeclaration || funcOp->hasAttr(CPP_METHOD_ATTR_NAME))
        {
            for (auto [index, type] : llvm::enumerate(fnType.getResults()))
            {
                if (auto extension = getIntegerExtensionAttrName(type); !extension.empty())
                {
                    newFuncOp.setResultAttr(index, extension, rewriter.getUnitAttr());
                }
            }
        }

        for (const auto &namedAttr : funcOp->getAttrs())
        {
            if (namedAttr.getName() == funcOp.getFunctionTypeAttrName() || namedAttr.getName() == CPP_METHOD_ATTR_NAME)
            {
                continue;
            }

            if (namedAttr.getName() == SymbolTable::getSymbolAttrName())
            {
                //name = dyn_cast<mlir::StringAttr>(namedAttr.getValue()).getValue().str();
                continue;
            }

            newFuncOp->setAttr(namedAttr.getName(), namedAttr.getValue());
        }

        SmallVector<mlir::Attribute> funcAttrs;

        // No `mustprogress`: JavaScript has no forward-progress rule, so an endless loop with no side effects
        // (`while (true) { c++; }`) runs forever, as in node. Under mustprogress LLVM took it for one that ends -
        // undefined behaviour, compiled to a trap that stopped the program at once (#1484). A loop LLVM can count
        // (`for (let i = 0; i < n; i++)`) is optimized as before: it needs no promise to be known finite.

        // A function that returns `never` does not come back (it traps at its end, above): what follows a call
        // of it is unreachable, which lets LLVM drop that code, and tells it no value is missing where a
        // function falls off its end after the call
        if (llvm::any_of(fnType.getResults(), [](mlir::Type type) { return isa<mlir_ts::NeverType>(type); }))
        {
            funcAttrs.push_back(TS_ATTR("noreturn"));
        }

        // (castPrimitiveTypeFromAny: the helper that calls it is short, to be inlined)
        auto isUnboxRest = funcOp.getSymName().starts_with(".unbox") && funcOp.getSymName().contains(UNBOX_REST_SUFFIX "<");
        if (isUnboxRest)
        {
            funcAttrs.push_back(TS_ATTR("noinline"));
        }

        if (funcOp.getPersonality().has_value() && funcOp.getPersonality().value())
        {
            LLVMRTTIHelperVC rttih(funcOp, rewriter, typeConverter, tsLlvmContext->compileOptions);
            rttih.setPersonality(newFuncOp);

            // A function with a `try`, a `using`, or a value to give back when a call throws is inlined as any other
            // (#2489): on Windows Win32ExceptionPass has made its landing pads funclets before the optimizer runs,
            // and LLVM's inliner copies funclets as it copies Itanium landing pads. Kept out of line there, a helper
            // with `any` parameters under rc or own - which gives them back when its `+` throws - was a call and two
            // boxes for each use.
        }

        // copy attributes over
        auto skipAttrs = mlir::func::FuncOp::getAttributeNames();
        for (auto attr : funcOp->getAttrs())
        {
            auto name = attr.getName();
            if (name == "specialization") {
                // a specialization of a `declare function` has no body: it stays an external
                // declaration (linkonce_odr/private are only for definitions) (TSLANG 104)
                if (funcOp.getBody().empty())
                {
                    continue;
                }

                auto inlineLinkage = LLVM::linkage::Linkage::LinkonceODR;
                auto linkage = LLVM::LinkageAttr::get(getContext(), inlineLinkage);
                newFuncOp->setAttr("llvm.linkage", linkage);
                // TODO: dso_local somehow linked with -fno-pic
                //newFuncOp->setAttr("dso_local", rewriter.getUnitAttr());
                newFuncOp.setPrivate();

                addComdat(newFuncOp, rewriter, tsLlvmContext->compileOptions);
                continue;
            }

            // read by -mm=own only
            if (name == OWN_DECLARED_NO_DROPS_ATTR_NAME || name == OWN_DECLARED_KEEPS_ATTR_NAME ||
                name == OWN_DECLARED_BORROWS_ATTR_NAME || name == OWN_DECLARED_LENDS_ATTR_NAME ||
                name == OWN_DECLARED_RECORD_ATTR_NAME || name == OWN_DECLARED_RETURNS_THIS_ATTR_NAME ||
                name == OWN_IMPLIED_LENDS_ATTR_NAME || name == RETURNS_THIS_ATTR_NAME ||
                name == OWN_DECLARED_PARAM_NAMES_ATTR_NAME ||
                name == OWN_DECLARED_IMMORTALIZES_ATTR_NAME || name == OWN_DECLARED_COPIES_ATTR_NAME ||
                name == OWN_CANNOT_SHARE_ATTR_NAME || name == DECLARED_OWNED_RESULT_ATTR_NAME ||
                name == DEFAULT_LIB_DECLARATION_ATTR_NAME) {
                continue;
            }

            // module-local: a private symbol alone still comes out external
            if (name == "internal_linkage") {
                newFuncOp->setAttr("llvm.linkage", LLVM::LinkageAttr::get(getContext(), LLVM::linkage::Linkage::Internal));
                continue;
            }

            auto addAttr =
                std::find(skipAttrs.begin(), skipAttrs.end(), name) == skipAttrs.end();
            // (a GPU kernel's block, "x,y,z", which tslang/gpu.cpp reads; the borrowed parameters, which
            // transform.cpp makes captures(address))
            if (addAttr && (name == DLL_NAME || name == "tslang.gpu_block" || name == BORROWED_PARAMS_ATTR_NAME ||
                            name == ADAPTER_FUNCTION_ATTR_NAME))
                funcAttrs.push_back(ArrayAttr::get(rewriter.getContext(), {name, attr.getValue()}));
            else if (addAttr)
                funcAttrs.push_back(name);
        }

#ifdef DISABLE_OPT
        // add LLVM attributes to fix issue with shift >> 32
        funcAttrs.append({
            TS_ATTR("noinline"),
            // TS_ATTR("norecurse"),
            // TS_ATTR("nounwind"),
            TS_ATTR("optnone"),
            // TS_ATTR("uwtable"),
            // NAMED_TS_ATTR("correctly-rounded-divide-sqrt-fp-math","false"),
            // NAMED_TS_ATTR("disable-tail-calls","false"),
            // NAMED_TS_ATTR("frame-pointer","none"),
            // NAMED_TS_ATTR("less-precise-fpmad","false"),
            // NAMED_TS_ATTR("min-legal-vector-width","0"),
            // NAMED_TS_ATTR("no-infs-fp-math","false"),
            // NAMED_TS_ATTR("no-jump-tables","false"),
            // NAMED_TS_ATTR("no-nans-fp-math","false"),
            // NAMED_TS_ATTR("no-signed-zeros-fp-math","false"),
            // NAMED_TS_ATTR("no-trapping-math","true"),
            // NAMED_TS_ATTR("stack-protector-buffer-size","8"),
            // NAMED_TS_ATTR("target-cpu","x86-64"),
            // NAMED_TS_ATTR("target-features","+cx8,+fxsr,+mmx,+sse,+sse2,+x87"),
            // NAMED_TS_ATTR("tune-cpu","generic"),
            // NAMED_TS_ATTR("unsafe-fp-math","false"),
            // NAMED_TS_ATTR("use-soft-float","false"),
        }));
#endif

        if (funcAttrs.size() > 0)
        {
            newFuncOp->setAttr("llvm.passthrough", ArrayAttr::get(rewriter.getContext(), funcAttrs));
        }

        rewriter.inlineRegionBefore(funcOp.getBody(), newFuncOp.getBody(), newFuncOp.end());
        if (failed(rewriter.convertRegionTypes(&newFuncOp.getBody(), *typeConverter, &signatureInputsConverter)))
        {
            return failure();
        }

        rewriter.eraseOp(funcOp);

        return success();
    }

    static void addComdat(mlir::func::FuncOp &func,
                        mlir::ConversionPatternRewriter &rewriter, CompileOptions &compileOptions) {
        // `llvm.` prefixed: LLVM 23 drops an unprefixed func.func attribute named like an llvm.func
        // property; a linkonce_odr function without its comdat is then a COFF weak external whose
        // generated name (.weak.<f>.default.<first symbol>) collides across objects
        func->setAttr("llvm.comdat", addComdatSelector(func->getParentOfType<mlir::ModuleOp>(), func.getSymName(),
                                                  mlir::LLVM::comdat::Comdat::Any, rewriter, compileOptions));
    }
};

// a call's LLVM arguments: the argument for a `never` parameter is the byte that holds its place (FuncOpLowering)
static void appendCallArgs(SmallVectorImpl<mlir::Value> &args, mlir::ValueRange tsArgs, mlir::ValueRange llvmArgs,
                           ConversionPatternRewriter &rewriter, mlir::Location loc)
{
    for (auto [tsArg, llvmArg] : llvm::zip(tsArgs, llvmArgs))
    {
        args.push_back(isa<mlir_ts::NeverType>(tsArg.getType())
            ? mlir::Value(rewriter.create<LLVM::ZeroOp>(loc, rewriter.getI8Type()))
            : llvmArg);
    }
}

static std::unique_ptr<CFunctionAbi> cCallAbi(Operation *op, StringRef callee, mlir::TypeRange tsArgs, mlir::TypeRange tsResults,
                                              ConversionPatternRewriter &rewriter, const TypeConverter *typeConverter,
                                              const CompileOptions &compileOptions, mlir::LogicalResult &result);
static void lowerCCallArgs(Operation *op, ConversionPatternRewriter &rewriter, const CFunctionAbi &abi, mlir::ValueRange tsArgs,
                           mlir::ValueRange llvmArgs, SmallVectorImpl<mlir::Value> &args, mlir::Value &sretSlot);
static mlir::Value cCallResult(Operation *op, ConversionPatternRewriter &rewriter, const CFunctionAbi &abi, mlir::Value result,
                               mlir::Value sretSlot);

struct SymbolCallInternalOpLowering : public TsLlvmPattern<mlir_ts::SymbolCallInternalOp>
{
    using TsLlvmPattern<mlir_ts::SymbolCallInternalOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SymbolCallInternalOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();

        TypeConverterHelper tch(getTypeConverter());

        // a declared C function taking or returning a record, called as the C ABI passes them
        mlir::LogicalResult cAbiResult = mlir::success();
        if (auto cAbi = cCallAbi(op, op.getCallee(), op.getCallOperands().getTypes(), op.getResultTypes(), rewriter, getTypeConverter(),
                                 tsLlvmContext->compileOptions, cAbiResult))
        {
            if (failed(cAbiResult))
            {
                return failure();
            }

            SmallVector<mlir::Value> args;
            mlir::Value sretSlot;
            lowerCCallArgs(op, rewriter, *cAbi, op.getCallOperands(), transformed.getCallOperands(), args, sretSlot);
            auto callRes = rewriter.create<LLVM::CallOp>(loc, cAbi->llvmType,
                                                         ::mlir::FlatSymbolRefAttr::get(rewriter.getContext(), op.getCallee()), args);
            callRes.setArgAttrsAttr(mlir::ArrayAttr::get(rewriter.getContext(), cAbi->argAttrs));
            if (cAbi->result.kind != CValueAbi::Kind::Plain)
            {
                rewriter.replaceOp(op, cCallResult(op, rewriter, *cAbi, callRes.getNumResults() ? callRes.getResult() : mlir::Value(), sretSlot));
            }
            else if (callRes.getNumResults() > 0)
            {
                rewriter.replaceOp(op, callRes.getResults());
            }
            else
            {
                rewriter.eraseOp(op);
            }

            return success();
        }

        auto moduleOp = op->getParentOfType<mlir::ModuleOp>();

        LLVMCodeHelper symbolsHelper(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto funcOp = symbolsHelper.lookupSymbol(moduleOp, op.getCallee());

        LLVM::LLVMFunctionType llvmFuncType;
        if (auto llvmFuncOp = dyn_cast_or_null<LLVM::LLVMFuncOp>(funcOp))
        {
            llvmFuncType = llvmFuncOp.getFunctionType();
        }
        else if (auto mlirFuncOp = dyn_cast_or_null<func::FuncOp>(funcOp))
        {
            auto funcType = mlirFuncOp.getFunctionType();
            llvmFuncType = tch.convertFunctionSignature(op.getContext(), funcType.getResults(), funcType.getInputs(), false);
        }
        else if (auto tsFuncOp = dyn_cast_or_null<mlir_ts::FuncOp>(funcOp))
        {
            auto tsFuncType = tsFuncOp.getFunctionType();
            llvmFuncType = tch.convertFunctionSignature(op.getContext(), tsFuncType.getResults(), tsFuncType.getInputs(),
                                                       tsFuncType.isVarArg() || tsFuncType.isCVarArg());
        }

        if (!llvmFuncType)
        {
            return rewriter.notifyMatchFailure(op, "unable to resolve callee symbol to a function type");
        }

        SmallVector<mlir::Value> callOperands;
        appendCallArgs(callOperands, op.getCallOperands(), transformed.getCallOperands(), rewriter, loc);

        auto callRes = rewriter.create<LLVM::CallOp>(
            loc, llvmFuncType, ::mlir::FlatSymbolRefAttr::get(rewriter.getContext(), op.getCallee()), callOperands);

        auto returns = callRes.getResults();
        if (returns.size() > 0)
        {
            rewriter.replaceOp(op, returns);
        }
        else
        {
            rewriter.eraseOp(op);
        }

        return success();
    }
};

// A call of a C++ method (a @cpp class's) as the target's C++ ABI makes it, from the ts call's
// `args` (its operands after the callee) and their LLVM values:
// - CPP_CALL_ATTR_NAME: an integer argument narrower than 32 bits, a boolean too, is `zeroext`
//   (`signext` if signed), as a C++ caller extends it: clang's code relies on it, and tslang's
//   otherwise leaves the register's upper bits undefined;
// - SRET_ARG_ATTR_NAME: the hidden pointer the method returns a record through (the Itanium ABI)
//   is `sret`, so the target passes it where the ABI does: RDI on x86-64, as the first argument
//   anyway, but X8 on AArch64;
// - a record (a tuple: a trivially copyable C++ struct) passed by value is passed as the C++ ABI
//   passes it (clang's MicrosoftCXXABI, X86_64ABIInfo and AArch64ABIInfo classifications), from a
//   copy of it in a zeroed slot of 16 bytes or more (TargetInfo::cppRecordAbi):
//   - MSVC x64: a record of 1, 2, 4 or 8 bytes in a register, as an integer of its size; any other
//     by a pointer to the copy, which the callee may change;
//   - SysV x86-64: one of up to 16 bytes of integers and pointers in one or two 64-bit registers,
//     if that many of the six remain, else on the stack (`byval`), as a bigger one is;
//   - AAPCS64: one of up to 16 bytes in one or two consecutive 64-bit registers ([N x i64], which
//     the backend places in registers all or none), a bigger one by a pointer to the copy;
//   a record with floating-point fields is left for the SSE registers or an HFA's on the Itanium
//   targets, which isn't done here (an error);
// - a record the Itanium ABI returns in registers (a tuple result: MSVC's come back through the
//   hidden pointer, and so do the Itanium ABI's marked @cppnontrivial) comes back in one or two
//   64-bit registers, up to 16 bytes of integers and pointers (more is returned in memory: an
//   error, unless the method is @cppnontrivial), read back through a slot as the record.
struct CppCallABI
{
    // the call's LLVM arguments (the callee's not among them) and their attributes
    SmallVector<mlir::Value> args;
    SmallVector<mlir::Attribute> argAttrs;
    bool anyArgAttr = false;
    // a record returned in registers: its type, and the registers' the call returns instead
    mlir::Type recordResult;
    mlir::Type registersResult;
};

// Whether an LLVM type is made of integers and pointers only (no floating point, nor vectors)
static bool isIntegerOnlyType(mlir::Type type)
{
    if (isa<mlir::IntegerType, LLVM::LLVMPointerType>(type))
    {
        return true;
    }

    if (auto structType = dyn_cast<LLVM::LLVMStructType>(type))
    {
        return llvm::all_of(structType.getBody(), isIntegerOnlyType);
    }

    if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type))
    {
        return isIntegerOnlyType(arrayType.getElementType());
    }

    return false;
}

// A slot of slotType (at the function's top, as allocas go), zeroed, holding value of valueType
static mlir::Value spillToSlot(Operation *op, ConversionPatternRewriter &rewriter, mlir::Type slotType, mlir::Value value)
{
    auto loc = op->getLoc();
    TypeHelper th(rewriter);
    mlir::Value slot;
    {
        mlir::OpBuilder::InsertionGuard insertGuard(rewriter);
        if (auto parentFuncOp = op->getParentOfType<LLVM::LLVMFuncOp>())
        {
            rewriter.setInsertionPoint(&parentFuncOp.getBody().front().front());
        }

        auto one = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(1));
        slot = rewriter.create<LLVM::AllocaOp>(loc, th.getPtrType(), slotType, one);
    }

    rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::ZeroOp>(loc, slotType), slot);
    if (value)
    {
        rewriter.create<LLVM::StoreOp>(loc, value, slot);
    }

    return slot;
}

// The 64-bit registers a record of `size` bytes takes: i64, or two (SysV: `{i64, i64}`, two
// arguments; AAPCS64: `[2 x i64]`, placed together)
static mlir::Type registersOf(mlir::MLIRContext *context, uint64_t size, TargetInfo::CppRecordAbi abi)
{
    auto i64 = mlir::IntegerType::get(context, 64);
    if (size <= 8)
    {
        return i64;
    }

    return abi == TargetInfo::CppRecordAbi::AAPCS64 ? mlir::Type(LLVM::LLVMArrayType::get(i64, 2))
                                                    : mlir::Type(LLVM::LLVMStructType::getLiteral(context, {i64, i64}));
}

static LogicalResult lowerCppCallArgs(Operation *tsOp, mlir::ValueRange tsArgs, mlir::ValueRange llvmArgs,
                                      mlir::TypeRange tsResults, ConversionPatternRewriter &rewriter, TypeConverterHelper &tch,
                                      LLVMTypeConverterHelper &llvmtch, const CompileOptions &compileOptions, CppCallABI &out)
{
    auto sretArg = tsOp->getAttrOfType<mlir::IntegerAttr>(SRET_ARG_ATTR_NAME);
    auto cppCall = tsOp->hasAttr(CPP_CALL_ATTR_NAME);
    auto *context = tsOp->getContext();
    auto loc = tsOp->getLoc();
    auto name = [&](StringRef attrName) { return mlir::StringAttr::get(context, attrName); };
    auto abi = compileOptions.targetInfo.cppRecordAbi;
    auto i64 = rewriter.getI64Type();
    // SysV x86-64: the general purpose registers the arguments take, of six
    unsigned gprs = 0;
    for (auto [index, tsArg] : llvm::enumerate(tsArgs))
    {
        SmallVector<mlir::NamedAttribute> attrs;
        auto type = tsArg.getType();
        auto llvmArg = llvmArgs[index];
        // the argument for a `never` parameter: the byte that holds its place (FuncOpLowering)
        if (isa<mlir_ts::NeverType>(type))
        {
            llvmArg = rewriter.create<LLVM::ZeroOp>(loc, rewriter.getI8Type());
        }

        if (cppCall && isa<mlir_ts::TupleType>(type))
        {
            auto llvmType = llvmArg.getType();
            auto size = llvmtch.getTypeAllocSizeInBytes(llvmType);
            auto align = llvmtch.getTypeAlignSizeInBits(llvmType) / 8;
            // a slot as big as the record or its registers, so that both read and write all of it
            auto slotType = LLVM::LLVMArrayType::get(i64, std::max<uint64_t>(2, (size + 7) / 8));
            auto slot = spillToSlot(tsOp, rewriter, slotType, llvmArg);
            auto inRegisters = size <= 16 && abi != TargetInfo::CppRecordAbi::MicrosoftX64;
            if (abi != TargetInfo::CppRecordAbi::MicrosoftX64 && abi != TargetInfo::CppRecordAbi::None && !isIntegerOnlyType(llvmType))
            {
                return tsOp->emitError() << TSLANG_CODE(20073) << "a record with floating-point fields passed by value to a C++ method isn't supported on this target yet";
            }

            switch (abi)
            {
            case TargetInfo::CppRecordAbi::MicrosoftX64:
                if (size == 1 || size == 2 || size == 4 || size == 8)
                {
                    auto intType = mlir::IntegerType::get(context, size * 8);
                    out.args.push_back(rewriter.create<LLVM::LoadOp>(loc, intType, slot));
                }
                else
                {
                    out.args.push_back(slot);
                }
                break;
            case TargetInfo::CppRecordAbi::SysVX86_64:
                if (inRegisters && gprs + (size + 7) / 8 <= 6)
                {
                    out.args.push_back(rewriter.create<LLVM::LoadOp>(loc, i64, slot));
                    attrs.clear();
                    if (size > 8)
                    {
                        out.argAttrs.push_back(mlir::DictionaryAttr::get(context, attrs));
                        auto second = rewriter.create<LLVM::GEPOp>(loc, slot.getType(), slotType, slot, ArrayRef<LLVM::GEPArg>{0, 1});
                        out.args.push_back(rewriter.create<LLVM::LoadOp>(loc, i64, second));
                        gprs++;
                    }
                    gprs++;
                }
                else
                {
                    // in memory: the stack, a copy the call makes of the slot
                    out.args.push_back(slot);
                    attrs.push_back(mlir::NamedAttribute(name(LLVM::LLVMDialect::getByValAttrName()), mlir::TypeAttr::get(slotType)));
                    attrs.push_back(mlir::NamedAttribute(name(LLVM::LLVMDialect::getAlignAttrName()),
                                                         rewriter.getI64IntegerAttr(std::max<uint64_t>(8, align))));
                }
                break;
            case TargetInfo::CppRecordAbi::AAPCS64:
                if (inRegisters)
                {
                    out.args.push_back(rewriter.create<LLVM::LoadOp>(loc, registersOf(context, size, abi), slot));
                }
                else
                {
                    out.args.push_back(slot);
                }
                break;
            case TargetInfo::CppRecordAbi::None:
                return tsOp->emitError() << TSLANG_CODE(20074) << "a record passed by value to a C++ method needs the MSVC ABI on x86-64, or the Itanium ABI on x86-64 or AArch64";
            }

            out.anyArgAttr |= !attrs.empty();
            out.argAttrs.push_back(mlir::DictionaryAttr::get(context, attrs));
            continue;
        }

        if (sretArg && sretArg.getInt() == static_cast<int64_t>(index))
        {
            if (auto refType = dyn_cast<mlir_ts::RefType>(type))
            {
                attrs.push_back(mlir::NamedAttribute(name(LLVM::LLVMDialect::getStructRetAttrName()),
                                                     mlir::TypeAttr::get(tch.convertType(refType.getElementType()))));
            }
        }

        if (cppCall)
        {
            if (isa<mlir_ts::BooleanType>(type))
            {
                attrs.push_back(mlir::NamedAttribute(name(LLVM::LLVMDialect::getZExtAttrName()), mlir::UnitAttr::get(context)));
            }
            else if (auto intType = dyn_cast<mlir::IntegerType>(type); intType && intType.getWidth() < 32)
            {
                attrs.push_back(mlir::NamedAttribute(
                    name(intType.isSigned() ? LLVM::LLVMDialect::getSExtAttrName() : LLVM::LLVMDialect::getZExtAttrName()),
                    mlir::UnitAttr::get(context)));
            }
        }

        // an integer or a pointer takes a general purpose register (floats take SSE registers)
        if (!isa<mlir::FloatType>(llvmArg.getType()))
        {
            gprs++;
        }

        out.args.push_back(llvmArg);
        out.anyArgAttr |= !attrs.empty();
        out.argAttrs.push_back(mlir::DictionaryAttr::get(context, attrs));
    }

    // a record returned in registers (the Itanium ABI)
    if (cppCall && tsResults.size() == 1 && isa<mlir_ts::TupleType>(tsResults.front())
        && (abi == TargetInfo::CppRecordAbi::SysVX86_64 || abi == TargetInfo::CppRecordAbi::AAPCS64))
    {
        auto llvmType = tch.convertType(tsResults.front());
        auto size = llvmtch.getTypeAllocSizeInBytes(llvmType);
        if (!isIntegerOnlyType(llvmType))
        {
            return tsOp->emitError() << TSLANG_CODE(20075) << "a C++ method returning a record with floating-point fields in registers isn't supported on this target yet";
        }

        if (size > 16)
        {
            return tsOp->emitError() << TSLANG_CODE(20076) << ("a C++ method returns a record of more than 16 bytes through a pointer on this target: mark it @" CPP_NON_TRIVIAL);
        }

        out.recordResult = llvmType;
        out.registersResult = registersOf(context, size, abi);
    }

    return success();
}

// The record a call returned in registers (CppCallABI::registersResult), read back through a slot
static mlir::Value recordFromRegisters(Operation *op, ConversionPatternRewriter &rewriter, const CppCallABI &abi, mlir::Value registers)
{
    auto slotType = LLVM::LLVMArrayType::get(rewriter.getI64Type(), 2);
    auto slot = spillToSlot(op, rewriter, slotType, registers);
    return rewriter.create<LLVM::LoadOp>(op->getLoc(), abi.recordResult, slot);
}

// A slot a record of `size` bytes is copied into, its registers read from or written to: 16 bytes or more
static mlir::Type cRecordSlotType(ConversionPatternRewriter &rewriter, uint64_t size)
{
    return LLVM::LLVMArrayType::get(rewriter.getI64Type(), std::max<uint64_t>(2, (size + 7) / 8));
}

// The arguments of a call of a declared C function (CFunctionAbi): a record is copied into a zeroed
// slot, and its pieces are loaded from there (each eightbyte's at its offset), or the slot is passed
// (`byval`, or a copy the callee may change); first the slot a record result is returned through
static void lowerCCallArgs(Operation *op, ConversionPatternRewriter &rewriter, const CFunctionAbi &abi, mlir::ValueRange tsArgs,
                           mlir::ValueRange llvmArgs, SmallVectorImpl<mlir::Value> &args, mlir::Value &sretSlot)
{
    auto loc = op->getLoc();
    TypeHelper th(rewriter);
    if (abi.result.kind == CValueAbi::Kind::SRet)
    {
        sretSlot = spillToSlot(op, rewriter, cRecordSlotType(rewriter, abi.result.size), mlir::Value());
        args.push_back(sretSlot);
    }

    for (auto [index, tsArg] : llvm::enumerate(tsArgs))
    {
        auto &param = abi.params[index];
        auto llvmArg = llvmArgs[index];
        if (isa<mlir_ts::NeverType>(tsArg.getType()))
        {
            args.push_back(rewriter.create<LLVM::ZeroOp>(loc, rewriter.getI8Type()));
            continue;
        }

        if (param.kind == CValueAbi::Kind::Plain)
        {
            args.push_back(llvmArg);
            continue;
        }

        auto slot = spillToSlot(op, rewriter, cRecordSlotType(rewriter, param.size), llvmArg);
        if (param.kind != CValueAbi::Kind::Pieces)
        {
            args.push_back(slot);
            continue;
        }

        for (auto [pieceIndex, piece] : llvm::enumerate(param.pieces))
        {
            mlir::Value address = slot;
            if (pieceIndex > 0)
            {
                address = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), rewriter.getI8Type(), slot,
                                                       ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(pieceIndex * 8)});
            }

            args.push_back(rewriter.create<LLVM::LoadOp>(loc, piece, address));
        }
    }
}

// The record a call of a declared C function returned: through its hidden pointer (sretSlot), or in
// registers (`result`), read back through a slot
static mlir::Value cCallResult(Operation *op, ConversionPatternRewriter &rewriter, const CFunctionAbi &abi, mlir::Value result,
                               mlir::Value sretSlot)
{
    auto loc = op->getLoc();
    if (abi.result.kind == CValueAbi::Kind::SRet)
    {
        return rewriter.create<LLVM::LoadOp>(loc, abi.result.recordType, sretSlot);
    }

    auto slot = spillToSlot(op, rewriter, cRecordSlotType(rewriter, abi.result.size), result);
    return rewriter.create<LLVM::LoadOp>(loc, abi.result.recordType, slot);
}

// A call of a declared C function taking or returning a record (CFunctionAbi), by its symbol: the
// ABI, or null if it isn't one
static std::unique_ptr<CFunctionAbi> cCallAbi(Operation *op, StringRef callee, mlir::TypeRange tsArgs, mlir::TypeRange tsResults,
                                              ConversionPatternRewriter &rewriter, const TypeConverter *typeConverter,
                                              const CompileOptions &compileOptions, mlir::LogicalResult &result)
{
    result = mlir::success();
    if (!hasRecord(tsArgs) && !hasRecord(tsResults))
    {
        return nullptr;
    }

    auto moduleOp = op->getParentOfType<mlir::ModuleOp>();
    auto calleeOp = moduleOp.lookupSymbol(callee);
    if (!isCDeclaration(calleeOp))
    {
        return nullptr;
    }

    TypeConverterHelper tch(typeConverter);
    LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(typeConverter));
    auto abi = std::make_unique<CFunctionAbi>();
    result = classifyCFunctionAbi(op, tsArgs, tsResults, false, tch, llvmtch, compileOptions, *abi);
    return abi;
}

// An indirect call of a C variadic function (`@varargs`, the callee's !ts.func or
// !ts.hybrid_func says so) is a variadic call: `var_callee_type` names the fixed parameters, and
// the arguments after them go to `...` as the C ABI passes those (on Win64 a double goes in both
// its XMM and its integer register). Without it LLVM passes every argument as a fixed one, where
// printf does not look.
template <typename CallOpTy>
static void markCVarArgCall(CallOpTy callOp, mlir::Type calleeType, mlir::ValueRange args, mlir::TypeRange llvmResults)
{
    auto fixedCount = 0u;
    if (auto funcType = dyn_cast<mlir_ts::FunctionType>(calleeType); funcType && funcType.isCVarArg())
    {
        fixedCount = funcType.getNumInputs();
    }
    else if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(calleeType); hybridFuncType && hybridFuncType.isCVarArg())
    {
        fixedCount = hybridFuncType.getNumInputs();
    }
    else
    {
        return;
    }

    SmallVector<mlir::Type> params;
    for (auto arg : args.take_front(fixedCount))
    {
        params.push_back(arg.getType());
    }

    auto *context = callOp->getContext();
    auto result = llvmResults.empty() ? LLVM::LLVMVoidType::get(context) : llvmResults.front();
    callOp.setVarCalleeTypeAttr(mlir::TypeAttr::get(LLVM::LLVMFunctionType::get(result, params, /*isVarArg=*/true)));
}

struct CallInternalOpLowering : public TsLlvmPattern<mlir_ts::CallInternalOp>
{
    using TsLlvmPattern<mlir_ts::CallInternalOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CallInternalOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
      

        auto loc = op->getLoc();

        TypeConverterHelper tch(getTypeConverter());
        SmallVector<mlir::Type> llvmTypes;
        for (auto type : op.getResultTypes())
        {
            if (isa<mlir_ts::VoidType>(type))
            {
                continue;
            }

            llvmTypes.push_back(tch.convertType(type));
        }

        // special case for HybridFunctionType
        LLVM_DEBUG(llvm::dbgs() << "\n!! CallInternalOp - arg #0:" << op.getOperand(0) << "\n");
        if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(op.getOperand(0).getType()))
        {
            rewriter.replaceOpWithNewOp<mlir_ts::CallHybridInternalOp>(
                op, hybridFuncType.getResults(), op.getOperand(0),
                OperandRange(op.getOperands().begin() + 1, op.getOperands().end()));
            return success();
        }

        // the arguments follow the callee pointer, operand #0, as the C++ ABI passes them to a C++ method
        LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));
        CppCallABI abi;
        if (failed(lowerCppCallArgs(op, op.getOperands().drop_front(), transformed.getOperands().drop_front(), op.getResultTypes(),
                                    rewriter, tch, llvmtch, tsLlvmContext->compileOptions, abi)))
        {
            return failure();
        }

        if (abi.registersResult)
        {
            llvmTypes.assign({abi.registersResult});
        }

        SmallVector<mlir::Value> callOperands;
        callOperands.push_back(transformed.getOperands().front());
        callOperands.append(abi.args.begin(), abi.args.end());
        auto callRes = rewriter.create<LLVM::CallOp>(loc, llvmTypes, callOperands);
        // indirect call: callee pointer is operand #0, the rest are call arguments;
        // AttrSizedOperandSegments requires this split to be set explicitly, the
        // generic (TypeRange, ValueRange) builder above does not set it.
        callRes.getProperties().setOperandSegmentSizes({static_cast<int32_t>(callOperands.size()), 0});
        callRes.setOpBundleSizes({});
        markCVarArgCall(callRes, op.getOperand(0).getType(), abi.args, llvmTypes);
        if (abi.anyArgAttr)
        {
            callRes.setArgAttrsAttr(mlir::ArrayAttr::get(rewriter.getContext(), abi.argAttrs));
        }

        auto returns = callRes.getResults();
        if (abi.registersResult)
        {
            rewriter.replaceOp(op, recordFromRegisters(op, rewriter, abi, returns.front()));
        }
        else if (returns.size() > 0)
        {
            rewriter.replaceOp(op, returns);
        }
        else
        {
            rewriter.eraseOp(op);
        }

        return success();
    }
};

struct CallHybridInternalOpLowering : public TsLlvmPattern<mlir_ts::CallHybridInternalOp>
{
    using TsLlvmPattern<mlir_ts::CallHybridInternalOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CallHybridInternalOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        auto loc = op->getLoc();

        TypeConverterHelper tch(getTypeConverter());

        auto hybridFuncType = cast<mlir_ts::HybridFunctionType>(op.getCallee().getType());

        SmallVector<mlir::Type> llvmTypes;
        for (auto type : op.getResultTypes())
        {
            if (isa<mlir_ts::VoidType>(type))
            {
                continue;
            }

            llvmTypes.push_back(tch.convertType(type));
        }

        mlir::ValueRange returns;
        mlir::OpBuilder::InsertionGuard insertGuard(rewriter);
        {
            CodeLogicHelper clh(loc, rewriter);

            // test 'this'
            auto thisType = mlir_ts::OpaqueType::get(rewriter.getContext());
            auto thisVal = rewriter.create<mlir_ts::GetThisOp>(loc, thisType, op.getOperand(0));
            auto thisAsBoolVal =
                rewriter.create<mlir_ts::CastOp>(loc, mlir_ts::BooleanType::get(rewriter.getContext()), thisVal);

            SmallVector<mlir::Type, 4> results;
            for (auto &resultType : hybridFuncType.getResults())
            {
                if (isa<mlir_ts::VoidType>(resultType))
                {
                    continue;
                }

                results.push_back(tch.convertType(resultType));
            }

            // no value yet.
            returns = clh.conditionalBlocksLowering(
                results, thisAsBoolVal,
                [&](OpBuilder &builder, Location loc) {
                    mlir::SmallVector<mlir::Type> inputs;
                    inputs.push_back(thisType);
                    inputs.append(hybridFuncType.getInputs().begin(), hybridFuncType.getInputs().end());

                    // with this
                    auto funcType =
                        mlir_ts::FunctionType::get(rewriter.getContext(), inputs, hybridFuncType.getResults());
                    auto methodPtr = rewriter.create<mlir_ts::GetMethodOp>(loc, funcType, op.getOperand(0));

                    auto methodPtrAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(funcType), methodPtr);
                    auto thisValAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(thisType), thisVal);

                    mlir::SmallVector<mlir::Value> ops;
                    ops.push_back(methodPtrAsLLVMType);
                    ops.push_back(thisValAsLLVMType);
                    appendCallArgs(ops, op->getOperands().drop_front(), transformed.getOperands().drop_front(), rewriter, loc);
                    auto callRes = rewriter.create<LLVM::CallOp>(loc, llvmTypes, ops);
                    callRes.getProperties().setOperandSegmentSizes({static_cast<int32_t>(ops.size()), 0});
                    callRes.setOpBundleSizes({});
                    return callRes.getResults();
                },
                [&](OpBuilder &builder, Location loc) {
                    // no this
                    auto funcType = mlir_ts::FunctionType::get(rewriter.getContext(), hybridFuncType.getInputs(),
                                                               hybridFuncType.getResults());
                    auto methodPtr = rewriter.create<mlir_ts::GetMethodOp>(loc, funcType, op.getOperand(0));

                    auto methodPtrAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(funcType), methodPtr);

                    mlir::SmallVector<mlir::Value> ops;
                    ops.push_back(methodPtrAsLLVMType);
                    appendCallArgs(ops, op->getOperands().drop_front(), transformed.getOperands().drop_front(), rewriter, loc);
                    auto callRes = rewriter.create<LLVM::CallOp>(loc, llvmTypes, ops);
                    callRes.getProperties().setOperandSegmentSizes({static_cast<int32_t>(ops.size()), 0});
                    callRes.setOpBundleSizes({});
                    // a C variadic function is held with no `this`, so it is called here
                    markCVarArgCall(callRes, hybridFuncType, mlir::ValueRange(ops).drop_front(), llvmTypes);
                    return callRes.getResults();
                });
        }

        if (returns.size() > 0)
        {
            rewriter.replaceOp(op, returns);
        }
        else
        {
            rewriter.eraseOp(op);
        }

        return success();
    }
};

struct AccessorUnwindEdgeOpLowering : public TsLlvmPattern<mlir_ts::AccessorUnwindEdgeOp>
{
    using TsLlvmPattern<mlir_ts::AccessorUnwindEdgeOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AccessorUnwindEdgeOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        // the access before it unwinds there by an invoke of its own, when the slot is a cell
        rewriter.replaceOpWithNewOp<LLVM::BrOp>(op, ValueRange{}, op.getNormalDest());
        return success();
    }
};

struct InvokeOpLowering : public TsLlvmPattern<mlir_ts::InvokeOp>
{
    using TsLlvmPattern<mlir_ts::InvokeOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::InvokeOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {

        if (!op.getCallee().has_value())
        {
            // special case for HybridFunctionType
            LLVM_DEBUG(llvm::dbgs() << "\n!! InvokeOp - arg #0:" << op.getOperand(0) << "\n");
            if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(op.getOperand(0).getType()))
            {
                rewriter.replaceOpWithNewOp<mlir_ts::InvokeHybridOp>(
                    op, hybridFuncType.getResults(), op.getOperand(0),
                    OperandRange(op.getOperands().begin() + 1, op.getOperands().end()), op.getNormalDestOperands(),
                    op.getUnwindDestOperands(), op.getNormalDest(), op.getUnwindDest());
                return success();
            }
        }

        TypeConverterHelper tch(getTypeConverter());
        SmallVector<mlir::Type> llvmTypes;
        for (auto type : op.getResultTypes())
        {
            // a `never` result (a call of a function that doesn't return: `await fail()`, the
            // body of an async function being in a try) is no value, as a call's is
            // (SymbolCallInternalOpLowering): an invoke can't produce a `void` (GitHub #1204)
            if (isa<mlir_ts::VoidType, mlir_ts::NeverType>(type))
            {
                continue;
            }

            llvmTypes.push_back(tch.convertType(type));
        }

        // the op's results: the invoke's, or none for a `never` one, whose uses (a store of it)
        // go too
        auto replaceWithInvoke = [&](LLVM::InvokeOp invokeOp) {
            if (invokeOp.getNumResults() == 0 && op->getNumResults() > 0)
            {
                rewriter.eraseOp(op);
            }
            else
            {
                rewriter.replaceOp(op, invokeOp.getResults());
            }
        };

        // a declared C function taking or returning a record, called as the C ABI passes them; the
        // record result read back where the call returns to
        mlir::LogicalResult cAbiResult = mlir::success();
        std::unique_ptr<CFunctionAbi> cAbi;
        if (op.getCalleeAttr())
        {
            cAbi = cCallAbi(op, op.getCalleeAttr().getValue(), op.getCallOperands().getTypes(), op.getResultTypes(), rewriter,
                            getTypeConverter(), tsLlvmContext->compileOptions, cAbiResult);
            if (failed(cAbiResult))
            {
                return failure();
            }
        }

        if (cAbi)
        {
            SmallVector<mlir::Value> args;
            mlir::Value sretSlot;
            lowerCCallArgs(op, rewriter, *cAbi, op.getCallOperands(), transformed.getCallOperands(), args, sretSlot);
            SmallVector<mlir::Type> results;
            if (!isa<LLVM::LLVMVoidType>(cAbi->llvmType.getReturnType()))
            {
                results.push_back(cAbi->llvmType.getReturnType());
            }

            auto invokeOp = rewriter.create<LLVM::InvokeOp>(op->getLoc(), results, op.getCalleeAttr(), args, op.getNormalDest(),
                                                            transformed.getNormalDestOperands(), op.getUnwindDest(),
                                                            transformed.getUnwindDestOperands());
            invokeOp.setArgAttrsAttr(mlir::ArrayAttr::get(rewriter.getContext(), cAbi->argAttrs));
            if (cAbi->result.kind != CValueAbi::Kind::Plain)
            {
                mlir::OpBuilder::InsertionGuard insertGuard(rewriter);
                rewriter.setInsertionPointToStart(op.getNormalDest());
                rewriter.replaceOp(op, cCallResult(op, rewriter, *cAbi, results.empty() ? mlir::Value() : invokeOp.getResult(), sretSlot));
            }
            else
            {
                replaceWithInvoke(invokeOp);
            }
        }
        else if (op.getCalleeAttr())
        {
            SmallVector<mlir::Value> callOperands;
            appendCallArgs(callOperands, op.getCallOperands(), transformed.getCallOperands(), rewriter, op->getLoc());

            replaceWithInvoke(rewriter.create<LLVM::InvokeOp>(op->getLoc(), llvmTypes, op.getCalleeAttr(), callOperands,
                op.getNormalDest(), transformed.getNormalDestOperands(), op.getUnwindDest(),
                transformed.getUnwindDestOperands()));
        }
        else
        {
            // an indirect call: the arguments follow the callee pointer, call operand #0, as the C++
            // ABI passes them to a C++ method
            LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));
            CppCallABI abi;
            auto callOperands = transformed.getOperands().take_front(op.getCallOperands().size());
            if (failed(lowerCppCallArgs(op, op.getCallOperands().drop_front(), callOperands.drop_front(), op.getResultTypes(),
                                        rewriter, tch, llvmtch, tsLlvmContext->compileOptions, abi)))
            {
                return failure();
            }

            if (abi.registersResult)
            {
                llvmTypes.assign({abi.registersResult});
            }

            SmallVector<mlir::Value> operands;
            operands.push_back(callOperands.front());
            operands.append(abi.args.begin(), abi.args.end());
            auto invokeOp = rewriter.create<LLVM::InvokeOp>(op->getLoc(), llvmTypes, mlir::FlatSymbolRefAttr(), operands,
                op.getNormalDest(), transformed.getNormalDestOperands(), op.getUnwindDest(),
                transformed.getUnwindDestOperands());
            markCVarArgCall(invokeOp, op.getCallOperands().front().getType(), abi.args, llvmTypes);
            if (abi.anyArgAttr)
            {
                invokeOp.setArgAttrsAttr(mlir::ArrayAttr::get(rewriter.getContext(), abi.argAttrs));
            }

            if (abi.registersResult)
            {
                // the record, read back where the call returns to
                mlir::OpBuilder::InsertionGuard insertGuard(rewriter);
                rewriter.setInsertionPointToStart(op.getNormalDest());
                rewriter.replaceOp(op, recordFromRegisters(op, rewriter, abi, invokeOp.getResult()));
            }
            else
            {
                replaceWithInvoke(invokeOp);
            }
        }

        return success();
    }
};

struct InvokeHybridOpLowering : public TsLlvmPattern<mlir_ts::InvokeHybridOp>
{
    using TsLlvmPattern<mlir_ts::InvokeHybridOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::InvokeHybridOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {

        auto loc = op->getLoc();

        TypeConverterHelper tch(getTypeConverter());

        auto hybridFuncType = cast<mlir_ts::HybridFunctionType>(op.getCallee().getType());

        SmallVector<mlir::Type> llvmTypes;
        for (auto type : op.getResultTypes())
        {
            // a `never` result is no value: an invoke can't produce a `void` (GitHub #1204)
            if (isa<mlir_ts::VoidType, mlir_ts::NeverType>(type))
            {
                continue;
            }

            llvmTypes.push_back(tch.convertType(type));
        }

        mlir::ValueRange returns;
        mlir::OpBuilder::InsertionGuard insertGuard(rewriter);
        {
            CodeLogicHelper clh(loc, rewriter);

            // test 'this'
            auto thisType = mlir_ts::OpaqueType::get(rewriter.getContext());
            auto thisVal = rewriter.create<mlir_ts::GetThisOp>(loc, thisType, op.getOperand(0));
            auto thisAsBoolVal =
                rewriter.create<mlir_ts::CastOp>(loc, mlir_ts::BooleanType::get(rewriter.getContext()), thisVal);

            SmallVector<mlir::Type, 4> results;
            for (auto &resultType : hybridFuncType.getResults())
            {
                if (isa<mlir_ts::VoidType, mlir_ts::NeverType>(resultType))
                {
                    continue;
                }

                results.push_back(tch.convertType(resultType));
            }

            // no value yet.
            returns = clh.conditionalBlocksLowering(
                results, thisAsBoolVal,
                [&](OpBuilder &builder, Location loc) {
                    mlir::SmallVector<mlir::Type> inputs;
                    inputs.push_back(thisType);
                    inputs.append(hybridFuncType.getInputs().begin(), hybridFuncType.getInputs().end());

                    // with this
                    auto funcType =
                        mlir_ts::FunctionType::get(rewriter.getContext(), inputs, hybridFuncType.getResults());
                    auto methodPtr = rewriter.create<mlir_ts::GetMethodOp>(loc, funcType, op.getOperand(0));

                    mlir::Value methodPtrAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(methodPtr.getType()), methodPtr);
                    mlir::Value thisValAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(thisVal.getType()), thisVal);

                    mlir::SmallVector<mlir::Value> ops;
                    ops.push_back(methodPtrAsLLVMType);
                    ops.push_back(thisValAsLLVMType);
                    appendCallArgs(ops, op->getOperands().drop_front(), transformed.getOperands().drop_front(), rewriter, loc);

                    auto *continuationBlock = clh.CutBlockAndSetInsertPointToEndOfBlock();

                    auto callRes = rewriter.create<LLVM::InvokeOp>(loc, TypeRange(llvmTypes), mlir::FlatSymbolRefAttr(), ops, continuationBlock,
                                                                   transformed.getNormalDestOperands(), 
                                                                   op.getUnwindDest(), transformed.getUnwindDestOperands());

                    rewriter.setInsertionPointToStart(continuationBlock);

                    return callRes.getResults();
                },
                [&](OpBuilder &builder, Location loc) {
                    // no this
                    auto funcType = mlir_ts::FunctionType::get(rewriter.getContext(), hybridFuncType.getInputs(),
                                                               hybridFuncType.getResults());
                    auto methodPtr = rewriter.create<mlir_ts::GetMethodOp>(loc, funcType, op.getOperand(0));

                    mlir::Value methodPtrAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(methodPtr.getType()), methodPtr);

                    mlir::SmallVector<mlir::Value> ops;
                    ops.push_back(methodPtrAsLLVMType);
                    appendCallArgs(ops, op->getOperands().drop_front(), transformed.getOperands().drop_front(), rewriter, loc);

                    auto *continuationBlock = clh.CutBlockAndSetInsertPointToEndOfBlock();

                    auto callRes = rewriter.create<LLVM::InvokeOp>(loc, TypeRange(llvmTypes), mlir::FlatSymbolRefAttr(), ops, continuationBlock,
                                                                   transformed.getNormalDestOperands(), op.getUnwindDest(),
                                                                   transformed.getUnwindDestOperands());
                    // a C variadic function is held with no `this`, so it is called here
                    markCVarArgCall(callRes, hybridFuncType, mlir::ValueRange(ops).drop_front(), llvmTypes);

                    rewriter.setInsertionPointToStart(continuationBlock);

                    return callRes.getResults();
                });

            rewriter.create<LLVM::BrOp>(loc, ValueRange{}, op.getNormalDest());
        }

        if (returns.size() > 0)
        {
            rewriter.replaceOp(op, returns);
        }
        else
        {
            rewriter.eraseOp(op);
        }

        return success();
    }
};

struct DialectCastOpLowering : public TsLlvmPattern<mlir_ts::DialectCastOp>
{
    using TsLlvmPattern<mlir_ts::DialectCastOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::DialectCastOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();

        

        TypeConverterHelper tch(getTypeConverter());

        auto in = transformed.getIn();
        auto resType = op.getRes().getType();

        CastLogicHelper castLogic(op, rewriter, tch, tsLlvmContext->compileOptions);
        auto [result, converted] = castLogic.dialectCast(in, in.getType(), resType);
        if (!converted)
        {
            rewriter.replaceOp(op, in);
            return success();
        }

        if (!result)
        {
            return failure();
        }

        rewriter.replaceOp(op, result);
        return success();
    }
};

// The vtable an interface value gets when it is cast to an interface whose members are not where its
// own interface has them (INTERFACE_VTABLE_MAP_ATTR_NAME): slot i is slot map[i] of the value's vtable,
// or -1 where map[i] is -1. A vtable with the same content is one vtable: it is built the first time it
// is asked for and kept in a list for as long as the program runs, so a cast made again (in a loop)
// allocates nothing, and nothing has to free one. A vtable holds function pointers, field offsets and
// addresses of globals, no heap pointer. A null vtable (a null interface) stays null.
//   ptr ts_remap_vtable(ptr vtable, ptr map, index count)
static LLVM::LLVMFuncOp getOrCreateRemapVTableFunction(Operation *op, ConversionPatternRewriter &rewriter,
                                                       const TypeConverter *typeConverter, CompileOptions &compileOptions)
{
    StringRef name = "ts_remap_vtable";
    StringRef listName = "ts_remap_vtable_list";

    auto parentModule = op->getParentOfType<ModuleOp>();
    if (auto existing = LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
    {
        return existing;
    }

    TypeHelper th(rewriter);
    TypeConverterHelper tch(typeConverter);

    auto loc = rewriter.getUnknownLoc();
    auto ptrType = th.getPtrType();
    auto i32Type = th.getI32Type();
    auto wordType = tch.convertType(th.getIndexType());
    auto wordBytes = wordType.getIntOrFloatBitWidth() / 8;

    OpBuilder::InsertionGuard insertGuard(rewriter);
    rewriter.setInsertionPointToStart(parentModule.getBody());

    // the first vtable built; each starts with the next one and its slot count: {next, count, slots...}
    LLVMCodeHelper globals(op, rewriter, typeConverter, compileOptions);
    auto list = globals.createGlobal(loc, ptrType, /*isConstant=*/false, LLVM::Linkage::Internal, listName,
                                     mlir::Attribute{});
    {
        OpBuilder::InsertionGuard initGuard(rewriter);
        rewriter.setInsertionPointToStart(rewriter.createBlock(&list.getInitializerRegion()));
        mlir::Value nullList = rewriter.create<LLVM::ZeroOp>(loc, ptrType);
        rewriter.create<LLVM::ReturnOp>(loc, ValueRange{nullList});
    }

    auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, 
        loc, name, th.getFunctionType(ptrType, {ptrType, ptrType, wordType}), LLVM::Linkage::Internal);

    // anchored at the function, not at `op`: what it builds takes the anchor's location, and one in
    // the function that asked for the vtable is a debug location in a foreign subprogram (--di)
    LLVMCodeHelper ch(funcOp, rewriter, typeConverter, compileOptions);

    auto *entryBlock = funcOp.addEntryBlock(rewriter);
    auto vtable = entryBlock->getArgument(0);
    auto map = entryBlock->getArgument(1);
    auto count = entryBlock->getArgument(2);

    auto &body = funcOp.getBody();
    auto newBlock = [&](ArrayRef<mlir::Type> types) {
        SmallVector<mlir::Location> locations(types.size(), loc);
        return rewriter.createBlock(&body, body.end(), types, locations);
    };

    auto *returnNullBlock = newBlock({});
    auto *scanStartBlock = newBlock({});
    auto *scanBlock = newBlock({ptrType});
    auto *compareCountBlock = newBlock({});
    auto *compareBlock = newBlock({wordType});
    auto *compareSlotBlock = newBlock({});
    auto *foundBlock = newBlock({});
    auto *nextNodeBlock = newBlock({});
    auto *insertBlock = newBlock({});
    auto *fillBlock = newBlock({wordType});
    auto *fillSlotBlock = newBlock({});
    auto *linkStartBlock = newBlock({});
    auto *linkBlock = newBlock({ptrType});
    auto *linkedBlock = newBlock({});

    auto word = [&](int64_t value) -> mlir::Value {
        return rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, value));
    };
    auto wordAt = [&](mlir::Value base, mlir::Value index) -> mlir::Value {
        return rewriter.create<LLVM::GEPOp>(loc, ptrType, wordType, base, ValueRange{index});
    };
    auto nodeCount = [&](mlir::Value node) { return wordAt(node, word(1)); };
    auto nodeSlots = [&](mlir::Value node) { return wordAt(node, word(2)); };
    auto listAddress = [&]() -> mlir::Value { return rewriter.create<LLVM::AddressOfOp>(loc, ptrType, listName); };
    auto loadList = [&](LLVM::AtomicOrdering ordering) -> mlir::Value {
        return rewriter.create<LLVM::LoadOp>(loc, ptrType, listAddress(), wordBytes, /*isVolatile=*/false,
                                             /*isNonTemporal=*/false, /*isInvariant=*/false,
                                             /*isInvariantGroup=*/false, ordering);
    };
    // slot `index` of the vtable being asked for
    auto mappedSlot = [&](mlir::Value index) -> mlir::Value {
        mlir::Value fromAddress = rewriter.create<LLVM::GEPOp>(loc, ptrType, i32Type, map, ValueRange{index});
        mlir::Value from = rewriter.create<LLVM::LoadOp>(loc, i32Type, fromAddress);
        if (wordType != i32Type)
        {
            from = rewriter.create<LLVM::SExtOp>(loc, wordType, from);
        }

        mlir::Value absent = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, from, word(0));
        mlir::Value readFrom = rewriter.create<LLVM::SelectOp>(loc, absent, word(0), from);
        mlir::Value slot = rewriter.create<LLVM::LoadOp>(loc, wordType, wordAt(vtable, readFrom));
        return rewriter.create<LLVM::SelectOp>(loc, absent, word(-1), slot);
    };

    rewriter.setInsertionPointToEnd(entryBlock);
    mlir::Value nullPtr = rewriter.create<LLVM::ZeroOp>(loc, ptrType);
    mlir::Value isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, vtable, nullPtr);
    rewriter.create<LLVM::CondBrOp>(loc, isNull, returnNullBlock, scanStartBlock);

    rewriter.setInsertionPointToEnd(returnNullBlock);
    rewriter.create<LLVM::ReturnOp>(loc, ValueRange{nullPtr});

    rewriter.setInsertionPointToEnd(scanStartBlock);
    rewriter.create<LLVM::BrOp>(loc, ValueRange{loadList(LLVM::AtomicOrdering::acquire)}, scanBlock);

    // look for a vtable with this content
    rewriter.setInsertionPointToEnd(scanBlock);
    auto node = scanBlock->getArgument(0);
    mlir::Value isEnd = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, node, nullPtr);
    rewriter.create<LLVM::CondBrOp>(loc, isEnd, insertBlock, compareCountBlock);

    rewriter.setInsertionPointToEnd(compareCountBlock);
    mlir::Value nodeCountValue = rewriter.create<LLVM::LoadOp>(loc, wordType, nodeCount(node));
    mlir::Value sameCount = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, nodeCountValue, count);
    rewriter.create<LLVM::CondBrOp>(loc, sameCount, compareBlock, ValueRange{word(0)}, nextNodeBlock, ValueRange{});

    rewriter.setInsertionPointToEnd(compareBlock);
    auto compareIndex = compareBlock->getArgument(0);
    mlir::Value compared = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, compareIndex, count);
    rewriter.create<LLVM::CondBrOp>(loc, compared, foundBlock, compareSlotBlock);

    rewriter.setInsertionPointToEnd(compareSlotBlock);
    mlir::Value nodeSlot = rewriter.create<LLVM::LoadOp>(loc, wordType, wordAt(nodeSlots(node), compareIndex));
    mlir::Value sameSlot = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, nodeSlot, mappedSlot(compareIndex));
    mlir::Value nextCompareIndex = rewriter.create<LLVM::AddOp>(loc, compareIndex, word(1));
    rewriter.create<LLVM::CondBrOp>(loc, sameSlot, compareBlock, ValueRange{nextCompareIndex}, nextNodeBlock, ValueRange{});

    rewriter.setInsertionPointToEnd(foundBlock);
    rewriter.create<LLVM::ReturnOp>(loc, ValueRange{nodeSlots(node)});

    rewriter.setInsertionPointToEnd(nextNodeBlock);
    mlir::Value nextNode = rewriter.create<LLVM::LoadOp>(loc, ptrType, node);
    rewriter.create<LLVM::BrOp>(loc, ValueRange{nextNode}, scanBlock);

    // none: build it
    rewriter.setInsertionPointToEnd(insertBlock);
    mlir::Value slotsWithHeader = rewriter.create<LLVM::AddOp>(loc, count, word(2));
    mlir::Value size = rewriter.create<LLVM::MulOp>(loc, slotsWithHeader, word(wordBytes));
    auto newNode = ch.MemoryAlloc(size);
    rewriter.create<LLVM::StoreOp>(loc, count, nodeCount(newNode));
    rewriter.create<LLVM::BrOp>(loc, ValueRange{word(0)}, fillBlock);

    rewriter.setInsertionPointToEnd(fillBlock);
    auto fillIndex = fillBlock->getArgument(0);
    mlir::Value filled = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, fillIndex, count);
    rewriter.create<LLVM::CondBrOp>(loc, filled, linkStartBlock, fillSlotBlock);

    rewriter.setInsertionPointToEnd(fillSlotBlock);
    rewriter.create<LLVM::StoreOp>(loc, mappedSlot(fillIndex), wordAt(nodeSlots(newNode), fillIndex));
    mlir::Value nextFillIndex = rewriter.create<LLVM::AddOp>(loc, fillIndex, word(1));
    rewriter.create<LLVM::BrOp>(loc, ValueRange{nextFillIndex}, fillBlock);

    // put it first in the list; a cast running at the same time on another thread may add the same
    // content too, which costs a block and nothing else
    rewriter.setInsertionPointToEnd(linkStartBlock);
    rewriter.create<LLVM::BrOp>(loc, ValueRange{loadList(LLVM::AtomicOrdering::monotonic)}, linkBlock);

    rewriter.setInsertionPointToEnd(linkBlock);
    auto expectedFirst = linkBlock->getArgument(0);
    rewriter.create<LLVM::StoreOp>(loc, expectedFirst, newNode);
    auto exchange = rewriter.create<LLVM::AtomicCmpXchgOp>(loc, listAddress(), expectedFirst, newNode,
                                                           LLVM::AtomicOrdering::acq_rel,
                                                           LLVM::AtomicOrdering::monotonic);
    mlir::Value seenFirst = rewriter.create<LLVM::ExtractValueOp>(loc, exchange, ArrayRef<int64_t>{0});
    mlir::Value linked = rewriter.create<LLVM::ExtractValueOp>(loc, exchange, ArrayRef<int64_t>{1});
    rewriter.create<LLVM::CondBrOp>(loc, linked, linkedBlock, ValueRange{}, linkBlock, ValueRange{seenFirst});

    rewriter.setInsertionPointToEnd(linkedBlock);
    rewriter.create<LLVM::ReturnOp>(loc, ValueRange{nodeSlots(newNode)});

    return funcOp;
}

static mlir::Value remapInterfaceVTable(Operation *op, mlir::Value interfaceValue, ArrayRef<int32_t> vtableMap,
                                        ConversionPatternRewriter &rewriter, const TypeConverter *typeConverter,
                                        CompileOptions &compileOptions)
{
    TypeHelper th(rewriter);
    TypeConverterHelper tch(typeConverter);

    auto loc = op->getLoc();
    auto ptrType = th.getPtrType();
    auto i32Type = th.getI32Type();
    auto wordType = tch.convertType(th.getIndexType());

    auto remapFunction = getOrCreateRemapVTableFunction(op, rewriter, typeConverter, compileOptions);

    // the map, one constant per content
    auto mapName = "ts_vtable_map_" + std::to_string((size_t)llvm::hash_combine_range(vtableMap.begin(), vtableMap.end()));
    auto parentModule = op->getParentOfType<ModuleOp>();
    LLVMCodeHelper globals(op, rewriter, typeConverter, compileOptions);
    if (!globals.lookupGlobal(parentModule, mapName))
    {
        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto mapType = LLVM::LLVMArrayType::get(i32Type, vtableMap.size());
        auto mapValue = mlir::DenseIntElementsAttr::get(
            mlir::RankedTensorType::get({(int64_t)vtableMap.size()}, i32Type), vtableMap);
        globals.createGlobal(loc, mapType, /*isConstant=*/true, LLVM::Linkage::Internal, mapName, mapValue);
    }

    mlir::Value vtable = rewriter.create<LLVM::ExtractValueOp>(loc, interfaceValue, ArrayRef<int64_t>{DATA_VALUE_INDEX});
    mlir::Value mapAddress = rewriter.create<LLVM::AddressOfOp>(loc, ptrType, mapName);
    mlir::Value count = rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, vtableMap.size()));
    auto remapped = rewriter.create<LLVM::CallOp>(loc, remapFunction, ValueRange{vtable, mapAddress, count});
    return rewriter.create<LLVM::InsertValueOp>(loc, interfaceValue, remapped.getResult(),
                                                ArrayRef<int64_t>{DATA_VALUE_INDEX});
}

// The vtable a function gives (INTERFACE_HELD_VTABLE_ATTR_NAME) for `in`, that of the object held; null: `value`'s own stays
static mlir::Value withHeldVTable(mlir::Location loc, mlir::FlatSymbolRefAttr heldVTable, mlir::Value in, mlir::Value value,
                                  ConversionPatternRewriter &rewriter)
{
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    mlir::Value held = rewriter.create<LLVM::CallOp>(loc, TypeRange{ptrType}, heldVTable, ValueRange{in}).getResult();
    mlir::Value nullPtr = rewriter.create<LLVM::ZeroOp>(loc, ptrType);
    mlir::Value isKnown = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, held, nullPtr);
    mlir::Value own = rewriter.create<LLVM::ExtractValueOp>(loc, value, ArrayRef<int64_t>{DATA_VALUE_INDEX});
    mlir::Value vtable = rewriter.create<LLVM::SelectOp>(loc, isKnown, held, own);
    return rewriter.create<LLVM::InsertValueOp>(loc, value, vtable, ArrayRef<int64_t>{DATA_VALUE_INDEX});
}

struct CastOpLowering : public TsLlvmPattern<mlir_ts::CastOp>
{
    using TsLlvmPattern<mlir_ts::CastOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CastOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();

        TypeConverterHelper tch(getTypeConverter());

        auto in = transformed.getIn();
        auto resType = op.getRes().getType();

        if (auto vtableMap = op->getAttrOfType<mlir::DenseI32ArrayAttr>(INTERFACE_VTABLE_MAP_ATTR_NAME))
        {
            auto remapped = remapInterfaceVTable(op, in, vtableMap.asArrayRef(), rewriter, getTypeConverter(),
                                                 tsLlvmContext->compileOptions);
            // the vtable of the object it holds, where that is known: the value's own lacks a member (#2789)
            if (auto heldVTable = op->getAttrOfType<mlir::FlatSymbolRefAttr>(INTERFACE_HELD_VTABLE_ATTR_NAME))
            {
                remapped = withHeldVTable(loc, heldVTable, in, remapped, rewriter);
            }

            rewriter.replaceOp(op, remapped);
            return success();
        }

        // an interface value out of an `any`: the vtable of the object it holds, where that is known (#2928)
        if (auto heldVTable = op->getAttrOfType<mlir::FlatSymbolRefAttr>(INTERFACE_HELD_VTABLE_ATTR_NAME))
        {
            rewriter.replaceOp(op, withHeldVTable(loc, heldVTable, in, in, rewriter));
            return success();
        }

        // a closure given as another function type: its captures with the adapter's code
        if (auto adapter = op->getAttrOfType<mlir::FlatSymbolRefAttr>(CLOSURE_ADAPTER_ATTR_NAME))
        {
            auto code = rewriter.create<LLVM::AddressOfOp>(loc, LLVM::LLVMPointerType::get(rewriter.getContext()), adapter);
            rewriter.replaceOpWithNewOp<LLVM::InsertValueOp>(op, in, code, ArrayRef<int64_t>{DATA_VALUE_INDEX});
            return success();
        }

        CastLogicHelper castLogic(op, rewriter, tch, tsLlvmContext->compileOptions);
        // in case of Union we need mlir_ts::UnionType value
        auto result = castLogic.cast(isa<mlir_ts::UnionType>(op.getIn().getType()) ? op.getIn() : in, op.getIn().getType(), resType);
        if (!result)
        {
            return failure();
        }

        rewriter.replaceOp(op, result);

        return success();
    }
};

struct BoxOpLowering : public TsLlvmPattern<mlir_ts::BoxOp>
{
    using TsLlvmPattern<mlir_ts::BoxOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::BoxOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();

        TypeConverterHelper tch(getTypeConverter());

        auto in = transformed.getIn();

        AnyLogic al(op, rewriter, tch, loc, tsLlvmContext->compileOptions);
        auto result = al.castToAny(in, transformed.getTypeInfo(), in.getType());

        rewriter.replaceOp(op, result);

        return success();
    }
};

struct UnboxOpLowering : public TsLlvmPattern<mlir_ts::UnboxOp>
{
    using TsLlvmPattern<mlir_ts::UnboxOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::UnboxOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        auto loc = op->getLoc();

        TypeConverterHelper tch(getTypeConverter());

        auto in = transformed.getIn();
        auto resType = op.getRes().getType();

        AnyLogic al(op, rewriter, tch, loc, tsLlvmContext->compileOptions);

        // `typeof a === "number"`: the box may hold a number of any width
        if (op.getAnyNumber())
        {
            TypeHelper th(rewriter);
            CodeLogicHelper clh(op, rewriter);
            LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));
            rewriter.replaceOp(op, unboxAnyNumberAsF64(in, al.getTypeOfAny(in), loc, al, clh, th, llvmtch, rewriter));
            return success();
        }

        // `f as any as (...) => R`: a hybrid function is { function, this, closure tag }, but a box
        // made from a plain function holds the function's pointer alone. Loading the whole struct
        // read past the box and took whatever followed for `this` - a call through it then passed a
        // garbage `this` (only a zeroing allocator, the collector's, made it null). The box's size
        // says which it holds: a pointer (8 bytes, 4 on wasm32) or the struct (24, or 12).
        if (auto hybridType = dyn_cast<mlir_ts::HybridFunctionType>(resType))
        {
            TypeHelper th(rewriter);
            CodeLogicHelper clh(op, rewriter);
            auto llvmResType = tch.convertType(resType);
            auto llvmStructType = dyn_cast<LLVM::LLVMStructType>(llvmResType);
            if (llvmStructType)
            {
                auto size = al.getDataSizeOfAny(in);
                auto pointerWide = rewriter.create<LLVM::ConstantOp>(loc, size.getType(), rewriter.getIntegerAttr(size.getType(), 8));
                auto holdsPointer = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ule, size, pointerWide);
                auto result = clh.conditionalExpressionLowering(
                    loc, llvmResType, holdsPointer,
                    [&](OpBuilder &builder, Location loc) -> mlir::Value {
                        auto func = al.UnboxAny(in, th.getPtrType());
                        mlir::Value value = rewriter.create<LLVM::UndefOp>(loc, llvmResType);
                        auto fields = llvmStructType.getBody();
                        for (auto index = 0u; index < fields.size(); index++)
                        {
                            mlir::Value field = index == DATA_VALUE_INDEX
                                                    ? mlir::Value(func)
                                                    : mlir::Value(rewriter.create<LLVM::ZeroOp>(loc, fields[index]));
                            value = rewriter.create<LLVM::InsertValueOp>(loc, value, field,
                                                                         MLIRHelper::getStructIndex(rewriter, index));
                        }

                        return value;
                    },
                    [&](OpBuilder &builder, Location loc) -> mlir::Value {
                        return al.UnboxAny(in, llvmResType);
                    });

                rewriter.replaceOp(op, result);
                return success();
            }
        }

        auto result = al.UnboxAny(in, tch.convertType(resType), isa<mlir_ts::OpaqueType>(resType));

        rewriter.replaceOp(op, result);

        return success();
    }
};

struct CreateUnionInstanceOpLowering : public TsLlvmPattern<mlir_ts::CreateUnionInstanceOp>
{
    using TsLlvmPattern<mlir_ts::CreateUnionInstanceOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CreateUnionInstanceOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op->getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(op, rewriter);
        MLIRTypeHelper mth(rewriter.getContext(), tsLlvmContext->compileOptions);

        CastLogicHelper castLogic(op, rewriter, tch, tsLlvmContext->compileOptions);

        auto in = transformed.getIn();

        auto i8PtrTy = th.getPtrType();
        auto valueType = in.getType();
        auto resType = tch.convertType(op.getRes().getType());

        mlir::SmallVector<mlir::Type> types;
        types.push_back(i8PtrTy);
        types.push_back(valueType);
        auto unionPartialType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(), types, UNION_TYPE_PACKED);
        // shapes told apart by their first field have no tag: the value is the member's bytes, in the largest's room
        if (mth.isUnionTypeNeedsTag(loc, cast<mlir_ts::UnionType>(op.getType()))
            && MLIRTypeHelper::isTaglessUnion(cast<mlir_ts::UnionType>(op.getType()), op))
        {
            auto casted = castLogic.castLLVMTypes(in, in.getType(), resType, resType, /*sizesMayDiffer=*/true);
            if (!casted)
            {
                return mlir::failure();
            }

            rewriter.replaceOp(op, ValueRange{casted});
        }
        else if (!mth.isUnionTypeNeedsTag(loc, cast<mlir_ts::UnionType>(op.getType())))
        {
            // this is union of tuples, no need to add Tag to it
            // create tagged union
            auto casted = castLogic.castLLVMTypes(in, in.getType(), op.getType(), resType);
            if (!casted)
            {
                return mlir::failure();
            }

            rewriter.replaceOp(op, ValueRange{casted});
        }
        else
        {
            // create tagged union
            auto udefVal = rewriter.create<LLVM::UndefOp>(loc, unionPartialType);
            auto val0 =
                rewriter.create<LLVM::InsertValueOp>(loc, udefVal, transformed.getTypeInfo(), MLIRHelper::getStructIndex(rewriter, UNION_TAG_INDEX));
            auto val1 = rewriter.create<LLVM::InsertValueOp>(loc, val0, in, MLIRHelper::getStructIndex(rewriter, UNION_VALUE_INDEX));

            auto casted = castLogic.castLLVMTypes(val1, unionPartialType, op.getType(), resType, /*sizesMayDiffer=*/true);
            if (!casted)
            {
                return mlir::failure();
            }

            rewriter.replaceOp(op, ValueRange{casted});
        }

        return success();
    }
};

struct GetValueFromUnionOpLowering : public TsLlvmPattern<mlir_ts::GetValueFromUnionOp>
{
    using TsLlvmPattern<mlir_ts::GetValueFromUnionOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::GetValueFromUnionOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        auto loc = op->getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(op, rewriter);
        MLIRTypeHelper mth(rewriter.getContext(), tsLlvmContext->compileOptions);

        bool needTag = mth.isUnionTypeNeedsTag(loc, cast<mlir_ts::UnionType>(op.getIn().getType()));
        // shapes told apart by their first field have no tag: the value is the member's bytes
        if (needTag && MLIRTypeHelper::isTaglessUnion(cast<mlir_ts::UnionType>(op.getIn().getType()), op))
        {
            CastLogicHelper castLogic(op, rewriter, tch, tsLlvmContext->compileOptions);
            auto valueType = tch.convertType(op.getType());
            auto casted = castLogic.castLLVMTypes(transformed.getIn(), transformed.getIn().getType(), valueType, valueType,
                                                  /*sizesMayDiffer=*/true);
            if (!casted)
            {
                return mlir::failure();
            }

            rewriter.replaceOp(op, ValueRange{casted});
        }
        else if (needTag)
        {
            auto in = transformed.getIn();

            auto i8PtrTy = th.getPtrType();
            auto valueType = tch.convertType(op.getType());

            mlir::SmallVector<mlir::Type> types;
            types.push_back(i8PtrTy);
            types.push_back(valueType);
            auto unionPartialType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(), types, UNION_TYPE_PACKED);

            // TODO: should not cast anything
            CastLogicHelper castLogic(op, rewriter, tch, tsLlvmContext->compileOptions);
            auto casted = castLogic.castLLVMTypes(transformed.getIn(), transformed.getIn().getType(), unionPartialType,
                                                  unionPartialType, /*sizesMayDiffer=*/true);
            if (!casted)
            {
                return mlir::failure();
            }

            auto val1 = rewriter.create<LLVM::ExtractValueOp>(loc, valueType, casted, MLIRHelper::getStructIndex(rewriter, UNION_VALUE_INDEX));

            // (an object its tag names as another interface's: #2927)
            if (auto heldVTable = op->getAttrOfType<mlir::FlatSymbolRefAttr>(INTERFACE_HELD_VTABLE_ATTR_NAME))
            {
                rewriter.replaceOp(op, withHeldVTable(loc, heldVTable, in, val1, rewriter));
                return success();
            }

            rewriter.replaceOp(op, ValueRange{val1});
        }
        else
        {
            // (`typeof v === "number"` of a `v: 1 | 2`, whose members are integers: the number of it, #2990, #2994)
            mlir::Value value = transformed.getIn();
            auto valueType = tch.convertType(op.getType());
            mlir::Type baseType;
            auto unionType = cast<mlir_ts::UnionType>(op.getIn().getType());
            if (value.getType() != valueType && !mth.isUnionTypeNeedsTag(loc, unionType, baseType) && baseType
                && mth.isNumericType(baseType) && mth.isNumericType(op.getType()))
            {
                CastLogicHelper castLogic(op, rewriter, tch, tsLlvmContext->compileOptions);
                value = castLogic.cast(value, baseType, tch.convertType(baseType), op.getType(), valueType);
                if (!value)
                {
                    return mlir::failure();
                }
            }

            rewriter.replaceOp(op, ValueRange{value});
        }

        return success();
    }
};

struct GetTypeInfoFromUnionOpLowering : public TsLlvmPattern<mlir_ts::GetTypeInfoFromUnionOp>
{
    using TsLlvmPattern<mlir_ts::GetTypeInfoFromUnionOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::GetTypeInfoFromUnionOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(op, rewriter);
        MLIRTypeHelper mth(rewriter.getContext(), tsLlvmContext->compileOptions);

        auto loc = op->getLoc();

        mlir::Type baseType;
        bool needTag = mth.isUnionTypeNeedsTag(loc, cast<mlir_ts::UnionType>(op.getIn().getType()), baseType);
        auto unionType = cast<mlir_ts::UnionType>(op.getIn().getType());
        if (needTag && MLIRTypeHelper::isFirstFieldDiscriminatedUnion(unionType))
        {
            // the tag of the member its first field names: that member's descriptor, null when it names none
            DiscriminatedUnionLogic dul(op, rewriter, tch, loc, tsLlvmContext->compileOptions);
            auto index = dul.memberIndexOfValue(unionType, transformed.getIn());

            TypeHelper th(rewriter);
            TypeOfOpHelper toh(rewriter);
            auto tagType = tch.convertType(op.getType());
            mlir::Value tag = rewriter.create<LLVM::ZeroOp>(loc, tagType);
            for (auto [memberIndex, member] : llvm::enumerate(unionType.getTypes()))
            {
                auto descriptor = rewriter.create<mlir_ts::DialectCastOp>(loc, tagType, toh.typeDescriptorValue(loc, member));
                auto thisIndex = rewriter.create<LLVM::ConstantOp>(loc, th.getI32Type(), rewriter.getI32IntegerAttr((int32_t)memberIndex));
                auto isMember = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, index, thisIndex);
                tag = rewriter.create<LLVM::SelectOp>(loc, isMember, descriptor, tag);
            }

            rewriter.replaceOp(op, ValueRange{tag});
        }
        else if (needTag && MLIRTypeHelper::isClassesOnlyUnion(unionType, op))
        {
            // the tag of the class the object says it is (null's when it is null)
            OwnershipRoutineLogic orl(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            auto index = orl.classUnionMemberIndex(unionType, transformed.getIn());

            TypeHelper th(rewriter);
            TypeOfOpHelper toh(rewriter);
            auto tagType = tch.convertType(op.getType());
            mlir::Value tag = rewriter.create<LLVM::ZeroOp>(loc, tagType);
            for (auto [memberIndex, member] : llvm::enumerate(unionType.getTypes()))
            {
                auto descriptor = rewriter.create<mlir_ts::DialectCastOp>(loc, tagType, toh.typeDescriptorValue(loc, member));
                auto thisIndex = rewriter.create<LLVM::ConstantOp>(loc, th.getI32Type(), rewriter.getI32IntegerAttr((int32_t)memberIndex));
                auto isMember = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, index, thisIndex);
                tag = rewriter.create<LLVM::SelectOp>(loc, isMember, descriptor, tag);
            }

            rewriter.replaceOp(op, ValueRange{tag});
        }
        else if (needTag)
        {
            auto val0 = rewriter.create<LLVM::ExtractValueOp>(loc, tch.convertType(op.getType()), transformed.getIn(),
                                                              MLIRHelper::getStructIndex(rewriter, UNION_TAG_INDEX));

            rewriter.replaceOp(op, ValueRange{val0});
        }
        else
        {
            auto typeOfValue = rewriter.create<mlir_ts::TypeOfOp>(loc, mlir_ts::StringType::get(rewriter.getContext()), transformed.getIn());

            rewriter.replaceOp(op, ValueRange{typeOfValue});
        }

        return success();
    }
};

struct VariableOpLowering : public TsLlvmPattern<mlir_ts::VariableOp>
{
    using TsLlvmPattern<mlir_ts::VariableOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::VariableOp varOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        LLVMCodeHelper ch(varOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(varOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());

        auto location = varOp.getLoc();

        auto referenceType = varOp.getType();
        auto storageType = tch.convertType(referenceType.getElementType());
        // a `never` variable (the result of `await fail()`) holds nothing, which is stored and read
        // nowhere (StoreOpLowering, LoadOpLowering): a byte holds its place, as for a `never`
        // parameter - LLVM can't allocate a `void` (GitHub #1204)
        if (isa<mlir_ts::NeverType>(referenceType.getElementType()))
        {
            storageType = rewriter.getI8Type();
        }

#ifdef ALLOC_ALL_VARS_IN_HEAP
        auto isCaptured = true;
#elif ALLOC_CAPTURED_VARS_IN_HEAP
        auto isCaptured = varOp.getCaptured().has_value() && varOp.getCaptured().value();
#else
        auto isCaptured = false;
#endif

        LLVM_DEBUG(llvm::dbgs() << "\n!! variable op: " << varOp
                                << "\n";);

        LLVM_DEBUG(llvm::dbgs() << "\n!! variable allocation: " << storageType << " is captured: " << isCaptured
                                << "\n";);

        mlir::Value allocated;
        if (!isCaptured)
        {
            auto count = 1;
            if (varOp->hasAttrOfType<mlir::IntegerAttr>(INSTANCES_COUNT_ATTR_NAME))
            {
                auto intAttr = varOp->getAttrOfType<mlir::IntegerAttr>(INSTANCES_COUNT_ATTR_NAME);
                count = intAttr.getValue().getZExtValue();
            }

            allocated = ch.Alloca(storageType, count);
        }
        else if (varOp->hasAttr(STACK_ALLOC_ATTR_NAME))
        {
            // a capture box stack promotion put in the frame: its closures never leave it
            allocated = ch.StackBlockAlloc(storageType);
        }
        else
        {

            allocated = ch.MemoryAlloc(storageType);

            // A captured variable's storage is a heap block - a cell - shared by the frame that
            // declared it and by every capture box that captured it. Unlike a value block, which
            // is born unowned because a receiver is about to take it (§9.24), a cell is born
            // owned: the frame is its first owner, and the frame's scope exit is what gives that
            // reference back. A box is the one heap variable with no frame owner, and says so.
            // Under own the frame owns the cell outright; there is no count to start at one.
            if (tsLlvmContext->compileOptions.isRefCounted() && !varOp->hasAttr(CAPTURE_BOX_ATTR_NAME))
            {
                OwnershipRoutineLogic orl(varOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
                orl.emitRetainCell(allocated);
            }
        }

#ifdef GC_ENABLE
        // register root which is in stack, if you call Malloc - it is not in stack anymore
        if (!isCaptured)
        {
            auto  tsStorageType = referenceType.getElementType();
            if (isa<mlir_ts::ClassType>(tsStorageType) ||
                isa<mlir_ts::SharedType>(tsStorageType) ||
                isa<mlir_ts::WeakRefType>(tsStorageType) ||
                isa<mlir_ts::StringType>(tsStorageType) ||
                isa<mlir_ts::ArrayType>(tsStorageType) ||
                isa<mlir_ts::ObjectType>(tsStorageType) ||
                isa<mlir_ts::AnyType>(tsStorageType))
            {
                TypeHelper th(rewriter);

                auto gcRootOp = ch.getOrInsertFunction(
                    "llvm.gcroot", th.getFunctionType(th.getVoidType(), {th.getPtrType(), th.getPtrType()}));
                auto nullPtr = rewriter.create<LLVM::ZeroOp>(location, th.getPtrType());
                rewriter.create<LLVM::CallOp>(location, gcRootOp, ValueRange{allocated, nullPtr});
            }
        }
#endif

        LLVM::DILocalVariableAttr varInfo;
        if (tsLlvmContext->compileOptions.generateDebugInfo)
        {
            if (auto localVarAttrFusedLoc = dyn_cast<mlir::FusedLocWith<LLVM::DILocalVariableAttr>>(location))
            {
                varInfo = localVarAttrFusedLoc.getMetadata();
                rewriter.create<LLVM::DbgDeclareOp>(location, allocated, varInfo);

                // TODO: do I need it? does it have an effect?
                allocated.getDefiningOp()->setLoc(mlir::FusedLoc::get(rewriter.getContext(), {allocated.getDefiningOp()->getLoc()}, varInfo));
            }            
        }

        auto value = transformed.getInitializer();
        auto isUnwrittenCell = isCaptured && !varOp->hasAttr(CAPTURE_BOX_ATTR_NAME);
        if (!value && tsLlvmContext->compileOptions.tracksOwnership() &&
            (varOp->hasAttr(OWNED_LOCAL_ATTR_NAME) || isUnwrittenCell))
        {
            // An owned local with no initializer here is one whose storage was hoisted out in
            // front of a TryOp; its initializing store stayed behind at the declaration. The
            // unwind edge can reach the cleanup region before that store runs, and the release
            // waiting there reads whatever the frame happened to hold. Null is the one value
            // the release routines treat as nothing to do, so the slot starts as null.
            //
            // A cell needs it for the plainer reason that it is a *heap* block, so what it holds
            // before its first store is whatever the allocator last had there. `let x: string;`
            // captured by a closure that only assigns on a path never taken is the case: the
            // scope exit releases the cell, the cell releases its contents, and the contents were
            // never written. Not a corner - it is any captured declaration without an
            // initializer, which an owned local can never be (§9.36).
            //
            // Only under rc and own: in the other models nothing reads the slot before its store,
            // so this step stores nothing there - except for an array, below, which every model
            // starts as null.
            rewriter.create<LLVM::StoreOp>(location, rewriter.create<LLVM::ZeroOp>(location, storageType), allocated);
        }
        else if (!value && isa<mlir_ts::ArrayType>(referenceType.getElementType()))
        {
            // `let a: T[];`: an array is a header pointer, and reading one out of an unwritten
            // slot - even only to its data - branches on whatever the frame held, which the
            // optimizer may take as unreachable (newWithSpread.ts's `let g: C[]; g[1]` faulted).
            // Null is no array, which reads as empty (array-reference spec, ruling R1)
            rewriter.create<LLVM::StoreOp>(location, rewriter.create<LLVM::ZeroOp>(location, storageType), allocated);
        }

        if (value)
        {
            rewriter.create<LLVM::StoreOp>(location, value, allocated);

#ifdef DBG_INFO_ADD_VALUE_OP            
            if (tsLlvmContext->compileOptions.generateDebugInfo && varInfo)
            {                
                rewriter.create<LLVM::DbgValueOp>(location, value, varInfo);
            }
#endif            

            // A cell owns the value in it: giving up the last reference to the cell releases
            // what it holds (`emitReleaseCell`), and every store into one hands the count over
            // (`isOwningSlot`). So the first value has to be taken too, unless the frame has
            // already taken it - which is what an owned local's mark says, and what a captured
            // parameter's storage is precisely missing, the argument being the caller's.
            //
            // Not under own, which has no count to take: such a cell borrows the value, and its
            // release frees the cell alone (OWN_CELL_BORROWS_ATTR_NAME, which ownership inference
            // sets, or rejects the program).
            // A handle is counted under own too (spec 23.2).
            auto counted = MLIRTypeHelper::isSharedHandleType(referenceType.getElementType());
            if (isCaptured &&
                (tsLlvmContext->compileOptions.isRefCounted() || (tsLlvmContext->compileOptions.tracksOwnership() && counted)) &&
                !varOp->hasAttr(CAPTURE_BOX_ATTR_NAME) && !varOp->hasAttr(OWNED_LOCAL_ATTR_NAME))
            {
                OwnershipRoutineLogic orl(varOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
                orl.emitRetainSlot(referenceType.getElementType(), allocated);
            }
        }

        rewriter.replaceOp(varOp, ValueRange{allocated});
        return success();
    }
};

struct DebugVariableOpLowering : public TsLlvmPattern<mlir_ts::DebugVariableOp>
{
    using TsLlvmPattern<mlir_ts::DebugVariableOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::DebugVariableOp debugVarOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(debugVarOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(debugVarOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());

        auto location = debugVarOp.getLoc();

        LLVM_DEBUG(llvm::dbgs() << "\n!! debug variable: " << debugVarOp << "\n";);

        //DIScopeAttr scope, StringAttr name, DIFileAttr file, unsigned line, unsigned arg, unsigned alignInBits, DITypeAttr type
        LocationHelper lh(rewriter.getContext());
        if (auto localVarAttrFusedLoc = dyn_cast<mlir::FusedLocWith<LLVM::DILocalVariableAttr>>(location))
        {
            auto value = transformed.getInitializer();

            auto varInfo = localVarAttrFusedLoc.getMetadata();

            auto allocated = ch.Alloca(value.getType(), 1);

            rewriter.create<LLVM::DbgDeclareOp>(location, allocated, varInfo);

            rewriter.create<LLVM::StoreOp>(location, value, allocated);     
#ifdef DBG_INFO_ADD_VALUE_OP                                   
            rewriter.create<LLVM::DbgValueOp>(location, value, varInfo);
#endif
        }

        rewriter.eraseOp(debugVarOp);
        return success();
    }
};

struct AllocaOpLowering : public TsLlvmPattern<mlir_ts::AllocaOp>
{
    using TsLlvmPattern<mlir_ts::AllocaOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AllocaOp varOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        LLVMCodeHelper ch(varOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(varOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto location = varOp.getLoc();

        auto referenceType = cast<mlir_ts::RefType>(varOp.getReference().getType());
        auto storageType = referenceType.getElementType();
        auto llvmStorageType = tch.convertType(storageType);

        LLVM_DEBUG(llvm::dbgs() << "\n!! alloca: " << storageType << " llvm: " << llvmStorageType << "\n";);

        mlir::Value count;
        if (transformed.getCount())
        {
            count = transformed.getCount();
        }
        else
        {
            count = clh.createI32ConstantOf(1);
        }

        mlir::Value allocated = rewriter.create<LLVM::AllocaOp>(location, th.getPtrType(), llvmStorageType, count);

        // TODO: call MemSet

        rewriter.replaceOp(varOp, ValueRange{allocated});
        return success();
    }
};

struct NewOpLowering : public TsLlvmPattern<mlir_ts::NewOp>
{
    using TsLlvmPattern<mlir_ts::NewOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::NewOp newOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(newOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(newOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = newOp.getLoc();

        mlir::Type storageType = newOp.getInstance().getType();
        if (auto classType = dyn_cast_or_null<mlir_ts::ClassType>(storageType))
        {
            storageType = classType.getStorageType();
        }
        else if (auto valueRef = dyn_cast<mlir_ts::ValueRefType>(storageType))
        {
            storageType = valueRef.getElementType();
        }

        mlir::Value value;
        if (newOp.getStackAlloc().has_value() && newOp.getStackAlloc().value())
        {
            value = ch.StackBlockAlloc(tch.convertType(storageType));
        }
        else
        {
            // an object that owns something says how to give back all of it, for a release that sees it as a type of
            // fewer fields (#2764); its header's first half is 0 otherwise, as the block is zeroed
            OwnershipRoutineLogic orl(newOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            if (isa<mlir_ts::ValueRefType>(newOp.getInstance().getType()) && orl.hasRest(storageType))
            {
                value = ch.MemoryAlloc(orl.emitSizeWithRest(storageType, tch.convertType(th.getIndexType())), MemoryAllocSet::Zero);
                orl.emitStoreRest(storageType, value, borrowedFieldsOf(newOp));
            }
            else
            {
                value = ch.MemoryAlloc(storageType, MemoryAllocSet::Zero);
            }

            // `new C()` of a class defined here (MLIRGen's NewClassInstanceAsMethodCallOp): the
            // block is handed over owned, as `C..new`'s retained return hands it, so under rc it
            // starts with that one reference. A block is otherwise born with none, and whoever
            // keeps it retains it. Under own the block starts as it did from `C..new`, whose
            // retain ownership inference erased, and under gc or none there is no count.
            if (tsLlvmContext->compileOptions.isRefCounted() && newOp->hasAttr(OWNED_RESULT_ATTR_NAME))
            {
                ch.storeCount(loc, value, 1);
            }
        }

        rewriter.replaceOp(newOp, ValueRange{value});
        return success();
    }

    // -mm=own: the fields a borrowing record's box borrows, on the box or on the cast that sees it as its object type
    static llvm::ArrayRef<int32_t> borrowedFieldsOf(mlir_ts::NewOp newOp)
    {
        if (auto attr = newOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME))
        {
            return attr.asArrayRef();
        }

        for (auto *user : newOp->getUsers())
        {
            if (auto attr = user->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME))
            {
                return attr.asArrayRef();
            }
        }

        return {};
    }
};

struct CreateTupleOpLowering : public TsLlvmPattern<mlir_ts::CreateTupleOp>
{
    using TsLlvmPattern<mlir_ts::CreateTupleOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CreateTupleOp createTupleOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(createTupleOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(createTupleOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = createTupleOp.getLoc();
        auto tupleType = cast<mlir_ts::TupleType>(createTupleOp.getType());

        auto tupleVar = rewriter.create<mlir_ts::VariableOp>(
            loc, mlir_ts::RefType::get(tupleType), mlir::Value(), rewriter.getBoolAttr(false), rewriter.getIndexAttr(0));

        // set values here
        auto ptrType = th.getPtrType();
        auto llvmTupleType = tch.convertType(tupleType);
        for (auto [index, itemPair] : enumerate(llvm::zip(transformed.getItems(), createTupleOp.getItems())))
        {
            auto item = std::get<0>(itemPair);
            auto itemOrig = std::get<1>(itemPair);

            auto llvmValueType = tch.convertType(itemOrig.getType());

            mlir::Value tupleVarAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, ptrType, tupleVar);

            LLVM_DEBUG(llvm::dbgs() << "\n!! CreateTuple: type - " << tupleType << " llvm: " << llvmTupleType << "\n";);

            auto offset = rewriter.create<LLVM::GEPOp>(
                loc, ptrType, llvmTupleType, tupleVarAsLLVMType, ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(index)});

            LLVM_DEBUG(llvm::dbgs() << "\n!! CreateTuple: op " << offset << "\n";);

            // cast item if needed
            auto destItemType = tupleType.getFields()[index].type;
            auto llvmDestValueType = tch.convertType(destItemType);

            mlir::Value itemValue = item;

            // TODO: Op should ensure that in ops types are equal result types
            if (llvmDestValueType != llvmValueType)
            {
                CastLogicHelper castLogic(createTupleOp, rewriter, tch, tsLlvmContext->compileOptions);
                itemValue =
                    castLogic.cast(itemValue, itemOrig.getType(), llvmValueType, destItemType, llvmDestValueType);
                if (!itemValue)
                {
                    return failure();
                }

                itemValue = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(itemValue.getType()), itemValue);
            }

            rewriter.create<LLVM::StoreOp>(loc, itemValue, offset);
        }

        auto loadedValue = rewriter.create<mlir_ts::LoadOp>(loc, tupleType, tupleVar);

        rewriter.replaceOp(createTupleOp, ValueRange{loadedValue});
        return success();
    }
};

struct DeconstructTupleOpLowering : public TsLlvmPattern<mlir_ts::DeconstructTupleOp>
{
    using TsLlvmPattern<mlir_ts::DeconstructTupleOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::DeconstructTupleOp deconstructTupleOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        CodeLogicHelper clh(deconstructTupleOp, rewriter);

        auto loc = deconstructTupleOp.getLoc();
        auto tupleVar = transformed.getInstance();
        auto tupleType = cast<LLVM::LLVMStructType>(tupleVar.getType());

        // values
        SmallVector<mlir::Value> results;

        // set values here
        for (auto [index, item] : enumerate(tupleType.getBody()))
        {
            auto llvmValueType = item;
            auto value =
                rewriter.create<LLVM::ExtractValueOp>(loc, llvmValueType, tupleVar, MLIRHelper::getStructIndex(rewriter, index));

            results.push_back(value);
        }

        rewriter.replaceOp(deconstructTupleOp, ValueRange{results});
        return success();
    }
};

struct CreateArrayOpLowering : public TsLlvmPattern<mlir_ts::CreateArrayOp>
{
    using TsLlvmPattern<mlir_ts::CreateArrayOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CreateArrayOp createArrayOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        LLVMCodeHelper ch(createArrayOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(createArrayOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = createArrayOp.getLoc();

        auto arrayType = createArrayOp.getType();
        auto elementType = arrayType.getElementType();
        auto llvmElementType = tch.convertType(elementType);
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto newCountAsIndexType = clh.createIndexConstantOf(llvmIndexType, createArrayOp.getItems().size());

        auto sizeOfTypeValueMLIR = rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), elementType);
        auto sizeOfTypeValue = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, sizeOfTypeValueMLIR);

        auto multSizeOfTypeValue =
            rewriter.create<LLVM::MulOp>(loc, llvmIndexType, ValueRange{sizeOfTypeValue, newCountAsIndexType});

        // a promoted literal: the elements in a block in the frame, immortal like a heap block that
        // is never freed (StackBlockAlloc)
        // (none for `[]`: its first growth makes one)
        auto onStack = createArrayOp->hasAttr(STACK_ALLOC_ATTR_NAME);
        ArrayLayout layout(createArrayOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        mlir::Value allocated = onStack ? ch.StackBlockAlloc(TypeHelper::arrayTypeOf(llvmElementType, createArrayOp.getItems().size()))
                                 : createArrayOp.getItems().empty() ? rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType()).getResult()
                                 : layout.allocateData(arrayType, multSizeOfTypeValue);

        mlir::Value index = clh.createIndexConstantOf(llvmIndexType, 0);
        auto next = false;
        mlir::Value value1;
        for (auto item : transformed.getItems())
        {
            if (next)
            {
                if (!value1)
                {
                    value1 = clh.createIndexConstantOf(llvmIndexType, 1);
                }

                index = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{index, value1});
            }

            // save new element
            auto offset = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmElementType, allocated, ValueRange{index});

            auto effectiveItem = item;
            if (llvmElementType != item.getType())
            {
                // effectiveItem = rewriter.create<mlir_ts::CastOp>(loc, llvmElementType, item);
                llvm_unreachable("type mismatch");
                return failure();
            }

            auto save = rewriter.create<LLVM::StoreOp>(loc, effectiveItem, offset);
            next = true;
        }

        if (onStack)
        {
            // its header too: nothing counts either block, nothing frees them
            auto header = ch.StackBlockAlloc(layout.headerType());
            rewriter.create<LLVM::StoreOp>(loc, allocated, layout.dataAddress(arrayType, header));
            rewriter.create<LLVM::StoreOp>(loc, newCountAsIndexType, layout.lengthAddress(arrayType, header));
            rewriter.create<LLVM::StoreOp>(loc, newCountAsIndexType, layout.capacityAddress(arrayType, header));
            rewriter.replaceOp(createArrayOp, ValueRange{header});
            return success();
        }

        auto structValue3 = layout.make(arrayType, allocated, newCountAsIndexType);

        rewriter.replaceOp(createArrayOp, ValueRange{structValue3});
        return success();
    }
};

struct NewEmptyArrayOpLowering : public TsLlvmPattern<mlir_ts::NewEmptyArrayOp>
{
    using TsLlvmPattern<mlir_ts::NewEmptyArrayOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::NewEmptyArrayOp newEmptyArrOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        LLVMCodeHelper ch(newEmptyArrOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(newEmptyArrOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = newEmptyArrOp.getLoc();

        auto arrayType = newEmptyArrOp.getType();
        auto elementType = arrayType.getElementType();

        mlir::Type storageType = elementType;
        // TODO: find out if the following is correct
        // storageType = MLIRHelper::getStorageTypeFrom(elementType);

        auto llvmElementType = tch.convertType(elementType);

        auto allocated = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());

        auto llvmIndexType = tch.convertType(th.getIndexType());

        ArrayLayout layout(newEmptyArrOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto size0 = clh.createIndexConstantOf(llvmIndexType, 0);
        auto structValue3 = layout.make(arrayType, allocated, size0);

        rewriter.replaceOp(newEmptyArrOp, ValueRange{structValue3});
        return success();
    }
};

struct NewArrayOpLowering : public TsLlvmPattern<mlir_ts::NewArrayOp>
{
    using TsLlvmPattern<mlir_ts::NewArrayOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::NewArrayOp newArrOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        LLVMCodeHelper ch(newArrOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(newArrOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = newArrOp.getLoc();

        auto arrayType = newArrOp.getType();
        auto elementType = arrayType.getElementType();
        auto llvmIndexType = tch.convertType(th.getIndexType());
        auto llvmElementType = tch.convertType(elementType);

        auto countAsIndexTypeMLIR = rewriter.create<mlir_ts::CastOp>(loc, th.getIndexType(), transformed.getCount());
        auto countAsIndexType = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, countAsIndexTypeMLIR);

        // a length past 2^32 - 1 (a negative one included), a size that overflows, or a failed
        // allocation stops the program (#483)
        ArrayLayout layout(newArrOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        layout.checkLength(countAsIndexType);
        auto multSizeOfTypeValue = layout.bytesFor(arrayType, countAsIndexType);

        // zeroed: its elements are not set yet, and under `-mm=rc` the first store into one
        // releases what the slot held - `malloc`'s leftovers would be released as a reference
        auto allocated = layout.allocateData(arrayType, multSizeOfTypeValue, MemoryAllocSet::Zero);
        layout.checkAllocated(allocated, multSizeOfTypeValue);

        auto structValue3 = layout.make(arrayType, allocated, transformed.getCount());

        rewriter.replaceOp(newArrOp, ValueRange{structValue3});
        return success();
    }
};

struct ArrayPushOpLowering : public TsLlvmPattern<mlir_ts::ArrayPushOp>
{
    using TsLlvmPattern<mlir_ts::ArrayPushOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ArrayPushOp pushOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        CodeLogicHelper clh(pushOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = pushOp.getLoc();

        auto arrayType = cast<mlir_ts::ArrayType>(cast<mlir_ts::RefType>(pushOp.getOp().getType()).getElementType());
        auto elementType = arrayType.getElementType();

        auto llvmElementType = tch.convertType(elementType);
        auto llvmIndexType = tch.convertType(th.getIndexType());

        // TODO: use GetAddressOfArrayElement method to sync code
        ArrayLayout layout(pushOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto header = layout.headerForUpdate(arrayType, transformed.getOp());

        auto countAsIndexTypePtr = layout.lengthAddress(arrayType, header);
        auto countAsIndexType = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, countAsIndexTypePtr);

        auto incSize = clh.createIndexConstantOf(llvmIndexType, transformed.getItems().size());
        auto newCountAsIndexType =
            rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{countAsIndexType, incSize});

        // room for the new elements: the block grows by doubling (spec section 6)
        auto allocated = layout.ensureCapacity(arrayType, header, newCountAsIndexType);

        mlir::Value index = countAsIndexType;
        auto next = false;
        mlir::Value value1;
        for (auto itemPair : llvm::zip(transformed.getItems(), pushOp.getItems()))
        {
            auto item = std::get<0>(itemPair);
            auto itemOrig = std::get<1>(itemPair);

            if (next)
            {
                if (!value1)
                {
                    value1 = clh.createIndexConstantOf(llvmIndexType, 1);
                }

                index = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{index, value1});
            }

            // save new element
            auto offset = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmElementType, allocated, ValueRange{index});

            auto effectiveItem = item;
            if (elementType != itemOrig.getType())
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! push cast: store type: " << elementType
                                        << " value type: " << item.getType() << "\n";);
                llvm_unreachable("cast must happen earlier");
                // effectiveItem = rewriter.create<mlir_ts::CastOp>(loc, elementType, item);
                return failure();
            }

            auto save = rewriter.create<LLVM::StoreOp>(loc, effectiveItem, offset);
            next = true;
        }

        rewriter.create<LLVM::StoreOp>(loc, newCountAsIndexType, countAsIndexTypePtr);

        rewriter.replaceOp(pushOp, ValueRange{newCountAsIndexType});
        return success();
    }
};

struct ArrayPopOpLowering : public TsLlvmPattern<mlir_ts::ArrayPopOp>
{
    using TsLlvmPattern<mlir_ts::ArrayPopOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ArrayPopOp popOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(popOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(popOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = popOp.getLoc();

        auto ptrType = th.getPtrType();
        auto arrayType = cast<mlir_ts::ArrayType>(cast<mlir_ts::RefType>(popOp.getOp().getType()).getElementType());
        auto elementType = arrayType.getElementType();
        
        auto llvmElementType = tch.convertType(elementType);
        auto llvmIndexType = tch.convertType(th.getIndexType());

        ArrayLayout layout(popOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto header = layout.headerForUpdate(arrayType, transformed.getOp());
        auto currentPtrPtr = layout.dataAddress(arrayType, header);
        auto currentPtr = rewriter.create<LLVM::LoadOp>(loc, ptrType, currentPtrPtr);

        auto countAsIndexTypePtr = layout.lengthAddress(arrayType, header);
        auto countAsIndexType = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, countAsIndexTypePtr);

        // the block is kept (spec section 6): the last element is read, its slot zeroed and the
        // length shortened. An empty array stays empty and gives a zeroed element - the slot
        // before the first is an rc block's count word
        auto isEmpty = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, countAsIndexType,
                                                     clh.createIndexConstantOf(llvmIndexType, 0));
        auto loadedElement = clh.conditionalExpressionLowering(
            loc, llvmElementType, isEmpty,
            [&](OpBuilder &, Location) -> mlir::Value { return rewriter.create<LLVM::ZeroOp>(loc, llvmElementType); },
            [&](OpBuilder &, Location) -> mlir::Value {
                auto incSize = clh.createIndexConstantOf(llvmIndexType, 1);
                auto newCountAsIndexType =
                    rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{countAsIndexType, incSize});

                // load last element
                auto offset = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmElementType, currentPtr,
                                                           ValueRange{newCountAsIndexType});
                mlir::Value element = rewriter.create<LLVM::LoadOp>(loc, llvmElementType, offset);

                layout.zeroElements(arrayType, currentPtr, newCountAsIndexType, incSize);
                rewriter.create<LLVM::StoreOp>(loc, newCountAsIndexType, countAsIndexTypePtr);
                return element;
            });

        rewriter.replaceOp(popOp, ValueRange{loadedElement});
        return success();
    }
};

struct ArrayUnshiftOpLowering : public TsLlvmPattern<mlir_ts::ArrayUnshiftOp>
{
    using TsLlvmPattern<mlir_ts::ArrayUnshiftOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ArrayUnshiftOp unshiftOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(unshiftOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(unshiftOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = unshiftOp.getLoc();

        auto ptrType = th.getPtrType();
        auto arrayType = cast<mlir_ts::ArrayType>(cast<mlir_ts::RefType>(unshiftOp.getOp().getType()).getElementType());
        auto elementType = arrayType.getElementType();

        auto llvmElementType = tch.convertType(elementType);
        auto llvmIndexType = tch.convertType(th.getIndexType());

        ArrayLayout layout(unshiftOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto header = layout.headerForUpdate(arrayType, transformed.getOp());

        auto countAsIndexTypePtr = layout.lengthAddress(arrayType, header);
        auto countAsIndexType = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, countAsIndexTypePtr);

        auto incSize = clh.createIndexConstantOf(llvmIndexType, transformed.getItems().size());
        auto newCountAsIndexType =
            rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{countAsIndexType, incSize});

        auto sizeOfTypeValueMLIR = rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), elementType);
        auto sizeOfTypeValue = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, sizeOfTypeValueMLIR);

        // room for the new elements: the block grows by doubling (spec section 6)
        auto allocated = layout.ensureCapacity(arrayType, header, newCountAsIndexType);

        auto offset0 = allocated;
        auto offsetN = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmElementType, allocated, ValueRange{incSize});

        // shift the existing elements up: only the old count is there to move - moving the new count wrote
        // `incSize` elements past the end of the block (caught by the debug heap under -mm=rc)
        auto moveBytes = rewriter.create<LLVM::MulOp>(loc, llvmIndexType, ValueRange{sizeOfTypeValue, countAsIndexType});
        auto moveBytesAdapt = rewriter.create<mlir_ts::DialectCastOp>(loc, th.getIndexType(), moveBytes);
        rewriter.create<mlir_ts::MemoryMoveOp>(loc, offsetN, offset0, moveBytesAdapt);

        mlir::Value index = clh.createIndexConstantOf(llvmIndexType, 0);
        auto next = false;
        mlir::Value value1;
        for (auto itemPair : llvm::zip(transformed.getItems(), unshiftOp.getItems()))
        {
            auto item = std::get<0>(itemPair);
            auto itemOrig = std::get<1>(itemPair);

            if (next)
            {
                if (!value1)
                {
                    value1 = clh.createIndexConstantOf(llvmIndexType, 1);
                }

                index = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{index, value1});
            }

            // save new element
            auto offset = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmElementType, allocated, ValueRange{index});

            auto effectiveItem = item;
            if (elementType != itemOrig.getType())
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! push cast: store type: " << elementType
                                        << " value type: " << item.getType() << "\n";);
                llvm_unreachable("cast must happen earlier");
                // effectiveItem = rewriter.create<mlir_ts::CastOp>(loc, elementType, item);
                return failure();
            }

            auto save = rewriter.create<LLVM::StoreOp>(loc, effectiveItem, offset);
            next = true;
        }

        rewriter.create<LLVM::StoreOp>(loc, newCountAsIndexType, countAsIndexTypePtr);

        rewriter.replaceOp(unshiftOp, ValueRange{newCountAsIndexType});
        return success();
    }
};

struct ArrayShiftOpLowering : public TsLlvmPattern<mlir_ts::ArrayShiftOp>
{
    using TsLlvmPattern<mlir_ts::ArrayShiftOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ArrayShiftOp shiftOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(shiftOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(shiftOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = shiftOp.getLoc();

        auto ptrType = th.getPtrType();
        auto arrayType = cast<mlir_ts::ArrayType>(cast<mlir_ts::RefType>(shiftOp.getOp().getType()).getElementType());
        auto elementType = arrayType.getElementType();

        auto llvmElementType = tch.convertType(elementType);
        auto llvmIndexType = tch.convertType(th.getIndexType());

        mlir::Type storageType = elementType;
        // storageType = MLIRHelper::getStorageTypeFrom(elementType);

        ArrayLayout layout(shiftOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto header = layout.headerForUpdate(arrayType, transformed.getOp());
        auto currentPtrPtr = layout.dataAddress(arrayType, header);
        auto currentPtr = rewriter.create<LLVM::LoadOp>(loc, ptrType, currentPtrPtr);

        auto countAsIndexTypePtr = layout.lengthAddress(arrayType, header);
        auto countAsIndexType = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, countAsIndexTypePtr);

        // the block is kept (spec section 6): the first element is read, the rest moved down over
        // it, the slot that frees at the end zeroed and the length shortened. An empty array stays
        // empty and gives a zeroed element, as pop does
        auto isEmpty = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, countAsIndexType,
                                                     clh.createIndexConstantOf(llvmIndexType, 0));
        auto loadedElement = clh.conditionalExpressionLowering(
            loc, llvmElementType, isEmpty,
            [&](OpBuilder &, Location) -> mlir::Value { return rewriter.create<LLVM::ZeroOp>(loc, llvmElementType); },
            [&](OpBuilder &, Location) -> mlir::Value {
                auto incSize = clh.createIndexConstantOf(llvmIndexType, 1);
                auto newCountAsIndexType =
                    rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{countAsIndexType, incSize});

                // load first element
                auto offset0 = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmElementType, currentPtr,
                                                            ValueRange{clh.createIndexConstantOf(llvmIndexType, 0)});
                mlir::Value element = rewriter.create<LLVM::LoadOp>(loc, llvmElementType, offset0);

                auto offset1 =
                    rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), llvmElementType, currentPtr, ValueRange{incSize});

                auto sizeOfTypeValueMLIR = rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), storageType);
                auto sizeOfTypeValue = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, sizeOfTypeValueMLIR);

                auto multSizeOfTypeValue =
                    rewriter.create<LLVM::MulOp>(loc, llvmIndexType, ValueRange{sizeOfTypeValue, newCountAsIndexType});

                auto multSizeOfTypeValueAdapt =
                    rewriter.create<mlir_ts::DialectCastOp>(loc, th.getIndexType(), multSizeOfTypeValue);
                rewriter.create<mlir_ts::MemoryMoveOp>(loc, offset0, offset1, multSizeOfTypeValueAdapt);

                layout.zeroElements(arrayType, currentPtr, newCountAsIndexType, incSize);
                rewriter.create<LLVM::StoreOp>(loc, newCountAsIndexType, countAsIndexTypePtr);
                return element;
            });

        rewriter.replaceOp(shiftOp, ValueRange{loadedElement});
        return success();
    }
};

struct ArraySpliceOpLowering : public TsLlvmPattern<mlir_ts::ArraySpliceOp>
{
    using TsLlvmPattern<mlir_ts::ArraySpliceOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ArraySpliceOp spliceOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(spliceOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(spliceOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = spliceOp.getLoc();

        auto ptrType = th.getPtrType();
        auto arrayType = cast<mlir_ts::ArrayType>(cast<mlir_ts::RefType>(spliceOp.getOp().getType()).getElementType());
        auto elementType = arrayType.getElementType();

        auto llvmElementType = tch.convertType(elementType);
        auto indexType = th.getIndexType();
        auto llvmIndexType = tch.convertType(indexType);

        ArrayLayout layout(spliceOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto header = layout.headerForUpdate(arrayType, transformed.getOp());
        auto currentPtrPtr = layout.dataAddress(arrayType, header);
        auto currentPtr = rewriter.create<LLVM::LoadOp>(loc, ptrType, currentPtrPtr);

        auto countAsIndexTypePtr = layout.lengthAddress(arrayType, header);
        auto countAsIndexType = rewriter.create<LLVM::LoadOp>(loc, llvmIndexType, countAsIndexTypePtr);

        auto startIndexAsIndexType = spliceOp.getStart();
        auto decSizeAsIndexType = spliceOp.getDeleteCount();

        mlir::Value startIndexAsLLVMType = rewriter.create<mlir::index::CastUOp>(loc, llvmIndexType, startIndexAsIndexType);
        mlir::Value decSizeAsLLVMType = rewriter.create<mlir::index::CastUOp>(loc, llvmIndexType, decSizeAsIndexType);

        // Start and delete count arrive signed (mlirGenArraySplice). As JavaScript has it, a
        // negative start counts from the end and stops at 0, a start past the end is the end, and
        // a negative delete count deletes nothing. `a.splice(-1, 1)` used to take -1 as the largest
        // unsigned index and fault.
        {
            auto zero = clh.createIndexConstantOf(llvmIndexType, 0);
            auto startIsNegative =
                rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, startIndexAsLLVMType, zero);
            auto fromEnd = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{startIndexAsLLVMType, countAsIndexType});
            auto fromEndIsNegative = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, fromEnd, zero);
            auto negativeStart = rewriter.create<LLVM::SelectOp>(loc, fromEndIsNegative, zero, fromEnd);
            auto startPastEnd =
                rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt, startIndexAsLLVMType, countAsIndexType);
            auto positiveStart = rewriter.create<LLVM::SelectOp>(loc, startPastEnd, countAsIndexType, startIndexAsLLVMType);
            startIndexAsLLVMType = rewriter.create<LLVM::SelectOp>(loc, startIsNegative, negativeStart, positiveStart);

            auto deleteIsNegative =
                rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, decSizeAsLLVMType, zero);
            decSizeAsLLVMType = rewriter.create<LLVM::SelectOp>(loc, deleteIsNegative, zero, decSizeAsLLVMType);
        }

        auto incSizeAsLLVMType = clh.createIndexConstantOf(llvmIndexType, transformed.getItems().size());

        // Give back what the removed elements were holding, before anything moves or frees them.
        //
        // `splice` moves the tail over the deleted range (and may grow the block first); the
        // references those slots held are simply overwritten, so under `-mm=rc` every element it
        // removes leaked. Measured on a loop that splices two of three boxed strings away: 16.4 MB
        // against 4.1 for the same program without the splice. See §9.74.
        //
        // This runs on `currentPtr`, before `layout.ensureCapacity` below, which is the only
        // correct place: growth reallocates the block, and a realloc may move it, so releasing
        // afterwards would read the deleted elements through a stale pointer.
        //
        // The delete count is first clamped to what is actually in the array, which JavaScript's
        // `splice` also does ("if greater than the number of elements after start, then all of
        // the elements from start onwards will be deleted"). It was not clamped here, and the
        // subtraction below then underflowed an unsigned index: `["p","q"].splice(1, 10)` asked
        // `memmove` for about 2^64 bytes and faulted. That reproduces under every memory model
        // and long predates any of this - it simply had to be settled before releasing anything,
        // since a release loop walking off the end reads freed memory rather than merely
        // computing a wrong size.
        auto availableAsLLVMType =
            rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{countAsIndexType, startIndexAsLLVMType});
        auto deleteFits =
            rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ule, decSizeAsLLVMType, availableAsLLVMType);
        decSizeAsLLVMType = rewriter.create<LLVM::SelectOp>(loc, deleteFits, decSizeAsLLVMType, availableAsLLVMType);

        auto sizeOfElementMLIR = rewriter.create<mlir_ts::SizeOfOp>(loc, indexType, elementType);
        auto sizeOfElement = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, sizeOfElementMLIR);

        // What splice gives back: the removed elements, moved (not copied) into an array of their
        // own, which holds the references the source block held - so nothing is released here. When
        // nothing reads the result there is no array to make, and the removed elements are released
        // in place instead.
        // A result whose only use is to be released (`a.splice(i, 1);` under rc and own) is not read
        // either: releasing that array would release each removed element, which is what releasing
        // them in place does, without the array.
        mlir::Value removedArray;
        auto removedUsers = llvm::to_vector(spliceOp.getRemoved().getUsers());
        if (llvm::all_of(removedUsers, [](mlir::Operation *user) { return isa<mlir_ts::ReleaseOp>(user); }))
        {
            for (auto *user : removedUsers)
            {
                rewriter.eraseOp(user);
            }

            OwnershipRoutineLogic orl(spliceOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            orl.emitReleaseArrayElements(elementType, currentPtr, startIndexAsLLVMType, decSizeAsLLVMType);
            removedArray = rewriter.create<LLVM::UndefOp>(loc, tch.convertType(arrayType));
        }
        else
        {
            auto removedBytes = layout.bytesFor(arrayType, decSizeAsLLVMType);
            auto removedData = layout.allocateData(arrayType, removedBytes);
            layout.checkAllocated(removedData, removedBytes);

            auto removedFrom = rewriter.create<LLVM::GEPOp>(loc, ptrType, llvmElementType, currentPtr, ValueRange{startIndexAsLLVMType});
            auto removedCopyBytes = rewriter.create<LLVM::MulOp>(loc, llvmIndexType, ValueRange{sizeOfElement, decSizeAsLLVMType});
            rewriter.create<mlir_ts::MemoryCopyOp>(loc, removedData, removedFrom,
                                                   rewriter.create<mlir_ts::DialectCastOp>(loc, indexType, removedCopyBytes));

            removedArray = layout.make(arrayType, removedData, decSizeAsLLVMType);

            // The result arrives owned (mlirGenArraySplice marks it, as a `new` is): its receiver takes
            // the reference over and does not retain, and one nothing receives is released (§9.30). Under
            // rc the header block has to carry that reference, as an owned `new C()`'s does
            // (NewOpLowering); born with none, `const removed = a.splice(i, 1); return removed;` was
            // retained to 1 by the return and freed by the local's release on the way out, and the caller
            // read a freed array (array_class_splice.ts, -mm=rc --di: heap corruption on Linux)
            if (tsLlvmContext->compileOptions.isRefCounted() && spliceOp->hasAttr(OWNED_RESULT_ATTR_NAME))
            {
                ch.storeCount(loc, removedArray, 1);
            }
        }

        // Keep all arithmetic in the already-LLVM-converted domain (llvmIndexType), matching
        // every sibling array-mutation lowering (ArrayPushOp/ArrayUnshiftOp/ArrayShiftOp) --
        // mlir::index::*Op ops require genuinely `index`-typed operands, but countAsIndexType
        // (despite its name) is loaded as llvmIndexType, and incSizeAsLLVMType is already
        // LLVM-typed, so mixing them into index:: ops here was a dialect-operand mismatch.
        mlir::Value newCountAsLLVMType = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{countAsIndexType, decSizeAsLLVMType});
        newCountAsLLVMType = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{newCountAsLLVMType, incSizeAsLLVMType});

        mlir::Value sizeOfTypeValue = sizeOfElement;

        // The block grows by doubling when the array gets longer, and is kept when it gets shorter
        // (spec section 6). Growth comes first - it may move the block - and is a no-op while the
        // capacity suffices; then the tail after the deleted range moves to just after the
        // inserted one, and the slots a shorter array leaves at its end, [newCount, count), are
        // zeroed (none when it does not get shorter).
        auto allocated = layout.ensureCapacity(arrayType, header, newCountAsLLVMType);

        {
            auto moveCountAsLLVMType =
                rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{countAsIndexType, startIndexAsLLVMType});
            moveCountAsLLVMType =
                rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{moveCountAsLLVMType, decSizeAsLLVMType});

            auto offsetStart = rewriter.create<LLVM::GEPOp>(loc, ptrType, llvmElementType, allocated, ValueRange{startIndexAsLLVMType});
            auto offsetFrom = rewriter.create<LLVM::GEPOp>(loc, ptrType, llvmElementType, offsetStart, ValueRange{decSizeAsLLVMType});
            auto offsetTo = rewriter.create<LLVM::GEPOp>(loc, ptrType, llvmElementType, offsetStart, ValueRange{incSizeAsLLVMType});
            auto moveBytes = rewriter.create<LLVM::MulOp>(loc, llvmIndexType, ValueRange{sizeOfTypeValue, moveCountAsLLVMType});
            auto moveBytesAdapt = rewriter.create<mlir_ts::DialectCastOp>(loc, indexType, moveBytes);
            rewriter.create<mlir_ts::MemoryMoveOp>(loc, offsetTo, offsetFrom, moveBytesAdapt);

            auto shrinks = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ugt, decSizeAsLLVMType, incSizeAsLLVMType);
            auto vacated = rewriter.create<LLVM::SelectOp>(
                loc, shrinks, rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{decSizeAsLLVMType, incSizeAsLLVMType}),
                clh.createIndexConstantOf(llvmIndexType, 0));
            layout.zeroElements(arrayType, allocated, newCountAsLLVMType, vacated);
        }

        mlir::Value indexAsLLVMType = startIndexAsLLVMType;
        auto next = false;
        mlir::Value value1;
        for (auto itemPair : llvm::zip(transformed.getItems(), spliceOp.getItems()))
        {
            auto item = std::get<0>(itemPair);
            auto itemOrig = std::get<1>(itemPair);

            if (next)
            {
                if (!value1)
                {
                    value1 = clh.createIndexConstantOf(llvmIndexType, 1);
                }

                indexAsLLVMType = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{indexAsLLVMType, value1});
            }

            // save new element
            auto offset = rewriter.create<LLVM::GEPOp>(loc, ptrType, llvmElementType, allocated, ValueRange{indexAsLLVMType});

            auto effectiveItem = item;
            if (elementType != itemOrig.getType())
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! push cast: store type: " << elementType
                                        << " value type: " << item.getType() << "\n";);
                llvm_unreachable("cast must happen earlier");
                // effectiveItem = rewriter.create<mlir_ts::CastOp>(loc, elementType, item);
                return failure();
            }

            auto save = rewriter.create<LLVM::StoreOp>(loc, effectiveItem, offset);
            next = true;
        }

        rewriter.create<LLVM::StoreOp>(loc, newCountAsLLVMType, countAsIndexTypePtr);

        rewriter.replaceOp(spliceOp, ValueRange{removedArray});
        return success();
    }
};

struct ArrayViewOpLowering : public TsLlvmPattern<mlir_ts::ArrayViewOp>
{
    using TsLlvmPattern<mlir_ts::ArrayViewOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ArrayViewOp arrayViewOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        LLVMCodeHelper ch(arrayViewOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(arrayViewOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter);

        auto loc = arrayViewOp.getLoc();

        auto ptrType = th.getPtrType();
        auto arrayType = arrayViewOp.getOp().getType();
        auto elementType = arrayType.getElementType();

        auto llvmIndexType = tch.convertType(th.getIndexType());

        ArrayLayout layout(arrayViewOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto arrayPtr = layout.data(arrayType, transformed.getOp());
        auto length = layout.length(arrayType, transformed.getOp());

        // The slice is clamped to the array: the offset to [0, length] and the count to
        // [0, length - offset]. `view(from, to)` arrives as offset `from` and count
        // `to - from + 1`, unchecked, so `[a, b, c].view(1, 40)` copied 40 elements out of a
        // block of 3 - and under rc retained each of the 37 garbage words as a reference. Both
        // are read as signed: a negative offset is 0, and a negative count (`to < from`) is
        // nothing.
        auto zero = clh.createIndexConstantOf(llvmIndexType, 0);
        mlir::Value offset = transformed.getOffset();
        auto offsetIsNegative = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, offset, zero);
        auto offsetFits = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ule, offset, length);
        offset = rewriter.create<LLVM::SelectOp>(loc, offsetIsNegative, zero,
                                                 rewriter.create<LLVM::SelectOp>(loc, offsetFits, offset, length));
        auto available = rewriter.create<LLVM::SubOp>(loc, llvmIndexType, ValueRange{length, offset});
        mlir::Value count = transformed.getCount();
        auto countIsNegative = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, count, zero);
        auto countFits = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ule, count, available);
        count = rewriter.create<LLVM::SelectOp>(loc, countIsNegative, zero,
                                                rewriter.create<LLVM::SelectOp>(loc, countFits, count, available));

        auto arrayOffset = ch.GetAddressOfPointerOffset(elementType, arrayPtr, offset);

        // a copy of the slice: an array owns its data block, and a header over the middle of
        // another array's block would free (and realloc) an interior pointer
        auto sizeOfTypeValueMLIR = rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), elementType);
        auto sizeOfTypeValue = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, sizeOfTypeValueMLIR);
        auto bytes = rewriter.create<LLVM::MulOp>(loc, llvmIndexType, ValueRange{sizeOfTypeValue, count});
        auto copy = layout.allocateData(arrayType, bytes);
        ch.MemoryCopy(copy, bytes, arrayOffset, bytes);

        // the copy holds a second reference to each element, and its release gives them back
        {
            OwnershipRoutineLogic orl(arrayViewOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            orl.emitRetainArrayElements(elementType, copy, count);
        }

        auto structValue3 = layout.make(arrayType, copy, count);

        rewriter.replaceOp(arrayViewOp, ValueRange{structValue3});
        return success();
    }
};

struct DeleteOpLowering : public TsLlvmPattern<mlir_ts::DeleteOp>
{
    using TsLlvmPattern<mlir_ts::DeleteOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::DeleteOp deleteOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        // Under reference counting `delete` drops a reference rather than freeing outright:
        // the object goes only if this was the last one, and what it owns is released with it.
        // That also keeps `delete` off an immortal block, which a bare free would not.
        if (tsLlvmContext->compileOptions.tracksOwnership())
        {
            OwnershipRoutineLogic orl(deleteOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            if (auto valueRefType = dyn_cast<mlir_ts::ValueRefType>(deleteOp.getReference().getType()))
            {
                orl.emitReleaseValueRef(valueRefType, transformed.getReference());
            }
            else
            {
                orl.emitReleaseValue(deleteOp.getReference().getType(), transformed.getReference());
            }

            rewriter.eraseOp(deleteOp);
            return mlir::success();
        }

        LLVMCodeHelper ch(deleteOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        if (mlir::failed(ch.MemoryFree(transformed.getReference())))
        {
            return mlir::failure();
        }

        rewriter.eraseOp(deleteOp);
        return mlir::success();
    }
};

LogicalResult NegativeOpValue(mlir_ts::ArithmeticUnaryOp &unaryOp, mlir::Value oper, mlir::PatternRewriter &builder)
{
    CodeLogicHelper clh(unaryOp, builder);

    auto type = oper.getType();
    if (type.isIntOrIndex())
    {
        builder.replaceOpWithNewOp<arith::SubIOp>(unaryOp, type, clh.createIConstantOf(type.getIntOrFloatBitWidth(), 0), oper);
        return mlir::success();
    }
    else if (!type.isIntOrIndex() && type.isIntOrIndexOrFloat())
    {
        // negf, not 0.0 - x: that is +0 for x = 0, where -x is -0 (1 / -x was Infinity)
        builder.replaceOpWithNewOp<arith::NegFOp>(unaryOp, type, oper);
        return mlir::success();
    }
    else
    {
        unaryOp->emitError() << TSLANG_CODE(20077) << "unary '-'/'+' is not supported for this operand type";
        return mlir::failure();
    }

    return mlir::failure();
}

LogicalResult NegativeOpBin(mlir_ts::ArithmeticUnaryOp &unaryOp, mlir::Value oper, mlir::PatternRewriter &builder)
{
    CodeLogicHelper clh(unaryOp, builder);

    auto type = oper.getType();
    if (type.isIntOrIndex())
    {
        mlir::Value lhs;
        if (type.isInteger(1))
        {
            lhs = clh.createI1ConstantOf(true);
        }
        else
        {
            // all ones of the operand's width: a bigint's were the low 32 only (`~a` of 5n was 4294967290n, #2384)
            lhs = builder.create<arith::ConstantOp>(unaryOp.getLoc(), type,
                                                    builder.getIntegerAttr(type, APInt::getAllOnes(type.getIntOrFloatBitWidth())));
        }

        builder.replaceOpWithNewOp<LLVM::XOrOp>(unaryOp, type, oper, lhs);
        return mlir::success();
    }
    else
    {
        unaryOp->emitError() << TSLANG_CODE(20078) << "unary '!'/'~' is not supported for this operand type";
        return mlir::failure();
    }

    return mlir::failure();
}

struct ArithmeticUnaryOpLowering : public TsLlvmPattern<mlir_ts::ArithmeticUnaryOp>
{
    using TsLlvmPattern<mlir_ts::ArithmeticUnaryOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ArithmeticUnaryOp arithmeticUnaryOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        auto opCode = (SyntaxKind)arithmeticUnaryOp.getOpCode();
        switch (opCode)
        {
        case SyntaxKind::ExclamationToken:
            return NegativeOpBin(arithmeticUnaryOp, transformed.getOperand1(), rewriter);
        case SyntaxKind::PlusToken:
            rewriter.replaceOp(arithmeticUnaryOp, transformed.getOperand1());
            return success();
        case SyntaxKind::MinusToken:
            return NegativeOpValue(arithmeticUnaryOp, transformed.getOperand1(), rewriter);
        case SyntaxKind::TildeToken:
            return NegativeOpBin(arithmeticUnaryOp, transformed.getOperand1(), rewriter);
        default:
            // `+ - ~ !` are the complete set of opcodes MLIRGen ever constructs this op
            // with (mlirGen(PrefixUnaryExpression) routes `++`/`--` to a different op,
            // IncDecOp, and rejects any other operator before reaching codegen).
            arithmeticUnaryOp->emitError() << TSLANG_CODE(20079) << "unsupported unary operator";
            return failure();
        }
    }
};

struct ArithmeticBinaryOpLowering : public TsLlvmPattern<mlir_ts::ArithmeticBinaryOp>
{
    using TsLlvmPattern<mlir_ts::ArithmeticBinaryOp>::TsLlvmPattern;

    // JS shift operators (<<, >>, >>>) use only the low 5 bits of the shift amount
    // (i.e. count & 31 for 32-bit operands). LLVM's shl/ashr/lshr are undefined
    // behavior when the shift amount >= the operand's bit width, so without this
    // mask, optimized (-O) builds can produce garbage for e.g. `10 << 100`.
    static mlir::Value maskShiftAmount(mlir::Location loc, mlir::Value shiftAmount, ConversionPatternRewriter &rewriter)
    {
        auto intType = dyn_cast<mlir::IntegerType>(shiftAmount.getType());
        if (!intType)
        {
            return shiftAmount;
        }

        auto mask = rewriter.create<arith::ConstantOp>(
            loc, intType, rewriter.getIntegerAttr(intType, intType.getWidth() - 1));
        return rewriter.create<arith::AndIOp>(loc, shiftAmount, mask);
    }

    // `base ** exponent` of two integers (a bigint's), by squaring: math.powf is for floats only, and
    // through one `2n ** 62n` was rounded. A negative exponent is checked where the op is made; here
    // it gives 1.
    static mlir::Value integerPower(mlir::Location loc, mlir::Value base, mlir::Value exponent,
                                    ConversionPatternRewriter &rewriter)
    {
        auto intType = base.getType();

        auto *currentBlock = rewriter.getInsertionBlock();
        auto *continuationBlock = rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
        auto result = continuationBlock->addArgument(intType, loc);
        auto *bodyBlock = rewriter.createBlock(continuationBlock, {intType, intType, intType}, {loc, loc, loc});
        auto *headerBlock = rewriter.createBlock(bodyBlock, {intType, intType, intType}, {loc, loc, loc});

        auto zero = [&]() { return rewriter.create<arith::ConstantOp>(loc, intType, rewriter.getIntegerAttr(intType, 0)); };
        auto one = [&]() { return rewriter.create<arith::ConstantOp>(loc, intType, rewriter.getIntegerAttr(intType, 1)); };

        // header(result, base, exponent): done once the exponent is 0
        rewriter.setInsertionPointToEnd(headerBlock);
        auto more = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, headerBlock->getArgument(2), zero());
        rewriter.create<cf::CondBranchOp>(loc, more, bodyBlock, headerBlock->getArguments(), continuationBlock,
                                          ValueRange{headerBlock->getArgument(0)});

        // body: multiply the result by the base for a set low bit, square the base, halve the exponent
        rewriter.setInsertionPointToEnd(bodyBlock);
        auto accumulated = bodyBlock->getArgument(0);
        auto factor = bodyBlock->getArgument(1);
        auto remaining = bodyBlock->getArgument(2);
        auto lowBit = rewriter.create<arith::AndIOp>(loc, remaining, one());
        auto isOdd = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, lowBit, zero());
        auto multiplied = rewriter.create<arith::MulIOp>(loc, accumulated, factor);
        auto nextResult = rewriter.create<arith::SelectOp>(loc, isOdd, multiplied, accumulated);
        auto squared = rewriter.create<arith::MulIOp>(loc, factor, factor);
        auto halved = rewriter.create<arith::ShRUIOp>(loc, remaining, one());
        rewriter.create<cf::BranchOp>(loc, headerBlock, ValueRange{nextResult, squared, halved});

        rewriter.setInsertionPointToEnd(currentBlock);
        rewriter.create<cf::BranchOp>(loc, headerBlock, ValueRange{one(), base, exponent});

        rewriter.setInsertionPointToStart(continuationBlock);
        return result;
    }

    // `a % b` of integers. The division is a fault by zero, and of a type's least value by -1: it is made by 1 there, which
    // leaves 0. By zero a result that is a number is NaN (#2698).
    mlir::Value integerRemainder(mlir_ts::ArithmeticBinaryOp op, mlir::Value left, mlir::Value right,
                                 ConversionPatternRewriter &rewriter) const
    {
        auto loc = op->getLoc();
        auto intType = cast<mlir::IntegerType>(right.getType());
        auto isUnsigned = op.getOperand1().getType().isUnsignedInteger();
        auto constantOf = [&](int64_t value) -> mlir::Value {
            return rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(intType, value));
        };

        mlir::Value divisor = right;
        APInt known;
        if (!matchPattern(right, m_ConstantInt(&known)) || known.isZero() || (!isUnsigned && known.isAllOnes()))
        {
            // 0, and -1 of a signed one: the two below 2 once 1 is added
            mlir::Value faults = isUnsigned
                ? rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, right, constantOf(0)).getResult()
                : rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                                 rewriter.create<arith::AddIOp>(loc, right, constantOf(1)), constantOf(2)).getResult();
            divisor = rewriter.create<arith::SelectOp>(loc, faults, constantOf(1), right);
        }

        mlir::Value remainder = isUnsigned ? rewriter.create<arith::RemUIOp>(loc, left, divisor).getResult()
                                           : rewriter.create<arith::RemSIOp>(loc, left, divisor).getResult();
        if (!isa<mlir_ts::NumberType>(op.getType()))
        {
            return remainder;
        }

        auto numberType = cast<mlir::FloatType>(getTypeConverter()->convertType(op.getType()));
        mlir::Value number = isUnsigned ? rewriter.create<arith::UIToFPOp>(loc, numberType, remainder).getResult()
                                        : rewriter.create<arith::SIToFPOp>(loc, numberType, remainder).getResult();
        auto nan = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getFloatAttr(numberType, APFloat::getQNaN(numberType.getFloatSemantics())));
        auto byZero = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, right, constantOf(0));
        return rewriter.create<arith::SelectOp>(loc, byZero, nan, number);
    }

    LogicalResult matchAndRewrite(mlir_ts::ArithmeticBinaryOp arithmeticBinaryOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {


        auto opCode = (SyntaxKind)arithmeticBinaryOp.getOpCode();
        switch (opCode)
        {
        case SyntaxKind::PlusToken:
            if (isa<mlir_ts::StringType>(arithmeticBinaryOp.getOperand1().getType()))
            {
                rewriter.replaceOpWithNewOp<mlir_ts::StringConcatOp>(
                    arithmeticBinaryOp, mlir_ts::StringType::get(rewriter.getContext()),
                    ValueRange{transformed.getOperand1(), transformed.getOperand2()});
                return success();
            }

            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::AddIOp, arith::AddFOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                                transformed.getOperand2(), rewriter);

        case SyntaxKind::MinusToken:
            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::SubIOp, arith::SubFOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                               transformed.getOperand2(), rewriter);

        case SyntaxKind::AsteriskToken:
            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::MulIOp, arith::MulFOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                               transformed.getOperand2(), rewriter);

        case SyntaxKind::SlashToken:
            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::DivSIOp, arith::DivFOp, arith::DivUIOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                               transformed.getOperand2(), rewriter);

        case SyntaxKind::GreaterThanGreaterThanToken:
            // the lowered operand is signless: an unsigned one (u64 keeps its type) shifts zeros in
            if (arithmeticBinaryOp.getOperand1().getType().isUnsignedInteger())
            {
                return BinOp<mlir_ts::ArithmeticBinaryOp, arith::ShRUIOp, arith::ShRUIOp>(
                    arithmeticBinaryOp, transformed.getOperand1(), maskShiftAmount(arithmeticBinaryOp->getLoc(), transformed.getOperand2(), rewriter), rewriter);
            }

            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::ShRSIOp, arith::ShRSIOp, arith::ShRUIOp>(
                arithmeticBinaryOp, transformed.getOperand1(), maskShiftAmount(arithmeticBinaryOp->getLoc(), transformed.getOperand2(), rewriter), rewriter);

        case SyntaxKind::GreaterThanGreaterThanGreaterThanToken:
            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::ShRUIOp, arith::ShRUIOp>(
                arithmeticBinaryOp, transformed.getOperand1(), maskShiftAmount(arithmeticBinaryOp->getLoc(), transformed.getOperand2(), rewriter), rewriter);

        case SyntaxKind::LessThanLessThanToken:
            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::ShLIOp, arith::ShLIOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                                         maskShiftAmount(arithmeticBinaryOp->getLoc(), transformed.getOperand2(), rewriter), rewriter);

        case SyntaxKind::AmpersandToken:
            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::AndIOp, arith::AndIOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                             transformed.getOperand2(), rewriter);

        case SyntaxKind::BarToken:
            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::OrIOp, arith::OrIOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                           transformed.getOperand2(), rewriter);

        case SyntaxKind::CaretToken:
            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::XOrIOp, arith::XOrIOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                             transformed.getOperand2(), rewriter);

        case SyntaxKind::PercentToken:
            if (isa<mlir::IntegerType>(transformed.getOperand1().getType()))
            {
                rewriter.replaceOp(arithmeticBinaryOp, integerRemainder(arithmeticBinaryOp, transformed.getOperand1(),
                                                                       transformed.getOperand2(), rewriter));
                return success();
            }

            // the lowered operand is signless: an unsigned one (`u64 % u64`) takes the unsigned remainder
            if (arithmeticBinaryOp.getOperand1().getType().isUnsignedInteger())
            {
                return BinOp<mlir_ts::ArithmeticBinaryOp, arith::RemUIOp, arith::RemFOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                                   transformed.getOperand2(), rewriter);
            }

            return BinOp<mlir_ts::ArithmeticBinaryOp, arith::RemSIOp, arith::RemFOp, arith::RemUIOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                               transformed.getOperand2(), rewriter);

        case SyntaxKind::AsteriskAsteriskToken:
            if (isa<mlir::IntegerType>(transformed.getOperand1().getType()))
            {
                rewriter.replaceOp(arithmeticBinaryOp,
                                   integerPower(arithmeticBinaryOp->getLoc(), transformed.getOperand1(), transformed.getOperand2(), rewriter));
                return success();
            }

            return BinOp<mlir_ts::ArithmeticBinaryOp, math::PowFOp, math::PowFOp>(arithmeticBinaryOp, transformed.getOperand1(),
                                                                           transformed.getOperand2(), rewriter);

        default:
            // every ArithmeticBinaryOp construction site (MLIRGenExpressions.cpp's
            // binaryOpLogic default branch, plus a handful of synthetic-codegen sites in
            // MLIRGenClasses.cpp/MLIRGenVariables.cpp/MLIRGenImpl.h) only ever uses one of
            // the opcodes already handled above.
            arithmeticBinaryOp->emitError() << TSLANG_CODE(20080) << "unsupported arithmetic operator";
            return failure();
        }
    }
};

struct LogicalBinaryOpLowering : public TsLlvmPattern<mlir_ts::LogicalBinaryOp>
{
    using TsLlvmPattern<mlir_ts::LogicalBinaryOp>::TsLlvmPattern;

    template <arith::CmpIPredicate v1, arith::CmpFPredicate v2>
    mlir::Value logicOp(mlir_ts::LogicalBinaryOp logicalBinaryOp, SyntaxKind op, mlir::Value left,
                        mlir::Type leftTypeOrig, mlir::Value right, mlir::Type rightTypeOrig,
                        PatternRewriter &builder) const
    {
        return LogicOp<arith::CmpIOp, arith::CmpIPredicate, v1, arith::CmpFOp, arith::CmpFPredicate, v2>(
            logicalBinaryOp, op, left, leftTypeOrig, right, rightTypeOrig, builder, *(const LLVMTypeConverter *)getTypeConverter(),
            tsLlvmContext->compileOptions);
    }

    LogicalResult matchAndRewrite(mlir_ts::LogicalBinaryOp logicalBinaryOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto op = (SyntaxKind)logicalBinaryOp.getOpCode();

        auto op1 = transformed.getOperand1();
        auto op2 = transformed.getOperand2();
        auto opType1 = logicalBinaryOp.getOperand1().getType();
        auto opType2 = logicalBinaryOp.getOperand2().getType();

        // mlir_ts::BooleanType lowers to a signless i1, so isUnsignedInteger() (which
        // only recognizes mlir::IntegerType's unsigned flavor) is false for it, and
        // ordering comparisons fell to the signed predicate -- where i1 `true` (bit
        // pattern 1) reads as -1, making `true > false` compare as `-1 > 0` (false).
        // Booleans compare as unsigned 0/1, so treat them as such here explicitly.
        auto isUnsignedOrBoolean = [](mlir::Type type) {
            return type.isUnsignedInteger() || isa<mlir_ts::BooleanType>(type);
        };
        auto useUnsignedCompare = isUnsignedOrBoolean(opType1) && isUnsignedOrBoolean(opType2);

        // int and float
        mlir::Value value;
        switch (op)
        {
        case SyntaxKind::EqualsEqualsToken:
        case SyntaxKind::EqualsEqualsEqualsToken:
            value = logicOp<arith::CmpIPredicate::eq, arith::CmpFPredicate::OEQ>(logicalBinaryOp, op, op1, opType1, op2, opType2,
                                                                   rewriter);
            break;
        case SyntaxKind::ExclamationEqualsToken:
        case SyntaxKind::ExclamationEqualsEqualsToken:
            // UNE, not ONE: JS `!=`/`!==` is the negation of `==`, so NaN != x must be
            // true. ONE (ordered) yields false when either side is NaN, and `x != x`
            // (the idiomatic NaN test) folds to constant false.
            value = logicOp<arith::CmpIPredicate::ne, arith::CmpFPredicate::UNE>(logicalBinaryOp, op, op1, opType1, op2, opType2,
                                                                   rewriter);
            break;
        case SyntaxKind::GreaterThanToken:

            if (useUnsignedCompare)
            {
                value = logicOp<arith::CmpIPredicate::ugt, arith::CmpFPredicate::OGT>(
                    logicalBinaryOp, op, op1, opType1, op2, opType2, rewriter);
            }
            else
            {
                value = logicOp<arith::CmpIPredicate::sgt, arith::CmpFPredicate::OGT>(
                    logicalBinaryOp, op, op1, opType1, op2, opType2, rewriter);
            }
            break;
        case SyntaxKind::GreaterThanEqualsToken:
            if (useUnsignedCompare)
            {
                value = logicOp<arith::CmpIPredicate::uge, arith::CmpFPredicate::OGE>(
                    logicalBinaryOp, op, op1, opType1, op2, opType2, rewriter);
            }
            else
            {
                value = logicOp<arith::CmpIPredicate::sge, arith::CmpFPredicate::OGE>(
                    logicalBinaryOp, op, op1, opType1, op2, opType2, rewriter);
            }

            break;
        case SyntaxKind::LessThanToken:
            if (useUnsignedCompare)
            {
                value = logicOp<arith::CmpIPredicate::ult, arith::CmpFPredicate::OLT>(
                    logicalBinaryOp, op, op1, opType1, op2, opType2, rewriter);
            }
            else
            {
                value = logicOp<arith::CmpIPredicate::slt, arith::CmpFPredicate::OLT>(
                    logicalBinaryOp, op, op1, opType1, op2, opType2, rewriter);
            }

            break;
        case SyntaxKind::LessThanEqualsToken:
            if (useUnsignedCompare)
            {
                value = logicOp<arith::CmpIPredicate::ule, arith::CmpFPredicate::OLE>(
                    logicalBinaryOp, op, op1, opType1, op2, opType2, rewriter);
            }
            else
            {
                value = logicOp<arith::CmpIPredicate::sle, arith::CmpFPredicate::OLE>(
                    logicalBinaryOp, op, op1, opType1, op2, opType2, rewriter);
            }

            break;
        // of two booleans, both already computed (the union-of-members tests: mlirGenUnionHoldsOneOf,
        // `k in` a union of classes, `any + any`)
        case SyntaxKind::BarBarToken:
        case SyntaxKind::AmpersandAmpersandToken:
            if (!isa<mlir_ts::BooleanType>(opType1) || !isa<mlir_ts::BooleanType>(opType2))
            {
                logicalBinaryOp->emitError() << TSLANG_CODE(20081) << "'||' and '&&' of a logical op take two booleans";
                return failure();
            }

            value = op == SyntaxKind::BarBarToken
                ? rewriter.create<LLVM::OrOp>(logicalBinaryOp->getLoc(), op1, op2).getResult()
                : rewriter.create<LLVM::AndOp>(logicalBinaryOp->getLoc(), op1, op2).getResult();
            break;
        default:
            logicalBinaryOp->emitError() << TSLANG_CODE(20082) << "unsupported relational operator";
            return failure();
        }

        rewriter.replaceOp(logicalBinaryOp, value);
        return success();
    }
};

struct LoadOpLowering : public TsLlvmPattern<mlir_ts::LoadOp>
{
    using TsLlvmPattern<mlir_ts::LoadOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::LoadOp loadOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        // ...nor anything to read: a read of a `never` slot is used only to be cast (to zero, castNever), or not at all
        if (isa<mlir_ts::NeverType>(loadOp.getType()) && loadOp->use_empty())
        {
            rewriter.eraseOp(loadOp);
            return success();
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(loadOp, rewriter);

        auto loc = loadOp.getLoc();

        mlir::Type elementType;
        mlir::Type elementTypeConverted;

        auto elementRefType = loadOp.getReference().getType();
        auto resultType = loadOp.getType();

        if (auto refType = dyn_cast<mlir_ts::RefType>(elementRefType))
        {
            elementType = refType.getElementType();
            elementTypeConverted = tch.convertType(elementType);
        }
        else if (auto valueRefType = dyn_cast<mlir_ts::ValueRefType>(elementRefType))
        {
            elementType = valueRefType.getElementType();
            elementTypeConverted = tch.convertType(elementType);
        }

        auto isOptional = false;
        if (auto optType = dyn_cast<mlir_ts::OptionalType>(resultType))
        {
            isOptional = optType.getElementType() == elementType;
        }

        // an interface's `f?: T` of a @value type is read as the optional it is stored as
        // (MLIRTypeHelper::getMissingValueType); a member the object lacks has no address, and reads
        // as undefined
        auto interfaceSymbolRefOp = loadOp.getReference().getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
        auto isMissingValueMember = resultType == elementType && MLIRTypeHelper::getMissingValueElement(resultType)
            && interfaceSymbolRefOp && interfaceSymbolRefOp.getOptional().value_or(false);

        mlir::Value loadedValue;
        auto loadedValueFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
            mlir::Value loadedValue;
            if (elementType)
            {
                auto alignment = 0;
                auto isVolatile = false;
                auto isNonTemporal = false;
                auto isInvariant = false;
                auto ordering = LLVM::AtomicOrdering::not_atomic;
                StringRef syncscope = {};

                if (auto atomicAttr = loadOp->getAttrOfType<mlir::BoolAttr>(ATOMIC_ATTR_NAME))
                {
                    if (atomicAttr.getValue()) 
                    {
                        auto orderingAttr = loadOp->getAttrOfType<mlir::IntegerAttr>(ORDERING_ATTR_NAME);
                        auto syncScopeAttr = loadOp->getAttrOfType<mlir::StringAttr>(SYNCSCOPE_ATTR_NAME);
                        if (orderingAttr && syncScopeAttr)
                        {
                            ordering = (LLVM::AtomicOrdering) orderingAttr.getValue().getZExtValue();
                            if (ordering == LLVM::AtomicOrdering::release || ordering == LLVM::AtomicOrdering::acq_rel)
                            {
                                ordering = LLVM::AtomicOrdering::acquire;
                            }

                            syncscope = syncScopeAttr.getValue();
                            LLVMTypeConverterHelper ltch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));
                            alignment = ltch.getTypeAlignSizeInBits(elementTypeConverted);
                        }
                    }
                }

                if (auto volatileAttr = loadOp->getAttrOfType<mlir::BoolAttr>(VOLATILE_ATTR_NAME))
                {
                    isVolatile = volatileAttr.getValue();
                }

                if (auto nonTemporalAttr = loadOp->getAttrOfType<mlir::BoolAttr>(NONTEMPORAL_ATTR_NAME))
                {
                    isNonTemporal = nonTemporalAttr.getValue();
                }    

                if (auto invariantAttr = loadOp->getAttrOfType<mlir::BoolAttr>(INVARIANT_ATTR_NAME))
                {
                    isInvariant = invariantAttr.getValue();
                }    

                const bool isInvariantGroup = false; // TODO: Determine if this should be set based on some condition
                loadedValue = rewriter.create<LLVM::LoadOp>(loc, elementTypeConverted, transformed.getReference(), alignment, isVolatile, isNonTemporal, isInvariant, isInvariantGroup, ordering, syncscope);
                tagAccess(loadedValue, classifyReference(loadOp.getReference()), tsLlvmContext->compileOptions);
            }
            else if (auto boundRefType = dyn_cast<mlir_ts::BoundRefType>(elementRefType))
            {
                auto loadRoundRef = rewriter.create<mlir_ts::LoadBoundRefOp>(loc, resultType, loadOp.getReference());

                // a method read out of an object literal's box (`o.len`): the box's type, seen through the
                // casts to its storage, which a bound value made from it counts under rc as a class
                // object's method does (BOUND_OBJECT_TYPE_ATTR_NAME) - with no tag, `return o.len` freed
                // the box under the method. One stored into a field of its own box holds it weakly
                // (OwnedReturnConsumptionPass's weakBoundMethodsOnOwnObject).
                if (auto propertyRefOp = loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>())
                {
                    auto object = propertyRefOp.getObjectRef();
                    while (auto castOp = object.getDefiningOp<mlir_ts::CastOp>())
                    {
                        if (isa<mlir_ts::ObjectType>(object.getType()))
                        {
                            break;
                        }

                        object = castOp.getIn();
                    }

                    if (isa<mlir_ts::ObjectType>(object.getType()))
                    {
                        loadRoundRef->setAttr(BOUND_OBJECT_TYPE_ATTR_NAME, mlir::TypeAttr::get(object.getType()));
                    }
                }

                if (loadOp->hasAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME))
                {
                    loadRoundRef->setAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME, rewriter.getUnitAttr());
                }

                // copy attrs over
                if (auto atomicAttr = loadOp->getAttrOfType<mlir::BoolAttr>(ATOMIC_ATTR_NAME))
                {
                    auto orderingAttr = loadOp->getAttrOfType<mlir::IntegerAttr>(ORDERING_ATTR_NAME);
                    auto syncScopeAttr = loadOp->getAttrOfType<mlir::StringAttr>(SYNCSCOPE_ATTR_NAME);
                    loadRoundRef->setAttr(ATOMIC_ATTR_NAME, atomicAttr);
                    loadRoundRef->setAttr(ORDERING_ATTR_NAME, orderingAttr);
                    loadRoundRef->setAttr(SYNCSCOPE_ATTR_NAME, syncScopeAttr);
                }

                if (auto volatileAttr = loadOp->getAttrOfType<mlir::BoolAttr>(VOLATILE_ATTR_NAME))
                {
                    loadRoundRef->setAttr(VOLATILE_ATTR_NAME, volatileAttr);
                }    

                if (auto nonTemporalAttr = loadOp->getAttrOfType<mlir::BoolAttr>(NONTEMPORAL_ATTR_NAME))
                {
                    loadRoundRef->setAttr(NONTEMPORAL_ATTR_NAME, nonTemporalAttr);
                }    

                if (auto invariantAttr = loadOp->getAttrOfType<mlir::BoolAttr>(INVARIANT_ATTR_NAME))
                {
                    loadRoundRef->setAttr(INVARIANT_ATTR_NAME, invariantAttr);
                }    

                loadedValue = loadRoundRef;            
            }

            return loadedValue;
        };

        if (isOptional || isMissingValueMember)
        {
            auto resultTypeLlvm = tch.convertType(resultType);

            auto missingFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                mlir::Value val = rewriter.create<mlir_ts::OptionalUndefOp>(loc, resultType);
                mlir::Value valAsLLVMType = builder.create<mlir_ts::DialectCastOp>(loc, resultTypeLlvm, val);
                return valAsLLVMType;
            };

            // no address: a member the object has not, or one it fills by a getter, which is called (#3025)
            auto undefOptionalFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                auto accessorCell = InterfaceAccessorCell::of(loadOp.getReference(), rewriter, tsLlvmContext->compileOptions);
                if (!accessorCell)
                {
                    return missingFunc(builder, location);
                }

                auto getterFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                    auto getter = accessorCell->accessor(loc, rewriter, 0);
                    return InterfaceAccessorCell::call(loc, rewriter, resultTypeLlvm, ValueRange{getter, accessorCell->thisVal},
                                                       InterfaceAccessorCell::unwindBlockOf(loadOp));
                };
                return clh.conditionalExpressionLowering(loc, resultTypeLlvm, accessorCell->isCell, getterFunc, missingFunc);
            };

            auto createOptionalFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                auto dataValue = loadedValueFunc(builder, location);

                // (an owned read, as the getter's is; of a @value type that says itself that it is missing too)
                if (interfaceSymbolRefOp)
                {
                    retainOwnedInterfaceRead(loadOp, elementType, dataValue, rewriter);
                }

                if (isMissingValueMember)
                {
                    return dataValue;
                }

                // an interface's member the object has, set to `undefined` (`u.email = undefined`, `delete u.email`): the
                // object holds a plain value, so it is a null in one held by its address. It read as a value that prints
                // `undefined` and is not `=== undefined`
                if (interfaceSymbolRefOp && isa<mlir_ts::StringType, mlir_ts::ClassType, mlir_ts::ObjectType>(elementType)
                    && isa<LLVM::LLVMPointerType>(dataValue.getType()))
                {
                    auto nullValue = rewriter.create<LLVM::ZeroOp>(loc, dataValue.getType());
                    auto isGiven = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, dataValue, nullValue);
                    auto given = rewriter.create<mlir_ts::DialectCastOp>(loc, mlir_ts::BooleanType::get(rewriter.getContext()), isGiven);
                    mlir::Value val = rewriter.create<mlir_ts::OptionalValueOp>(loc, resultType, dataValue, given);
                    return builder.create<mlir_ts::DialectCastOp>(loc, resultTypeLlvm, val);
                }

                mlir::Value val = rewriter.create<mlir_ts::OptionalValueOp>(loc, resultType, dataValue);
                mlir::Value valAsLLVMType = builder.create<mlir_ts::DialectCastOp>(loc, resultTypeLlvm, val);
                return valAsLLVMType;
            };

            LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));

            auto intPtrType = llvmtch.getIntPtrType(0);

            // not null condition
            auto dataIntPtrValue = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, transformed.getReference());
            auto const0 = clh.createIConstantOf(llvmtch.getPointerBitwidth(0), 0);
            auto ptrCmpResult1 = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, dataIntPtrValue, const0);

            loadedValue =
                clh.conditionalExpressionLowering(loc, resultTypeLlvm, ptrCmpResult1, createOptionalFunc, undefOptionalFunc);
        }
        else if (auto accessorCell = elementType ? InterfaceAccessorCell::of(loadOp.getReference(), rewriter, tsLlvmContext->compileOptions)
                                                 : std::nullopt)
        {
            // the field filled by a getter: call it
            auto getterCallFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                auto getter = accessorCell->accessor(loc, rewriter, 0);
                return InterfaceAccessorCell::call(loc, rewriter, elementTypeConverted, ValueRange{getter, accessorCell->thisVal},
                                                   InterfaceAccessorCell::unwindBlockOf(loadOp));
            };

            // an owned read (InterfaceFieldAccess): the getter's result is retained, so what the slot holds is too
            auto slotLoadFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                auto value = loadedValueFunc(builder, location);
                retainOwnedInterfaceRead(loadOp, elementType, value, rewriter);
                return value;
            };

            loadedValue = clh.conditionalExpressionLowering(loc, elementTypeConverted, accessorCell->isCell, getterCallFunc,
                                                            slotLoadFunc);
        }
        else
        {
            loadedValue = loadedValueFunc(rewriter, loc);
            if (interfaceSymbolRefOp)
            {
                retainOwnedInterfaceRead(loadOp, elementType, loadedValue, rewriter);
            }
        }

        if (!loadedValue)
        {
            // LoadOp's `reference` operand is TableGen-constrained to
            // TypeScript_RefOrBoundRefOrValueRef (RefType|BoundRefType|ValueRefType),
            // enforced by the verifier - every case is handled above.
            loadOp->emitError() << TSLANG_CODE(20083) << "unsupported reference type in load";
            return failure();
        }

        rewriter.replaceOp(loadOp, ValueRange{loadedValue});

        //LLVM_DEBUG(llvm::dbgs() << "\n!! LoadOp Ref value: \n" << transformed.getReference() << "\n";);
        //LLVM_DEBUG(llvm::dbgs() << "\n!! LoadOp DUMP: \n" << *loadOp->getParentOp() << "\n";);

        return success();
    }

  private:
    // A read through an interface's field that MLIRGen marked owned under rc: what a plain slot holds is retained,
    // as the getter of a field filled by accessors retains its result
    void retainOwnedInterfaceRead(mlir_ts::LoadOp loadOp, mlir::Type elementType, mlir::Value value,
                                  ConversionPatternRewriter &rewriter) const
    {
        if (!tsLlvmContext->compileOptions.isRefCounted() || !loadOp->hasAttr(OWNED_RESULT_ATTR_NAME))
        {
            return;
        }

        OwnershipRoutineLogic orl(loadOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        orl.emitRetainValue(elementType, value);
    }
};

struct StoreOpLowering : public TsLlvmPattern<mlir_ts::StoreOp>
{
    using TsLlvmPattern<mlir_ts::StoreOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::StoreOp storeOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        // a `never` value (`let v = null!`) holds nothing, and there is nothing to store
        if (isa<mlir_ts::NeverType>(storeOp.getValue().getType()))
        {
            rewriter.eraseOp(storeOp);
            return success();
        }

        if (auto boundRefType = dyn_cast<mlir_ts::BoundRefType>(storeOp.getReference().getType()))
        {
            auto storeBoundRefOp = rewriter.create<mlir_ts::StoreBoundRefOp>(storeOp->getLoc(), storeOp.getValue(), storeOp.getReference());

            // copy attrs over
            if (auto atomicAttr = storeOp->getAttrOfType<mlir::BoolAttr>(ATOMIC_ATTR_NAME))
            {
                auto orderingAttr = storeOp->getAttrOfType<mlir::IntegerAttr>(ORDERING_ATTR_NAME);
                auto syncScopeAttr = storeOp->getAttrOfType<mlir::StringAttr>(SYNCSCOPE_ATTR_NAME);
                storeBoundRefOp->setAttr(ATOMIC_ATTR_NAME, atomicAttr);
                storeBoundRefOp->setAttr(ORDERING_ATTR_NAME, orderingAttr);
                storeBoundRefOp->setAttr(SYNCSCOPE_ATTR_NAME, syncScopeAttr);
            }

            if (auto volatileAttr = storeOp->getAttrOfType<mlir::BoolAttr>(VOLATILE_ATTR_NAME))
            {
                storeBoundRefOp->setAttr(VOLATILE_ATTR_NAME, volatileAttr);
            }    

            if (auto nonTemporalAttr = storeOp->getAttrOfType<mlir::BoolAttr>(NONTEMPORAL_ATTR_NAME))
            {
                storeBoundRefOp->setAttr(NONTEMPORAL_ATTR_NAME, nonTemporalAttr);
            }    

            // if (auto invariantAttr = storeOp->getAttrOfType<mlir::BoolAttr>(INVARIANT_ATTR_NAME))
            // {
            //     storeBoundRefOp->setAttr(INVARIANT_ATTR_NAME, invariantAttr);
            // }   

            rewriter.eraseOp(storeOp);
            return success();
        }

        // atomic attributes
        auto alignment = 0;
        auto isVolatile = false;
        auto isNonTemporal = false;
        auto ordering = LLVM::AtomicOrdering::not_atomic;
        StringRef syncscope = {};

        if (auto atomicAttr = storeOp->getAttrOfType<mlir::BoolAttr>(ATOMIC_ATTR_NAME))
        {
            if (atomicAttr.getValue()) 
            {
                auto orderingAttr = storeOp->getAttrOfType<mlir::IntegerAttr>(ORDERING_ATTR_NAME);
                auto syncScopeAttr = storeOp->getAttrOfType<mlir::StringAttr>(SYNCSCOPE_ATTR_NAME);
                if (orderingAttr && syncScopeAttr)
                {
                    ordering = (LLVM::AtomicOrdering) orderingAttr.getValue().getZExtValue();
                    if (ordering == LLVM::AtomicOrdering::acquire || ordering == LLVM::AtomicOrdering::acq_rel)
                    {
                        ordering = LLVM::AtomicOrdering::release;
                    }

                    syncscope = syncScopeAttr.getValue();
                    LLVMTypeConverterHelper ltch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));
                    alignment = ltch.getTypeAlignSizeInBits(transformed.getValue().getType());
                }
            }
        }

        if (auto volatileAttr = storeOp->getAttrOfType<mlir::BoolAttr>(VOLATILE_ATTR_NAME))
        {
            isVolatile = volatileAttr.getValue();
        }        

        if (auto nonTemporalAttr = storeOp->getAttrOfType<mlir::BoolAttr>(NONTEMPORAL_ATTR_NAME))
        {
            isNonTemporal = nonTemporalAttr.getValue();
        }    

        // if (auto invariantAttr = storeOp->getAttrOfType<mlir::BoolAttr>(INVARIANT_ATTR_NAME))
        // {
        //     isInvariant = invariantAttr.getValue();
        // }           

        // an immortal global's initializer (own spec 25): the block it is given is marked, so every
        // release of a read of the global skips it
        if (tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn && storeOp->hasAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME))
        {
            OwnershipRoutineLogic orl(storeOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            // an array's header may be a constant one in read-only data, immortal already (TSLANG 61)
            if (mlir::isa<mlir_ts::ArrayType>(storeOp.getValue().getType()))
            {
                orl.emitMarkImmortalIfMortal(transformed.getValue());
            }
            else
            {
                orl.emitMarkImmortal(transformed.getValue());
            }
        }

        const bool isInvariantGroup = false; // TODO: Determine if this should be set based on some condition

        // the field filled by a setter: call it; a class with a getter only has nothing to write
        if (auto accessorCell = InterfaceAccessorCell::of(storeOp.getReference(), rewriter, tsLlvmContext->compileOptions))
        {
            TypeHelper th(rewriter);
            CodeLogicHelper clh(storeOp, rewriter);
            auto loc = storeOp.getLoc();
            // (an optional field's setter takes an optional: `undefined` where that is what is stored)
            auto setterValue = [&]() -> mlir::Value {
                auto writeAttr = storeOp.getReference().getDefiningOp()->getAttrOfType<mlir::BoolAttr>(INTERFACE_OPTIONAL_WRITE_ATTR);
                auto valueType = storeOp.getValue().getType();
                if (!writeAttr || isa<mlir_ts::OptionalType>(valueType) || MLIRTypeHelper::getMissingValueElement(valueType))
                {
                    return transformed.getValue();
                }

                auto optionalType = mlir_ts::OptionalType::get(valueType);
                auto given = rewriter.create<mlir_ts::ConstantOp>(loc, mlir_ts::BooleanType::get(rewriter.getContext()), writeAttr);
                mlir::Value optional = rewriter.create<mlir_ts::OptionalValueOp>(loc, optionalType, transformed.getValue(), given);
                TypeConverterHelper tch(getTypeConverter());
                return rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(optionalType), optional);
            };
            clh.conditionalBlocksLowering(
                accessorCell->isCell,
                [&](OpBuilder &builder, Location location) -> ValueRange {
                    auto setter = accessorCell->accessor(loc, rewriter, 1);
                    auto hasSetter = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, setter,
                                                                   rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType()));
                    clh.conditionalBlocksLowering(
                        hasSetter,
                        [&](OpBuilder &builder, Location location) -> ValueRange {
                            InterfaceAccessorCell::call(loc, rewriter, th.getVoidType(),
                                                        ValueRange{setter, accessorCell->thisVal, setterValue()},
                                                        InterfaceAccessorCell::unwindBlockOf(storeOp));
                            return ValueRange{};
                        },
                        [&](OpBuilder &builder, Location location) -> ValueRange { return ValueRange{}; });

                    // the value stored is owned by the slot it would have gone to; the setter keeps its own
                    if (tsLlvmContext->compileOptions.tracksOwnership())
                    {
                        OwnershipRoutineLogic orl(storeOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
                        orl.emitReleaseValue(storeOp.getValue().getType(), transformed.getValue());
                    }

                    return ValueRange{};
                },
                [&](OpBuilder &builder, Location location) -> ValueRange {
                    auto store = rewriter.create<LLVM::StoreOp>(loc, transformed.getValue(), transformed.getReference(), alignment,
                                                                isVolatile, isNonTemporal, isInvariantGroup, ordering, syncscope);
                    tagAccess(store, classifyReference(storeOp.getReference()), tsLlvmContext->compileOptions);
                    return ValueRange{};
                });
            rewriter.eraseOp(storeOp);
            return success();
        }

        auto aliasClass = classifyReference(storeOp.getReference());
        auto store = rewriter.replaceOpWithNewOp<LLVM::StoreOp>(storeOp, transformed.getValue(), transformed.getReference(), alignment, isVolatile, isNonTemporal, isInvariantGroup, ordering, syncscope);
        tagAccess(store, aliasClass, tsLlvmContext->compileOptions);
#ifdef DBG_INFO_ADD_VALUE_OP        
        if (tsLlvmContext->compileOptions.generateDebugInfo)
        {
            if (auto varInfo = dyn_cast<mlir::FusedLocWith<LLVM::DILocalVariableAttr>>(transformed.getReference().getDefiningOp()->getLoc()))
            {
                rewriter.create<LLVM::DbgValueOp>(storeOp->getLoc(), transformed.getValue(), varInfo.getMetadata());
            }
        }
#endif        

        return success();
    }
};

// Both values are read before either place is written, so a place swapped with itself keeps its
// value. The loads and stores are the dialect's own, lowered as any other.
struct SwapOpLowering : public TsLlvmPattern<mlir_ts::SwapOp>
{
    using TsLlvmPattern<mlir_ts::SwapOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SwapOp swapOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = swapOp->getLoc();
        auto valueType = cast<mlir_ts::RefType>(swapOp.getFirst().getType()).getElementType();
        auto first = rewriter.create<mlir_ts::LoadOp>(loc, valueType, swapOp.getFirst());
        auto second = rewriter.create<mlir_ts::LoadOp>(loc, valueType, swapOp.getSecond());
        rewriter.create<mlir_ts::StoreOp>(loc, second, swapOp.getFirst());
        rewriter.create<mlir_ts::StoreOp>(loc, first, swapOp.getSecond());
        rewriter.eraseOp(swapOp);
        return success();
    }
};

struct ElementRefOpLowering : public TsLlvmPattern<mlir_ts::ElementRefOp>
{
    using TsLlvmPattern<mlir_ts::ElementRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ElementRefOp elementOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(elementOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto elementType = MLIRHelper::getElementTypeOrSelf(elementOp.getArray().getType());

        // `s[i]` of an i outside the string, or below zero, reads the NUL at its end: what was behind it was read, and
        // was a character of something else, or a fault (#2699)
        auto index = transformed.getIndex();
        if (elementOp->hasAttr(STRING_READ_ATTR_NAME))
        {
            auto loc = elementOp->getLoc();
            mlir::Value length = ch.getStringLength(loc, transformed.getArray());
            auto indexWidth = cast<mlir::IntegerType>(index.getType()).getWidth();
            auto lengthWidth = cast<mlir::IntegerType>(length.getType()).getWidth();
            if (indexWidth < lengthWidth)
            {
                length = rewriter.create<LLVM::TruncOp>(loc, index.getType(), length);
            }
            else if (indexWidth > lengthWidth)
            {
                length = rewriter.create<LLVM::ZExtOp>(loc, index.getType(), length);
            }

            auto inside = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ult, index, length);
            index = rewriter.create<LLVM::SelectOp>(loc, inside, index, length);
        }

        auto addr = ch.GetAddressOfArrayElement(elementType, elementOp.getArray().getType(),
                                                transformed.getArray(), index,
                                                elementOp->hasAttr(ARRAY_HEADER_NONNULL_ATTR_NAME));
        rewriter.replaceOp(elementOp, addr);
        return success();
    }
};

struct PointerOffsetRefOpLowering : public TsLlvmPattern<mlir_ts::PointerOffsetRefOp>
{
    using TsLlvmPattern<mlir_ts::PointerOffsetRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::PointerOffsetRefOp elementOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(elementOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto addr = ch.GetAddressOfPointerOffset(elementOp.getResult().getType().getElementType(), 
            transformed.getRef(), transformed.getIndex());
        rewriter.replaceOp(elementOp, addr);
        return success();
    }
};

struct ExtractPropertyOpLowering : public TsLlvmPattern<mlir_ts::ExtractPropertyOp>
{
    using TsLlvmPattern<mlir_ts::ExtractPropertyOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ExtractPropertyOp extractPropertyOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeConverterHelper tch(getTypeConverter());
        rewriter.replaceOpWithNewOp<LLVM::ExtractValueOp>(extractPropertyOp,
                                                          tch.convertType(extractPropertyOp.getType()),
                                                          transformed.getObject(), extractPropertyOp.getPosition());
        return success();
    }
};

struct InsertPropertyOpLowering : public TsLlvmPattern<mlir_ts::InsertPropertyOp>
{
    using TsLlvmPattern<mlir_ts::InsertPropertyOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::InsertPropertyOp insertPropertyOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeConverterHelper tch(getTypeConverter());
        auto loc = insertPropertyOp->getLoc();

        rewriter.replaceOpWithNewOp<LLVM::InsertValueOp>(
            insertPropertyOp, tch.convertType(insertPropertyOp.getObject().getType()), transformed.getObject(),
            transformed.getValue(), insertPropertyOp.getPosition());

        return success();
    }
};

struct PropertyRefOpLowering : public TsLlvmPattern<mlir_ts::PropertyRefOp>
{
    using TsLlvmPattern<mlir_ts::PropertyRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::PropertyRefOp propertyRefOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        assert(propertyRefOp.getPosition() != -1);

        LLVMCodeHelper ch(propertyRefOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto addr =
            ch.GetAddressOfStructElement(propertyRefOp.getObjectRef().getType(), transformed.getObjectRef(), propertyRefOp.getPosition());

        if (auto boundRefType = dyn_cast<mlir_ts::BoundRefType>(propertyRefOp.getType()))
        {
            auto boundRef = rewriter.create<mlir_ts::CreateBoundRefOp>(propertyRefOp->getLoc(), boundRefType,
                                                                       propertyRefOp.getObjectRef(), addr);
            addr = boundRef;
        }

        rewriter.replaceOp(propertyRefOp, addr);

        return success();
    }
};

// The file, line and column `loc` names, without the scope (a function's subprogram) or call site
// around it; null when it names none (an unknown location)
static mlir::FileLineColLoc fileLocationOf(mlir::Location loc)
{
    if (auto fileLoc = mlir::dyn_cast<mlir::FileLineColLoc>(loc))
    {
        return fileLoc;
    }

    if (auto nameLoc = mlir::dyn_cast<mlir::NameLoc>(loc))
    {
        return fileLocationOf(nameLoc.getChildLoc());
    }

    if (auto callSiteLoc = mlir::dyn_cast<mlir::CallSiteLoc>(loc))
    {
        return fileLocationOf(callSiteLoc.getCaller());
    }

    if (auto fusedLoc = mlir::dyn_cast<mlir::FusedLoc>(loc))
    {
        for (auto inner : fusedLoc.getLocations())
        {
            if (auto fileLoc = fileLocationOf(inner))
            {
                return fileLoc;
            }
        }
    }

    return mlir::FileLineColLoc();
}

struct GlobalOpLowering : public TsLlvmPattern<mlir_ts::GlobalOp>
{
    using TsLlvmPattern<mlir_ts::GlobalOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::GlobalOp globalOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = globalOp->getLoc();

        LLVMCodeHelper lch(globalOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto createAsGlobalConstructor = false;
        // TODO: we need to write correct attributes to Ops and detect which ops should be in GlobalConstructor
        auto visitorAllOps = [&](Operation *op) {
            if (isa<mlir_ts::NewOp>(op) || isa<mlir_ts::NewInterfaceOp>(op) || isa<mlir_ts::NewArrayOp>(op) ||
                isa<mlir_ts::SymbolCallInternalOp>(op) || isa<mlir_ts::CallInternalOp>(op) ||
                isa<mlir_ts::CallHybridInternalOp>(op) || isa<mlir_ts::VariableOp>(op) || isa<mlir_ts::AllocaOp>(op) ||
                isa<mlir_ts::CreateArrayOp>(op) || isa<mlir_ts::NewEmptyArrayOp>(op) || isa<mlir_ts::CreateTupleOp>(op) ||
                isa<mlir_ts::LoadOp>(op) || isa<mlir_ts::StoreOp>(op) ||
                isa<mlir_ts::LoadLibraryPermanentlyOp>(op) || isa<mlir_ts::SearchForAddressOfSymbolOp>(op) ||
                isa<mlir_ts::ArrayPushOp>(op) || isa<mlir_ts::ArrayUnshiftOp>(op) || isa<mlir_ts::ArraySpliceOp>(op) ||
                isa<mlir_ts::ArrayPopOp>(op) || isa<mlir_ts::ArrayShiftOp>(op) || isa<mlir_ts::DeleteOp>(op) ||
                isa<mlir_ts::SetLengthOfOp>(op) || isa<mlir_ts::StringResizeOp>(op) ||
                isa<mlir_ts::StringConcatOp>(op) || isa<mlir_ts::CharToStringOp>(op) ||
                // a tagged union's value goes in and out through memory (an alloca and a copy),
                // which a global's initializer cannot hold
                isa<mlir_ts::CreateUnionInstanceOp>(op) || isa<mlir_ts::GetValueFromUnionOp>(op))
            {
                createAsGlobalConstructor = true;
            }
            else if (auto binaryOp = dyn_cast<mlir_ts::ArithmeticBinaryOp>(op);
                     binaryOp && isa<mlir_ts::StringType>(binaryOp.getResult().getType()))
            {
                // `"text" + 4` is a string concatenation, which allocates, even when every operand
                // is a constant (#469)
                createAsGlobalConstructor = true;
            }
            else if (auto castOp = dyn_cast<mlir_ts::CastOp>(op))
            {
                auto castType = castOp.getRes().getType();
                auto inType = castOp.getIn().getType();
                if (auto literalType = dyn_cast<mlir_ts::LiteralType>(inType))
                {
                    inType = literalType.getElementType();
                }

                if (isa<mlir_ts::ArrayType>(castType) || isa<mlir_ts::TupleType>(MLIRTypeHelper::stripValueType(castType)))
                {
                   createAsGlobalConstructor = true;
                }
                else if (isa<mlir_ts::StringType>(castType) && !isa<mlir_ts::StringType>(inType))
                {
                    // a number or a boolean made into a string allocates it (#469)
                    createAsGlobalConstructor = true;
                }
                else if (isa<mlir_ts::AnyType>(castType) || isa<mlir_ts::UnknownType>(castType) ||
                         isa<mlir_ts::AnyType>(inType) || isa<mlir_ts::UnknownType>(inType))
                {
                    // a value given as `any` is boxed (allocated), and one read from it is unboxed
                    // with a type check: `let r: any = 5;` at module level was refused by LLVM's
                    // verifier ("ops with side effects not allowed in global initializers")
                    createAsGlobalConstructor = true;
                }
                else
                {
                    // see CreateUnionInstanceOp above: a cast to or from a tagged union lowers to
                    // one of those ops
                    MLIRTypeHelper mth(rewriter.getContext(), tsLlvmContext->compileOptions);
                    for (auto type : {castType, castOp.getIn().getType()})
                    {
                        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
                        {
                            if (mth.isUnionTypeNeedsTag(castOp->getLoc(), unionType))
                            {
                                createAsGlobalConstructor = true;
                            }
                        }
                    }
                }
            }

            // TODO: error in try-catch
            // if it has memory side effect - can't be in global init.
            // auto iface = dyn_cast<MemoryEffectOpInterface>(op);
            // if (!iface || !iface.hasNoEffect())
            // {
            //     createAsGlobalConstructor = true;
            // }
        };

        globalOp.getInitializerRegion().walk(visitorAllOps);

        // a branch in the initializer (a conditional, an optional widened into a union) has left
        // it more than one block, which only a function can hold (#462)
        if (!globalOp.getInitializerRegion().empty() && !globalOp.getInitializerRegion().hasOneBlock())
        {
            createAsGlobalConstructor = true;
        }

        // an immortal global (own spec 25) whose region gives it its value gets it from a store,
        // which marks the block. A class static's region yields only the default: the store in the
        // static constructor gives it its value, and a constructor here would run after that one.
        if (globalOp->hasAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME) && globalOp.getInitializerBlock() &&
            !own_facts::regionYieldsDefault(globalOp))
        {
            createAsGlobalConstructor = true;
        }

        auto linkage = globalOp.getLinkage();
        // a `never` global (`let v = null!` at the top of a script, TypeScript's `never`) holds nothing: a byte, as a
        // `never` field is, given no value - LLVM has no global of `void`
        auto globalLlvmType = getTypeConverter()->convertType(globalOp.getType());
        if (isa<mlir_ts::NeverType>(globalOp.getType()))
        {
            globalLlvmType = rewriter.getI8Type();
            createAsGlobalConstructor = false;
            if (!globalOp.getInitializerRegion().empty())
            {
                rewriter.eraseBlock(&globalOp.getInitializerRegion().front());
            }
        }

        LLVM::GlobalOp llvmGlobalOp;
        if (createAsGlobalConstructor)
        {
            // we can't have constant here as we need to initialize it in global construct
            llvmGlobalOp = lch.createUndefGlobalVarIfNew(
                globalOp.getSymName(), globalLlvmType,
                globalOp.getValueAttr(), false /*globalOp.getConstant()*/, linkage);

            auto name = globalOp.getSymName().str();
            name.append("__cctor");
            // this synthesized per-global constructor function is compiler-internal glue, not
            // user source - it must NOT be created with `loc` (the GlobalOp's own location):
            // globalOp can be a lazily-triggered vtable/global whose location is wherever the
            // triggering expression happened to be (e.g. a cast expression deep inside an
            // unrelated function's body), and giving the new FuncOp that same "live" source
            // location causes the debug-info pass to attach that enclosing function's
            // DISubprogram to __cctor too - LLVM's verifier then rejects the module
            // ("DISubprogram attached to more than one function") since a DISubprogram must
            // identify exactly one function. Same "no debug info for this synthetic function"
            // precedent as setDISubProgramTypesToFormOp's bodiless-declaration handling above.
            auto initFuncOp = lch.createFunctionFromRegion(mlir::UnknownLoc::get(rewriter.getContext()), name,
                                                           globalOp.getInitializerRegion(), globalOp.getSymName());

            // ...but with --di DIScopeForLLVMFuncOp still gives it a subprogram, and a call in it to a
            // function with a body (an inlinable one) then had no location: the LLVM dialect's
            // verifier rejected the module (a class extending a -shared import, whose vtable is filled
            // at run time). One plain place in the file for all of it - no other function's scope, so
            // the subprogram the pass makes is its own.
            if (tsLlvmContext->compileOptions.generateDebugInfo)
            {
                auto fileLoc = fileLocationOf(globalOp.getLoc());
                if (!fileLoc)
                {
                    fileLoc = fileLocationOf(globalOp->getParentOfType<ModuleOp>().getLoc());
                }

                if (fileLoc)
                {
                    initFuncOp->walk([&](mlir::Operation *nested) {
                        nested->setLoc(fileLoc);
                        for (auto &region : nested->getRegions())
                        {
                            for (auto &block : region)
                            {
                                for (auto arg : block.getArguments())
                                {
                                    arg.setLoc(fileLoc);
                                }
                            }
                        }
                    });
                }
            }

            // an immortal global (own spec 25): its one store, here, marks the block it is given
            if (globalOp->hasAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME))
            {
                initFuncOp.walk([&](mlir_ts::StoreOp storeOp) {
                    auto addressOfOp = storeOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>();
                    if (addressOfOp && addressOfOp.getGlobalName() == globalOp.getSymName())
                    {
                        storeOp->setAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME, rewriter.getUnitAttr());
                    }
                });
            }

            {
                OpBuilder::InsertionGuard insertGuard(rewriter);
                
                auto parentModule = globalOp->getParentOfType<ModuleOp>();
                rewriter.setInsertionPointToStart(parentModule.getBody());

                lch.seekLastOp<mlir_ts::GlobalConstructorOp>(parentModule.getBody());

                // at the place MLIRGen gave it among the module's constructors, in the order of the source, so a class's
                // static constructor after it reads its value (TSLANG 191)
                auto reserved = globalOp->getAttrOfType<mlir::IntegerAttr>(GLOBAL_CONSTRUCTOR_PRIORITY_ATTR_NAME);
                rewriter.create<mlir_ts::GlobalConstructorOp>(loc,
                    FlatSymbolRefAttr::get(rewriter.getContext(), StringRef(name)),
                    rewriter.getIndexAttr(reserved ? reserved.getInt() : tsLlvmContext->nextGlobalConstructorPriority++));
            }
        }
        else
        {
            llvmGlobalOp = lch.createGlobalVarIfNew(globalOp.getSymName(), globalLlvmType,
                                     globalOp.getValueAttr(), globalOp.getConstant(), globalOp.getInitializerRegion(),
                                     linkage);
        }

        // copy attributes over
        if (llvmGlobalOp)
        {
            auto attrs = globalOp->getAttrs();

            for (auto &attr : attrs)
            {
                if (attr.getName() == "export")
                {
                    llvmGlobalOp.setSection("export");
                    llvmGlobalOp.setPublic();
                }

                if (attr.getName() == "import")
                {
                    llvmGlobalOp.setSection("import");
                }

                if (attr.getName() == DLL_EXPORT)
                {
                    llvmGlobalOp.setSection(DLL_EXPORT);
                }

                if (attr.getName() == DLL_IMPORT)
                {
                    llvmGlobalOp.setSection(DLL_IMPORT);
                }
            }

            if (globalOp.getLinkage() == LLVM::Linkage::LinkonceODR || globalOp.getComdat().has_value())
            {
                auto comdat = globalOp.getComdat().has_value() 
                    ? static_cast<mlir::LLVM::comdat::Comdat>(globalOp.getComdat().value()) 
                    : mlir::LLVM::comdat::Comdat::Any;
                addComdat(llvmGlobalOp, rewriter, tsLlvmContext->compileOptions, comdat);
            }

            if (tsLlvmContext->compileOptions.generateDebugInfo)
            {
                LocationHelper lh(rewriter.getContext());
                if (auto globalVarAttrFusedLoc = dyn_cast<mlir::FusedLocWith<LLVM::DIGlobalVariableAttr>>(loc))
                {
                    auto varInfo = globalVarAttrFusedLoc.getMetadata();
                    LLVM::DIExpressionAttr exprAttr;
                    llvmGlobalOp.setDbgExprsAttr(ArrayAttr::get(rewriter.getContext(), {LLVM::DIGlobalVariableExpressionAttr::get(rewriter.getContext(), varInfo, exprAttr)}));
                }
            }
        }

        rewriter.eraseOp(globalOp);
        return success();
    }

    static void addComdat(mlir::LLVM::GlobalOp &global,
                        mlir::ConversionPatternRewriter &rewriter, CompileOptions &compileOptions,
                        mlir::LLVM::comdat::Comdat comdat = mlir::LLVM::comdat::Comdat::Any) {
        // TODO: add check if name already added
        global.setComdatAttr(addComdatSelector(global->getParentOfType<mlir::ModuleOp>(), global.getSymName(), comdat,
                                               rewriter, compileOptions));
    }
};

struct GlobalResultOpLowering : public TsLlvmPattern<mlir_ts::GlobalResultOp>
{
    using TsLlvmPattern<mlir_ts::GlobalResultOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::GlobalResultOp globalResultOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        rewriter.replaceOpWithNewOp<mlir::func::ReturnOp>(globalResultOp, transformed.getResults());
        return success();
    }
};

struct AddressOfOpLowering : public TsLlvmPattern<mlir_ts::AddressOfOp>
{
    using TsLlvmPattern<mlir_ts::AddressOfOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AddressOfOp addressOfOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        LLVMCodeHelper lch(addressOfOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto actualType = addressOfOp.getType();
        if (isa<mlir_ts::OpaqueType>(actualType))
        {
            // load type from symbol
            auto module = addressOfOp->getParentOfType<mlir::ModuleOp>();
            assert(module);
            auto globalOp = lch.lookupGlobal(module, addressOfOp.getGlobalName());
            if (globalOp)
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! found symbol: " << globalOp << "\n";);
                actualType = mlir_ts::RefType::get(globalOp.getType());
            }
            // a global defined after the one whose initializer is lowered here is not converted yet (`var before =
            // new C()` above `class C` reads the class's vtable): its type is its ts.Global's
            else if (auto tsGlobalOp = module.lookupSymbol<mlir_ts::GlobalOp>(addressOfOp.getGlobalName()))
            {
                actualType = mlir_ts::RefType::get(tsGlobalOp.getType());
            }
            else
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! NOT found symbol: " << addressOfOp.getGlobalName() << "\n";);
                return mlir::failure();
            }

            auto value = lch.getAddressOfGlobalVar(addressOfOp.getGlobalName(), tch.convertType(actualType),
                                                   addressOfOp.getOffset() ? addressOfOp.getOffset().value() : 0);

            mlir::Value castedValue =
                rewriter.create<LLVM::BitcastOp>(addressOfOp->getLoc(), tch.convertType(addressOfOp.getType()), value);

            rewriter.replaceOp(addressOfOp, castedValue);
        }
        else
        {
            auto value = lch.getAddressOfGlobalVar(addressOfOp.getGlobalName(), tch.convertType(actualType),
                                                   addressOfOp.getOffset() ? addressOfOp.getOffset().value() : 0);
            rewriter.replaceOp(addressOfOp, value);
        }
        return success();
    }
};

struct DefaultOpLowering : public TsLlvmPattern<mlir_ts::DefaultOp>
{
    using TsLlvmPattern<mlir_ts::DefaultOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::DefaultOp defaultOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = defaultOp->getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        DefaultLogic dl(defaultOp, rewriter, tch, loc, tsLlvmContext->compileOptions);

        auto valueType = defaultOp.getRes().getType();
        auto llvmValueType = tch.convertType(valueType);

        mlir::Value defaultValue = dl.getDefaultValueForOrUndef(llvmValueType);

        rewriter.replaceOp(defaultOp, {defaultValue});

        return success();
    }
};

struct ValueOptionalOpLowering : public TsLlvmPattern<mlir_ts::OptionalValueOp>
{
    using TsLlvmPattern<mlir_ts::OptionalValueOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::OptionalValueOp createOptionalOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        auto loc = createOptionalOp->getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(createOptionalOp, rewriter);

        auto boxedType = cast<mlir_ts::OptionalType>(createOptionalOp.getRes().getType()).getElementType();
        auto llvmBoxedType = tch.convertType(boxedType);
        auto llvmOptType = tch.convertType(createOptionalOp.getRes().getType());

        auto valueOrigType = createOptionalOp.getIn().getType();

        LLVM_DEBUG(llvm::dbgs() << "\n!! CreateOptional : " << createOptionalOp.getIn() << "\n";);

        auto value = transformed.getIn();
        auto valueLLVMType = value.getType();

        auto structValue = rewriter.create<LLVM::UndefOp>(loc, llvmOptType);

        // TODO: it should be tested by OP that value is equal to value in optional type
        if (valueLLVMType != llvmBoxedType)
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! CreateOptional value types : " << valueLLVMType
                                    << " optional type: " << llvmBoxedType << "\n";);

            // cast value to box
            CastLogicHelper castLogic(createOptionalOp, rewriter, tch, tsLlvmContext->compileOptions);
            value = castLogic.cast(value, valueOrigType, valueLLVMType, boxedType, llvmBoxedType);
            if (!value)
            {
                return failure();
            }

            value = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmBoxedType, value);
        }

        auto structValue2 = rewriter.create<LLVM::InsertValueOp>(loc, llvmOptType, structValue, value,
                                                                 MLIRHelper::getStructIndex(rewriter, OPTIONAL_VALUE_INDEX));

        auto hasValue = transformed.getHasValue() ? transformed.getHasValue() : (mlir::Value)clh.createI1ConstantOf(true);
        rewriter.replaceOpWithNewOp<LLVM::InsertValueOp>(createOptionalOp, llvmOptType, structValue2, hasValue,
                                                         MLIRHelper::getStructIndex(rewriter, OPTIONAL_HASVALUE_INDEX));

        return success();
    }
};

struct UndefOptionalOpLowering : public TsLlvmPattern<mlir_ts::OptionalUndefOp>
{
    using TsLlvmPattern<mlir_ts::OptionalUndefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::OptionalUndefOp undefOptionalOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        auto loc = undefOptionalOp->getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(undefOptionalOp, rewriter);
        DefaultLogic dl(undefOptionalOp, rewriter, tch, loc, tsLlvmContext->compileOptions);

        auto boxedType = cast<mlir_ts::OptionalType>(undefOptionalOp.getRes().getType()).getElementType();
        auto llvmBoxedType = tch.convertType(boxedType);
        auto llvmOptType = tch.convertType(undefOptionalOp.getRes().getType());

        mlir::Value structValue = rewriter.create<LLVM::UndefOp>(loc, llvmOptType);
        auto structValue2 = structValue;

        // default value
        mlir::Value defaultValue = dl.getDefaultValueForOrUndef(llvmBoxedType);
        if (defaultValue)
        {
            structValue2 = rewriter.create<LLVM::InsertValueOp>(loc, llvmOptType, structValue, defaultValue,
                                                                MLIRHelper::getStructIndex(rewriter, OPTIONAL_VALUE_INDEX));
        }

        auto falseValue = clh.createI1ConstantOf(false);
        rewriter.replaceOpWithNewOp<LLVM::InsertValueOp>(undefOptionalOp, llvmOptType, structValue2, falseValue,
                                                         MLIRHelper::getStructIndex(rewriter, OPTIONAL_HASVALUE_INDEX));

        return success();
    }
};

struct HasValueOpLowering : public TsLlvmPattern<mlir_ts::HasValueOp>
{
    using TsLlvmPattern<mlir_ts::HasValueOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::HasValueOp hasValueOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        auto loc = hasValueOp->getLoc();

        TypeHelper th(rewriter);

        rewriter.replaceOpWithNewOp<LLVM::ExtractValueOp>(hasValueOp, th.getLLVMBoolType(), transformed.getIn(),
                                                          MLIRHelper::getStructIndex(rewriter, OPTIONAL_HASVALUE_INDEX));

        return success();
    }
};

struct ValueOpLowering : public TsLlvmPattern<mlir_ts::ValueOp>
{
    using TsLlvmPattern<mlir_ts::ValueOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ValueOp valueOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = valueOp->getLoc();

        TypeConverterHelper tch(getTypeConverter());

        auto valueType = valueOp.getRes().getType();
        auto llvmValueType = tch.convertType(valueType);

        rewriter.replaceOpWithNewOp<LLVM::ExtractValueOp>(valueOp, llvmValueType, transformed.getIn(),
                                                          MLIRHelper::getStructIndex(rewriter, OPTIONAL_VALUE_INDEX));

        return success();
    }
};

struct ValueOrDefaultOpLowering : public TsLlvmPattern<mlir_ts::ValueOrDefaultOp>
{
    using TsLlvmPattern<mlir_ts::ValueOrDefaultOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ValueOrDefaultOp valueOrDefaultOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = valueOrDefaultOp->getLoc();

        if (!valueOrDefaultOp->hasAttr(EXPLICIT_CAST_ATTR_NAME))
        {
            valueOrDefaultOp->emitWarning() << TSLANG_CODE(20084) << "casting from optional (undefined) value";
        }

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        DefaultLogic dl(valueOrDefaultOp, rewriter, tch, loc, tsLlvmContext->compileOptions);

        auto valueType = valueOrDefaultOp.getRes().getType();
        auto llvmValueType = tch.convertType(valueType);

        auto hasValue = rewriter.create<LLVM::ExtractValueOp>(loc, th.getLLVMBoolType(), transformed.getIn(),
                                                          MLIRHelper::getStructIndex(rewriter, OPTIONAL_HASVALUE_INDEX));
        auto value = rewriter.create<LLVM::ExtractValueOp>(loc, llvmValueType, transformed.getIn(),
                                                          MLIRHelper::getStructIndex(rewriter, OPTIONAL_VALUE_INDEX));

        mlir::Value defaultValue = dl.getDefaultValueForOrUndef(llvmValueType);

        rewriter.replaceOpWithNewOp<LLVM::SelectOp>(valueOrDefaultOp, hasValue, value, defaultValue);

        return success();
    }
};

struct LoadSaveValueLowering : public TsLlvmPattern<mlir_ts::LoadSaveOp>
{
    using TsLlvmPattern<mlir_ts::LoadSaveOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::LoadSaveOp loadSaveOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = loadSaveOp->getLoc();

        auto value = rewriter.create<LLVM::LoadOp>(loc, transformed.getSrc().getType(), transformed.getSrc());
        rewriter.create<LLVM::StoreOp>(loc, value, transformed.getDst());

        rewriter.eraseOp(loadSaveOp);

        return success();
    }
};

struct CopyStructOpLowering : public TsLlvmPattern<mlir_ts::CopyStructOp>
{
    using TsLlvmPattern<mlir_ts::CopyStructOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CopyStructOp memoryCopyOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = memoryCopyOp->getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(memoryCopyOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(memoryCopyOp, rewriter);
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto copyMemFuncOp = ch.getOrInsertFunction(
            llvmIndexType.getIntOrFloatBitWidth() == 32 
                ? "llvm.memcpy.p0.p0.i32" 
                : "llvm.memcpy.p0.p0.i64", 
            th.getFunctionType(th.getVoidType(), {th.getPtrType(), th.getPtrType(), llvmIndexType, th.getLLVMBoolType()}));

        mlir::SmallVector<mlir::Value, 4> values;
        values.push_back(transformed.getDst());
        values.push_back(transformed.getSrc());

        LLVM_DEBUG(llvm::dbgs() << "[CopyStructOp(1)] from type: " << memoryCopyOp.getSrc().getType() << " to type: " << memoryCopyOp.getDst().getType()
                                << "\n";);        

        assert(isa<LLVM::LLVMPointerType>(transformed.getSrc().getType()));
        auto srcStorageType = MLIRHelper::getElementTypeOrSelf(memoryCopyOp.getSrc().getType());
        auto srcSizeMLIR = rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), srcStorageType);
        auto srcSize = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, srcSizeMLIR);

        assert(isa<LLVM::LLVMPointerType>(transformed.getDst().getType()));
        auto dstStorageType = MLIRHelper::getElementTypeOrSelf(memoryCopyOp.getDst().getType());
        auto dstSizeMLIR = rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), dstStorageType);
        auto dstSize = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, dstSizeMLIR);

        auto cmpVal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ult, srcSize, dstSize);
        auto minSize = rewriter.create<LLVM::SelectOp>(loc, cmpVal, srcSize, dstSize);

        values.push_back(minSize);

        auto immarg = clh.createI1ConstantOf(false);
        values.push_back(immarg);

        rewriter.create<LLVM::CallOp>(loc, copyMemFuncOp, values);

        // Notify the rewriter that this operation has been removed.
        rewriter.eraseOp(memoryCopyOp);

        return success();
    }
};

struct MemoryCopyOpLowering : public TsLlvmPattern<mlir_ts::MemoryCopyOp>
{
    using TsLlvmPattern<mlir_ts::MemoryCopyOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::MemoryCopyOp memoryCopyOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = memoryCopyOp->getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(memoryCopyOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(memoryCopyOp, rewriter);
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto copyMemFuncOp = ch.getOrInsertFunction(
            llvmIndexType.getIntOrFloatBitWidth() == 32 
                ? "llvm.memcpy.p0.p0.i32" 
                : "llvm.memcpy.p0.p0.i64", 
            th.getFunctionType(th.getVoidType(), {th.getPtrType(), th.getPtrType(), llvmIndexType, th.getLLVMBoolType()}));

        mlir::SmallVector<mlir::Value, 4> values;
        values.push_back(transformed.getDst());
        values.push_back(transformed.getSrc());

        auto countIndexType = transformed.getCount();

        values.push_back(countIndexType);

        auto immarg = clh.createI1ConstantOf(false);
        values.push_back(immarg);

        rewriter.create<LLVM::CallOp>(loc, copyMemFuncOp, values);

        // Notify the rewriter that this operation has been removed.
        rewriter.eraseOp(memoryCopyOp);

        return success();
    }
};

struct MemoryMoveOpLowering : public TsLlvmPattern<mlir_ts::MemoryMoveOp>
{
    using TsLlvmPattern<mlir_ts::MemoryMoveOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::MemoryMoveOp memoryMoveOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = memoryMoveOp->getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(memoryMoveOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(memoryMoveOp, rewriter);
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto moveMemFuncOp = ch.getOrInsertFunction(
            llvmIndexType.getIntOrFloatBitWidth() == 32 
                ? "llvm.memmove.p0.p0.i32" 
                : "llvm.memmove.p0.p0.i64", 
            th.getFunctionType(th.getVoidType(), {th.getPtrType(), th.getPtrType(), llvmIndexType, th.getLLVMBoolType()}));

        mlir::SmallVector<mlir::Value, 4> values;
        values.push_back(transformed.getDst());
        values.push_back(transformed.getSrc());

        // the count is in bytes, as for MemoryCopyOp: the operands are plain pointers, so the element
        // size is only known to the caller. Scaling by the size of the source's type scaled by a
        // pointer's size, which moved half of every 16-byte element (e.g. a tuple) in shift/unshift/splice.
        values.push_back(transformed.getCount());

        auto immarg = clh.createI1ConstantOf(false);
        values.push_back(immarg);
        
        rewriter.create<LLVM::CallOp>(loc, moveMemFuncOp, values);

        // Notify the rewriter that this operation has been removed.
        rewriter.eraseOp(memoryMoveOp);

        return success();
    }
};

struct UnreachableOpLowering : public TsLlvmPattern<mlir_ts::UnreachableOp>
{
    using TsLlvmPattern<mlir_ts::UnreachableOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::UnreachableOp unreachableOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = unreachableOp.getLoc();
        CodeLogicHelper clh(unreachableOp, rewriter);

        auto unreachable = clh.FindUnreachableBlockOrCreate();

        rewriter.replaceOpWithNewOp<mlir::cf::BranchOp>(unreachableOp, unreachable);

        // no need for cut if this is last op in block
        auto terminator = rewriter.getInsertionBlock()->getTerminator();
        if (terminator != unreachableOp && terminator != unreachableOp->getNextNode())
        {
            clh.CutBlock();
        }

        return success();
    }
};

struct ThrowCallOpLowering : public TsLlvmPattern<mlir_ts::ThrowCallOp>
{
    using TsLlvmPattern<mlir_ts::ThrowCallOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ThrowCallOp throwCallOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeConverterHelper tch(getTypeConverter());

        ThrowLogic tl(throwCallOp, rewriter, tch, throwCallOp.getLoc(), tsLlvmContext->compileOptions);
        tl.logic(transformed.getException(), throwCallOp.getException().getType(), nullptr);

        rewriter.eraseOp(throwCallOp);

        return success();
    }
};

// see ItaniumEndCatchPass: the try's id, at its entry, on the Itanium path; nothing elsewhere
struct TryEntryOpLowering : public TsLlvmPattern<mlir_ts::TryEntryOp>
{
    using TsLlvmPattern<mlir_ts::TryEntryOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::TryEntryOp tryEntryOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto &compileOptions = tsLlvmContext->compileOptions;
        if (compileOptions.isWindows || compileOptions.isWasm)
        {
            rewriter.eraseOp(tryEntryOp);
            return success();
        }

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(tryEntryOp, rewriter, getTypeConverter(), compileOptions);
        CodeLogicHelper clh(tryEntryOp, rewriter);

        auto tryMarkerFunc =
            ch.getOrInsertFunction("ts.internal.eh_try", th.getFunctionType(th.getVoidType(), {th.getI32Type()}));
        rewriter.replaceOpWithNewOp<LLVM::CallOp>(tryEntryOp, tryMarkerFunc,
                                                  ValueRange{clh.createI32ConstantOf(tryEntryOp.getId())});

        return success();
    }
};

struct ThrowUnwindOpLowering : public TsLlvmPattern<mlir_ts::ThrowUnwindOp>
{
    using TsLlvmPattern<mlir_ts::ThrowUnwindOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ThrowUnwindOp throwUnwindOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeConverterHelper tch(getTypeConverter());
        ThrowLogic tl(throwUnwindOp, rewriter, tch, throwUnwindOp.getLoc(), tsLlvmContext->compileOptions);
        tl.logic(transformed.getException(), throwUnwindOp.getException().getType(), throwUnwindOp.getUnwindDest());

        rewriter.eraseOp(throwUnwindOp);

        return success();
    }
};

// A landing pad in a function the TypeScript lowering did not make, so it has no personality: the body of an
// `async.execute` that MLIR's async lowering outlined into a func.func - the task an `await` runs, which catches
// what its expression throws to throw it again after the await (mlirGen(AwaitExpression)). It gets the one a
// ts.Func with a `try` gets (FuncOpLowering): "llvm.landingpad needs to be in a function with a personality".
static void ensurePersonality(mlir::Operation *op, ConversionPatternRewriter &rewriter, const TypeConverter *typeConverter,
                              CompileOptions &compileOptions)
{
    if (auto funcOp = op->getParentOfType<mlir::func::FuncOp>())
    {
        if (!funcOp->hasAttr("llvm.personality"))
        {
            LLVMRTTIHelperVC rttih(funcOp, rewriter, typeConverter, compileOptions);
            rttih.setPersonality(funcOp);
        }

        return;
    }

    if (auto llvmFuncOp = op->getParentOfType<LLVM::LLVMFuncOp>(); llvmFuncOp && !llvmFuncOp.getPersonality())
    {
        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, typeConverter, compileOptions);
        auto name = compileOptions.isWindows ? "__CxxFrameHandler3" : "__gxx_personality_v0";
        ch.getOrInsertFunction(name, th.getFunctionType(th.getI32Type(), {}, true));
        llvmFuncOp.setPersonalityAttr(FlatSymbolRefAttr::get(rewriter.getContext(), name));
    }
}

namespace windows {

struct LandingPadOpLowering : public TsLlvmPattern<mlir_ts::LandingPadOp>
{
    using TsLlvmPattern<mlir_ts::LandingPadOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::LandingPadOp landingPadOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        Location loc = landingPadOp.getLoc();
        ensurePersonality(landingPadOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        // the funclet nesting TryOpLowering worked out, for Win32ExceptionPass: a call right
        // after the pad, ts.internal.eh_pad(this catch pad's id, id of the catch it is nested
        // in), 0 for none. The pass reads it and removes it.
        auto padId = landingPadOp->getAttrOfType<mlir::IntegerAttr>(EH_PAD_ID_ATTR_NAME);
        auto padParent = landingPadOp->getAttrOfType<mlir::IntegerAttr>(EH_PAD_PARENT_ATTR_NAME);
        auto tagPad = [&](LLVM::LandingpadOp newLandingPadOp) {
            if (!padId && !padParent)
            {
                return;
            }

            TypeHelper th(rewriter);
            LLVMCodeHelper ch(landingPadOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            CodeLogicHelper clh(landingPadOp, rewriter);

            auto ehPadFunc = ch.getOrInsertFunction(
                "ts.internal.eh_pad", th.getFunctionType(th.getVoidType(), {th.getI32Type(), th.getI32Type()}));

            mlir::OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointAfter(newLandingPadOp);
            rewriter.create<LLVM::CallOp>(loc, ehPadFunc,
                                          ValueRange{clh.createI32ConstantOf(padId ? padId.getInt() : 0),
                                                     clh.createI32ConstantOf(padParent ? padParent.getInt() : 0)});
        };

        if (!landingPadOp.getCleanup())
        {
            auto catch1 = transformed.getCatches().front();
            mlir::Type llvmLandingPadTy = getTypeConverter()->convertType(landingPadOp.getType());
            tagPad(rewriter.replaceOpWithNewOp<LLVM::LandingpadOp>(landingPadOp, llvmLandingPadTy, false, ValueRange{catch1}));
        }
        else
        {
            // cleanup marker contract: the operand here is the undef-array value built by
            // TryOpLowering, and being array-typed it becomes a *filter* clause on the LLVM
            // landingpad -- a deliberate marker (alongside the cleanup flag) identifying
            // cleanup pads across the LLVM-level passes. LandingPadFixPass rewrites any
            // filter-bearing landingpad to a canonical clause-less `landingpad { cleanup }`
            // and Win32ExceptionPass then replaces pads with SEH funclets -- both run before
            // any optimization, so the filter never reaches EH-table emission.
            auto cleanupMarker = transformed.getCatches().front();

            mlir::Type llvmLandingPadTy = getTypeConverter()->convertType(landingPadOp.getType());
            tagPad(rewriter.replaceOpWithNewOp<LLVM::LandingpadOp>(landingPadOp, llvmLandingPadTy, true,
                                                                   ValueRange{cleanupMarker}));
        }

        return success();
    }
};

struct CompareCatchTypeOpLowering : public TsLlvmPattern<mlir_ts::CompareCatchTypeOp>
{
    using TsLlvmPattern<mlir_ts::CompareCatchTypeOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CompareCatchTypeOp compareCatchTypeOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        CodeLogicHelper clh(compareCatchTypeOp, rewriter);

        auto trueVal = clh.createI1ConstantOf(true);
        rewriter.replaceOp(compareCatchTypeOp, ValueRange{trueVal});

        return success();
    }
};

struct BeginCatchOpLowering : public TsLlvmPattern<mlir_ts::BeginCatchOp>
{
    using TsLlvmPattern<mlir_ts::BeginCatchOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::BeginCatchOp beginCatchOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = beginCatchOp.getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(beginCatchOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(beginCatchOp, rewriter);

        auto i8PtrTy = th.getPtrType();

        // catches:extract
        auto loadedI8PtrValue = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), transformed.getLandingPad(),
                                                                      MLIRHelper::getStructIndex(rewriter, 0));

        auto beginCatchFuncName = "__cxa_begin_catch";
        auto beginCatchFunc = ch.getOrInsertFunction(beginCatchFuncName, th.getFunctionType(i8PtrTy, {i8PtrTy}));

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(beginCatchOp, beginCatchFunc, ValueRange{loadedI8PtrValue});

        return success();
    }
};

struct SaveCatchVarOpLowering : public TsLlvmPattern<mlir_ts::SaveCatchVarOp>
{
    using TsLlvmPattern<mlir_ts::SaveCatchVarOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SaveCatchVarOp saveCatchVarOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = saveCatchVarOp.getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(saveCatchVarOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto ptr = rewriter.create<mlir_ts::CastOp>(loc, th.getPtrType(), transformed.getVarStore());

        auto saveCatchFuncName = "ts.internal.save_catch_var";
        auto saveCatchFunc = ch.getOrInsertFunction(
            saveCatchFuncName,
            th.getFunctionType(th.getVoidType(), ArrayRef<mlir::Type>{getTypeConverter()->convertType(
                                                                          /*saveCatchVarOp*/transformed.getExceptionInfo().getType()),
                                                                      ptr.getType()}));

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(saveCatchVarOp, saveCatchFunc,
                                                  ValueRange{/*saveCatchVarOp*/transformed.getExceptionInfo(), ptr});

        return success();
    }
};

struct EndCatchOpLowering : public TsLlvmPattern<mlir_ts::EndCatchOp>
{
    using TsLlvmPattern<mlir_ts::EndCatchOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::EndCatchOp endCatchOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = endCatchOp.getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(endCatchOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto endCatchFuncName = "__cxa_end_catch";
        auto endCatchFunc =
            ch.getOrInsertFunction(endCatchFuncName, th.getFunctionType(th.getVoidType(), ArrayRef<mlir::Type>{}));

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(endCatchOp, endCatchFunc, ValueRange{});

        return success();
    }
};

struct BeginCleanupOpLowering : public TsLlvmPattern<mlir_ts::BeginCleanupOp>
{
    using TsLlvmPattern<mlir_ts::BeginCleanupOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::BeginCleanupOp beginCleanupOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        rewriter.eraseOp(beginCleanupOp);

        return success();
    }
};

struct EndCleanupOpLowering : public TsLlvmPattern<mlir_ts::EndCleanupOp>
{
    using TsLlvmPattern<mlir_ts::EndCleanupOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::EndCleanupOp endCleanupOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = endCleanupOp.getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(endCleanupOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(endCleanupOp, rewriter);

        auto endCatchFuncName = "__cxa_end_catch";
        if (!endCleanupOp.getUnwindDest().empty())
        {
            clh.Invoke(loc, [&](mlir::Block *continueBlock) {
                rewriter.replaceOpWithNewOp<LLVM::InvokeOp>(
                    endCleanupOp, mlir::TypeRange{},
                    ::mlir::FlatSymbolRefAttr::get(rewriter.getContext(), endCatchFuncName), ValueRange{},
                    continueBlock, ValueRange{}, endCleanupOp.getUnwindDest().front(), ValueRange{});
            });
            rewriter.setInsertionPointAfter(endCleanupOp);
        }
        else
        {
            auto endCatchFunc =
                ch.getOrInsertFunction(endCatchFuncName, th.getFunctionType(th.getVoidType(), ArrayRef<mlir::Type>{}));
            rewriter.replaceOpWithNewOp<LLVM::CallOp>(endCleanupOp, endCatchFunc, ValueRange{});
            rewriter.setInsertionPointAfter(endCleanupOp);
        }

        rewriter.create<LLVM::ResumeOp>(loc, transformed.getLandingPad());

        // no need for cut if this is last op in block
        auto terminator = rewriter.getInsertionBlock()->getTerminator();
        if (terminator != endCleanupOp && terminator != endCleanupOp->getNextNode())
        {
            clh.CutBlock();
        }

        // add resume

        return success();
    }
};

} // namespace windows

namespace linux {
struct LandingPadOpLowering : public TsLlvmPattern<mlir_ts::LandingPadOp>
{
    using TsLlvmPattern<mlir_ts::LandingPadOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::LandingPadOp landingPadOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        Location loc = landingPadOp.getLoc();
        ensurePersonality(landingPadOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        TypeHelper th(rewriter);

        // every clause TryOpLowering attached, not just the first: a typed catch's catch-all
        // clause comes second (linuxHasCleanups, linuxTypedCatchChains), and dropping it left
        // the pad unentered for any other exception type
        mlir::Type llvmLandingPadTy = getTypeConverter()->convertType(landingPadOp.getType());
        auto tryId = landingPadOp->getAttrOfType<mlir::IntegerAttr>(ITANIUM_TRY_ID_ATTR_NAME);
        auto newLandingPadOp =
            rewriter.replaceOpWithNewOp<LLVM::LandingpadOp>(landingPadOp, llvmLandingPadTy, false, transformed.getCatches());

        // which try this pad is one of, for ItaniumEndCatchPass, which reads and removes it
        if (tryId)
        {
            LLVMCodeHelper ch(landingPadOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
            CodeLogicHelper clh(landingPadOp, rewriter);
            auto padMarkerFunc =
                ch.getOrInsertFunction("ts.internal.eh_try_pad", th.getFunctionType(th.getVoidType(), {th.getI32Type()}));

            mlir::OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointAfter(newLandingPadOp);
            rewriter.create<LLVM::CallOp>(loc, padMarkerFunc, ValueRange{clh.createI32ConstantOf(tryId.getInt())});
        }

        return success();
    }
};

struct CompareCatchTypeOpLowering : public TsLlvmPattern<mlir_ts::CompareCatchTypeOp>
{
    using TsLlvmPattern<mlir_ts::CompareCatchTypeOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CompareCatchTypeOp compareCatchTypeOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = compareCatchTypeOp.getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(compareCatchTypeOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(compareCatchTypeOp, rewriter);

        auto i8PtrTy = th.getPtrType();

        auto loadedI32Value = rewriter.create<LLVM::ExtractValueOp>(loc, th.getI32Type(), transformed.getLandingPad(),
                                                                    MLIRHelper::getStructIndex(rewriter, 1));

        auto typeIdFuncName = "llvm.eh.typeid.for.p0";
        auto typeIdFunc = ch.getOrInsertFunction(typeIdFuncName, th.getFunctionType(th.getI32Type(), {i8PtrTy}));

        auto callInfo =
            rewriter.create<LLVM::CallOp>(loc, typeIdFunc, ValueRange{transformed.getThrowTypeInfo()});
        auto typeIdValue = callInfo.getResult();

        // icmp
        auto cmpValue = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, loadedI32Value, typeIdValue);
        rewriter.replaceOp(compareCatchTypeOp, ValueRange{cmpValue});

        return success();
    }
};

struct BeginCatchOpLowering : public TsLlvmPattern<mlir_ts::BeginCatchOp>
{
    using TsLlvmPattern<mlir_ts::BeginCatchOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::BeginCatchOp beginCatchOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = beginCatchOp.getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(beginCatchOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(beginCatchOp, rewriter);

        auto i8PtrTy = th.getPtrType();

        // catches:extract
        auto loadedI8PtrValue = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), transformed.getLandingPad(),
                                                                      MLIRHelper::getStructIndex(rewriter, 0));

        auto beginCatchFuncName = "__cxa_begin_catch";
        auto beginCatchFunc = ch.getOrInsertFunction(beginCatchFuncName, th.getFunctionType(i8PtrTy, {i8PtrTy}));

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(beginCatchOp, beginCatchFunc, ValueRange{loadedI8PtrValue});

        return success();
    }
};

struct SaveCatchVarOpLowering : public TsLlvmPattern<mlir_ts::SaveCatchVarOp>
{
    using TsLlvmPattern<mlir_ts::SaveCatchVarOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SaveCatchVarOp saveCatchVarOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = saveCatchVarOp.getLoc();

        TypeHelper th(rewriter);

        auto catchRefType = cast<mlir_ts::RefType>(saveCatchVarOp.getVarStore().getType());
        auto catchType = catchRefType.getElementType();
        auto llvmCatchType = getTypeConverter()->convertType(catchType);

        mlir::Value catchVal;
        if (isa<mlir_ts::AnyType>(catchType))
        {
            catchVal = boxCaughtException(saveCatchVarOp, transformed.getExceptionInfo(), rewriter);
        }
        else if (isa<mlir_ts::NumberType>(catchType))
        {
            catchVal = loadCaughtNumber(saveCatchVarOp, transformed.getExceptionInfo(), llvmCatchType, rewriter);
        }
        else if (!isa<LLVM::LLVMPointerType>(llvmCatchType))
        {
            auto ptrVal =
                rewriter.create<LLVM::BitcastOp>(loc, th.getPtrType(), transformed.getExceptionInfo());
            catchVal = rewriter.create<LLVM::LoadOp>(loc, llvmCatchType, ptrVal);
        }
        else
        {
            catchVal = rewriter.create<LLVM::BitcastOp>(loc, llvmCatchType, transformed.getExceptionInfo());
        }

        rewriter.replaceOpWithNewOp<mlir_ts::StoreOp>(saveCatchVarOp, catchVal, transformed.getVarStore());

        return success();
    }

    // A `catch (e: number)` also catches a thrown int (TryOpLowering lists its type_info as a
    // second clause), which has to be widened rather than read as a double.
    mlir::Value loadCaughtNumber(mlir_ts::SaveCatchVarOp saveCatchVarOp, mlir::Value exceptionInfo, mlir::Type llvmNumberType,
                                 ConversionPatternRewriter &rewriter) const
    {
        auto loc = saveCatchVarOp.getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(saveCatchVarOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(saveCatchVarOp, rewriter);

        auto ptrTy = th.getPtrType();
        auto typeFunc = ch.getOrInsertFunction("__cxa_current_exception_type", th.getFunctionType(ptrTy, ArrayRef<mlir::Type>{}));
        auto typeInfo = rewriter.create<LLVM::CallOp>(loc, typeFunc, ValueRange{}).getResult();
        auto intTypeInfo = rewriter.create<LLVM::AddressOfOp>(loc, ptrTy, ::typescript::linux::I32Type::typeName);
        auto isInt = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, typeInfo, intTypeInfo);

        return clh.conditionalExpressionLowering(
            loc, llvmNumberType, isInt,
            [&](OpBuilder &, Location) -> mlir::Value {
                auto intValue = rewriter.create<LLVM::LoadOp>(loc, th.getI32Type(), exceptionInfo);
                return rewriter.create<LLVM::SIToFPOp>(loc, llvmNumberType, intValue);
            },
            [&](OpBuilder &, Location) -> mlir::Value {
                auto uintTypeInfo = rewriter.create<LLVM::AddressOfOp>(loc, ptrTy, ::typescript::linux::U32Type::typeName);
                auto isUInt = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, typeInfo, uintTypeInfo);
                return clh.conditionalExpressionLowering(
                    loc, llvmNumberType, isUInt,
                    [&](OpBuilder &, Location) -> mlir::Value {
                        auto uintValue = rewriter.create<LLVM::LoadOp>(loc, th.getI32Type(), exceptionInfo);
                        return rewriter.create<LLVM::UIToFPOp>(loc, llvmNumberType, uintValue);
                    },
                    [&](OpBuilder &, Location) -> mlir::Value {
                        auto floatTypeInfo = rewriter.create<LLVM::AddressOfOp>(loc, ptrTy, ::typescript::linux::F32Type::typeName);
                        auto isFloat = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, typeInfo, floatTypeInfo);
                        return clh.conditionalExpressionLowering(
                            loc, llvmNumberType, isFloat,
                            [&](OpBuilder &, Location) -> mlir::Value {
                                auto floatValue = rewriter.create<LLVM::LoadOp>(loc, rewriter.getF32Type(), exceptionInfo);
                                return rewriter.create<LLVM::FPExtOp>(loc, llvmNumberType, floatValue);
                            },
                            [&](OpBuilder &, Location) -> mlir::Value {
                                return rewriter.create<LLVM::LoadOp>(loc, llvmNumberType, exceptionInfo);
                            });
                    });
            });
    }

    // The value an untyped `catch (e)` / `catch (e: any)` binds, boxed into an `any`. Such a
    // catch is a catch-all, so the exception's type is only known at run time: compare its
    // type_info with each type tslang throws and box the thrown object accordingly.
    // `exceptionInfo` is __cxa_begin_catch's result, which for a catch-all is the address of
    // the thrown object. (The Win64 equivalent is done by the CRT, through the copy thunks in
    // the `.PEAX` CatchableType records - see copyThunkPrefix in LLVMRTTIHelperVCWin32Const.h.)
    mlir::Value boxCaughtException(mlir_ts::SaveCatchVarOp saveCatchVarOp, mlir::Value exceptionInfo,
                                   ConversionPatternRewriter &rewriter) const
    {
        auto loc = saveCatchVarOp.getLoc();
        auto &compileOptions = tsLlvmContext->compileOptions;

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        LLVMCodeHelper ch(saveCatchVarOp, rewriter, getTypeConverter(), compileOptions);
        CodeLogicHelper clh(saveCatchVarOp, rewriter);

        auto ptrTy = th.getPtrType();
        auto ctx = rewriter.getContext();

        auto typeFuncName = "__cxa_current_exception_type";
        auto typeFunc = ch.getOrInsertFunction(typeFuncName, th.getFunctionType(ptrTy, ArrayRef<mlir::Type>{}));
        auto typeInfo = rewriter.create<LLVM::CallOp>(loc, typeFunc, ValueRange{}).getResult();

        auto isThrownType = [&](const char *typeInfoName) -> mlir::Value {
            auto typeInfoAddress = rewriter.create<LLVM::AddressOfOp>(loc, ptrTy, typeInfoName);
            return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, typeInfo, typeInfoAddress);
        };

        auto boxThrown = [&](mlir::Type type) -> mlir::Value {
            auto llvmType = tch.convertType(type);
            auto value = rewriter.create<LLVM::LoadOp>(loc, llvmType, exceptionInfo);
            TypeOfOpHelper toh(rewriter);
            auto boxed = rewriter.create<mlir_ts::BoxOp>(loc, mlir_ts::AnyType::get(ctx), value, toh.typeOfLogic(loc, type));
            // the box takes over the reference the `throw` took for the payload, and the catch
            // variable owns the box (mlirGen(TryStatement)): under rc it needs its own count, as
            // the Windows copy thunk's box has - a box left at 0 was freed by `throw e`'s release of
            // the variable, after the throw had taken it
            if (compileOptions.isRefCounted())
            {
                rewriter.create<mlir_ts::RetainOp>(loc, boxed);
            }

            return rewriter.create<mlir_ts::DialectCastOp>(loc, ptrTy, boxed);
        };

        // each type tslang throws, by the type_info a throw of it carries
        SmallVector<std::pair<std::string, mlir::Type>> candidates{
            {::typescript::linux::I32Type::typeName, mlir::IntegerType::get(ctx, 32, mlir::IntegerType::Signed)},
            {::typescript::linux::U32Type::typeName, mlir::IntegerType::get(ctx, 32, mlir::IntegerType::Unsigned)},
            {::typescript::linux::F64Type::typeName, mlir_ts::NumberType::get(ctx)},
            {::typescript::linux::F32Type::typeName, mlir::Float32Type::get(ctx)},
            {::typescript::linux::BoolType::typeName, mlir_ts::BooleanType::get(ctx)},
            {::typescript::linux::I64Type::typeName, mlir_ts::BigIntType::get(ctx)},
            {::typescript::linux::StringType::typeName, mlir_ts::StringType::get(ctx)},
            // a thrown `any` is already a box
            {::typescript::linux::I8PtrType::typeName, mlir_ts::AnyType::get(ctx)}};

        // A class needs its own type descriptor in the box - unboxing checks for a class tag,
        // and the descriptor carries the class's release routine - and the class may be one this
        // module has never heard of, thrown from another. So the thrower supplies the box: a
        // class is thrown as a pointer, and its __pointer_type_info carries a thunk that boxes
        // the instance (see linux::ClassType::boxThunkPrefix). Anything else - a foreign C++
        // exception - is boxed as a plain object.
        auto boxClass = [&]() -> mlir::Value {
            auto pointerTypeInfoVtable = rewriter.create<LLVM::GEPOp>(
                loc, ptrTy, ptrTy,
                rewriter.create<LLVM::AddressOfOp>(loc, ptrTy, ::typescript::linux::ClassType::pointerTypeInfoName),
                ArrayRef<LLVM::GEPArg>{2});
            auto typeInfoVtable = rewriter.create<LLVM::LoadOp>(loc, ptrTy, typeInfo);
            auto isPointer = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, typeInfoVtable, pointerTypeInfoVtable);
            return clh.conditionalExpressionLowering(
                loc, ptrTy, isPointer,
                [&](OpBuilder &, Location) -> mlir::Value {
                    auto pointerTypeInfoType = LLVM::LLVMStructType::getLiteral(
                        ctx, {ptrTy, ptrTy, th.getI32Type(), ptrTy, ptrTy}, false);
                    // only a type_info whose flags say so has the thunk field - see boxThunkFlag;
                    // the field is not read for any other, since it may lie past the object's end
                    auto flagsAddress = rewriter.create<LLVM::GEPOp>(
                        loc, ptrTy, pointerTypeInfoType, typeInfo,
                        ArrayRef<LLVM::GEPArg>{0, ::typescript::linux::ClassType::flagsField});
                    auto flags = rewriter.create<LLVM::LoadOp>(loc, th.getI32Type(), flagsAddress);
                    auto flagBit = rewriter.create<LLVM::ConstantOp>(
                        loc, th.getI32Type(), rewriter.getI32IntegerAttr(::typescript::linux::ClassType::boxThunkFlag));
                    auto flagged = rewriter.create<LLVM::ICmpOp>(
                        loc, LLVM::ICmpPredicate::ne, rewriter.create<LLVM::AndOp>(loc, flags, flagBit),
                        rewriter.create<LLVM::ConstantOp>(loc, th.getI32Type(), rewriter.getI32IntegerAttr(0)));
                    return clh.conditionalExpressionLowering(
                        loc, ptrTy, flagged,
                        [&](OpBuilder &, Location) -> mlir::Value {
                            auto thunkAddress = rewriter.create<LLVM::GEPOp>(
                                loc, ptrTy, pointerTypeInfoType, typeInfo,
                                ArrayRef<LLVM::GEPArg>{0, ::typescript::linux::ClassType::boxThunkField});
                            auto thunk = rewriter.create<LLVM::LoadOp>(loc, ptrTy, thunkAddress);
                            auto hasThunk = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, thunk,
                                                                          rewriter.create<LLVM::ZeroOp>(loc, ptrTy));
                            return clh.conditionalExpressionLowering(
                                loc, ptrTy, hasThunk,
                                [&](OpBuilder &, Location) -> mlir::Value {
                                    auto anyType = mlir_ts::AnyType::get(ctx);
                                    auto boxSlot = rewriter.create<mlir_ts::VariableOp>(
                                        loc, mlir_ts::RefType::get(anyType), mlir::Value(), rewriter.getBoolAttr(false),
                                        rewriter.getIndexAttr(0));
                                    auto boxSlotPtr = rewriter.create<mlir_ts::DialectCastOp>(loc, ptrTy, boxSlot);
                                    // void thunk(ref<any> dest, ref<class> src); exceptionInfo is the
                                    // address of the thrown pointer
                                    auto thunkType = LLVM::LLVMFunctionType::get(th.getVoidType(), {ptrTy, ptrTy});
                                    rewriter.create<LLVM::CallOp>(loc, thunkType, ValueRange{thunk, boxSlotPtr, exceptionInfo});
                                    auto boxed = rewriter.create<mlir_ts::LoadOp>(loc, anyType, boxSlot);
                                    return rewriter.create<mlir_ts::DialectCastOp>(loc, ptrTy, boxed);
                                },
                                [&](OpBuilder &, Location) { return boxThrown(mlir_ts::OpaqueType::get(ctx)); });
                        },
                        [&](OpBuilder &, Location) { return boxThrown(mlir_ts::OpaqueType::get(ctx)); });
                },
                [&](OpBuilder &, Location) { return boxThrown(mlir_ts::OpaqueType::get(ctx)); });
        };

        std::function<mlir::Value(size_t)> dispatch = [&](size_t index) -> mlir::Value {
            if (index == candidates.size())
            {
                return boxClass();
            }

            auto [typeInfoName, type] = candidates[index];
            return clh.conditionalExpressionLowering(
                loc, ptrTy, isThrownType(typeInfoName.c_str()),
                [&, type = type](OpBuilder &, Location) -> mlir::Value {
                    if (isa<mlir_ts::AnyType>(type))
                    {
                        return rewriter.create<LLVM::LoadOp>(loc, ptrTy, exceptionInfo);
                    }

                    return boxThrown(type);
                },
                [&, index = index](OpBuilder &, Location) { return dispatch(index + 1); });
        };

        return dispatch(0);
    }
};

struct EndCatchOpLowering : public TsLlvmPattern<mlir_ts::EndCatchOp>
{
    using TsLlvmPattern<mlir_ts::EndCatchOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::EndCatchOp endCatchOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = endCatchOp.getLoc();

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(endCatchOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto endCatchFuncName = "__cxa_end_catch";
        auto endCatchFunc =
            ch.getOrInsertFunction(endCatchFuncName, th.getFunctionType(th.getVoidType(), ArrayRef<mlir::Type>{}));

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(endCatchOp, endCatchFunc, ValueRange{});

        return success();
    }
};

struct BeginCleanupOpLowering : public TsLlvmPattern<mlir_ts::BeginCleanupOp>
{
    using TsLlvmPattern<mlir_ts::BeginCleanupOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::BeginCleanupOp beginCleanupOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        rewriter.eraseOp(beginCleanupOp);

        return success();
    }
};

struct EndCleanupOpLowering : public TsLlvmPattern<mlir_ts::EndCleanupOp>
{
    using TsLlvmPattern<mlir_ts::EndCleanupOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::EndCleanupOp endCleanupOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = endCleanupOp.getLoc();

        CodeLogicHelper clh(endCleanupOp, rewriter);

        // getUnwindDest() is deliberately not read here, unlike the windows lowering above. A
        // landingpad is only reachable as an invoke's unwind destination, so there is no way to
        // hand the exception to another pad from here - resume is the only exit. TryOpLowering
        // knows this and never gives an EndCleanupOp an unwind destination on this path: a
        // cleanup that does have an enclosing pad to reach is lowered to a catch-all pad and a
        // rethrow instead (linuxCleanupOnlyChainsToParent).
        rewriter.replaceOpWithNewOp<LLVM::ResumeOp>(endCleanupOp, transformed.getLandingPad());

        auto terminator = rewriter.getInsertionBlock()->getTerminator();
        if (terminator != endCleanupOp && terminator != endCleanupOp->getNextNode())
        {
            clh.CutBlock();
        }

        // add resume

        return success();
    }
};

} // namespace linux

struct VTableOffsetRefOpLowering : public TsLlvmPattern<mlir_ts::VTableOffsetRefOp>
{
    using TsLlvmPattern<mlir_ts::VTableOffsetRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::VTableOffsetRefOp vtableOffsetRefOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = vtableOffsetRefOp.getLoc();

        TypeHelper th(rewriter);
        CodeLogicHelper clh(vtableOffsetRefOp, rewriter);

        auto ptrToArrOfPtrs = rewriter.create<mlir_ts::CastOp>(loc, th.getPtrType(), transformed.getVtable());

        auto index = clh.createI32ConstantOf(vtableOffsetRefOp.getIndex());
        auto methodOrInterfacePtrPtr =
            rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), th.getPtrType(), ptrToArrOfPtrs, ValueRange{index});
        auto methodOrInterfacePtr = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), methodOrInterfacePtrPtr);

        rewriter.replaceOp(vtableOffsetRefOp, ValueRange{methodOrInterfacePtr});

        return success();
    }
};

struct VirtualSymbolRefOpLowering : public TsLlvmPattern<mlir_ts::VirtualSymbolRefOp>
{
    using TsLlvmPattern<mlir_ts::VirtualSymbolRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::VirtualSymbolRefOp virtualSymbolRefOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        assert(virtualSymbolRefOp.getIndex() != -1);

        Location loc = virtualSymbolRefOp.getLoc();

        TypeHelper th(rewriter);

        auto methodOrFieldPtr = rewriter.create<mlir_ts::VTableOffsetRefOp>(
            loc, th.getPtrType(), transformed.getVtable(), virtualSymbolRefOp.getIndex());

        if (auto funcType = dyn_cast<mlir_ts::FunctionType>(virtualSymbolRefOp.getType()))
        {
            auto methodTyped = rewriter.create<mlir_ts::CastOp>(loc, funcType, methodOrFieldPtr);
            rewriter.replaceOp(virtualSymbolRefOp, ValueRange{methodTyped});
        }
        else if (auto fieldType = dyn_cast<mlir_ts::RefType>(virtualSymbolRefOp.getType()))
        {
            auto fieldTyped = rewriter.create<mlir_ts::CastOp>(loc, fieldType, methodOrFieldPtr);
            rewriter.replaceOp(virtualSymbolRefOp, ValueRange{fieldTyped});
        }
        else
        {
            // every VirtualSymbolRefOp construction site (traced across the whole
            // codebase) only ever passes an explicit RefType or a FunctionType-typed
            // FunctionEntry/MethodInfo field, despite the op's TableGen result-type
            // constraint (TypeScript_AnyRefOrCallable) technically allowing more.
            virtualSymbolRefOp->emitError() << TSLANG_CODE(20085) << "unsupported virtual symbol reference type";
            return failure();
        }

        return success();
    }
};

struct ThisVirtualSymbolRefOpLowering : public TsLlvmPattern<mlir_ts::ThisVirtualSymbolRefOp>
{
    using TsLlvmPattern<mlir_ts::ThisVirtualSymbolRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ThisVirtualSymbolRefOp thisVirtualSymbolRefOp,
                                  Adaptor transformed, ConversionPatternRewriter &rewriter) const final
    {
        

        assert(thisVirtualSymbolRefOp.getIndex() != -1);

        Location loc = thisVirtualSymbolRefOp.getLoc();

        TypeHelper th(rewriter);

        auto methodPtr = rewriter.create<mlir_ts::VTableOffsetRefOp>(loc, th.getPtrType(), transformed.getVtable(),
                                                                     thisVirtualSymbolRefOp.getIndex());
        // auto methodTyped = rewriter.create<mlir_ts::CastOp>(loc, thisVirtualSymbolRefOp.getType(), methodPtr);

        if (auto boundFunc = dyn_cast<mlir_ts::BoundFunctionType>(thisVirtualSymbolRefOp.getType()))
        {
            auto thisOpaque = rewriter.create<mlir_ts::CastOp>(loc, mlir_ts::OpaqueType::get(rewriter.getContext()),
                                                               transformed.getThisVal());
            auto methodTyped = rewriter.create<mlir_ts::CastOp>(
                loc, mlir_ts::FunctionType::get(rewriter.getContext(), boundFunc.getInputs(), boundFunc.getResults()),
                methodPtr);
            auto boundFuncVal =
                rewriter.create<mlir_ts::CreateBoundFunctionOp>(loc, boundFunc, thisOpaque, methodTyped);
            boundFuncVal->setAttr(BOUND_OBJECT_TYPE_ATTR_NAME,
                                  mlir::TypeAttr::get(thisVirtualSymbolRefOp.getThisVal().getType()));
            if (thisVirtualSymbolRefOp->hasAttr(OWN_BOUND_OWNS_OBJECT_ATTR_NAME))
            {
                boundFuncVal->setAttr(OWN_BOUND_OWNS_OBJECT_ATTR_NAME, rewriter.getUnitAttr());
            }
            if (thisVirtualSymbolRefOp->hasAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME))
            {
                boundFuncVal->setAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME, rewriter.getUnitAttr());
            }
            if (thisVirtualSymbolRefOp->hasAttr(OWN_COUNTED_BOUND_ATTR_NAME))
            {
                boundFuncVal->setAttr(OWN_COUNTED_BOUND_ATTR_NAME, rewriter.getUnitAttr());
            }
            rewriter.replaceOp(thisVirtualSymbolRefOp, ValueRange{boundFuncVal});
        }
        else
        {
            // the sole construction site always passes getBoundFunctionType(...)'s
            // (strongly BoundFunctionType-typed) result, despite the op's TableGen
            // result-type constraint technically allowing more.
            thisVirtualSymbolRefOp->emitError() << TSLANG_CODE(20086) << "unsupported this-virtual symbol reference type";
            return failure();
        }

        return success();
    }
};

// A method of a known class read as a value, not called (`const fn = f.m` on a @final class's
// object): the method bound to its object, as ThisVirtualSymbolRefOpLowering binds the vtable's.
// A call through it was folded into a direct call before this lowering.
struct ThisSymbolRefOpLowering : public TsLlvmPattern<mlir_ts::ThisSymbolRefOp>
{
    using TsLlvmPattern<mlir_ts::ThisSymbolRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ThisSymbolRefOp thisSymbolRefOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto boundFunc = dyn_cast<mlir_ts::BoundFunctionType>(thisSymbolRefOp.getType());
        if (!boundFunc)
        {
            thisSymbolRefOp->emitError() << TSLANG_CODE(20087) << "unsupported this symbol reference type";
            return failure();
        }

        Location loc = thisSymbolRefOp.getLoc();
        auto thisOpaque = rewriter.create<mlir_ts::CastOp>(loc, mlir_ts::OpaqueType::get(rewriter.getContext()),
                                                           transformed.getThisVal());
        auto method = rewriter.create<mlir_ts::SymbolRefOp>(
            loc, mlir_ts::FunctionType::get(rewriter.getContext(), boundFunc.getInputs(), boundFunc.getResults()),
            thisSymbolRefOp.getIdentifierAttr());
        auto ownsObject = thisSymbolRefOp->hasAttr(OWN_BOUND_OWNS_OBJECT_ATTR_NAME);
        auto boundToOwnObject = thisSymbolRefOp->hasAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME);
        auto countedBound = thisSymbolRefOp->hasAttr(OWN_COUNTED_BOUND_ATTR_NAME);
        auto boundFuncVal = rewriter.replaceOpWithNewOp<mlir_ts::CreateBoundFunctionOp>(thisSymbolRefOp, boundFunc, thisOpaque, method);
        boundFuncVal->setAttr(BOUND_OBJECT_TYPE_ATTR_NAME, mlir::TypeAttr::get(thisSymbolRefOp.getThisVal().getType()));
        if (ownsObject)
        {
            boundFuncVal->setAttr(OWN_BOUND_OWNS_OBJECT_ATTR_NAME, rewriter.getUnitAttr());
        }
        if (countedBound)
        {
            boundFuncVal->setAttr(OWN_COUNTED_BOUND_ATTR_NAME, rewriter.getUnitAttr());
        }
        if (boundToOwnObject)
        {
            boundFuncVal->setAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME, rewriter.getUnitAttr());
        }
        return success();
    }
};

struct InterfaceSymbolRefOpLowering : public TsLlvmPattern<mlir_ts::InterfaceSymbolRefOp>
{
    using TsLlvmPattern<mlir_ts::InterfaceSymbolRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::InterfaceSymbolRefOp interfaceSymbolRefOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        assert(interfaceSymbolRefOp.getIndex() != -1);

        Location loc = interfaceSymbolRefOp.getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(interfaceSymbolRefOp, rewriter);
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto fieldLLVMTypeRef = tch.convertType(interfaceSymbolRefOp.getType());

        auto isOptional = interfaceSymbolRefOp.getOptional().has_value() && interfaceSymbolRefOp.getOptional().value();

        auto vtable = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), transformed.getInterfaceVal(),
                                                            MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));
        auto thisVal = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), transformed.getInterfaceVal(),
                                                             MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));

        // the vtable starts with its header, the implementer's type tag and `.instanceOf` - see
        // INTERFACE_VTABLE_HEADER_SLOTS
        mlir::Value methodOrFieldPtr;
        if (auto finalInterface = interfaceSymbolRefOp->getAttrOfType<mlir::StringAttr>(FINAL_INTERFACE_ATTR_NAME))
        {
            // a method of a @final interface: the same read of the slot, the vtable indexed as an
            // array of a struct named for the interface, which tells SpeculativeDirectCallPass that
            // the vtable is one of that interface's (FINAL_INTERFACE_IR_PREFIX)
            auto slotType = LLVM::LLVMStructType::getIdentified(
                rewriter.getContext(), (llvm::Twine(FINAL_INTERFACE_IR_PREFIX) + finalInterface.getValue()).str());
            if (!slotType.isInitialized())
            {
                (void)slotType.setBody({th.getPtrType()}, false);
            }

            auto index = clh.createI32ConstantOf(interfaceSymbolRefOp.getIndex() + INTERFACE_VTABLE_HEADER_SLOTS);
            auto slotPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), slotType, vtable, ValueRange{index});
            methodOrFieldPtr = rewriter.create<LLVM::LoadOp>(loc, th.getPtrType(), slotPtr);
        }
        else
        {
            methodOrFieldPtr = rewriter.create<mlir_ts::VTableOffsetRefOp>(
                loc, th.getPtrType(), vtable, interfaceSymbolRefOp.getIndex() + INTERFACE_VTABLE_HEADER_SLOTS);
        }

        // a write of a function-typed field (`h.f = g`, not optional): the class field a tagged slot's cell
        // names, or null where nothing can be written - a method's cell (field offset -1), or an untagged
        // slot, an object literal's field holding a function that takes the object as its `this`
        if (interfaceSymbolRefOp->hasAttr(INTERFACE_FUNCTION_FIELD_WRITE_ATTR))
        {
            auto intPtrType = rewriter.getIntegerType(tsLlvmContext->compileOptions.sizeBits());
            auto slotValue = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, methodOrFieldPtr);
            auto tag = rewriter.create<LLVM::ConstantOp>(loc, intPtrType,
                                                         rewriter.getIntegerAttr(intPtrType, INTERFACE_METHOD_CELL_TAG));
            auto tagBit = rewriter.create<LLVM::AndOp>(loc, intPtrType, slotValue, tag);
            auto zero = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, 0));
            mlir::Value isMethodCell = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, tagBit, zero);
            // (an optional field the object has no place for: -1, which has the tag's bit)
            if (isOptional)
            {
                auto missing = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, -1));
                auto isPresent = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, slotValue, missing);
                isMethodCell = rewriter.create<LLVM::AndOp>(loc, isMethodCell, isPresent);
            }

            auto classFieldAddrFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                // the cell is {method, flag offset, field offset}
                auto cellInt = rewriter.create<LLVM::SubOp>(loc, intPtrType, slotValue, tag);
                auto cellAddr = rewriter.create<LLVM::IntToPtrOp>(loc, th.getPtrType(), cellInt.getResult());
                auto cellLLVMType = LLVM::LLVMStructType::getLiteral(
                    rewriter.getContext(), {th.getPtrType(), intPtrType, intPtrType}, false);
                auto fieldOffsetPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), cellLLVMType, cellAddr,
                                                                   ArrayRef<LLVM::GEPArg>{0, 2});
                auto fieldOffset = rewriter.create<LLVM::LoadOp>(loc, intPtrType, fieldOffsetPtr);
                auto negative1 = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, -1));
                auto isWritable = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, fieldOffset, negative1);
                auto thisInt = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, thisVal);
                auto fieldInt = rewriter.create<LLVM::AddOp>(loc, intPtrType, thisInt, fieldOffset);
                auto fieldPtr = rewriter.create<LLVM::IntToPtrOp>(loc, fieldLLVMTypeRef, fieldInt.getResult());
                auto nullAddr = rewriter.create<LLVM::ZeroOp>(loc, fieldLLVMTypeRef);
                return rewriter.create<LLVM::SelectOp>(loc, isWritable, fieldPtr, nullAddr);
            };
            auto nullAddrFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                return rewriter.create<LLVM::ZeroOp>(loc, fieldLLVMTypeRef);
            };

            auto fieldAddr = clh.conditionalExpressionLowering(loc, fieldLLVMTypeRef, isMethodCell, classFieldAddrFunc,
                                                               nullAddrFunc);
            rewriter.replaceOp(interfaceSymbolRefOp, ValueRange{fieldAddr});
            return success();
        }

        if (auto boundFunc = dyn_cast<mlir_ts::BoundFunctionType>(interfaceSymbolRefOp.getType()))
        {
            mlir::Value thisValEffective = thisVal;
            if (isOptional)
            {
                // an optional (`?`) interface method the object literal doesn't provide
                // is patched with a -1 sentinel in the vtable slot (see
                // mlirGenObjectVirtualTableDefinitionForInterface's missing-method
                // branch), same convention as the FIELD case below. Select a null
                // `this` when the slot is that sentinel, so the resulting bound_func
                // has a null `this` pointer - a real bound method's `this` is never
                // null - giving a later undefined-comparison something concrete to
                // check instead of always reading as "present". A branchless
                // LLVM::SelectOp is used here rather than CodeLogicHelper's
                // conditionalExpressionLowering (block-splitting control flow) since
                // this pattern - used successfully elsewhere in this file, e.g.
                // ValueOrDefaultOpLowering - is simpler and carries no risk of a
                // malformed/dangling basic block.
                // Both sides take the target width from compileOptions, not from the type converter's data layout, which is not yet target-derived.
                auto intPtrType = rewriter.getIntegerType(tsLlvmContext->compileOptions.sizeBits());
                auto negative1 = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, -1));
                auto methodOrFieldIntPtrValue = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, methodOrFieldPtr);
                auto isMissing =
                    rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, methodOrFieldIntPtrValue, negative1);
                auto nullThisVal = rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
                thisValEffective = rewriter.create<LLVM::SelectOp>(loc, isMissing, nullThisVal, thisVal);
            }

            // (under own, a method value --own-fallback=count counts, OWN_COUNTED_BOUND_ATTR_NAME, takes the tag as under
            // rc, below: its retains are extra owners of the object, its releases give them back through the tag)
            if (!tsLlvmContext->compileOptions.isRefCounted() && !interfaceSymbolRefOp->hasAttr(OWN_COUNTED_BOUND_ATTR_NAME))
            {
                auto thisOpaque = rewriter.create<mlir_ts::CastOp>(
                    loc, mlir_ts::OpaqueType::get(rewriter.getContext()), thisValEffective);
                auto methodTypedPtr = rewriter.create<mlir_ts::CastOp>(
                    loc, mlir_ts::FunctionType::get(rewriter.getContext(), boundFunc.getInputs(), boundFunc.getResults()),
                    methodOrFieldPtr);
                auto boundFuncVal =
                    rewriter.create<mlir_ts::CreateBoundFunctionOp>(loc, boundFunc, thisOpaque, methodTypedPtr);
                rewriter.replaceOp(interfaceSymbolRefOp, ValueRange{boundFuncVal});
                return success();
            }

            // Under rc a method bound to an object counts it through the object's type tag
            // (getBoundObjectTypeTag), and a receiver of the bound value - `c = ix.get` - holds the
            // object. Bound through an interface, the object's type is not known here, so the bound
            // value had no tag, counted nothing, and `c()` ran on a freed object once the interface
            // went. The interface's vtable carries the tag of what it points at (INTERFACE_VTABLE_TYPE_SLOT),
            // and the bound value takes that one: null for a missing optional method, whose `this` is.
            // The method's slot is read out of the same vtable, so it is not a null one.
            // (none for one stored into a field of the object the interface shows: it holds it weakly -
            // BOUND_TO_OWN_OBJECT_ATTR_NAME, OwnedReturnConsumptionPass's weakBoundMethodsOnOwnObject)
            mlir::Value tag = interfaceSymbolRefOp->hasAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME)
                                  ? rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType()).getResult()
                                  : rewriter.create<mlir_ts::VTableOffsetRefOp>(loc, th.getPtrType(), vtable, INTERFACE_VTABLE_TYPE_SLOT).getResult();
            if (isOptional)
            {
                auto isNullThis = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, thisValEffective,
                                                                rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType()));
                tag = rewriter.create<LLVM::SelectOp>(loc, isNullThis, rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType()), tag);
            }

            // built here as CreateBoundFunctionOpLowering builds it, rather than over a
            // ts.CreateBoundFunction still waiting for its own conversion
            auto structVal = rewriter.create<LLVM::UndefOp>(loc, tch.convertType(boundFunc));
            auto structVal2 = rewriter.create<LLVM::InsertValueOp>(loc, structVal, methodOrFieldPtr,
                                                                   MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));
            auto structVal3 = rewriter.create<LLVM::InsertValueOp>(loc, structVal2, thisValEffective,
                                                                   MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));
            auto structVal4 = rewriter.create<LLVM::InsertValueOp>(loc, structVal3, tag,
                                                                   MLIRHelper::getStructIndex(rewriter, CLOSURE_TYPE_INDEX));
            rewriter.replaceOp(interfaceSymbolRefOp, ValueRange{structVal4});
        }
        else
        {
            auto calcFieldTotalAddrFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                // BoundRef
                auto p1 = rewriter.create<LLVM::PtrToIntOp>(loc, llvmIndexType, thisVal);
                auto p2 = rewriter.create<LLVM::PtrToIntOp>(loc, llvmIndexType, methodOrFieldPtr);
                auto padded = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, p1, p2);
                auto typedPtr = rewriter.create<LLVM::IntToPtrOp>(loc, fieldLLVMTypeRef, padded.getResult());

                // no need to BoundRef
                // auto boundRefVal = rewriter.create<mlir_ts::CreateBoundRefOp>(loc, thisVal, typedPtr);
                return typedPtr;
            };

            // a function-typed field's slot tagged INTERFACE_METHOD_CELL_TAG: a class fills the field with a
            // method, or a class or object with a thunk calling its field, and the slot is the address of the
            // cell holding it. Tested ahead of
            // INTERFACE_OPTIONAL_STORAGE_TAG, which a cell's address can carry on a 32-bit target.
            // With checkPresence (a read of an optional field), the cell's flag offset decides: -1 is
            // present, any other is the offset from `this` of the instance's flag, and a clear flag reads
            // as absent (a null address).
            auto fieldRefType = dyn_cast<mlir_ts::RefType>(interfaceSymbolRefOp.getType());
            auto isFunctionField = fieldRefType && isa<mlir_ts::FunctionType>(fieldRefType.getElementType());
            auto orMethodCell = [&](std::function<mlir::Value(OpBuilder &, Location)> offsetAddrFunc, bool checkPresence) {
                return [&, offsetAddrFunc, checkPresence](OpBuilder &builder, Location location) -> mlir::Value {
                    auto intPtrType = rewriter.getIntegerType(tsLlvmContext->compileOptions.sizeBits());
                    auto slotValue = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, methodOrFieldPtr);
                    auto tag = rewriter.create<LLVM::ConstantOp>(
                        loc, intPtrType, rewriter.getIntegerAttr(intPtrType, INTERFACE_METHOD_CELL_TAG));
                    auto tagBit = rewriter.create<LLVM::AndOp>(loc, intPtrType, slotValue, tag);
                    auto zero = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, 0));
                    auto isMethodCell = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, tagBit, zero);
                    auto methodCellAddrFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                        auto cellInt = rewriter.create<LLVM::SubOp>(loc, intPtrType, slotValue, tag);
                        mlir::Value cellAddr = rewriter.create<LLVM::IntToPtrOp>(loc, fieldLLVMTypeRef, cellInt.getResult());
                        if (!checkPresence)
                        {
                            return cellAddr;
                        }

                        // the cell is {method, flag offset, field offset}
                        auto cellLLVMType = LLVM::LLVMStructType::getLiteral(
                            rewriter.getContext(), {th.getPtrType(), intPtrType, intPtrType}, false);
                        auto flagOffsetPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), cellLLVMType, cellAddr,
                                                                          ArrayRef<LLVM::GEPArg>{0, 1});
                        auto flagOffset = rewriter.create<LLVM::LoadOp>(loc, intPtrType, flagOffsetPtr);
                        auto negative1 =
                            rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, -1));
                        auto alwaysPresent =
                            rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, flagOffset, negative1);
                        auto cellAddrFunc = [&](OpBuilder &builder, Location location) -> mlir::Value { return cellAddr; };
                        auto instanceFlagAddrFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                            auto thisInt = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, thisVal);
                            auto flagInt = rewriter.create<LLVM::AddOp>(loc, intPtrType, thisInt, flagOffset);
                            auto flagPtr = rewriter.create<LLVM::IntToPtrOp>(loc, th.getPtrType(), flagInt.getResult());
                            auto hasValue = rewriter.create<LLVM::LoadOp>(loc, rewriter.getI1Type(), flagPtr);
                            auto nullAddr = rewriter.create<LLVM::ZeroOp>(loc, fieldLLVMTypeRef);
                            return rewriter.create<LLVM::SelectOp>(loc, hasValue, cellAddr, nullAddr);
                        };

                        // the flag is loaded only when there is one
                        return clh.conditionalExpressionLowering(loc, fieldLLVMTypeRef, alwaysPresent, cellAddrFunc,
                                                                 instanceFlagAddrFunc);
                    };

                    return clh.conditionalExpressionLowering(loc, fieldLLVMTypeRef, isMethodCell, methodCellAddrFunc,
                                                             offsetAddrFunc);
                };
            };

            mlir::Value fieldAddr;
            if (isOptional)
            {
                auto nullAddrFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                    auto typedPtr = rewriter.create<LLVM::ZeroOp>(loc, fieldLLVMTypeRef);
                    // a write the setter takes (StoreOpLowering): a place there is, which is not null
                    if (!isFunctionField && interfaceSymbolRefOp->hasAttr(INTERFACE_OPTIONAL_WRITE_ATTR))
                    {
                        auto sizeBits = tsLlvmContext->compileOptions.sizeBits();
                        auto intPtrType = rewriter.getIntegerType(sizeBits);
                        auto missing = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, -1));
                        auto slotValue = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, methodOrFieldPtr);
                        auto isMissing = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, slotValue, missing);
                        return rewriter.create<LLVM::SelectOp>(loc, isMissing, typedPtr, thisVal);
                    }

                    return typedPtr;
                };

                // Both sides take the target width from compileOptions, not from the type converter's data layout, which is not yet target-derived.
                auto sizeBits = tsLlvmContext->compileOptions.sizeBits();
                auto intPtrType = rewriter.getIntegerType(sizeBits);
                auto negative1 = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, -1));
                auto methodOrFieldIntPtrValue = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, methodOrFieldPtr);
                auto writesOptional = interfaceSymbolRefOp->hasAttr(INTERFACE_OPTIONAL_WRITE_ATTR);
                mlir::Value condVal;
                if (isFunctionField)
                {
                    condVal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, methodOrFieldIntPtrValue, negative1);
                }
                else
                {
                    // missing, or the cell of accessors: neither is a place (INTERFACE_OPTIONAL_ACCESSOR_CELL_TAG)
                    auto isWasm = tsLlvmContext->compileOptions.isWasm;
                    auto cellTag = llvm::APInt(sizeBits, INTERFACE_OPTIONAL_ACCESSOR_CELL_TAG(sizeBits, isWasm));
                    if (cellTag.isSignMask())
                    {
                        condVal = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, methodOrFieldIntPtrValue,
                                                                rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, 0)));
                    }
                    else
                    {
                        auto cellTagValue = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, cellTag));
                        condVal = rewriter.create<LLVM::ICmpOp>(
                            loc, LLVM::ICmpPredicate::eq,
                            rewriter.create<LLVM::AndOp>(loc, intPtrType, methodOrFieldIntPtrValue, cellTagValue), cellTagValue);
                    }
                }

                // a slot tagged INTERFACE_OPTIONAL_STORAGE_TAG: the field is stored as optional<T> (a class's `v?: T`),
                // present only when its flag is set. A write through the interface sets the flag (clears it for
                // `= undefined`), marked by MLIRGen with INTERFACE_OPTIONAL_WRITE_ATTR.
                auto writeAttr = interfaceSymbolRefOp->getAttrOfType<mlir::BoolAttr>(INTERFACE_OPTIONAL_WRITE_ATTR);
                auto storedAsOptionalAddrFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                    auto tag = rewriter.create<LLVM::ConstantOp>(
                        loc, intPtrType, rewriter.getIntegerAttr(intPtrType, INTERFACE_OPTIONAL_STORAGE_TAG(sizeBits)));
                    auto offset = rewriter.create<LLVM::SubOp>(loc, intPtrType, methodOrFieldIntPtrValue, tag);
                    auto thisInt = rewriter.create<LLVM::PtrToIntOp>(loc, intPtrType, thisVal);
                    auto addrInt = rewriter.create<LLVM::AddOp>(loc, intPtrType, thisInt, offset);
                    mlir::Value addr = rewriter.create<LLVM::IntToPtrOp>(loc, fieldLLVMTypeRef, addrInt.getResult());

                    auto valueType = mlir::cast<mlir_ts::RefType>(interfaceSymbolRefOp.getType()).getElementType();
                    auto optionalLLVMType = tch.convertType(mlir_ts::OptionalType::get(valueType));
                    auto flagPtr = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), optionalLLVMType, addr,
                                                                ArrayRef<LLVM::GEPArg>{0, OPTIONAL_HASVALUE_INDEX});
                    if (writeAttr)
                    {
                        auto flagValue = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI1Type(),
                                                                           rewriter.getBoolAttr(writeAttr.getValue()));
                        rewriter.create<LLVM::StoreOp>(loc, flagValue, flagPtr);
                        return addr;
                    }

                    auto hasValue = rewriter.create<LLVM::LoadOp>(loc, rewriter.getI1Type(), flagPtr);
                    auto nullAddr = rewriter.create<LLVM::ZeroOp>(loc, fieldLLVMTypeRef);
                    return rewriter.create<LLVM::SelectOp>(loc, hasValue, addr, nullAddr);
                };

                auto presentAddrFunc = [&](OpBuilder &builder, Location location) -> mlir::Value {
                    auto tag = rewriter.create<LLVM::ConstantOp>(
                        loc, intPtrType, rewriter.getIntegerAttr(intPtrType, INTERFACE_OPTIONAL_STORAGE_TAG(sizeBits)));
                    auto tagBit = rewriter.create<LLVM::AndOp>(loc, intPtrType, methodOrFieldIntPtrValue, tag);
                    auto zero = rewriter.create<LLVM::ConstantOp>(loc, intPtrType, rewriter.getIntegerAttr(intPtrType, 0));
                    auto isStoredAsOptional = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, tagBit, zero);
                    return clh.conditionalExpressionLowering(loc, fieldLLVMTypeRef, isStoredAsOptional,
                                                             storedAsOptionalAddrFunc, calcFieldTotalAddrFunc);
                };

                // an optional function-typed field is only read (a write is refused in MLIRGen), so the
                // presence check always applies
                auto presentOrMethodCellAddrFunc = orMethodCell(presentAddrFunc, true);
                auto result = clh.conditionalExpressionLowering(
                    loc, fieldLLVMTypeRef, condVal, nullAddrFunc,
                    isFunctionField ? mlir::function_ref<mlir::Value(OpBuilder &, Location)>(presentOrMethodCellAddrFunc)
                                    : mlir::function_ref<mlir::Value(OpBuilder &, Location)>(presentAddrFunc));
                fieldAddr = result;
            }
            else if (isFunctionField)
            {
                fieldAddr = orMethodCell(calcFieldTotalAddrFunc, false)(rewriter, loc);
            }
            else
            {
                auto typedPtr = calcFieldTotalAddrFunc(rewriter, loc);
                fieldAddr = typedPtr;
            }

            rewriter.replaceOp(interfaceSymbolRefOp, ValueRange{fieldAddr});
        }

        return success();
    }
};

struct NewInterfaceOpLowering : public TsLlvmPattern<mlir_ts::NewInterfaceOp>
{
    using TsLlvmPattern<mlir_ts::NewInterfaceOp>::TsLlvmPattern;

    // { vtable, this }: the runtime type tag of what `this` points at is the vtable's, made for
    // that type (INTERFACE_VTABLE_TYPE_SLOT, mlirGenInterfaceVTableTypeTag)
    LogicalResult matchAndRewrite(mlir_ts::NewInterfaceOp newInterfaceOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        Location loc = newInterfaceOp.getLoc();

        TypeConverterHelper tch(getTypeConverter());

        auto llvmInterfaceType = tch.convertType(newInterfaceOp.getType());

        auto structVal = rewriter.create<LLVM::UndefOp>(loc, llvmInterfaceType);
        auto structVal2 = rewriter.create<LLVM::InsertValueOp>(
            loc, structVal, transformed.getInterfaceVTable(), MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));
        auto structVal3 = rewriter.create<LLVM::InsertValueOp>(loc, structVal2, transformed.getThisVal(),
                                                               MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));

        rewriter.replaceOp(newInterfaceOp, ValueRange{structVal3});

        return success();
    }
};

struct ExtractInterfaceThisOpLowering : public TsLlvmPattern<mlir_ts::ExtractInterfaceThisOp>
{
    using TsLlvmPattern<mlir_ts::ExtractInterfaceThisOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ExtractInterfaceThisOp extractInterfaceThisOp,
                                  Adaptor transformed, ConversionPatternRewriter &rewriter) const final
    {
        

        // TODO: hack, if NullOp, return null

        Location loc = extractInterfaceThisOp.getLoc();

        TypeHelper th(rewriter);
        CodeLogicHelper clh(extractInterfaceThisOp, rewriter);

        LLVM_DEBUG(llvm::dbgs() << "\n!! ExtractInterfaceThis from: " << extractInterfaceThisOp.getInterfaceVal() << "\n");

        auto vtable = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), transformed.getInterfaceVal(),
                                                            MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));

        rewriter.replaceOp(extractInterfaceThisOp, ValueRange{vtable});

        return success();
    }
};

struct ExtractInterfaceVTableOpLowering : public TsLlvmPattern<mlir_ts::ExtractInterfaceVTableOp>
{
    using TsLlvmPattern<mlir_ts::ExtractInterfaceVTableOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ExtractInterfaceVTableOp extractInterfaceVTableOp,
                                  Adaptor transformed, ConversionPatternRewriter &rewriter) const final
    {
        

        // TODO: hack, if NullOp, return null

        Location loc = extractInterfaceVTableOp.getLoc();

        TypeHelper th(rewriter);
        CodeLogicHelper clh(extractInterfaceVTableOp, rewriter);

        LLVM_DEBUG(llvm::dbgs() << "\n!! ExtractInterfaceVTable from: " << transformed.getInterfaceVal()
                                << "\n");

        auto vtable = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), transformed.getInterfaceVal(),
                                                            MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));

        rewriter.replaceOp(extractInterfaceVTableOp, ValueRange{vtable});

        return success();
    }
};

struct LoadBoundRefOpLowering : public TsLlvmPattern<mlir_ts::LoadBoundRefOp>
{
    using TsLlvmPattern<mlir_ts::LoadBoundRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::LoadBoundRefOp loadBoundRefOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        auto loc = loadBoundRefOp.getLoc();

        TypeHelper th(rewriter);
        CodeLogicHelper clh(loadBoundRefOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());

        auto boundRefType = cast<mlir_ts::BoundRefType>(loadBoundRefOp.getReference().getType());

        auto llvmType = tch.convertType(boundRefType.getElementType());
        auto ptrType = th.getPtrType();

        auto thisVal = rewriter.create<LLVM::ExtractValueOp>(loc, ptrType, transformed.getReference(),
                                                             MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));
        auto valueRefVal = rewriter.create<LLVM::ExtractValueOp>(loc, ptrType, transformed.getReference(),
                                                                 MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));

        // atomic access attrs
        auto alignment = 0;
        auto isVolatile = false;
        auto isNonTemporal = false;
        auto isInvariant = false;
        auto ordering = LLVM::AtomicOrdering::not_atomic;
        StringRef syncscope = {};

        if (auto atomicAttr = loadBoundRefOp->getAttrOfType<mlir::BoolAttr>(ATOMIC_ATTR_NAME))
        {
            if (atomicAttr.getValue()) 
            {
                auto orderingAttr = loadBoundRefOp->getAttrOfType<mlir::IntegerAttr>(ORDERING_ATTR_NAME);
                auto syncScopeAttr = loadBoundRefOp->getAttrOfType<mlir::StringAttr>(SYNCSCOPE_ATTR_NAME);
                if (orderingAttr && syncScopeAttr)
                {
                    ordering = (LLVM::AtomicOrdering) orderingAttr.getValue().getZExtValue();
                    if (ordering == LLVM::AtomicOrdering::release || ordering == LLVM::AtomicOrdering::acq_rel)
                    {
                        ordering = LLVM::AtomicOrdering::acquire;
                    }

                    syncscope = syncScopeAttr.getValue();
                    LLVMTypeConverterHelper ltch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));
                    alignment = ltch.getTypeAlignSizeInBits(llvmType);
                }
            }
        }

        if (auto volatileAttr = loadBoundRefOp->getAttrOfType<mlir::BoolAttr>(VOLATILE_ATTR_NAME))
        {
            isVolatile = volatileAttr.getValue();
        }

        mlir::Value loadedValue = rewriter.create<LLVM::LoadOp>(loc, llvmType, valueRefVal, alignment, isVolatile, isNonTemporal, isInvariant, /*isInvariantGroup*/ false, ordering, syncscope);

        if (auto funcType = dyn_cast<mlir_ts::FunctionType>(boundRefType.getElementType()))
        {
            auto boundMethodOp =
                rewriter.create<mlir_ts::CreateBoundFunctionOp>(loc, loadBoundRefOp.getType(), thisVal, loadedValue);
            // the object literal's box the method was read out of (LoadOpLowering)
            for (auto name : {BOUND_OBJECT_TYPE_ATTR_NAME, BOUND_TO_OWN_OBJECT_ATTR_NAME})
            {
                if (auto attr = loadBoundRefOp->getAttr(name))
                {
                    boundMethodOp->setAttr(name, attr);
                }
            }

            mlir::Value boundMethodValue = boundMethodOp;

            LLVM_DEBUG(llvm::dbgs() << "\n!! LoadOp Bound Ref: LLVM Type :" << tch.convertType(loadBoundRefOp.getType())
                                    << "\n";);

            rewriter.replaceOp(loadBoundRefOp, boundMethodValue);
        }
        else
        {
            rewriter.replaceOp(loadBoundRefOp, loadedValue);
        }

        return success();
    }
};

struct StoreBoundRefOpLowering : public TsLlvmPattern<mlir_ts::StoreBoundRefOp>
{
    using TsLlvmPattern<mlir_ts::StoreBoundRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::StoreBoundRefOp storeBoundRefOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        auto loc = storeBoundRefOp.getLoc();

        TypeHelper th(rewriter);
        CodeLogicHelper clh(storeBoundRefOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());

        auto boundRefType = cast<mlir_ts::BoundRefType>(storeBoundRefOp.getReference().getType());

        auto llvmType = tch.convertType(boundRefType.getElementType());
        auto llvmRefType = th.getPtrType();

        auto valueRefVal = rewriter.create<LLVM::ExtractValueOp>(loc, llvmRefType, transformed.getReference(),
                                                                 MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));

        // atomic attributes
        auto alignment = 0;
        auto isVolatile = false;
        auto isNonTemporal = false;
        auto ordering = LLVM::AtomicOrdering::not_atomic;
        StringRef syncscope = {};

        if (auto atomicAttr = storeBoundRefOp->getAttrOfType<mlir::BoolAttr>(ATOMIC_ATTR_NAME))
        {
            if (atomicAttr.getValue()) 
            {
                auto orderingAttr = storeBoundRefOp->getAttrOfType<mlir::IntegerAttr>(ORDERING_ATTR_NAME);
                auto syncScopeAttr = storeBoundRefOp->getAttrOfType<mlir::StringAttr>(SYNCSCOPE_ATTR_NAME);
                if (orderingAttr && syncScopeAttr)
                {
                    ordering = (LLVM::AtomicOrdering) orderingAttr.getValue().getZExtValue();
                    if (ordering == LLVM::AtomicOrdering::acquire || ordering == LLVM::AtomicOrdering::acq_rel)
                    {
                        ordering = LLVM::AtomicOrdering::release;
                    }

                    syncscope = syncScopeAttr.getValue();
                    LLVMTypeConverterHelper ltch(static_cast<const LLVMTypeConverter *>(getTypeConverter()));
                    alignment = ltch.getTypeAlignSizeInBits(transformed.getValue().getType());
                }
            }
        }

        if (auto volatileAttr = storeBoundRefOp->getAttrOfType<mlir::BoolAttr>(VOLATILE_ATTR_NAME))
        {
            isVolatile = volatileAttr.getValue();
        } 

        rewriter.replaceOpWithNewOp<LLVM::StoreOp>(storeBoundRefOp, transformed.getValue(), valueRefVal, alignment, isVolatile, isNonTemporal, /*isInvariantGroup*/ false, ordering, syncscope);
        return success();
    }
};

struct CreateBoundRefOpLowering : public TsLlvmPattern<mlir_ts::CreateBoundRefOp>
{
    using TsLlvmPattern<mlir_ts::CreateBoundRefOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CreateBoundRefOp createBoundRefOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = createBoundRefOp.getLoc();

        TypeHelper th(rewriter);
        CodeLogicHelper clh(createBoundRefOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());

        auto llvmBoundRefType = tch.convertType(createBoundRefOp.getType());

        auto structVal = rewriter.create<mlir_ts::UndefOp>(loc, llvmBoundRefType);
        auto structVal2 = rewriter.create<LLVM::InsertValueOp>(loc, structVal, transformed.getValueRef(),
                                                               MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));
        auto structVal3 = rewriter.create<LLVM::InsertValueOp>(loc, structVal2, transformed.getThisVal(),
                                                               MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));

        rewriter.replaceOp(createBoundRefOp, ValueRange{structVal3});

        return success();
    }
};

struct CreateBoundFunctionOpLowering : public TsLlvmPattern<mlir_ts::CreateBoundFunctionOp>
{
    using TsLlvmPattern<mlir_ts::CreateBoundFunctionOp>::TsLlvmPattern;

    // The runtime type tag of the capture box, for CLOSURE_TYPE_INDEX.
    //
    // Only for a closure MLIRGen marked as owning its `this`. A bound method's receiver belongs to
    // whoever holds the object: it gets the object's own tag under rc (getBoundObjectTypeTag), so
    // a receiver of `obj.m` holds a reference to `obj`, and a null tag elsewhere.
    //
    // The box arrives as a `ref` to its tuple, which owns nothing by itself (a reference into
    // storage is not ownership). What has to be released is the block, so the tag names the
    // ObjectType over that tuple: its routine decrefs, releases whatever the box holds, and
    // frees - which is exactly what a capture box needs.
    mlir::Value getCaptureTypeTag(mlir_ts::CreateBoundFunctionOp createBoundFunctionOp,
                                  ConversionPatternRewriter &rewriter) const
    {
        TypeHelper th(rewriter);
        auto loc = createBoundFunctionOp.getLoc();
        auto nullTag = [&]() -> mlir::Value { return rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType()); };

        // (one given as another function type counts the same box: ADAPTED_CLOSURE_ATTR_NAME)
        auto adapted = createBoundFunctionOp->hasAttr(ADAPTED_CLOSURE_ATTR_NAME) && tsLlvmContext->compileOptions.isRefCounted() &&
                       tsLlvmContext->compileOptions.memoryModel != MemoryModelOwn;
        if (!createBoundFunctionOp->hasAttr(OWNS_CAPTURE_ATTR_NAME) && !adapted)
        {
            return getBoundObjectTypeTag(createBoundFunctionOp, rewriter);
        }

        auto captureRefType = dyn_cast<mlir_ts::RefType>(createBoundFunctionOp.getThisVal().getType());
        if (!captureRefType || !isa<mlir_ts::TupleType>(captureRefType.getElementType()))
        {
            return nullTag();
        }

        auto boxType = mlir_ts::ObjectType::get(captureRefType.getElementType());

        TypeOfOpHelper toh(rewriter);
        auto name = toh.typeOfAsString(boxType);
        if (name.empty())
        {
            return nullTag();
        }

        // generated first: the descriptor's initializer takes their addresses.
        //
        // The box has routines of its own rather than an object's, because a captured
        // variable's field holds the address of that variable's *cell* - a heap block the box
        // co-owns - and a RefType field owns nothing anywhere else in the compiler. Keyed by
        // the capture's `ref<tuple<..>>` for the same reason, so neither the routines nor the
        // descriptor can be reused for a plain object of the same shape.
        //
        // Under own, a closure that does not escape borrows what its box holds
        // (OWN_BORROWS_CAPTURES_ATTR_NAME), so its routine frees the box and nothing else.
        OwnershipRoutineLogic orl(createBoundFunctionOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto borrows = tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn &&
                       createBoundFunctionOp->hasAttr(OWN_BORROWS_CAPTURES_ATTR_NAME);
        auto releaseRoutineName = borrows ? orl.getOrCreateCaptureBoxFreeRoutine(captureRefType)
                                          : orl.getOrCreateCaptureBoxReleaseRoutine(captureRefType);
        // under own nothing retains: see TypeDescriptorOpLowering
        auto retainRoutineName = tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn
                                     ? std::string()
                                     : orl.getOrCreateCaptureBoxRetainRoutine(captureRefType);
        auto shareRoutineName = orl.getOrCreateCaptureBoxShareRoutine(captureRefType);

        LLVMCodeHelper ch(createBoundFunctionOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        return ch.getOrCreateTypeDescriptorName(captureRefType, name, TypeOfOpHelper::typeKindFromName(name),
                                                releaseRoutineName, retainRoutineName, shareRoutineName,
                                                borrows ? "b" : "");
    }

    // Under rc, a method bound to a class object counts that object like an interface over it does
    // (NewInterfaceOpLowering): the tag is the class's, so a `let m = v.get` - or a field, or an
    // element - holds a reference to `v`'s object, and `v = d` no longer frees what `m()` runs on.
    // A bound value is born with no count of its own, as an interface is; only its receivers take
    // one. Under own a bound method owns nothing (a second reference is an error there), and gc and
    // none count nothing, so their tag stays null.
    mlir::Value getBoundObjectTypeTag(mlir_ts::CreateBoundFunctionOp createBoundFunctionOp,
                                      ConversionPatternRewriter &rewriter) const
    {
        TypeHelper th(rewriter);
        auto loc = createBoundFunctionOp.getLoc();
        // a method bound to an object has its `this` cast to an opaque pointer, and the object's
        // type beside it (ThisSymbolRefOpLowering, ThisVirtualSymbolRefOpLowering)
        auto boundType = createBoundFunctionOp->getAttrOfType<mlir::TypeAttr>(BOUND_OBJECT_TYPE_ATTR_NAME);
        auto thisType = boundType ? boundType.getValue() : createBoundFunctionOp.getThisVal().getType();
        // ...and under own one the object moved into (OWN_BOUND_OWNS_OBJECT_ATTR_NAME), whose release
        // frees it
        auto own = tsLlvmContext->compileOptions.memoryModel == MemoryModelOwn;
        auto ownsObject = own && createBoundFunctionOp->hasAttr(OWN_BOUND_OWNS_OBJECT_ATTR_NAME);
        // ...or one --own-fallback=count counts as rc does (OWN_COUNTED_BOUND_ATTR_NAME): its retains are extra owners of
        // the object (retainClosureBoxExtraOwner), its releases give them back through the tag
        auto countedBound = own && createBoundFunctionOp->hasAttr(OWN_COUNTED_BOUND_ATTR_NAME) &&
                            !createBoundFunctionOp->hasAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME);
        // (under rc one stored into a field of the object it is bound to holds the object weakly:
        // BOUND_TO_OWN_OBJECT_ATTR_NAME)
        auto tagged = own ? (ownsObject || countedBound)
                          : tsLlvmContext->compileOptions.isRefCounted() &&
                                !createBoundFunctionOp->hasAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME);
        // A function read out of an interface's function-typed property (`o.fn` where `HasFn { fn: () => number }`, filled
        // by a class method or a literal's function) bound to the interface's object: the object's type is not known
        // here, so the bound value took no tag, counted nothing, and ran on a freed object once the object's other
        // owners went. It takes the tag of what the interface shows from the interface's vtable, as a method read through
        // an interface does (InterfaceSymbolRefOpLowering; USER DECISION 2026-12-13)
        if (auto extractOp = tagged && !boundType ? createBoundFunctionOp.getThisVal().getDefiningOp<mlir_ts::ExtractInterfaceThisOp>()
                                                  : mlir_ts::ExtractInterfaceThisOp())
        {
            auto interfaceVal = rewriter.getRemappedValue(extractOp.getInterfaceVal());
            auto vtable = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), interfaceVal,
                                                                MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));
            return rewriter.create<mlir_ts::VTableOffsetRefOp>(loc, th.getPtrType(), vtable, INTERFACE_VTABLE_TYPE_SLOT);
        }

        if (!tagged || !isa<mlir_ts::ClassType, mlir_ts::ObjectType>(thisType))
        {
            return rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        }

        TypeOfOpHelper toh(rewriter);
        auto name = toh.typeOfAsString(thisType);
        if (name.empty())
        {
            return rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType());
        }

        // generated first: the descriptor's initializer takes their addresses
        OwnershipRoutineLogic orl(createBoundFunctionOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto releaseRoutineName = orl.getOrCreateReleaseRoutine(thisType);
        // under own nothing retains: see TypeDescriptorOpLowering
        auto retainRoutineName = own ? std::string() : orl.getOrCreateRetainRoutine(thisType);
        auto shareRoutineName = orl.getOrCreateShareRoutine(thisType);

        LLVMCodeHelper ch(createBoundFunctionOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        // A descriptor of its own (`b`), not the one of a box of this type (TypeDescriptorOpLowering): it only gives the
        // object back, and that one names the adapters `any` reads keys by, when the module has them - which code
        // nothing runs can bring in or not (#2626), and which this kept in the program
        return ch.getOrCreateTypeDescriptorName(thisType, name, TypeOfOpHelper::typeKindFromName(name), releaseRoutineName,
                                                retainRoutineName, shareRoutineName, "b", TypeOfOpHelper::layoutIdOf(thisType));
    }

    LogicalResult matchAndRewrite(mlir_ts::CreateBoundFunctionOp createBoundFunctionOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = createBoundFunctionOp.getLoc();

        TypeHelper th(rewriter);
        CodeLogicHelper clh(createBoundFunctionOp, rewriter);
        TypeConverterHelper tch(getTypeConverter());

        assert(createBoundFunctionOp.getType());
        assert(isa<mlir_ts::BoundFunctionType>(createBoundFunctionOp.getType()) ||
               isa<mlir_ts::HybridFunctionType>(createBoundFunctionOp.getType()));

        auto llvmBoundFunctionType = tch.convertType(createBoundFunctionOp.getType());

        LLVM_DEBUG(llvm::dbgs() << "\n!! CreateBoundFunction: LLVM Type :" << llvmBoundFunctionType << "\n";);
        LLVM_DEBUG(llvm::dbgs() << "\n!! CreateBoundFunction: Func Type :"
                                << tch.convertType(createBoundFunctionOp.getFunc().getType()) << "\n";);
        LLVM_DEBUG(llvm::dbgs() << "\n!! CreateBoundFunction: This Type :" << createBoundFunctionOp.getThisVal().getType()
                                << "\n";);

        auto structVal = rewriter.create<mlir_ts::UndefOp>(loc, llvmBoundFunctionType);
        auto structVal2 = rewriter.create<LLVM::InsertValueOp>(loc, structVal, transformed.getFunc(),
                                                               MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));
        auto structVal3 = rewriter.create<LLVM::InsertValueOp>(loc, structVal2, transformed.getThisVal(),
                                                               MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));

        // Every bound or hybrid function value in the program is built here, which is what makes
        // the tag safe to read - the same property NewInterface has (§9.31).
        auto structVal4 = rewriter.create<LLVM::InsertValueOp>(
            loc, structVal3, getCaptureTypeTag(createBoundFunctionOp, rewriter),
            MLIRHelper::getStructIndex(rewriter, CLOSURE_TYPE_INDEX));

        rewriter.replaceOp(createBoundFunctionOp, ValueRange{structVal4});

        return success();
    }
};

struct GetThisOpLowering : public TsLlvmPattern<mlir_ts::GetThisOp>
{
    using TsLlvmPattern<mlir_ts::GetThisOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::GetThisOp getThisOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = getThisOp.getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(getThisOp, rewriter);

        auto llvmThisType = tch.convertType(getThisOp.getType());

        mlir::Value thisVal = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), transformed.getBoundFunc(),
                                                                    MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));

        auto thisValCasted = rewriter.create<LLVM::BitcastOp>(loc, llvmThisType, thisVal);

        rewriter.replaceOp(getThisOp, thisValCasted);

        return success();
    }
};

struct GetMethodOpLowering : public TsLlvmPattern<mlir_ts::GetMethodOp>
{
    using TsLlvmPattern<mlir_ts::GetMethodOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::GetMethodOp getMethodOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = getMethodOp.getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        CodeLogicHelper clh(getMethodOp, rewriter);
        CastLogicHelper castLogic(getMethodOp, rewriter, tch, tsLlvmContext->compileOptions);

        auto origType = getMethodOp.getBoundFunc().getType();

        mlir_ts::FunctionType funcType;
        mlir::Type llvmMethodType;
        if (auto boundType = dyn_cast<mlir_ts::BoundFunctionType>(origType))
        {
            funcType = mlir_ts::FunctionType::get(rewriter.getContext(), boundType.getInputs(), boundType.getResults());
            llvmMethodType = tch.convertType(funcType);
        }
        else if (auto hybridType = dyn_cast<mlir_ts::HybridFunctionType>(origType))
        {
            funcType =
                mlir_ts::FunctionType::get(rewriter.getContext(), hybridType.getInputs(), hybridType.getResults());
            llvmMethodType = tch.convertType(funcType);
        }
        else if (auto structType = dyn_cast<LLVM::LLVMStructType>(origType))
        {
            auto ptrType = cast<LLVM::LLVMPointerType>(structType.getBody().front());
            //assert(isa<LLVM::LLVMFunctionType>(ptrType.getElementType()));
            llvmMethodType = ptrType;
        }
        else
        {
            // GetMethodOp's `boundFunc` operand is TableGen-constrained to
            // TypeScript_BoundFunctionLike (BoundFunctionType|HybridFunctionType),
            // enforced by the verifier - the LLVMStructType case above is already
            // stricter than that constraint requires.
            LLVM_DEBUG(llvm::dbgs() << "\n!! GetMethodOp: " << getMethodOp << " result type: " << getMethodOp.getType()
                                    << "\n");
            getMethodOp->emitError() << TSLANG_CODE(20088) << "unsupported bound-function type in GetMethod";
            return failure();
        }

        mlir::Value methodVal = rewriter.create<LLVM::ExtractValueOp>(loc, llvmMethodType, transformed.getBoundFunc(),
                                                                      MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));

        if (methodVal.getType() != getMethodOp.getType())
        {
            methodVal = castLogic.cast(methodVal, methodVal.getType(), getMethodOp.getType());
        }

        rewriter.replaceOp(getMethodOp, ValueRange{methodVal});
        return success();
    }
};

// TODO: review it, i need it for Union type
struct TypeOfOpLowering : public TsLlvmPattern<mlir_ts::TypeOfOp>
{
    using TsLlvmPattern<mlir_ts::TypeOfOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::TypeOfOp typeOfOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeOfOpHelper toh(rewriter);
        auto typeOfValue = toh.typeOfLogic(typeOfOp->getLoc(), transformed.getValue(), typeOfOp.getValue().getType(), tsLlvmContext->compileOptions);

        rewriter.replaceOp(typeOfOp, ValueRange{typeOfValue});
        return success();
    }
};

struct IsTupleOfLayoutOpLowering : public TsLlvmPattern<mlir_ts::IsTupleOfLayoutOp>
{
    using TsLlvmPattern<mlir_ts::IsTupleOfLayoutOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::IsTupleOfLayoutOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op.getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());

        AnyLogic al(op, rewriter, tch, loc, tsLlvmContext->compileOptions);
        TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
        auto layout = tdl.getLayoutFromTag(al.getTypeOfAny(transformed.getValue()));
        auto expected = rewriter.create<LLVM::ConstantOp>(
            loc, th.getI32Type(), rewriter.getI32IntegerAttr((int32_t)TypeOfOpHelper::layoutIdOf(op.getLayoutType())));
        rewriter.replaceOpWithNewOp<LLVM::ICmpOp>(op, LLVM::ICmpPredicate::eq, layout, expected);
        return success();
    }
};

// TYPE_DESCR_CALL of the tag of a box that holds a function
struct AnyCallAdapterOpLowering : public TsLlvmPattern<mlir_ts::AnyCallAdapterOp>
{
    using TsLlvmPattern<mlir_ts::AnyCallAdapterOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AnyCallAdapterOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op.getLoc();

        TypeConverterHelper tch(getTypeConverter());

        AnyLogic al(op, rewriter, tch, loc, tsLlvmContext->compileOptions);
        TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
        rewriter.replaceOp(op, tdl.getCallFromTag(al.getTypeOfAny(transformed.getValue())));
        return success();
    }
};

// TYPE_DESCR_KEYS of the tag of a box
struct AnyKeysAdapterOpLowering : public TsLlvmPattern<mlir_ts::AnyKeysAdapterOp>
{
    using TsLlvmPattern<mlir_ts::AnyKeysAdapterOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AnyKeysAdapterOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op.getLoc();

        TypeConverterHelper tch(getTypeConverter());

        AnyLogic al(op, rewriter, tch, loc, tsLlvmContext->compileOptions);
        TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
        rewriter.replaceOp(op, tdl.getKeysFromTag(al.getTypeOfAny(transformed.getValue())));
        return success();
    }
};

// the keys adapter of an object's actual class: its vtable (the object's first word), the vtable's
// CLASS_VTABLE_MEMBERS_SLOT, the table's `keys` (MEMBERS_NAME); null when that is the function asking
struct ActualClassKeysOpLowering : public TsLlvmPattern<mlir_ts::ActualClassKeysOp>
{
    using TsLlvmPattern<mlir_ts::ActualClassKeysOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ActualClassKeysOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op.getLoc();

        TypeHelper th(rewriter);
        auto ptrType = th.getPtrType();
        auto i32Type = th.getI32Type();

        auto parentFunc = op->getParentOfType<mlir::FunctionOpInterface>();
        if (!parentFunc)
        {
            return failure();
        }

        mlir::Value object = transformed.getObject();
        auto vtable = rewriter.create<LLVM::LoadOp>(loc, ptrType, object);
        auto slot = rewriter.create<LLVM::GEPOp>(loc, ptrType, ptrType, vtable,
                                                 ArrayRef<LLVM::GEPArg>{CLASS_VTABLE_MEMBERS_SLOT});
        auto table = rewriter.create<LLVM::LoadOp>(loc, ptrType, slot);
        auto headerType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {i32Type, i32Type, ptrType, ptrType});
        auto keysPtr = rewriter.create<LLVM::GEPOp>(loc, ptrType, headerType, table, ArrayRef<LLVM::GEPArg>{0, 2});
        mlir::Value keys = rewriter.create<LLVM::LoadOp>(loc, ptrType, keysPtr);

        auto self = rewriter.create<LLVM::AddressOfOp>(loc, ptrType, mlir::SymbolTable::getSymbolName(parentFunc));
        auto isSelf = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, keys, self);
        auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, ptrType);
        rewriter.replaceOpWithNewOp<LLVM::SelectOp>(op, isSelf, nullPtr, keys);
        return success();
    }
};

// a text of an object's actual class: its vtable, the vtable's CLASS_VTABLE_MEMBERS_SLOT, the table's `field`
struct ActualClassTextOpLowering : public TsLlvmPattern<mlir_ts::ActualClassTextOp>
{
    using TsLlvmPattern<mlir_ts::ActualClassTextOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ActualClassTextOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op.getLoc();

        TypeHelper th(rewriter);
        auto ptrType = th.getPtrType();
        auto i32Type = th.getI32Type();

        // (a class value has the vtable itself)
        mlir::Value vtable = isa<mlir_ts::ClassValueType>(op.getObject().getType())
            ? mlir::Value(rewriter.create<LLVM::ExtractValueOp>(loc, ptrType, transformed.getObject(), ArrayRef<int64_t>{0}))
            : mlir::Value(rewriter.create<LLVM::LoadOp>(loc, ptrType, transformed.getObject()));
        auto slot = rewriter.create<LLVM::GEPOp>(loc, ptrType, ptrType, vtable,
                                                 ArrayRef<LLVM::GEPArg>{CLASS_VTABLE_MEMBERS_SLOT});
        auto table = rewriter.create<LLVM::LoadOp>(loc, ptrType, slot);
        auto headerType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(),
                                                           {i32Type, i32Type, ptrType, ptrType, ptrType, ptrType});
        auto textPtr = rewriter.create<LLVM::GEPOp>(loc, ptrType, headerType, table,
                                                    ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(op.getField())});
        rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, ptrType, textPtr);
        return success();
    }
};

// the class value at MEMBERS_HEADER_CLASS_VALUE of the object's member table's header (#1974)
struct ActualClassValueOpLowering : public TsLlvmPattern<mlir_ts::ActualClassValueOp>
{
    using TsLlvmPattern<mlir_ts::ActualClassValueOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ActualClassValueOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op.getLoc();

        TypeHelper th(rewriter);
        auto ptrType = th.getPtrType();
        auto i32Type = th.getI32Type();
        auto classValueType = getTypeConverter()->convertType(op.getType());

        auto vtable = rewriter.create<LLVM::LoadOp>(loc, ptrType, transformed.getObject());
        auto slot = rewriter.create<LLVM::GEPOp>(loc, ptrType, ptrType, vtable,
                                                 ArrayRef<LLVM::GEPArg>{CLASS_VTABLE_MEMBERS_SLOT});
        auto table = rewriter.create<LLVM::LoadOp>(loc, ptrType, slot);
        auto headerType = LLVM::LLVMStructType::getLiteral(
            rewriter.getContext(), {i32Type, i32Type, ptrType, ptrType, ptrType, ptrType, classValueType}, TUPLE_TYPE_PACKED);
        auto valuePtr = rewriter.create<LLVM::GEPOp>(loc, ptrType, headerType, table,
                                                     ArrayRef<LLVM::GEPArg>{0, MEMBERS_HEADER_CLASS_VALUE});
        rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, classValueType, valuePtr);
        return success();
    }
};

// the function at MEMBERS_HEADER_NUMBER of the object's member table's header (#2617)
struct ActualClassNumberOpLowering : public TsLlvmPattern<mlir_ts::ActualClassNumberOp>
{
    using TsLlvmPattern<mlir_ts::ActualClassNumberOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::ActualClassNumberOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op.getLoc();

        TypeHelper th(rewriter);
        auto ptrType = th.getPtrType();
        auto i32Type = th.getI32Type();
        auto classValueType = getTypeConverter()->convertType(MLIRTypeHelper::getClassValueStorageType(rewriter.getContext()));

        auto vtable = rewriter.create<LLVM::LoadOp>(loc, ptrType, transformed.getObject());
        auto slot = rewriter.create<LLVM::GEPOp>(loc, ptrType, ptrType, vtable,
                                                 ArrayRef<LLVM::GEPArg>{CLASS_VTABLE_MEMBERS_SLOT});
        auto table = rewriter.create<LLVM::LoadOp>(loc, ptrType, slot);
        auto headerType = LLVM::LLVMStructType::getLiteral(
            rewriter.getContext(), {i32Type, i32Type, ptrType, ptrType, ptrType, ptrType, classValueType, ptrType}, TUPLE_TYPE_PACKED);
        auto functionPtr = rewriter.create<LLVM::GEPOp>(loc, ptrType, headerType, table,
                                                        ArrayRef<LLVM::GEPArg>{0, MEMBERS_HEADER_NUMBER});
        rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, ptrType, functionPtr);
        return success();
    }
};

// a box on the stack, {size of a pointer, the tag, the object}, as AnyLogic's castToAny lays one out
struct InterfaceObjectBoxOpLowering : public TsLlvmPattern<mlir_ts::InterfaceObjectBoxOp>
{
    using TsLlvmPattern<mlir_ts::InterfaceObjectBoxOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::InterfaceObjectBoxOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op.getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeOfOpHelper toh(rewriter);
        auto ptrType = th.getPtrType();
        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto vtable = rewriter.create<LLVM::ExtractValueOp>(loc, ptrType, transformed.getInterfaceVal(),
                                                            MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));
        auto object = rewriter.create<LLVM::ExtractValueOp>(loc, ptrType, transformed.getInterfaceVal(),
                                                            MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));
        auto tagPtr = rewriter.create<LLVM::GEPOp>(loc, ptrType, ptrType, vtable,
                                                   ArrayRef<LLVM::GEPArg>{INTERFACE_VTABLE_TYPE_SLOT});
        mlir::Value tag = rewriter.create<LLVM::LoadOp>(loc, ptrType, tagPtr);
        auto noTag = rewriter.create<mlir_ts::DialectCastOp>(
            loc, ptrType, toh.typeOfLogic(loc, mlir_ts::UndefinedType::get(rewriter.getContext())));
        auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, tag, rewriter.create<LLVM::ZeroOp>(loc, ptrType));
        tag = rewriter.create<LLVM::SelectOp>(loc, isNull, noTag, tag);

        LLVMCodeHelperBase ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        auto boxType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {llvmIndexType, ptrType, ptrType}, false);
        auto box = ch.Alloca(boxType, 1);
        auto size = rewriter.create<mlir_ts::DialectCastOp>(
            loc, llvmIndexType, rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), ptrType));
        auto fieldAddress = [&](int index) {
            return rewriter.create<LLVM::GEPOp>(loc, ptrType, boxType, box, ArrayRef<LLVM::GEPArg>{0, index});
        };
        rewriter.create<LLVM::StoreOp>(loc, size, fieldAddress(ANY_SIZE));
        rewriter.create<LLVM::StoreOp>(loc, tag, fieldAddress(ANY_TYPE));
        rewriter.create<LLVM::StoreOp>(loc, object, fieldAddress(ANY_DATA));
        rewriter.replaceOp(op, box);
        return success();
    }
};

struct IsTypeTagOfOpLowering : public TsLlvmPattern<mlir_ts::IsTypeTagOfOp>
{
    using TsLlvmPattern<mlir_ts::IsTypeTagOfOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::IsTypeTagOfOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = op.getLoc();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(getTypeConverter());

        TypeDescriptorLogic tdl(rewriter, tch, loc, tsLlvmContext->compileOptions);
        if (op.getSameKind())
        {
            TypeOfOpHelper toh(rewriter);
            rewriter.replaceOp(op, tdl.isKind(transformed.getTag(), TypeOfOpHelper::typeKindFromName(toh.typeOfAsString(op.getType()))));
            return success();
        }

        auto layout = tdl.getLayoutFromTag(transformed.getTag());
        auto expected = rewriter.create<LLVM::ConstantOp>(
            loc, th.getI32Type(),
            rewriter.getI32IntegerAttr((int32_t)TypeOfOpHelper::layoutIdOf(TypeOfOpHelper::typeOfBaseType(op.getType()))));
        rewriter.replaceOpWithNewOp<LLVM::ICmpOp>(op, LLVM::ICmpPredicate::eq, layout, expected);
        return success();
    }
};

struct TypeOfAnyOpLowering : public TsLlvmPattern<mlir_ts::TypeOfAnyOp>
{
    using TsLlvmPattern<mlir_ts::TypeOfAnyOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::TypeOfAnyOp typeOfAnyOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        Location loc = typeOfAnyOp.getLoc();

        TypeConverterHelper tch(getTypeConverter());

        LLVM_DEBUG(llvm::dbgs() << "\n!! TypeOf: " << typeOfAnyOp.getValue() << "\n";);

        AnyLogic al(typeOfAnyOp, rewriter, tch, loc, tsLlvmContext->compileOptions);
        auto typeOfValue = al.getTypeOfAny(transformed.getValue());

        rewriter.replaceOp(typeOfAnyOp, ValueRange{typeOfValue});
        return success();
    }
};

class DebuggerOpLowering : public TsLlvmPattern<mlir_ts::DebuggerOp>
{
  public:
    using TsLlvmPattern<mlir_ts::DebuggerOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::DebuggerOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        TypeHelper th(rewriter);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        TypeConverterHelper tch(getTypeConverter());

        auto loc = op->getLoc();

        // Get a symbol reference to the printf function, inserting it if necessary.
        auto debugtrapFuncOp = ch.getOrInsertFunction("llvm.debugtrap", th.getFunctionType({}));

        rewriter.create<LLVM::CallOp>(loc, debugtrapFuncOp, ValueRange{});

        rewriter.eraseOp(op);

        return success();
    }
};

#ifndef DISABLE_SWITCH_STATE_PASS

struct StateLabelOpLowering : public TsLlvmPattern<mlir_ts::StateLabelOp>
{
    using TsLlvmPattern<mlir_ts::StateLabelOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::StateLabelOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        CodeLogicHelper clh(op, rewriter);

        clh.BeginBlock(op.getLoc());

        rewriter.eraseOp(op);

        return success();
    }
};

#define MLIR_SWITCH 1
class SwitchStateOpLowering : public TsLlvmPattern<mlir_ts::SwitchStateOp>
{
  public:
    using TsLlvmPattern<mlir_ts::SwitchStateOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SwitchStateOp switchStateOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        CodeLogicHelper clh(switchStateOp, rewriter);

        auto loc = switchStateOp->getLoc();

        auto returnBlock = clh.FindReturnBlock(true);

        assert(returnBlock);

        LLVM_DEBUG(llvm::dbgs() << "\n!! return block: "; returnBlock->dump(); llvm::dbgs() << "\n";);

        auto defaultBlock = returnBlock;

        assert(defaultBlock != nullptr);

        SmallVector<int32_t> caseValues;
        SmallVector<mlir::Block *> caseDestinations;

        SmallPtrSet<Operation *, 16> stateLabels;

        auto index = 1;

        // select all states
        auto visitorAllStateLabels = [&](Operation *op) {
            if (auto stateLabelOp = dyn_cast_or_null<mlir_ts::StateLabelOp>(op))
            {
                stateLabels.insert(op);
            }
        };

        switchStateOp->getParentOp()->walk(visitorAllStateLabels);

        {
            mlir::OpBuilder::InsertionGuard insertGuard(rewriter);
            for (auto [index, op] : enumerate(stateLabels))
            {
                auto stateLabelOp = dyn_cast_or_null<mlir_ts::StateLabelOp>(op);
                rewriter.setInsertionPoint(stateLabelOp);

                auto *continuationBlock = clh.BeginBlock(loc);

                rewriter.eraseOp(stateLabelOp);

                // add switch
                caseValues.push_back(index);
                caseDestinations.push_back(continuationBlock);
            }
        }

        // make switch to be terminator
        rewriter.setInsertionPointAfter(switchStateOp);
        auto *continuationBlock = clh.CutBlockAndSetInsertPointToEndOfBlock();

        // insert 0 state label
        caseValues.insert(caseValues.begin(), 0);
        caseDestinations.insert(caseDestinations.begin(), continuationBlock);

        rewriter.replaceOpWithNewOp<LLVM::SwitchOp>(switchStateOp, transformed.state(),
                                                    defaultBlock ? defaultBlock : continuationBlock, ValueRange{},
                                                    caseValues, caseDestinations);

        LLVM_DEBUG(llvm::dbgs() << "\n!! SWITCH DUMP: \n" << *switchStateOp->getParentOp() << "\n";);

        return success();
    }
};

struct YieldReturnValOpLowering : public TsLlvmPattern<mlir_ts::YieldReturnValOp>
{
    using TsLlvmPattern<mlir_ts::YieldReturnValOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::YieldReturnValOp yieldReturnValOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        CodeLogicHelper clh(yieldReturnValOp, rewriter);

        auto returnBlock = clh.FindReturnBlock();

        assert(returnBlock);

        LLVM_DEBUG(llvm::dbgs() << "\n!! return block: "; returnBlock->dump(); llvm::dbgs() << "\n";);

        auto retBlock = returnBlock;

        rewriter.replaceOpWithNewOp<mlir_ts::StoreOp>(yieldReturnValOp, transformed.operand(), transformed.getReference());

        rewriter.setInsertionPointAfter(yieldReturnValOp);
        clh.JumpTo(yieldReturnValOp.getLoc(), retBlock);

        LLVM_DEBUG(llvm::dbgs() << "\n!! YIELD DUMP: \n" << *yieldReturnValOp->getParentOp() << "\n";);

        return success();
    }
};

#endif

class SwitchStateInternalOpLowering : public TsLlvmPattern<mlir_ts::SwitchStateInternalOp>
{
  public:
    using TsLlvmPattern<mlir_ts::SwitchStateInternalOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::SwitchStateInternalOp switchStateOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        

        CodeLogicHelper clh(switchStateOp, rewriter);

        auto loc = switchStateOp->getLoc();

        SmallVector<int32_t> caseValues;
        SmallVector<mlir::Block *> caseDestinations;
        SmallVector<ValueRange> caseOperands;

        for (auto [index, case1] : enumerate(switchStateOp.getCases()))
        {
            caseValues.push_back(index);
            caseDestinations.push_back(case1);
            caseOperands.push_back(ValueRange());
        }

        rewriter.replaceOpWithNewOp<LLVM::SwitchOp>(switchStateOp, transformed.getState(), switchStateOp.getDefaultDest(),
                                                    ValueRange{}, caseValues, caseDestinations, caseOperands);

        LLVM_DEBUG(llvm::dbgs() << "\n!! SWITCH DUMP: \n" << *switchStateOp->getParentOp() << "\n";);

        return success();
    }
};

// the body of __mlir_gctors, whichever function op it is by now
static mlir::Region *gctorsBodyOf(mlir::Operation *op)
{
    if (auto llvmFunc = dyn_cast_or_null<LLVM::LLVMFuncOp>(op))
    {
        return &llvmFunc.getBody();
    }

    if (auto tsFunc = dyn_cast_or_null<mlir_ts::FuncOp>(op))
    {
        return &tsFunc.getBody();
    }

    if (auto func = dyn_cast_or_null<func::FuncOp>(op))
    {
        return &func.getBody();
    }

    return nullptr;
}

struct GlobalConstructorOpLowering : public TsLlvmPattern<mlir_ts::GlobalConstructorOp>
{
    using TsLlvmPattern<mlir_ts::GlobalConstructorOp>::TsLlvmPattern;

    // one that runs after the globals before it takes the next priority, as their own initializers do (GlobalOpLowering)
    uint64_t priorityOf(mlir_ts::GlobalConstructorOp globalConstructorOp) const
    {
        if (globalConstructorOp->hasAttr(AFTER_GLOBALS_ATTR_NAME))
        {
            return tsLlvmContext->nextGlobalConstructorPriority++;
        }

        return globalConstructorOp.getPriority().getLimitedValue();
    }

    LogicalResult matchAndRewrite(mlir_ts::GlobalConstructorOp globalConstructorOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        if (tsLlvmContext->compileOptions.appendGCtorsToMethod)
        {
            auto loc = globalConstructorOp->getLoc();

            auto priority = priorityOf(globalConstructorOp);

            auto parentModule = globalConstructorOp->getParentOfType<ModuleOp>();
            //auto mlirGCtors = parentModule.lookupSymbol<func::FuncOp>(MLIR_GCTORS);
            auto mlirGCtors = LLVMGlobalsIndex::lookupSymbolIn(tsLlvmContext->compileOptions, parentModule, MLIR_GCTORS, /*ownName=*/true);
            if (!mlirGCtors)
            {
                OpBuilder::InsertionGuard insertGuard(rewriter);

                // create dummy __mlir_gctors for JIT
                rewriter.setInsertionPointToEnd(parentModule.getBody());
                auto llvmFnType = mlir::FunctionType::get(rewriter.getContext(), {}, {});
                auto initFunc = LLVMGlobalsIndex::createSymbol<func::FuncOp>(tsLlvmContext->compileOptions, rewriter, loc,
                                                                             MLIR_GCTORS, llvmFnType);
                initFunc.setPublic();                
                auto linkage = LLVM::LinkageAttr::get(rewriter.getContext(), LLVM::Linkage::External);
                initFunc->setAttr("llvm.linkage", linkage);
                if (true || tsLlvmContext->compileOptions.isDLL)
                {
                    SmallVector<mlir::Attribute> funcAttrs;
                    funcAttrs.push_back(TS_ATTR("export"));
                    initFunc->setAttr("llvm.passthrough", ArrayAttr::get(rewriter.getContext(), funcAttrs));
                }

                auto &entryBlock = *initFunc.addEntryBlock();
                rewriter.setInsertionPointToEnd(&entryBlock);

                auto callOp = rewriter.create<LLVM::CallOp>(loc, TypeRange{}, globalConstructorOp.getGlobalNameAttr(), ValueRange{});
                tsLlvmContext->globalConstructorCalls.push_back({(int64_t)priority, callOp});
                rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});
            }
            else if (auto *gctorsBody = gctorsBodyOf(mlirGCtors))
            {
                // in priority order, each after the ones before it (#446): before the first call
                // already here with a higher priority, else after the last one here
                OpBuilder::InsertionGuard insertGuard(rewriter);
                auto &calls = tsLlvmContext->globalConstructorCalls;
                auto later = llvm::find_if(calls, [&](auto &entry) { return entry.first > (int64_t)priority; });
                if (later != calls.end())
                {
                    rewriter.setInsertionPoint(later->second);
                }
                else if (!calls.empty())
                {
                    rewriter.setInsertionPointAfter(calls.back().second);
                }
                else if (priority <= 1000)
                {
                    rewriter.setInsertionPointToStart(&gctorsBody->front());
                }
                else
                {
                    rewriter.setInsertionPoint(gctorsBody->back().getTerminator());
                }

                auto callOp = rewriter.create<LLVM::CallOp>(loc, TypeRange{}, globalConstructorOp.getGlobalNameAttr(), ValueRange{});
                calls.insert(later, {(int64_t)priority, callOp});
            }
            else 
            {
                assert(false);
                return mlir::failure();
            }

            rewriter.eraseOp(globalConstructorOp);
        }
        else
        {
            rewriter.replaceOpWithNewOp<LLVM::GlobalCtorsOp>(
                globalConstructorOp,
                rewriter.getArrayAttr({ globalConstructorOp.getGlobalNameAttr() }),
                rewriter.getArrayAttr({ rewriter.getI32IntegerAttr(priorityOf(globalConstructorOp)) }),
                rewriter.getArrayAttr({ LLVM::ZeroAttr::get(rewriter.getContext()) }));
        }

        return success();
    }
};

struct AppendToUsedOpLowering : public TsLlvmPattern<mlir_ts::AppendToUsedOp>
{
    using TsLlvmPattern<mlir_ts::AppendToUsedOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AppendToUsedOp appendToUsedOp, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto loc = appendToUsedOp->getLoc();

        LLVMCodeHelper lch(appendToUsedOp, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        
        lch.createGlobalVarRegionWithAppendingSymbolRef("llvm.used", appendToUsedOp.getGlobalNameAttr(), "llvm.metadata");

        rewriter.eraseOp(appendToUsedOp);
        return success();
    }
};

#ifdef ENABLE_TYPED_GC
class GCMakeDescriptorOpLowering : public TsLlvmPattern<mlir_ts::GCMakeDescriptorOp>
{
  public:
    using TsLlvmPattern<mlir_ts::GCMakeDescriptorOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::GCMakeDescriptorOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeHelper th(rewriter, tsLlvmContext->compileOptions);
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);

        auto i64PtrTy = th.getPtrType();

        // target-width: GC_make_descriptor returns GC_descr, a typedef of GC_word, which gc.h defines
        // as the unsigned integer the size of `void *`; its second parameter is a `size_t` bit count
        // (3rdParty/gc-8.2.12/include/gc_typed.h:52). Neither is a fixed 64 bits.
        auto gcMakeDescriptorFunc = ch.getOrInsertFunction("GC_make_descriptor", th.getFunctionType(th.getSizeType(), {i64PtrTy, th.getSizeType()}));
        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, gcMakeDescriptorFunc, ValueRange{transformed.getTypeBitmap(), transformed.getSizeOfBitmapInElements()});

        return success();
    }
};

// GC_malloc_explicitly_typed is a fresh-pointer-per-call allocator, just like GC_malloc
// (see GCPass.cpp markAsAllocatorIfNeeded for the full rationale). memory_effects alone
// doesn't stop GVN/EarlyCSE at -O3 from merging two `new` sites with identical (size,
// typeDescr) args - e.g. two instances of the same class - into one shared allocation;
// the `allockind` LLVM attribute is what actually blocks that call-CSE.
static void markGCMallocExplicitlyTypedAsAllocator(LLVM::LLVMFuncOp funcOp)
{
    auto *context = funcOp->getContext();

    // AllocFnKind::Alloc = 1<<0; not marking Zeroed since GC_malloc_explicitly_typed's
    // contents are then explicitly initialized by the caller.
    auto kindEntry = mlir::ArrayAttr::get(
        context, {mlir::StringAttr::get(context, "allockind"), mlir::StringAttr::get(context, "1")});

    llvm::SmallVector<mlir::Attribute> passthrough;
    if (auto existing = funcOp.getPassthroughAttr())
    {
        passthrough.append(existing.begin(), existing.end());
    }
    passthrough.push_back(kindEntry);
    funcOp.setPassthroughAttr(mlir::ArrayAttr::get(context, passthrough));
}

class GCNewExplicitlyTypedOpLowering : public TsLlvmPattern<mlir_ts::GCNewExplicitlyTypedOp>
{
  public:
    using TsLlvmPattern<mlir_ts::GCNewExplicitlyTypedOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::GCNewExplicitlyTypedOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        LLVMCodeHelper ch(op, rewriter, getTypeConverter(), tsLlvmContext->compileOptions);
        CodeLogicHelper clh(op, rewriter);
        TypeConverterHelper tch(getTypeConverter());
        TypeHelper th(rewriter, tsLlvmContext->compileOptions);

        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto loc = op.getLoc();

        mlir::Type storageType = op.getInstance().getType();
        if (auto classType = dyn_cast_or_null<mlir_ts::ClassType>(storageType))
        {
            storageType = classType.getStorageType();
        }
        else if (auto valueRef = dyn_cast<mlir_ts::ValueRefType>(storageType))
        {
            storageType = valueRef.getElementType();
        }

        auto resultType = tch.convertType(op.getType());

        auto sizeOfTypeValueMLIR = rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), storageType);
        auto sizeOfTypeValue = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, sizeOfTypeValueMLIR);

        auto i8PtrTy = th.getPtrType();

        // target-width: GC_malloc_explicitly_typed(size_t size_in_bytes, GC_descr d) - a byte count and
        // a GC_descr (= GC_word, the integer the size of `void *`), per gc_typed.h:81. Neither is fixed at 64.
        auto gcMallocExplicitlyTypedFunc = ch.getOrInsertFunction("GC_malloc_explicitly_typed", th.getFunctionType(i8PtrTy, {th.getSizeType(), th.getSizeType()}));
        // Without this, two `new` sites with identical (size, typeDescr) args - e.g. two
        // instances of the same class - look like redundant calls to GVN/EarlyCSE at -O3
        // and get merged into one shared allocation. See GCPass.cpp markAsAllocatorIfNeeded, and
        // the allocator's state as inaccessible memory it reads and writes, which is what stops it.
        gcMallocExplicitlyTypedFunc.setMemoryEffectsAttr(LLVM::MemoryEffectsAttr::get(
            rewriter.getContext(), LLVM::ModRefInfo::Mod, LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::ModRef,
            LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef));
        markGCMallocExplicitlyTypedAsAllocator(gcMallocExplicitlyTypedFunc);
        auto value = rewriter.create<LLVM::CallOp>(loc, gcMallocExplicitlyTypedFunc, ValueRange{sizeOfTypeValue, transformed.getTypeDescr()});

        rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, resultType, value.getResult());

        return success();
    }
};

#endif

struct UnrealizedConversionCastOpLowering : public ConvertOpToLLVMPattern<UnrealizedConversionCastOp>
{
    using ConvertOpToLLVMPattern<UnrealizedConversionCastOp>::ConvertOpToLLVMPattern;

    LogicalResult matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override
    {
        SmallVector<mlir::Type> convertedTypes;
        if (succeeded(typeConverter->convertTypes(op.getOutputs().getTypes(), convertedTypes)) &&
            convertedTypes == adaptor.getInputs().getTypes())
        {
            rewriter.replaceOp(op, adaptor.getInputs());
            return success();
        }

        convertedTypes.clear();
        if (succeeded(typeConverter->convertTypes(adaptor.getInputs().getTypes(), convertedTypes)) &&
            convertedTypes == op.getOutputs().getType())
        {
            rewriter.replaceOp(op, adaptor.getInputs());
            return success();
        }
        return failure();
    }
};

// internals
struct AtomicRMWOpLowering : public TsLlvmPattern<mlir_ts::AtomicRMWOp>
{
    using TsLlvmPattern<mlir_ts::AtomicRMWOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AtomicRMWOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        rewriter.replaceOpWithNewOp<LLVM::AtomicRMWOp>(
            op, 
            (LLVM::AtomicBinOp)transformed.getBinOp(), 
            transformed.getPtr(), 
            transformed.getValue(), 
            (LLVM::AtomicOrdering)transformed.getOrdering(),
            transformed.getSyncscope().value_or(StringRef()),
            transformed.getAlignment().value_or(0),
            transformed.getVolatile_());
        return success();
    }
};

struct AtomicCmpXchgOpLowering : public TsLlvmPattern<mlir_ts::AtomicCmpXchgOp>
{
    using TsLlvmPattern<mlir_ts::AtomicCmpXchgOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AtomicCmpXchgOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        rewriter.replaceOpWithNewOp<LLVM::AtomicCmpXchgOp>(
            op, 
            transformed.getPtr(), 
            transformed.getCmp(), 
            transformed.getValue(), 
            (LLVM::AtomicOrdering)transformed.getSuccessOrdering(),
            (LLVM::AtomicOrdering)transformed.getFailureOrdering(),
            transformed.getSyncscope().value_or(StringRef()),
            transformed.getAlignment().value_or(0),
            transformed.getWeak(),
            transformed.getVolatile_());
        return success();
    }
};

// LLVM wants an atomic load or store aligned; none given is the natural alignment of the value
static uint64_t atomicAccessAlignment(const mlir::TypeConverter *typeConverter, mlir::Type llvmType, std::optional<uint64_t> alignment)
{
    if (alignment.has_value() && *alignment > 0)
    {
        return *alignment;
    }

    LLVMTypeConverterHelper llvmtch(static_cast<const LLVMTypeConverter *>(typeConverter));
    return llvmtch.getTypeAllocSizeInBytes(llvmType);
}

struct AtomicLoadOpLowering : public TsLlvmPattern<mlir_ts::AtomicLoadOp>
{
    using TsLlvmPattern<mlir_ts::AtomicLoadOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AtomicLoadOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        TypeConverterHelper tch(getTypeConverter());
        auto llvmType = tch.convertType(op.getType());
        rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
            op,
            llvmType,
            transformed.getPtr(),
            atomicAccessAlignment(getTypeConverter(), llvmType, transformed.getAlignment()),
            transformed.getVolatile_(),
            /*isNonTemporal=*/false,
            /*isInvariant=*/false,
            /*isInvariantGroup=*/false,
            (LLVM::AtomicOrdering)transformed.getOrdering(),
            transformed.getSyncscope().value_or(StringRef()));
        return success();
    }
};

struct AtomicStoreOpLowering : public TsLlvmPattern<mlir_ts::AtomicStoreOp>
{
    using TsLlvmPattern<mlir_ts::AtomicStoreOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::AtomicStoreOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto value = transformed.getValue();
        rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
            op,
            value,
            transformed.getPtr(),
            atomicAccessAlignment(getTypeConverter(), value.getType(), transformed.getAlignment()),
            transformed.getVolatile_(),
            /*isNonTemporal=*/false,
            /*isInvariantGroup=*/false,
            (LLVM::AtomicOrdering)transformed.getOrdering(),
            transformed.getSyncscope().value_or(StringRef()));
        return success();
    }
};

struct FenceOpLowering : public TsLlvmPattern<mlir_ts::FenceOp>
{
    using TsLlvmPattern<mlir_ts::FenceOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::FenceOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        rewriter.replaceOpWithNewOp<LLVM::FenceOp>(
            op, 
            (LLVM::AtomicOrdering)transformed.getOrdering(),
            transformed.getSyncscope().value_or(StringRef())
        );
        return success();
    }
};

struct InlineAsmOpLowering : public TsLlvmPattern<mlir_ts::InlineAsmOp>
{
    using TsLlvmPattern<mlir_ts::InlineAsmOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::InlineAsmOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        SmallVector<mlir::Type> convertedTypes;
        if (failed(typeConverter->convertTypes(op->getResultTypes(), convertedTypes)))
        {
            return failure();
        }

        rewriter.replaceOpWithNewOp<LLVM::InlineAsmOp>(
            op, 
            TypeRange(convertedTypes), 
            transformed.getOperands(),
            transformed.getAsmString(), 
            transformed.getConstraints(), 
            transformed.getHasSideEffects(),
            transformed.getIsAlignStack(),
            LLVM::tailcallkind::TailCallKind::None,
            LLVM::AsmDialectAttr::get(rewriter.getContext(), transformed.getAsmDialect().value_or(0) == 0
                ? LLVM::AsmDialect::AD_ATT : LLVM::AsmDialect::AD_Intel),
            transformed.getOperandAttrsAttr());

        return success();
    }
};

struct CallIntrinsicOpLowering : public TsLlvmPattern<mlir_ts::CallIntrinsicOp>
{
    using TsLlvmPattern<mlir_ts::CallIntrinsicOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::CallIntrinsicOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        SmallVector<mlir::Type> convertedTypes;
        if (failed(typeConverter->convertTypes(op->getResultTypes(), convertedTypes)))
        {
            return failure();
        }

        rewriter.replaceOpWithNewOp<LLVM::CallIntrinsicOp>(
            op,
            TypeRange(convertedTypes),
            transformed.getIntrin(),
            transformed.getOperands(),
            (LLVM::FastmathFlags)transformed.getFastmathFlags(),
            ArrayRef<ValueRange>{},
            /*op_bundle_tags*/ nullptr,
            /*arg_attrs*/ nullptr,
            /*res_attrs*/ nullptr);

        return success();
    }
};

struct LinkerOptionsOpLowering : public TsLlvmPattern<mlir_ts::LinkerOptionsOp>
{
    using TsLlvmPattern<mlir_ts::LinkerOptionsOp>::TsLlvmPattern;

    LogicalResult matchAndRewrite(mlir_ts::LinkerOptionsOp op, Adaptor transformed,
                                  ConversionPatternRewriter &rewriter) const final
    {
        auto module = op->getParentOfType<mlir::ModuleOp>();
        auto sp = rewriter.saveInsertionPoint();
        rewriter.setInsertionPointToStart(module.getBody());
        rewriter.create<LLVM::LinkerOptionsOp>(op->getLoc(), transformed.getOptions());
        rewriter.restoreInsertionPoint(sp);

        rewriter.eraseOp(op);
        return success();
    }
};

static void populateTypeScriptConversionPatterns(LLVMTypeConverter &converter, mlir::ModuleOp &m,
                                                 mlir::SmallPtrSet<mlir::Type, 32> &usedTypes, CompileOptions& compileOptions)
{
    converter.addConversion(
        [&](mlir_ts::AnyType type) { return LLVM::LLVMPointerType::get(m.getContext()); });

    converter.addConversion(
        [&](mlir_ts::NullType type) { return LLVM::LLVMPointerType::get(m.getContext()); });

    converter.addConversion([&](mlir_ts::OpaqueType type) { return LLVM::LLVMPointerType::get(m.getContext()); });

    converter.addConversion([&](mlir_ts::VoidType type) { return LLVM::LLVMVoidType::get(m.getContext()); });

    converter.addConversion([&](mlir_ts::BooleanType type) {
        TypeHelper th(m.getContext());
        return th.getLLVMBoolType();
    });

    converter.addConversion([&](mlir_ts::TypePredicateType type) {
        TypeHelper th(m.getContext());
        return th.getLLVMBoolType();
    });

    converter.addConversion([&](mlir_ts::CharType type) {
        return mlir::IntegerType::get(m.getContext(), 8 /*, mlir::IntegerType::SignednessSemantics::Unsigned*/);
    });

    converter.addConversion([&](mlir_ts::ByteType type) {
        return mlir::IntegerType::get(m.getContext(), 8 /*, mlir::IntegerType::SignednessSemantics::Unsigned*/);
    });

    converter.addConversion([&](mlir_ts::NumberType type) {
#ifdef NUMBER_F64
        return Float64Type::get(m.getContext());
#else
        return Float32Type::get(m.getContext());
#endif
    });

    converter.addConversion([&](mlir_ts::BigIntType type) {
        return mlir::IntegerType::get(m.getContext(), 64 /*, mlir::IntegerType::SignednessSemantics::Signed*/);
    });

    converter.addConversion([&](mlir_ts::StringType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    converter.addConversion([&](mlir_ts::EnumType type) { return converter.convertType(type.getElementType()); });

    converter.addConversion([&](mlir_ts::ConstArrayType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    converter.addConversion([&](mlir_ts::ConstArrayValueType type) {
        return TypeHelper::arrayTypeOf(converter.convertType(type.getElementType()), type.getSize());
    });

    // an array is a reference to its header { data, length, capacity } (ArrayLayout.h)
    converter.addConversion([&](mlir_ts::ArrayType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    converter.addConversion([&](mlir_ts::RefType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    // Shared<T> (own spec 23): a pointer to the handle's payload
    converter.addConversion([&](mlir_ts::SharedType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    // WeakRef<T> (own spec 84): the target's pointer under own and none, a link block under gc
    converter.addConversion([&](mlir_ts::WeakRefType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    // NpuArray: a pointer to the NPU runtime's record of the array
    converter.addConversion([&](mlir_ts::NpuArrayType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    // GpuArray<T>: a pointer to the GPU runtime's record of the array
    converter.addConversion([&](mlir_ts::GpuArrayType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    converter.addConversion([&](mlir_ts::ValueRefType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    converter.addConversion([&](mlir_ts::ConstTupleType type) {
        SmallVector<mlir::Type> convertedTypes;
        for (auto subType : type.getFields())
        {
            // a `never` or `void` element (`[never, string]`) holds no value: a byte holds its place, as LLVM
            // has no struct of void
            auto convertedType = converter.convertType(subType.type);
            if (isa_and_nonnull<LLVM::LLVMVoidType>(convertedType))
            {
                convertedType = mlir::IntegerType::get(type.getContext(), 8);
            }

            convertedTypes.push_back(convertedType);
        }

        return LLVM::LLVMStructType::getLiteral(type.getContext(), convertedTypes, TUPLE_TYPE_PACKED);
    });

    converter.addConversion([&](mlir_ts::TupleType type) {
        SmallVector<mlir::Type> convertedTypes;
        for (auto subType : type.getFields())
        {
            // a `never` or `void` element (`[never, string]`) holds no value: a byte holds its place, as LLVM
            // has no struct of void
            auto convertedType = converter.convertType(subType.type);
            if (isa_and_nonnull<LLVM::LLVMVoidType>(convertedType))
            {
                convertedType = mlir::IntegerType::get(type.getContext(), 8);
            }

            convertedTypes.push_back(convertedType);
        }

        return LLVM::LLVMStructType::getLiteral(type.getContext(), convertedTypes, TUPLE_TYPE_PACKED);
    });

    // a @value class or interface is laid out as its storage tuple
    converter.addConversion([&](mlir_ts::ValueType type) {
        return converter.convertType(type.getStorageType());
    });

    // a class as a value: {vtable, .new, constructor, rtti}
    converter.addConversion([&](mlir_ts::ClassValueType type) {
        auto ptrType = LLVM::LLVMPointerType::get(m.getContext());
        return LLVM::LLVMStructType::getLiteral(type.getContext(), {ptrType, ptrType, ptrType, ptrType}, TUPLE_TYPE_PACKED);
    });

    converter.addConversion([&](mlir_ts::BoundRefType type) {
        SmallVector<mlir::Type> llvmStructType;
        llvmStructType.push_back(LLVM::LLVMPointerType::get(m.getContext()));
        llvmStructType.push_back(LLVM::LLVMPointerType::get(m.getContext()));
        return LLVM::LLVMStructType::getLiteral(type.getContext(), llvmStructType, false);
    });

    converter.addConversion([&](mlir_ts::FunctionType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    converter.addConversion([&](mlir_ts::ConstructFunctionType type) {
        return LLVM::LLVMPointerType::get(m.getContext());    
    });

    converter.addConversion([&](mlir_ts::BoundFunctionType type) {
        SmallVector<mlir::Type> llvmStructType;
        llvmStructType.push_back(LLVM::LLVMPointerType::get(m.getContext()));
        llvmStructType.push_back(LLVM::LLVMPointerType::get(m.getContext()));
        // type tag of the capture box, when this value is a closure - see CLOSURE_TYPE_INDEX
        llvmStructType.push_back(LLVM::LLVMPointerType::get(m.getContext()));
        return LLVM::LLVMStructType::getLiteral(type.getContext(), llvmStructType, false);
    });

    converter.addConversion([&](mlir_ts::HybridFunctionType type) {
        SmallVector<mlir::Type> llvmStructType;
        llvmStructType.push_back(LLVM::LLVMPointerType::get(m.getContext()));
        llvmStructType.push_back(LLVM::LLVMPointerType::get(m.getContext()));
        // as above
        llvmStructType.push_back(LLVM::LLVMPointerType::get(m.getContext()));
        return LLVM::LLVMStructType::getLiteral(type.getContext(), llvmStructType, false);
    });

    converter.addConversion([&](mlir_ts::ObjectType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    converter.addConversion([&](mlir_ts::ObjectStorageType type) {
        auto identStruct = LLVM::LLVMStructType::getIdentified(type.getContext(), type.getName().getValue());
        if (!usedTypes.contains(identStruct))
        {
            usedTypes.insert(identStruct);
            SmallVector<mlir::Type> convertedTypes;
            for (auto subType : type.getFields())
            {
                // a field of type `never`: a byte holds its place, as for a tuple
                auto convertedType = converter.convertType(subType.type);
                if (isa_and_nonnull<LLVM::LLVMVoidType>(convertedType))
                {
                    convertedType = mlir::IntegerType::get(type.getContext(), 8);
                }

                convertedTypes.push_back(convertedType);
            }

            identStruct.setBody(convertedTypes, false);
        }

        return identStruct;
    });    

    converter.addConversion([&](mlir_ts::UnknownType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    // the address of the constant string of the symbol (ConstantOp lowering)
    converter.addConversion([&](mlir_ts::SymbolType type) {
        return LLVM::LLVMPointerType::get(type.getContext());
     });

    converter.addConversion([&](mlir_ts::UndefinedType type) { 
        auto identStruct = LLVM::LLVMStructType::getIdentified(type.getContext(), UNDEFINED_NAME);
        SmallVector<mlir::Type> undefBodyTypes;
        // TODO: review size of int here, should it be 8?
        undefBodyTypes.push_back(mlir::IntegerType::get(m.getContext(), 1));
        identStruct.setBody(undefBodyTypes, false);
        return identStruct;
    });

    converter.addConversion([&](mlir_ts::ClassStorageType type) {
        auto identStruct = LLVM::LLVMStructType::getIdentified(type.getContext(), type.getName().getValue());
        if (!usedTypes.contains(identStruct))
        {
            usedTypes.insert(identStruct);
            SmallVector<mlir::Type> convertedTypes;
            for (auto subType : type.getFields())
            {
                // a field of type `never` (`b: never;`): a byte holds its place, as for a tuple
                auto convertedType = converter.convertType(subType.type);
                if (isa_and_nonnull<LLVM::LLVMVoidType>(convertedType))
                {
                    convertedType = mlir::IntegerType::get(type.getContext(), 8);
                }

                convertedTypes.push_back(convertedType);
            }

            identStruct.setBody(convertedTypes, false);
        }

        return identStruct;
    });

    converter.addConversion([&](mlir_ts::ClassType type) {
        return LLVM::LLVMPointerType::get(m.getContext());
    });

    converter.addConversion([&](mlir_ts::InterfaceType type) {
        TypeHelper th(m.getContext());

        SmallVector<mlir::Type> rtInterfaceType;
        // vtable, whose header holds the runtime type tag of what `this` points at - see
        // INTERFACE_VTABLE_TYPE_SLOT
        rtInterfaceType.push_back(th.getPtrType());
        // this
        rtInterfaceType.push_back(th.getPtrType());

        return LLVM::LLVMStructType::getLiteral(type.getContext(), rtInterfaceType, false);
    });

    converter.addConversion([&](mlir_ts::OptionalType type) {
        SmallVector<mlir::Type> convertedTypes;

        TypeHelper th(m.getContext());

        // wrapped type
        convertedTypes.push_back(converter.convertType(type.getElementType()));
        // field which shows undefined state
        convertedTypes.push_back(th.getLLVMBoolType());

        return LLVM::LLVMStructType::getLiteral(type.getContext(), convertedTypes, false);
    });

    converter.addConversion([&](mlir_ts::UnionType type) {
        TypeHelper th(m.getContext());
        LLVMTypeConverterHelper ltch(&converter);
        MLIRTypeHelper mth(m.getContext(), compileOptions);

        bool needTag = mth.isUnionTypeNeedsTag(mlir::UnknownLoc::get(type.getContext()), type);

        // a union of classes is the object's pointer alone: the class is asked of the object
        if (needTag && MLIRTypeHelper::isClassesOnlyUnion(type, m.getOperation()))
        {
            return mlir::Type(th.getPtrType());
        }

        // With a tag, the value field is padding-free storage as large as the largest member
        // (packed words plus a byte tail, see getUnionStorageType), not that member's struct
        // type. A value copy of a struct does not carry its padding, and another member's field
        // can sit in that padding: at 32-bit a member's f64 lands in the storage member's padding
        // after a 4-byte pointer, and it read back as garbage once the union was copied. Without
        // a tag there is no real union - the members share one base type - and that type is kept
        // as it is. `T | null` of a @value T kept without a tag (MLIRTypeHelper::getValueNullNiche)
        // is T: with one pointer field T's `{ptr}` is no larger than null's `ptr`, and the largest
        // member was null's - a bare pointer the niche code could not extract T's field from.
        mlir::Type selectedType;
        if (needTag)
        {
            selectedType = ltch.getUnionStorageType(type);
        }
        else if (auto valueType = MLIRTypeHelper::getMissingValueElement(type))
        {
            selectedType = converter.convertType(valueType);
        }
        else
        {
            selectedType = ltch.findMaxSizeType(type);
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! storage type in union: " << selectedType
                                << "\n size: " << ltch.getTypeAllocSizeInBytes(selectedType) << "\n Tag: " << (needTag ? "yes" : "no")
                                << "\n union type: " << type << "\n";);

        SmallVector<mlir::Type> convertedTypes;
        // shapes told apart by their first field keep no tag: the field is it (DiscriminatedUnionLogic)
        if (needTag && !MLIRTypeHelper::isFirstFieldDiscriminatedUnion(type))
        {
            convertedTypes.push_back(th.getPtrType());
        }

        convertedTypes.push_back(selectedType);
        if (convertedTypes.size() == 1)
        {
            return convertedTypes.front();
        }

        mlir::Type structType = LLVM::LLVMStructType::getLiteral(type.getContext(), convertedTypes, UNION_TYPE_PACKED);
        return structType;
    });

    converter.addConversion([&](mlir_ts::NeverType type) { return LLVM::LLVMVoidType::get(type.getContext()); });

    converter.addConversion([&](mlir_ts::LiteralType type) { return converter.convertType(type.getElementType()); });

    // an intersection that MLIRGen did not make into an interface (`string & MyBrand`) has no machine type:
    // a null type is a failed conversion, which the op converting it reports
    converter.addConversion([&](mlir_ts::IntersectionType type) {
        return mlir::Type();
    });

    /*
    converter.addSourceMaterialization(
        [&](OpBuilder &builder, mlir::Type resultType, ValueRange inputs, Location loc) -> std::optional<mlir::Value> {
            if (inputs.size() != 1)
                return std::nullopt;

            LLVM_DEBUG(llvm::dbgs() << "\n!! Materialization (Source): " << loc << " result type: " << resultType; for (auto inputType : inputs) llvm::dbgs() << "\n <- input: " << inputType;);

            mlir::Value val = builder.create<mlir_ts::DialectCastOp>(loc, resultType, inputs[0]);
            return val;
            //return inputs[0];
        });
    converter.addTargetMaterialization(
        [&](OpBuilder &builder, mlir::Type resultType, ValueRange inputs, Location loc) -> std::optional<mlir::Value> {
            if (inputs.size() != 1)
                return std::nullopt;

            LLVM_DEBUG(llvm::dbgs() << "\n!! Materialization (Target): " << loc << " result type: " << resultType; for (auto inputType : inputs) llvm::dbgs() << "\n <- input: " << inputType;);

            mlir::Value val = builder.create<mlir_ts::DialectCastOp>(loc, resultType, inputs[0]);
            return val;
            //return inputs[0];
        });
    */
}

} // end anonymous namespace

//===----------------------------------------------------------------------===//
// TypeScriptToLLVMLoweringPass
//===----------------------------------------------------------------------===//

namespace
{

struct TypeScriptToLLVMLoweringPass : public PassWrapper<TypeScriptToLLVMLoweringPass, OperationPass<ModuleOp>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TypeScriptToLLVMLoweringPass)

    TSContext tsContext;    

    TypeScriptToLLVMLoweringPass(CompileOptions &compileOptions) : tsContext(compileOptions)
    {
    }

    void getDependentDialects(DialectRegistry &registry) const override
    {
        registry.insert<
            LLVM::LLVMDialect, 
            mlir::math::MathDialect, 
            mlir::arith::ArithDialect, 
            mlir::cf::ControlFlowDialect, 
            mlir::func::FuncDialect,
            mlir::index::IndexDialect>();            
    }

    void runOnOperation() final;
};

} // end anonymous namespace

static LogicalResult verifyTerminatorSuccessors(Operation *op)
{
    auto *parent = op->getParentRegion();

    // Verify that the operands lines up with the BB arguments in the successor.
    for (mlir::Block *succ : op->getSuccessors())
        if (succ->getParent() != parent)
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! reference to block defined in another region: "; op->dump();
                       llvm::dbgs() << "\n";);
            assert(false);
            return op->emitError() << TSLANG_CODE(20089) << "DEBUG TEST: reference to block defined in another region";
        }

    return success();
}

static LogicalResult verifyAlloca(mlir::Block *block)
{
    auto beginAlloca = true;
    auto failed = false;
    auto withingStackSaveRestore = false;
    auto visitorAllOps = [&](Operation *op) {
        if (failed)
        {
            return;
        }

        if (isa<LLVM::ConstantOp>(op))
        {
            // ignore it
            return;
        }

        if (auto allocaOp = dyn_cast<LLVM::AllocaOp>(op))
        {
            if (beginAlloca)
            {
                return;
            }

            // check only alloca with const size
            auto sizeOp = allocaOp.getArraySize().getDefiningOp();
            if (!isa<mlir_ts::ConstantOp>(sizeOp) && !isa<mlir::arith::ConstantOp>(sizeOp))
            {
                return;
            }

            if (!withingStackSaveRestore)
            {
                failed = true;
                LLVM_DEBUG(llvm::dbgs() << "\n!! operator change stack without restoring it: "; op->dump();
                           llvm::dbgs() << "\n";);
                LLVM_DEBUG(llvm::dbgs() << "\n!! in func: \n"; op->getParentOfType<LLVM::LLVMFuncOp>()->dump();
                           llvm::dbgs() << "\n";);
                assert(false);
                op->emitError() << TSLANG_CODE(20090) << "DEBUG TEST: operator change stack without restoring it";
                return;
            }
        }

        if (isa<LLVM::StackSaveOp>(op))
        {
            withingStackSaveRestore = true;
        }

        if (isa<LLVM::StackRestoreOp>(op))
        {
            withingStackSaveRestore = false;
        }

        beginAlloca = false;
    };

    block->walk(visitorAllOps);

    if (failed)
    {
        return failure();
    }

    return success();
}

static LogicalResult verifyModule(mlir::ModuleOp &module)
{
    for (auto &block : module.getBodyRegion())
    {
        for (auto &op : block.getOperations())
        {
            if (auto funcOp = dyn_cast<LLVM::LLVMFuncOp>(op))
            {
                for (auto &region : funcOp->getRegions())
                {
                    for (auto &regionBlock : region)
                    {
                        if (failed(verifyTerminatorSuccessors(regionBlock.getTerminator())))
                        {
                            assert(false);
                            return failure();
                        }

                        if (failed(verifyAlloca(&regionBlock)))
                        {
                            assert(false);
                            return failure();
                        }
                    }
                }
            }
        }
    }

    return success();
}

static void selectAllVariablesAndDebugVariables(mlir::ModuleOp &module, SmallPtrSet<Operation *, 16> &workSet)
{
    auto visitorVariablesAndDebugVariablesOp = [&](Operation *op) {
        if (auto variableOp = dyn_cast_or_null<VariableOp>(op))
        {
            if (variableOp->getParentOfType<mlir_ts::GlobalOp>())
            {
                return;
            }

            workSet.insert(variableOp);
        }
        else if (auto debugVariableOp = dyn_cast_or_null<DebugVariableOp>(op))
        {
            workSet.insert(debugVariableOp);
        }        
        else if (auto globalOp = dyn_cast_or_null<GlobalOp>(op))
        {
            workSet.insert(globalOp);
        }        
    };

    module.walk(visitorVariablesAndDebugVariablesOp);
}

static void selectAllFuncOp(mlir::ModuleOp &module, SmallPtrSet<Operation *, 16> &workSet)
{
    auto visitorFuncOp = [&](Operation *op) {
        if (auto funcOp = dyn_cast_or_null<mlir_ts::FuncOp>(op))
        {
            workSet.insert(op);
        }
    };

    module.walk(visitorFuncOp);
}

static LogicalResult preserveTypesForDebugInfo(mlir::ModuleOp &module, LLVMTypeConverter &llvmTypeConverter, CompileOptions& compileOptions)
{
    SmallPtrSet<Operation *, 16> workSet;
    selectAllVariablesAndDebugVariables(module, workSet);

    for (auto op : workSet)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! workSet DI: " << *op << "\n");

        auto location = op->getLoc();
        //DIScopeAttr scope, StringAttr name, DIFileAttr file, unsigned line, unsigned arg, unsigned alignInBits, DITypeAttr type
        if (auto scopeFusedLoc = dyn_cast<mlir::FusedLocWith<LLVM::DIScopeAttr>>(location))
        {
            if (auto namedLoc = dyn_cast_or_null<mlir::NameLoc>(scopeFusedLoc.getLocations().front()))
            {
                LocationHelper lh(location.getContext());
                // we don't need TypeConverter here
                LLVMTypeConverterHelper llvmtch(&llvmTypeConverter);
                LLVMDebugInfoHelper di(location.getContext(), llvmtch, compileOptions);

                auto [file, lineAndColumn] = lh.getLineAndColumnAndFile(namedLoc);
                auto [line, column] = lineAndColumn;

                if (!file)
                {
                    continue;
                }

                mlir::Type dataType;
                auto argIndex = 0;
                auto isGlobal = false;
                auto isGlobalDefined = true;
                mlir::StringAttr linkageNameAttr;
                if (auto variableOp = dyn_cast<mlir_ts::VariableOp>(op))
                {
                    dataType = variableOp.getType().getElementType();
                    auto argVal = variableOp.getDiArgNumber();
                    argIndex = argVal.has_value() ? argVal.value().getLimitedValue() : 0;
                }
                else if (auto debugVariableOp = dyn_cast<mlir_ts::DebugVariableOp>(op))
                {
                    dataType = debugVariableOp.getInitializer().getType();
                }
                else if (auto globalOp = dyn_cast<mlir_ts::GlobalOp>(op))
                {
                    dataType = globalOp.getType();
                    linkageNameAttr = globalOp.getSymNameAttr();
                    isGlobal = true;
                    // an external declaration (no initializer value and empty initializer region) is not
                    // defined here - marking it as defined makes the debug info emit a dangling address
                    // relocation to a symbol that never gets emitted (e.g. static members of a class
                    // expression used only as a default-parameter type).
                    auto &initRegion = globalOp.getInitializerRegion();
                    isGlobalDefined = globalOp.getValueAttr() != nullptr ||
                                      (!initRegion.empty() && !initRegion.front().empty());

                    // skip debug info for external declarations - attaching a global-variable
                    // expression to a declaration global makes LLVM emit a DW_OP_addr relocation to
                    // a symbol that never gets defined (link error). This happens for static members
                    // of a class expression used only as a default-parameter type.
                    if (!isGlobalDefined)
                    {
                        continue;
                    }
                }

                // TODO: finish the DI logic
                unsigned alignInBits = llvmTypeConverter.getPointerBitwidth();
                auto diType = di.getDIType(location, mlir::Type(), dataType, file, line, file);

                // MLIRTypeHelper mth(module.getContext());
                // if ((mth.isAnyFunctionType(dataType) || isa<mlir_ts::TupleType>(dataType)) && argIndex > 0) {
                //     diType = di.getDIPointerType(diType, file, line);
                // }

                auto name = namedLoc.getName();
                auto scope = scopeFusedLoc.getMetadata();
                
                LLVM_DEBUG(llvm::dbgs() << "\n!! name: " << name << " scope: " << scope << "\n");

                if (isGlobal)
                {
                    // recreate globalVar later to set correct LinkageAttr and isDefined
                    auto varInfo = LLVM::DIGlobalVariableAttr::get(
                        location.getContext(), scope, name, linkageNameAttr,
                        file, line, diType, false, isGlobalDefined, alignInBits);
                    op->setLoc(mlir::FusedLoc::get(location.getContext(), {location}, varInfo));
                }
                else
                {
                    auto varInfo = LLVM::DILocalVariableAttr::get(
                        location.getContext(), scope, name, file, line, argIndex, alignInBits, diType, LLVM::DIFlags::Zero);
                    op->setLoc(mlir::FusedLoc::get(location.getContext(), {location}, varInfo));
                }
            }
        }
    }    

    return success();
}

static LogicalResult setDISubProgramTypesToFormOp(mlir::ModuleOp &module, LLVMTypeConverter &llvmTypeConverter, CompileOptions& compileOptions)
{
    // fixes for FuncOps, and it should be first
    SmallPtrSet<Operation *, 16> workSetFuncOps;

    selectAllFuncOp(module, workSetFuncOps);

    for (auto op : workSetFuncOps)
    {
        if (auto funcOp = dyn_cast<mlir_ts::FuncOp>(op)) {
            // debug info - adding return type
            auto hasBody = !funcOp.getBody().empty();
            if ((funcOp.getResultTypes().size() > 0 || funcOp.getArgumentTypes().size() > 0) && hasBody)
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! function fix: " << funcOp.getName() << "\n");

                LLVMDebugInfoHelperFixer ldif(funcOp, &llvmTypeConverter, compileOptions);
                ldif.fix();
            } else if (!hasBody) {
                // func declaration, we do not need Debug info for it
                funcOp->setLoc(mlir::UnknownLoc::get(funcOp->getContext()));
            }
        }
    }

    return success();
}

static void selectAllUnrealizedConversionCast(mlir::ModuleOp &module, SmallPtrSet<Operation *, 16> &workSet)
{
    auto visitorUnrealizedConversionCast = [&](Operation *op) {
        if (auto unrealizedConversionCastOp = dyn_cast_or_null<UnrealizedConversionCastOp>(op))
        {
            workSet.insert(unrealizedConversionCastOp);
        }
    };

    module.walk(visitorUnrealizedConversionCast);
}

static LogicalResult cleanupUnrealizedConversionCast(mlir::ModuleOp &module)
{
    SmallPtrSet<Operation *, 16> workSet;

    selectAllUnrealizedConversionCast(module, workSet);

    SmallPtrSet<Operation *, 16> removed;

    for (auto op : workSet)
    {
        if (removed.find(op) != removed.end())
        {
            continue;
        }

        auto unrealizedConversionCastOp = cast<UnrealizedConversionCastOp>(op);

        LLVM_DEBUG(llvm::dbgs() << "\nUnrealizedConversionCastOp to analyze: \n" << unrealizedConversionCastOp << "\n";);

        auto hasAnyUse = false;
        for (auto user : unrealizedConversionCastOp.getResult(0).getUsers())
        {
            hasAnyUse = true;
            auto nextUnrealizedConversionCastOp = dyn_cast_or_null<UnrealizedConversionCastOp>(user);
            if (nextUnrealizedConversionCastOp)
            {
                LLVM_DEBUG(llvm::dbgs() 
                    << "\n -> Next UnrealizedConversionCastOp: \n" 
                    << nextUnrealizedConversionCastOp 
                    << " <- result type: " 
                    << nextUnrealizedConversionCastOp.getResult(0).getType() 
                    << " -> input: " << unrealizedConversionCastOp.getOperand(0).getType() 
                    << "\n";);

                // two casts of each other's result (a cycle) are not a pair to fold: replacing a value's uses
                // with itself asserts, and in a release build never finished (an enum stored as a value,
                // declFileEnumUsedAsValue.ts)
                if (nextUnrealizedConversionCastOp.getResult(0).getType() == unrealizedConversionCastOp.getOperand(0).getType()
                    && nextUnrealizedConversionCastOp.getResult(0) != unrealizedConversionCastOp.getOperand(0))
                {
                    // remove both
                    nextUnrealizedConversionCastOp->getResult(0).replaceAllUsesWith(unrealizedConversionCastOp.getOperand(0));
                    
                    removed.insert(nextUnrealizedConversionCastOp);
                    if (removed.find(unrealizedConversionCastOp) == removed.end())
                    {
                        removed.insert(unrealizedConversionCastOp);
                    }                    
                }
            }
        }

        if (!hasAnyUse)
        {
            removed.insert(unrealizedConversionCastOp);
        }
    }    

    for (auto removedOp : removed)
    {
        removedOp->erase();
    }

    return success();
}

// A TypeScript `main` returning nothing lowers to `void @main()`, and the C runtime that calls it
// reads an exit code out of the return register regardless. Whatever the last instruction happened
// to leave there became the process's exit code: zero under `gc` and `none` by luck, and 1 under
// `rc`, where the last thing `main` does is give back a reference. So an ahead-of-time `rc` build
// of `function main() { print(1); }` printed the right answer and told the shell it had failed.
//
// Give the entry point the signature its caller assumes: `i32 @main()` returning 0. Only for a
// `main` that returns nothing and takes nothing - a `main` returning a value is left alone here,
// and is a separate question (today it lowers to `double @main()`, which is wrong in the same way
// and for the same reason).
//
// The test for "will be linked into an executable" is not `isExecutable`: that is only true for
// `--emit=exe`, and everything that links a program here compiles with `--emit=obj` and calls the
// linker itself, which is how this went unnoticed once already. A JIT run has no C runtime reading
// a return register, and a DLL's `main` is not an entry point and may be something an importer
// resolves, so those two are the exclusions.
// The module's borrow facts (BorrowFactsExportPass) as the exported char array importers read: a
// char array, NUL included, so its bytes sit in the object file where the symbol points.
// ExportFixPass makes it dllexport on Windows, so the JIT finds it in the default library's DLL.
// The module's own facts for importers' --own-facts (SHARED_LIB_OWN_OBJECT_FACTS) are made the same way.
// So is the default library's keys-adapter marker (SHARED_LIB_KEYS_CONTRACT), but not `exported`: it is read from the
// static library's file alone, and every program linked with that library would export it.
static void emitBorrowFacts(mlir::ModuleOp m, llvm::StringRef attrName = SHARED_LIB_BORROW_FACTS_ATTR_NAME, bool exported = true)
{
    auto facts = m->getAttrOfType<mlir::ArrayAttr>(attrName);
    if (!facts)
    {
        return;
    }

    m->removeAttr(attrName);
    auto name = mlir::cast<mlir::StringAttr>(facts[0]).getValue();
    auto text = mlir::cast<mlir::StringAttr>(facts[1]).getValue().str();
    text.push_back(char(0));

    mlir::OpBuilder builder(m.getBodyRegion());
    builder.setInsertionPointToEnd(m.getBody());
    auto arrayType = LLVM::LLVMArrayType::get(builder.getI8Type(), text.size());
    auto globalOp = builder.create<LLVM::GlobalOp>(m.getLoc(), arrayType, /*isConstant=*/true, LLVM::Linkage::External,
                                                   name, builder.getStringAttr(text));
    if (exported)
    {
        globalOp.setSection(llvm::StringRef(DLL_EXPORT));
    }
}

// A program that sets a timer (setTimeout, setInterval) runs the timers' callbacks after main returns, in time order
// (USER RULING 2026-12-18, #1824): the library's __run_timers, called where main returns. And one that queues a microtask
// (queueMicrotask, #2038): the library keeps it as a timer due at once
static void runTimersAfterMain(mlir::ModuleOp m, CompileOptions &compileOptions)
{
    // only where the program uses one: the default library's declarations are in every module
    auto used = [&](StringRef name) {
        auto symbol = m.lookupSymbol(name);
        return symbol && !mlir::SymbolTable::symbolKnownUseEmpty(symbol, m);
    };
    if (compileOptions.isDLL || (!used("setTimeout") && !used("setInterval") && !used("queueMicrotask")))
    {
        return;
    }

    auto funcOp = dyn_cast_or_null<LLVM::LLVMFuncOp>(m.lookupSymbol(MAIN_ENTRY_NAME));
    if (!funcOp || funcOp.getBody().empty())
    {
        return;
    }

    auto runTimers = dyn_cast_or_null<LLVM::LLVMFuncOp>(m.lookupSymbol("__run_timers"));
    if (!runTimers)
    {
        mlir::OpBuilder builder(m.getBodyRegion());
        builder.setInsertionPointToEnd(m.getBody());
        runTimers = builder.create<LLVM::LLVMFuncOp>(
            m.getLoc(), "__run_timers", LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(m.getContext()), {}, false));
    }

    SmallVector<LLVM::ReturnOp> returns;
    funcOp.walk([&](LLVM::ReturnOp returnOp) { returns.push_back(returnOp); });
    for (auto returnOp : returns)
    {
        mlir::OpBuilder returnBuilder(returnOp);
        returnBuilder.create<LLVM::CallOp>(returnOp.getLoc(), runTimers, mlir::ValueRange{});
    }
}

// `main(argc: int, args: Ref<string>)`: the C runtime (or the JIT) gives C's texts, which have no length in front of
// them. The entry point first makes the program's own strings of them, in a table like C's, a null after the last one;
// never freed, as C's are not, and their count says so (a literal's).
static void makeStringsOfMainArguments(mlir::ModuleOp m, CompileOptions &compileOptions)
{
    if (compileOptions.isDLL)
    {
        return;
    }

    auto funcOp = dyn_cast_or_null<LLVM::LLVMFuncOp>(m.lookupSymbol(MAIN_ENTRY_NAME));
    if (!funcOp || funcOp.getBody().empty() || funcOp.getNumArguments() < 2 || funcOp.getArgument(1).use_empty() ||
        !isa<LLVM::LLVMPointerType>(funcOp.getArgument(1).getType()))
    {
        return;
    }

    auto loc = mlir::UnknownLoc::get(m.getContext());
    mlir::OpBuilder builder(m.getBodyRegion());
    auto ptrType = LLVM::LLVMPointerType::get(m.getContext());
    auto i8Type = builder.getI8Type();
    auto sizeType = builder.getIntegerType(compileOptions.sizeBits());
    auto i32Type = builder.getI32Type();

    auto functionNamed = [&](StringRef name, mlir::Type result, ArrayRef<mlir::Type> inputs) {
        auto function = dyn_cast_or_null<LLVM::LLVMFuncOp>(m.lookupSymbol(name));
        if (!function)
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToEnd(m.getBody());
            function = builder.create<LLVM::LLVMFuncOp>(loc, name, LLVM::LLVMFunctionType::get(result, inputs, false));
        }

        return function;
    };
    auto mallocOp = functionNamed("malloc", ptrType, {sizeType});
    auto strlenOp = functionNamed("strlen", sizeType, {ptrType});

    builder.setInsertionPointToEnd(m.getBody());
    auto helper = builder.create<LLVM::LLVMFuncOp>(loc, "__tslang_main_arguments", LLVM::LLVMFunctionType::get(ptrType, {ptrType}, false),
                                                   LLVM::Linkage::Internal);
    auto *entry = helper.addEntryBlock(builder);
    auto addBlock = [&](ArrayRef<mlir::Type> types) {
        return builder.createBlock(&helper.getBody(), helper.getBody().end(), types, SmallVector<mlir::Location>(types.size(), loc));
    };
    auto *none = addBlock({});
    auto *counting = addBlock({sizeType});
    auto *counted = addBlock({});
    auto *making = addBlock({sizeType});
    auto *make = addBlock({});
    auto *made = addBlock({});

    auto size = [&](int64_t value) -> mlir::Value {
        return builder.create<LLVM::ConstantOp>(loc, sizeType, builder.getIntegerAttr(sizeType, value));
    };
    auto at = [&](mlir::Type type, mlir::Value base, mlir::Value index) -> mlir::Value {
        return builder.create<LLVM::GEPOp>(loc, ptrType, type, base, mlir::ValueRange{index});
    };
    auto add = [&](mlir::Value left, mlir::Value right) -> mlir::Value { return builder.create<LLVM::AddOp>(loc, left, right); };
    auto isNull = [&](mlir::Value pointer) -> mlir::Value {
        return builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, pointer, builder.create<LLVM::ZeroOp>(loc, ptrType));
    };
    auto call = [&](LLVM::LLVMFuncOp function, mlir::Value argument) -> mlir::Value {
        return builder.create<LLVM::CallOp>(loc, function, mlir::ValueRange{argument}).getResult();
    };
    mlir::Value texts = entry->getArgument(0);

    builder.setInsertionPointToStart(entry);
    // a host may give no table at all (a WebAssembly one)
    builder.create<LLVM::CondBrOp>(loc, isNull(texts), none, mlir::ValueRange{}, counting, mlir::ValueRange{size(0)});

    builder.setInsertionPointToStart(none);
    builder.create<LLVM::ReturnOp>(loc, mlir::ValueRange{texts});

    builder.setInsertionPointToStart(counting);
    mlir::Value count = counting->getArgument(0);
    auto last = isNull(builder.create<LLVM::LoadOp>(loc, ptrType, at(ptrType, texts, count)));
    auto next = add(count, size(1));
    builder.create<LLVM::CondBrOp>(loc, last, counted, mlir::ValueRange{}, counting, mlir::ValueRange{next});

    builder.setInsertionPointToStart(counted);
    auto table = call(mallocOp, builder.create<LLVM::MulOp>(loc, next, size(compileOptions.sizeBits() / 8)));
    builder.create<LLVM::BrOp>(loc, mlir::ValueRange{size(0)}, making);

    builder.setInsertionPointToStart(making);
    mlir::Value index = making->getArgument(0);
    auto text = builder.create<LLVM::LoadOp>(loc, ptrType, at(ptrType, texts, index));
    builder.create<LLVM::CondBrOp>(loc, isNull(text), made, make);

    builder.setInsertionPointToStart(make);
    auto length = call(strlenOp, text);
    // (with room for the text's hash, not found yet: StringHash.h)
    auto hashAt = builder.create<LLVM::AndOp>(loc, sizeType, mlir::ValueRange{add(length, size(4)), size(-4)});
    auto block = call(mallocOp, add(hashAt, size(CompileOptions::heapBlockHeaderBytes + ts_stringhash::HashBytes)));
    mlir::Value storedLength = sizeType == i32Type ? length : builder.create<LLVM::TruncOp>(loc, i32Type, length).getResult();
    builder.create<LLVM::StoreOp>(loc, storedLength, block);
    auto payload = at(i8Type, block, size(CompileOptions::heapBlockHeaderBytes));
    builder.create<LLVM::StoreOp>(
        loc, builder.create<LLVM::ConstantOp>(loc, i32Type, builder.getI32IntegerAttr(HEAP_BLOCK_IMMORTAL)),
        at(i8Type, payload, size(-CompileOptions::heapBlockCountBytes)));
    builder.create<LLVM::MemcpyOp>(loc, payload, text, add(length, size(1)), /*isVolatile=*/false);
    builder.create<LLVM::StoreOp>(loc, builder.create<LLVM::ConstantOp>(loc, i32Type, builder.getI32IntegerAttr(0)),
                                  at(i8Type, payload, hashAt));
    builder.create<LLVM::StoreOp>(loc, payload, at(ptrType, table, index));
    builder.create<LLVM::BrOp>(loc, mlir::ValueRange{add(index, size(1))}, making);

    builder.setInsertionPointToStart(made);
    builder.create<LLVM::StoreOp>(loc, builder.create<LLVM::ZeroOp>(loc, ptrType), at(ptrType, table, index));
    builder.create<LLVM::ReturnOp>(loc, mlir::ValueRange{table});

    builder.setInsertionPointToStart(&funcOp.getBody().front());
    // (a call without a debug location in a function that has debug information is refused by LLVM's verifier)
    auto strings = builder.create<LLVM::CallOp>(funcOp.getLoc(), helper, mlir::ValueRange{funcOp.getArgument(1)});
    funcOp.getArgument(1).replaceAllUsesExcept(strings.getResult(), strings);
}

static void giveEntryPointAnExitCode(mlir::ModuleOp m, CompileOptions &compileOptions)
{
    if (compileOptions.isJit || compileOptions.isDLL)
    {
        return;
    }

    auto funcOp = dyn_cast_or_null<LLVM::LLVMFuncOp>(m.lookupSymbol(MAIN_ENTRY_NAME));
    if (!funcOp || funcOp.getBody().empty())
    {
        return;
    }

    auto funcType = funcOp.getFunctionType();
    if (funcType.getNumParams() != 0 || !isa<LLVM::LLVMVoidType>(funcType.getReturnType()))
    {
        return;
    }

    // A call inside the module - a script's top-level `main();`, run by a global constructor -
    // calls the new signature and drops the code. Left `void @main()` for such a module, the C
    // runtime read the exit code from whatever the last call left in the register: 6, from
    // printing "done.\n", once -O0 kept it (gc_malloc_cse_o3.ts).
    SmallVector<LLVM::CallOp> internalCalls;
    m.walk([&](LLVM::CallOp callOp) {
        if (callOp.getCallee() && callOp.getCallee().value() == MAIN_ENTRY_NAME)
        {
            internalCalls.push_back(callOp);
        }
    });

    mlir::OpBuilder builder(funcOp);
    auto i32Type = builder.getI32Type();
    funcOp.setFunctionType(LLVM::LLVMFunctionType::get(i32Type, {}, false));

    for (auto callOp : internalCalls)
    {
        mlir::OpBuilder callBuilder(callOp);
        callBuilder.create<LLVM::CallOp>(callOp.getLoc(), funcOp, mlir::ValueRange{});
        callOp.erase();
    }

    SmallVector<LLVM::ReturnOp> returns;
    funcOp.walk([&](LLVM::ReturnOp returnOp) {
        if (returnOp.getNumOperands() == 0)
        {
            returns.push_back(returnOp);
        }
    });

    for (auto returnOp : returns)
    {
        mlir::OpBuilder returnBuilder(returnOp);
        auto zero = returnBuilder.create<LLVM::ConstantOp>(returnOp.getLoc(), i32Type,
                                                           returnBuilder.getI32IntegerAttr(0));
        returnBuilder.create<LLVM::ReturnOp>(returnOp.getLoc(), mlir::ValueRange{zero});
        returnOp.erase();
    }
}

// The module's comdat tables (addComdatSelector) become its first operations. MLIR's verifier and its translation to
// LLVM IR look the table up by name for every global and function that has a comdat (a vtable, an
// RTTI record, a generic's instance), each time scanning the module from its start: with the table
// last in a module of 4,000 classes the translation took 2.9 s, with it first 0.5 s. The globals
// lowered since it was created were put in front of it, so it is moved once the conversion is
// done. Where it stands changes nothing in the LLVM IR.
static void moveComdatsFirst(mlir::ModuleOp m)
{
    auto *body = m.getBody();
    SmallVector<mlir::Operation *> tables;
    for (auto &moduleOp : *body)
    {
        if (isa<mlir::LLVM::ComdatOp>(&moduleOp))
        {
            tables.push_back(&moduleOp);
        }
    }

    // in the order they stand in, so the same module always comes out the same
    mlir::Operation *after = nullptr;
    for (auto *table : tables)
    {
        if (after)
        {
            if (after->getNextNode() != table)
            {
                table->moveAfter(after);
            }
        }
        else if (table != &body->front())
        {
            table->moveBefore(&body->front());
        }

        after = table;
    }
}

// A function given as another function type (its result dropped or widened, fewer parameters than the type has) is an
// adapter that calls it, and was not equal to it: `handlers.indexOf(f)` did not find `f` (#2714). A module that compares
// functions compares them by what the adapters call, `__tslang_same_function(code, this, code, this)`, which
// FunctionAdaptersPass makes, with the list of the adapters.
static void addSameFunction(ModuleOp m, mlir::Type intPtrType)
{
    llvm::MapVector<mlir::Attribute, std::pair<mlir_ts::FuncOp, mlir::Attribute>> adapters;
    for (auto funcOp : m.getBody()->getOps<mlir_ts::FuncOp>())
    {
        if (auto adapterOf = funcOp->removeAttr(ADAPTER_OF_ATTR_NAME))
        {
            adapters.insert({funcOp.getSymNameAttr(), {funcOp, adapterOf}});
        }
    }

    for (auto &[name, adapter] : adapters)
    {
        auto [funcOp, adapterOf] = adapter;
        // an adapter of an adapter is one of what that one calls: the one between may be inlined and gone
        for (auto next = adapters.find(adapterOf); next != adapters.end(); next = adapters.find(adapterOf))
        {
            adapterOf = next->second.second;
        }

        auto callee = dyn_cast<mlir::StringAttr>(adapterOf);
        auto holds = callee ? llvm::StringRef()
                     : isa<mlir_ts::FunctionType>(cast<mlir::TypeAttr>(adapterOf).getValue()) ? llvm::StringRef(ADAPTER_HOLDS_PLAIN)
                                                                                             : llvm::StringRef(ADAPTER_HOLDS_WITH_THIS);
        funcOp->setAttr(ADAPTER_FUNCTION_ATTR_NAME, callee ? callee : mlir::StringAttr::get(m.getContext(), holds));
    }

    auto isFunction = [](mlir::Type type) {
        while (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            type = optionalType.getElementType();
        }

        return isa<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType, mlir_ts::FunctionType>(type);
    };
    auto compares = m.walk([&](mlir_ts::LogicalBinaryOp op) {
        return isFunction(op.getOperand1().getType()) && isFunction(op.getOperand2().getType()) ? WalkResult::interrupt()
                                                                                               : WalkResult::advance();
    });
    if (!compares.wasInterrupted())
    {
        return;
    }

    OpBuilder builder(m.getContext());
    builder.setInsertionPointToEnd(m.getBody());
    builder.create<LLVM::LLVMFuncOp>(mlir::UnknownLoc::get(m.getContext()), SAME_FUNCTION_NAME,
                                     LLVM::LLVMFunctionType::get(builder.getI1Type(), {intPtrType, intPtrType, intPtrType, intPtrType}));
}

void TypeScriptToLLVMLoweringPass::runOnOperation()
{
    auto m = getOperation();

    // The type converter sizes pointers, structs and unions and computes alignment with this layout,
    // so it has to be the target's. MLIRGenModule has already put the TargetMachine's layout on the
    // module. LLVM's default layout - what this used before - has 8-byte pointers and a 4-byte-aligned
    // i64, wrong for i686 in the first and for x64 in the second, so a module without the attribute is
    // an error rather than a fallback. SizeOfOp does not read this layout (it emits getelementptr
    // null, 1, which LLVM folds with the module's layout), but union storage sizing
    // (getUnionStorageSize), getIntPtrType and debug-info offsets do. Checked before anything else, so
    // the pass fails before it has changed the module (the @dllname renames below).
    auto dataLayoutAttr = m->getAttrOfType<mlir::StringAttr>(mlir::LLVM::LLVMDialect::getDataLayoutAttrName());
    if (!dataLayoutAttr)
    {
        m.emitError() << TSLANG_CODE(20091) << "module has no '" << mlir::LLVM::LLVMDialect::getDataLayoutAttrName()
                      << "' attribute; MLIRGenModule sets it from the target triple's TargetMachine, and lowering "
                         "will not guess a layout";
        signalPassFailure();
        return;
    }

    auto parsedDataLayout = llvm::DataLayout::parse(dataLayoutAttr.getValue());
    if (!parsedDataLayout)
    {
        m.emitError() << TSLANG_CODE(20092) << "invalid data layout '" << dataLayoutAttr.getValue()
                      << "': " << llvm::toString(parsedDataLayout.takeError());
        signalPassFailure();
        return;
    }


    // A box of a number (`const i = new (TypeOf<1>)()`) nothing reads but its debug variable (--di): without debug
    // info nothing uses it and it is never made; with it, the debug variable alone kept the allocation, and under rc,
    // own and none, where nothing frees a value box but `delete`, it leaked once per run of the code. It is dropped
    // with its debug variable, as it is without debug info.
    SmallVector<mlir_ts::NewOp> debugOnlyBoxes;
    m.walk([&](mlir_ts::NewOp newOp) {
        if (isa<mlir_ts::ValueRefType>(newOp.getType()) && !newOp->use_empty() &&
            llvm::all_of(newOp->getUsers(), [](Operation *user) { return isa<mlir_ts::DebugVariableOp>(user); }))
        {
            debugOnlyBoxes.push_back(newOp);
        }
    });

    for (auto newOp : debugOnlyBoxes)
    {
        for (auto *user : llvm::make_early_inc_range(newOp->getUsers()))
        {
            user->erase();
        }

        newOp->erase();
    }

    // @dllname on a global: unlike a function, an LLVM global carries no string attribute
    // ExportFixPass could rename it by, so rename the symbol and its uses here instead
    SmallVector<mlir_ts::GlobalOp> renamedGlobals;
    m.walk([&](mlir_ts::GlobalOp globalOp) {
        if (globalOp->hasAttr(DLL_NAME))
        {
            renamedGlobals.push_back(globalOp);
        }
    });

    for (auto globalOp : renamedGlobals)
    {
        auto dllName = globalOp->getAttrOfType<mlir::StringAttr>(DLL_NAME);
        globalOp->removeAttr(DLL_NAME);
        if (dllName == globalOp.getSymNameAttr())
        {
            continue;
        }

        // declared by several modules: one global, the one with a value if any has
        if (auto existing = dyn_cast_or_null<mlir_ts::GlobalOp>(SymbolTable::lookupSymbolIn(m, dllName)))
        {
            auto isDeclared = [](mlir_ts::GlobalOp op) { return op.getInitializerRegion().empty() && !op.getValueAttr(); };
            if (existing.getType() != globalOp.getType() || (!isDeclared(existing) && !isDeclared(globalOp)))
            {
                globalOp.emitError() << TSLANG_CODE(20093) << "'" << globalOp.getSymName() << "' binds symbol '" << dllName.getValue()
                                        << "', which another declaration has with another type or value";
                signalPassFailure();
                return;
            }

            if (isDeclared(globalOp))
            {
                if (failed(SymbolTable::replaceAllSymbolUses(globalOp, dllName, m)))
                {
                    signalPassFailure();
                    return;
                }

                globalOp.erase();
                continue;
            }

            existing.erase();
        }

        if (failed(SymbolTable::replaceAllSymbolUses(globalOp, dllName, m)))
        {
            globalOp.emitError() << TSLANG_CODE(20094) << "can't rename global to @dllname '" << dllName.getValue() << "'";
            signalPassFailure();
            return;
        }

        SymbolTable::setSymbolName(globalOp, dllName);
    }

    // @dllname/@linkname on a function: renamed here rather than in ExportFixPass, where LLVM's
    // setName silently makes a taken name unique ("strlen.1") and the call binds nothing.
    // Several TS declarations may bind one C symbol; the ones with the same TS type collapse into
    // one op. The type is compared as the TS type, not the LLVM one: string and Opaque both lower
    // to ptr, but the calls are still TS-typed here, and redirecting one to a callee of another
    // signature would fail the verifier.
    SmallVector<mlir_ts::FuncOp> renamedFuncs;
    // every name a rename moves a function away from, and where it goes: binding one of these
    // would bind whichever function holds the name when the loop gets there, so it is an error
    // whatever the order of the two declarations
    llvm::DenseMap<mlir::StringAttr, mlir::StringAttr> vacatedNames;
    m.walk([&](mlir_ts::FuncOp funcOp) {
        auto dllName = funcOp->getAttrOfType<mlir::StringAttr>(DLL_NAME);
        if (!dllName)
        {
            return;
        }

        // naming the symbol the function already has is a no-op; dropped up front so the loop
        // below never meets a still-attributed op under the target name
        if (dllName == funcOp.getSymNameAttr())
        {
            funcOp->removeAttr(DLL_NAME);
            return;
        }

        renamedFuncs.push_back(funcOp);
        vacatedNames[funcOp.getSymNameAttr()] = dllName;
    });

    for (auto funcOp : renamedFuncs)
    {
        auto dllName = funcOp->getAttrOfType<mlir::StringAttr>(DLL_NAME);
        funcOp->removeAttr(DLL_NAME);

        auto vacated = vacatedNames.find(dllName);
        if (vacated != vacatedNames.end())
        {
            funcOp.emitError() << TSLANG_CODE(20095) << "'" << funcOp.getSymName() << "' binds symbol '" << dllName.getValue()
                                  << "', which @dllname/@linkname renames to '" << vacated->second.getValue() << "'";
            signalPassFailure();
            return;
        }

        auto existingSymbol = SymbolTable::lookupSymbolIn(m, dllName);
        if (existingSymbol)
        {
            auto existingFunc = dyn_cast<mlir_ts::FuncOp>(existingSymbol);
            if (!existingFunc)
            {
                funcOp.emitError() << TSLANG_CODE(20096) << "'" << funcOp.getSymName() << "' binds symbol '" << dllName.getValue()
                                      << "', which is not a function";
                signalPassFailure();
                return;
            }

            if (existingFunc.getFunctionType() != funcOp.getFunctionType())
            {
                funcOp.emitError() << TSLANG_CODE(20097) << "'" << funcOp.getSymName() << "' binds symbol '" << dllName.getValue()
                                      << "' with type " << funcOp.getFunctionType() << ", but '"
                                      << existingFunc.getSymName() << "' declares it with type "
                                      << existingFunc.getFunctionType();
                signalPassFailure();
                return;
            }

            if (!funcOp.isExternal() && !existingFunc.isExternal())
            {
                funcOp.emitError() << TSLANG_CODE(20098) << "'" << funcOp.getSymName() << "' and '" << existingFunc.getSymName()
                                      << "' both define symbol '" << dllName.getValue() << "'";
                signalPassFailure();
                return;
            }

            if (failed(SymbolTable::replaceAllSymbolUses(funcOp, dllName, m)))
            {
                funcOp.emitError() << TSLANG_CODE(20099) << "can't rename function to @dllname '" << dllName.getValue() << "'";
                signalPassFailure();
                return;
            }

            // keep whichever of the two has the body
            if (funcOp.isExternal())
            {
                funcOp.erase();
            }
            else
            {
                existingFunc.erase();
                SymbolTable::setSymbolName(funcOp, dllName);
            }

            continue;
        }

        if (failed(SymbolTable::replaceAllSymbolUses(funcOp, dllName, m)))
        {
            funcOp.emitError() << TSLANG_CODE(20099) << "can't rename function to @dllname '" << dllName.getValue() << "'";
            signalPassFailure();
            return;
        }

        SymbolTable::setSymbolName(funcOp, dllName);
    }

    // The first thing to define is the conversion target. This will define the
    // final target for this lowering. For this lowering, we are only targeting
    // the LLVM dialect.
    LLVMConversionTarget target(getContext());
    target.addLegalOp<ModuleOp>();

    // During this lowering, we will also be lowering the MemRef types, that are
    // currently being operated on, to a representation in LLVM. To perform this
    // conversion we use a TypeConverter as part of the lowering. This converter
    // details how one type maps to another. This is necessary now that we will be
    // doing more complicated lowerings, involving loop region arguments.
    mlir::DataLayout dl(m);
    LowerToLLVMOptions options(&getContext(), dl);
    options.dataLayout = *parsedDataLayout;

    options.allocLowering = LowerToLLVMOptions::AllocLowering::AlignedAlloc;
    DataLayoutAnalysis analysis(m);
    LLVMTypeConverter typeConverter(&getContext(), options, &analysis);

    // Now that the conversion target has been defined, we need to provide the
    // patterns used for lowering. At this point of the compilation process, we
    // have a combination of `typescript`, `affine`, and `std` operations. Luckily, there
    // are already exists a set of patterns to transform `affine` and `std`
    // dialects. These patterns lowering in multiple stages, relying on transitive
    // lowerings. Transitive lowering, or A->B->C lowering, is when multiple
    // patterns must be applied to fully transform an illegal operation into a
    // set of legal ones.
    RewritePatternSet patterns(&getContext());
    populateAffineToStdConversionPatterns(patterns);
    arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
    index::populateIndexToLLVMConversionPatterns(typeConverter, patterns);
    cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);
    cf::populateAssertToLLVMConversionPattern(typeConverter, patterns);
    populateMathToLLVMConversionPatterns(typeConverter, patterns);
    populateFuncToLLVMConversionPatterns(typeConverter, patterns);

#ifdef ENABLE_ASYNC
    populateAsyncStructuralTypeConversionsAndLegality(typeConverter, patterns, target);
#endif

    addSameFunction(m, LLVMTypeConverterHelper(&typeConverter).getIntPtrType(0));

    // The only remaining operation to lower from the `typescript` dialect, is the PrintOp.
    TsLlvmContext tsLlvmContext{tsContext.compileOptions};
    for (auto existing : m.getBody()->getOps<mlir_ts::GlobalConstructorOp>())
    {
        if (existing->hasAttr(AFTER_GLOBALS_ATTR_NAME))
        {
            continue;
        }

        tsLlvmContext.nextGlobalConstructorPriority =
            std::max<int64_t>(tsLlvmContext.nextGlobalConstructorPriority, existing.getPriority().getSExtValue() + 1);
    }

    for (auto funcOp : m.getBody()->getOps<mlir_ts::FuncOp>())
    {
        if (funcOp.getName().starts_with("__tslang_gpu_launch") || funcOp.getName().starts_with("__tslang_gpu_reduce"))
        {
            tsLlvmContext.launchesGpuKernels = true;
            break;
        }
    }

    // ...and above every priority a global was given (GLOBAL_CONSTRUCTOR_PRIORITY_ATTR_NAME)
    for (auto globalOp : m.getBody()->getOps<mlir_ts::GlobalOp>())
    {
        if (auto reserved = globalOp->getAttrOfType<mlir::IntegerAttr>(GLOBAL_CONSTRUCTOR_PRIORITY_ATTR_NAME))
        {
            tsLlvmContext.nextGlobalConstructorPriority =
                std::max<int64_t>(tsLlvmContext.nextGlobalConstructorPriority, reserved.getInt() + 1);
        }
    }

    patterns.insert<
        AddressOfOpLowering, ArithmeticUnaryOpLowering, ArithmeticBinaryOpLowering,
        AssertOpLowering, CastOpLowering, ConstantOpLowering, DefaultOpLowering, 
        ValueOptionalOpLowering, UndefOptionalOpLowering, HasValueOpLowering, ValueOpLowering, 
        ValueOrDefaultOpLowering, SymbolRefOpLowering, GlobalOpLowering, GlobalResultOpLowering,
        FuncOpLowering, LoadOpLowering, ElementRefOpLowering, PropertyRefOpLowering, ExtractPropertyOpLowering,
        PointerOffsetRefOpLowering, LogicalBinaryOpLowering, NullOpLowering, NewOpLowering, CreateTupleOpLowering,
        DeconstructTupleOpLowering, CreateArrayOpLowering, NewEmptyArrayOpLowering, NewArrayOpLowering, ArrayPushOpLowering,
        ArrayPopOpLowering, ArrayUnshiftOpLowering, ArrayShiftOpLowering, ArraySpliceOpLowering, ArrayViewOpLowering, DeleteOpLowering, 
        ParseFloatOpLowering, ParseIntOpLowering, IsNaNOpLowering, PrintOpLowering, ConvertFOpLowering, StoreOpLowering, SwapOpLowering, SizeOfOpLowering, TypeDescriptorOpLowering, RetainOpLowering, ReleaseOpLowering, RetainSlotOpLowering, ReleaseSlotOpLowering, RetainCellOpLowering, ReleaseCellOpLowering, ReleaseContentsOpLowering, MakeImmortalOpLowering, MarkImmortalCellOpLowering, TakeOutOfFieldOpLowering,
        InsertPropertyOpLowering, LengthOfOpLowering, SetLengthOfOpLowering, StringLengthOpLowering, StringResizeOpLowering, StringConcatOpLowering, StringAppendOpLowering, StringAppendResetOpLowering, StringCopyOpLowering,
        SharedNewOpLowering, SharedValueRefOpLowering, SharedCountOpLowering, MarkSharedOpLowering,
        WeakRefNewOpLowering, WeakRefDerefOpLowering,
        StringCompareOpLowering, AnyCompareOpLowering, CharToStringOpLowering, UndefOpLowering, CopyStructOpLowering, MemoryCopyOpLowering, MemoryMoveOpLowering, 
        LoadSaveValueLowering, ThrowUnwindOpLowering, ThrowCallOpLowering, TryEntryOpLowering,VariableOpLowering, DebugVariableOpLowering, AllocaOpLowering, InvokeOpLowering, AccessorUnwindEdgeOpLowering, 
        InvokeHybridOpLowering, VirtualSymbolRefOpLowering, ThisVirtualSymbolRefOpLowering, ThisSymbolRefOpLowering, InterfaceSymbolRefOpLowering, 
        NewInterfaceOpLowering, VTableOffsetRefOpLowering, LoadBoundRefOpLowering, StoreBoundRefOpLowering, CreateBoundRefOpLowering, 
        CreateBoundFunctionOpLowering, GetThisOpLowering, GetMethodOpLowering, TypeOfOpLowering, TypeOfAnyOpLowering, IsTupleOfLayoutOpLowering, AnyCallAdapterOpLowering, AnyKeysAdapterOpLowering, ActualClassKeysOpLowering, ActualClassTextOpLowering, ActualClassValueOpLowering, ActualClassNumberOpLowering, InterfaceObjectBoxOpLowering, CheckMembersOpLowering, IsTypeTagOfOpLowering, DebuggerOpLowering,
        UnreachableOpLowering, SymbolCallInternalOpLowering, CallInternalOpLowering, CallHybridInternalOpLowering, 
        ReturnInternalOpLowering, GlobalConstructorOpLowering, AppendToUsedOpLowering, ExtractInterfaceThisOpLowering, 
        ExtractInterfaceVTableOpLowering, BoxOpLowering, UnboxOpLowering, DialectCastOpLowering, CreateUnionInstanceOpLowering,
        GetValueFromUnionOpLowering, GetTypeInfoFromUnionOpLowering
#ifndef DISABLE_SWITCH_STATE_PASS
        ,
        SwitchStateOpLowering, StateLabelOpLowering, YieldReturnValOpLowering
#endif
        ,
        SwitchStateInternalOpLowering, LoadLibraryPermanentlyOpLowering, SearchForAddressOfSymbolOpLowering,
        AtomicRMWOpLowering, AtomicCmpXchgOpLowering, AtomicLoadOpLowering, AtomicStoreOpLowering, FenceOpLowering, InlineAsmOpLowering, CallIntrinsicOpLowering, LinkerOptionsOpLowering>(
            typeConverter, &getContext(), &tsLlvmContext);

    if (tsLlvmContext.compileOptions.isWindows)
    {
        using namespace windows;

        patterns.insert<
            LandingPadOpLowering, CompareCatchTypeOpLowering, BeginCatchOpLowering,
            SaveCatchVarOpLowering, EndCatchOpLowering, BeginCleanupOpLowering, EndCleanupOpLowering>(
                typeConverter, &getContext(), &tsLlvmContext);        
    }
    else
    {
        using namespace linux;

        patterns.insert<
            LandingPadOpLowering, CompareCatchTypeOpLowering, BeginCatchOpLowering,
            SaveCatchVarOpLowering, EndCatchOpLowering, BeginCleanupOpLowering, EndCleanupOpLowering>(
                typeConverter, &getContext(), &tsLlvmContext);        
    }

#ifdef ENABLE_TYPED_GC
    patterns.insert<
        GCMakeDescriptorOpLowering, GCNewExplicitlyTypedOpLowering>(typeConverter, &getContext(), &tsLlvmContext);
#endif        

    mlir::SmallPtrSet<mlir::Type, 32> usedTypes;
    populateTypeScriptConversionPatterns(typeConverter, m, usedTypes, tsContext.compileOptions);

    // in processing ops types will be changed by LLVM versions overtime, we need to have actual information about types 
    // when generate Debug Info
    if (tsLlvmContext.compileOptions.generateDebugInfo)
    {
        setDISubProgramTypesToFormOp(m, typeConverter, tsContext.compileOptions);
        preserveTypesForDebugInfo(m, typeConverter, tsContext.compileOptions);
    }

    LLVM_DEBUG(llvm::dbgs() << "\n!! BEFORE DUMP: \n" << m << "\n";);

    // the vtables of @final interfaces (FINAL_INTERFACE_ATTR_NAME), noted before their globals are
    // replaced
    SmallVector<std::pair<std::string, std::string>> finalInterfaceVTables;
    for (auto globalOp : m.getOps<mlir_ts::GlobalOp>())
    {
        if (auto finalInterface = globalOp->getAttrOfType<mlir::StringAttr>(FINAL_INTERFACE_ATTR_NAME))
        {
            finalInterfaceVTables.push_back({finalInterface.getValue().str(), globalOp.getSymName().str()});
        }
    }

    // The LLVM globals of the module, for the helpers that ask whether one exists and where the
    // next one goes (LLVMGlobalsIndex.h). It listens to the conversion, to forget what a failed
    // pattern created.
    LLVMGlobalsIndex globalsIndex(m);
    globalsIndex.tableSymbols();
    ConversionConfig conversionConfig;
    conversionConfig.listener = &globalsIndex;
    tsContext.compileOptions.llvmGlobalsIndex = &globalsIndex;
    auto converted = applyFullConversion(m, target, std::move(patterns), conversionConfig);
    tsContext.compileOptions.llvmGlobalsIndex = nullptr;

    if (failed(converted))
    {
        signalPassFailure();
    }

    moveComdatsFirst(m);

    // For each, a global named for the interface and the vtable that holds the vtable's address:
    // how SpeculativeDirectCallPass finds every vtable the interface has (FINAL_INTERFACE_IR_PREFIX).
    // Nothing else reads it.
    for (auto &[interfaceName, vtableName] : finalInterfaceVTables)
    {
        auto markerName = (llvm::Twine(FINAL_INTERFACE_IR_PREFIX) + interfaceName + ":" + vtableName).str();
        if (m.lookupSymbol(markerName))
        {
            continue;
        }

        OpBuilder builder(m.getBodyRegion());
        builder.setInsertionPointToEnd(m.getBody());
        auto loc = m.getLoc();
        auto ptrType = LLVM::LLVMPointerType::get(builder.getContext());
        auto marker = builder.create<LLVM::GlobalOp>(loc, ptrType, true, LLVM::Linkage::Internal, markerName, mlir::Attribute());
        auto *block = new mlir::Block();
        marker.getInitializerRegion().push_back(block);
        builder.setInsertionPointToStart(block);
        // null, should the vtable not be a global: the pass then knows it cannot read every vtable
        mlir::Value address = m.lookupSymbol<LLVM::GlobalOp>(vtableName)
                                  ? mlir::Value(builder.create<LLVM::AddressOfOp>(loc, ptrType, vtableName))
                                  : mlir::Value(builder.create<LLVM::ZeroOp>(loc, ptrType));
        builder.create<LLVM::ReturnOp>(loc, mlir::ValueRange{address});
    }

    LLVM_DEBUG(llvm::dbgs() << "\n!! AFTER DUMP - BEFORE CLEANUP: \n" << m << "\n";);

    cleanupUnrealizedConversionCast(m);

    runTimersAfterMain(m, tsContext.compileOptions);
    makeStringsOfMainArguments(m, tsContext.compileOptions);
    giveEntryPointAnExitCode(m, tsContext.compileOptions);

    emitBorrowFacts(m);
    emitBorrowFacts(m, SHARED_LIB_OWN_OBJECT_FACTS_ATTR_NAME);
    emitBorrowFacts(m, SHARED_LIB_KEYS_CONTRACT_ATTR_NAME, /*exported=*/false);

    LLVM_DEBUG(llvm::dbgs() << "\n!! AFTER DUMP: \n" << m << "\n";);

    LLVM_DEBUG(verifyModule(m););
}

/// Create a pass for lowering operations the remaining `TypeScript` operations, as
/// well as `Affine` and `Std`, to the LLVM dialect for codegen.
std::unique_ptr<mlir::Pass> mlir::typescript::createLowerToLLVMPass(CompileOptions &compileOptions)
{
    return std::make_unique<TypeScriptToLLVMLoweringPass>(compileOptions);
}
