#ifndef MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_CONVERTERLOGIC_H_
#define MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_CONVERTERLOGIC_H_

#include "TypeScript/Config.h"
#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "TypeScript/LowerToLLVM/TypeHelper.h"
#include "TypeScript/LowerToLLVM/TypeConverterHelper.h"
#include "TypeScript/LowerToLLVM/LLVMTypeConverterHelper.h"
#include "TypeScript/LowerToLLVM/CodeLogicHelper.h"
#include "TypeScript/LowerToLLVM/LLVMCodeHelperBase.h"

#include <limits>

using namespace mlir;
namespace mlir_ts = mlir::typescript;

namespace typescript
{

class ConvertLogic
{
    Operation *op;
    PatternRewriter &rewriter;
    TypeConverterHelper &tch;
    TypeHelper th;
    LLVMCodeHelperBase ch;
    CodeLogicHelper clh;
    Location loc;
    CompileOptions &compileOptions;

  public:
    ConvertLogic(Operation *op, PatternRewriter &rewriter, TypeConverterHelper &tch, Location loc, CompileOptions &compileOptions)
        : op(op), rewriter(rewriter), tch(tch), th(rewriter), ch(op, rewriter, tch.typeConverter, compileOptions), clh(op, rewriter), loc(loc),
          compileOptions(compileOptions)
    {
    }

    mlir::Value sprintf(int buffSize, std::string format, mlir::Value value)
    {
        auto i8PtrTy = th.getPtrType();

        auto llvmIndexType = tch.convertType(th.getIndexType());
        auto bufferSizeValue = clh.createIndexConstantOf(llvmIndexType, buffSize);

        auto opHash = std::hash<std::string>{}(format);

        std::stringstream formatVarName;
        formatVarName << "frmt_" << opHash;

        auto formatSpecifierCst = ch.getOrCreateGlobalString(formatVarName.str(), format);

        auto newVal = rewriter.create<mlir_ts::ConvertFOp>(loc, th.getStringType(), bufferSizeValue, formatSpecifierCst, ValueRange{value});
        return newVal;
    }

    // A number as JS writes it (Number::toString, ECMA-262 6.1.6.1.20): the fewest digits that read
    // back as the same double, plain decimal for a decimal exponent n in -6 < n <= 21 and `d.ddde+N`
    // otherwise; NaN, Infinity, -Infinity, and "0" for -0. `%g` kept 6 digits (`0.1 + 0.2` printed
    // 0.3, `2 ** 53 + 2` 9.0072e+015), and the MSVC CRT writes 3-digit exponents. The work is done
    // by a routine of the module's own (getOrCreateNumberToStringRoutine), over the CRT's
    // snprintf/sprintf_s and strtod, which every target already links for the other conversions and
    // parseFloat.
    mlir::Value sprintfOfF64(mlir::Value value)
    {
#ifdef NUMBER_F64
        mlir::Value doubleValue = value;
#else
        mlir::Value doubleValue = rewriter.create<LLVM::FPExtOp>(loc, rewriter.getF64Type(), value);
#endif
        auto llvmIndexType = tch.convertType(th.getIndexType());
        auto bufferSizeValue = clh.createIndexConstantOf(llvmIndexType, NUMBER_TO_STRING_BUFFER_SIZE);

        auto routine = getOrCreateNumberToStringRoutine();

        auto buffer = ch.StringAlloc(bufferSizeValue);
        rewriter.create<LLVM::CallOp>(loc, routine, ValueRange{buffer, doubleValue});
        ch.setStringLength(loc, buffer, ch.measureText(loc, buffer));
        return buffer;
    }

    // the longest text is 25 characters: "-0.00000" and 17 digits, or "-d.dddddddddddddddde-308"
    static constexpr int NUMBER_TO_STRING_BUFFER_SIZE = 32;
    // a sign, the 20 digits of 2^64 - 1 and the terminator
    static constexpr int INTEGER_TO_STRING_BUFFER_SIZE = 24;

    // `void __ts_decimal_to_string(ptr out, i64 magnitude, i32 decimals, i1 negative)`, internal to the
    // module: the unsigned `magnitude` with its last `decimals` digits after the point (12345 with 2 is
    // "123.45", 5 with 3 "0.005"). At most 25 bytes, for up to 21 decimals. The CRT's printf took most of the
    // time of a conversion.
    LLVM::LLVMFuncOp getOrCreateDecimalToStringRoutine()
    {
        constexpr auto name = "__ts_decimal_to_string";
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (auto existing = LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return existing;
        }

        auto ptrTy = th.getPtrType();
        auto i1Ty = rewriter.getI1Type();
        auto i8Ty = th.getI8Type();
        auto i32Ty = rewriter.getI32Type();
        auto i64Ty = rewriter.getI64Type();
        auto noLoc = mlir::UnknownLoc::get(rewriter.getContext());

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(
            compileOptions, rewriter, noLoc, name, th.getFunctionType(th.getVoidType(), {ptrTy, i64Ty, i32Ty, i1Ty}),
            LLVM::Linkage::Internal);

        auto *entry = funcOp.addEntryBlock(rewriter);
        auto &body = funcOp.getBody();
        auto out = entry->getArgument(0);
        auto decimals = entry->getArgument(2);
        auto *loopBlock = rewriter.createBlock(&body, body.end(), {i32Ty, i64Ty, i32Ty}, {noLoc, noLoc, noLoc});
        auto *pointBlock = rewriter.createBlock(&body, body.end());
        auto *nextBlock = rewriter.createBlock(&body, body.end(), {i32Ty}, {noLoc});
        auto *doneBlock = rewriter.createBlock(&body, body.end());

        auto i32Const = [&](int32_t v) { return clh.createI32ConstantOf(v); };
        auto i64Const = [&](int64_t v) -> mlir::Value {
            return rewriter.create<LLVM::ConstantOp>(noLoc, i64Ty, rewriter.getI64IntegerAttr(v));
        };
        auto character = [&](char c) -> mlir::Value {
            return rewriter.create<LLVM::ConstantOp>(noLoc, i8Ty, rewriter.getI8IntegerAttr(c));
        };
        auto at = [&](mlir::Value base, mlir::Value index) -> mlir::Value {
            return rewriter.create<LLVM::GEPOp>(noLoc, ptrTy, i8Ty, base, ArrayRef<LLVM::GEPArg>{index});
        };
        auto before = [&](mlir::Value position) -> mlir::Value {
            return rewriter.create<LLVM::SubOp>(noLoc, position, i32Const(1));
        };

        // the text is made from its end, in a buffer of the routine's
        rewriter.setInsertionPointToEnd(entry);
        auto scratch = rewriter.create<LLVM::AllocaOp>(noLoc, ptrTy, i8Ty, i32Const(NUMBER_TO_STRING_BUFFER_SIZE));
        auto last = i32Const(NUMBER_TO_STRING_BUFFER_SIZE - 1);
        rewriter.create<LLVM::StoreOp>(noLoc, character(0), at(scratch, last));
        rewriter.create<LLVM::BrOp>(noLoc, ValueRange{last, entry->getArgument(1), i32Const(0)}, loopBlock);

        // loop(position, rest, written): one digit
        rewriter.setInsertionPointToEnd(loopBlock);
        auto rest = loopBlock->getArgument(1);
        mlir::Value quotient = rewriter.create<LLVM::UDivOp>(noLoc, rest, i64Const(10));
        mlir::Value digit = rewriter.create<LLVM::SubOp>(noLoc, rest, rewriter.create<LLVM::MulOp>(noLoc, quotient, i64Const(10)));
        mlir::Value digitText = rewriter.create<LLVM::AddOp>(noLoc, rewriter.create<LLVM::TruncOp>(noLoc, i8Ty, digit), character('0'));
        auto digitPosition = before(loopBlock->getArgument(0));
        rewriter.create<LLVM::StoreOp>(noLoc, digitText, at(scratch, digitPosition));
        mlir::Value written = rewriter.create<LLVM::AddOp>(noLoc, loopBlock->getArgument(2), i32Const(1));
        auto atPoint = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, written, decimals);
        rewriter.create<LLVM::CondBrOp>(noLoc, atPoint, pointBlock, ValueRange{}, nextBlock, ValueRange{digitPosition});

        rewriter.setInsertionPointToEnd(pointBlock);
        auto pointPosition = before(digitPosition);
        rewriter.create<LLVM::StoreOp>(noLoc, character('.'), at(scratch, pointPosition));
        rewriter.create<LLVM::BrOp>(noLoc, ValueRange{pointPosition}, nextBlock);

        // (a digit is written before the point as well)
        rewriter.setInsertionPointToEnd(nextBlock);
        auto start = nextBlock->getArgument(0);
        auto more = rewriter.create<LLVM::OrOp>(
            noLoc, rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::ne, quotient, i64Const(0)),
            rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::sle, written, decimals));
        rewriter.create<LLVM::CondBrOp>(noLoc, more, loopBlock, ValueRange{start, quotient, written}, doneBlock, ValueRange{});

        rewriter.setInsertionPointToEnd(doneBlock);
        auto signPosition = before(start);
        rewriter.create<LLVM::StoreOp>(noLoc, character('-'), at(scratch, signPosition));
        mlir::Value from = rewriter.create<LLVM::SelectOp>(noLoc, entry->getArgument(3), signPosition, start);
        mlir::Value size = rewriter.create<LLVM::SubOp>(noLoc, i32Const(NUMBER_TO_STRING_BUFFER_SIZE), from);
        rewriter.create<LLVM::MemcpyOp>(noLoc, out, at(scratch, from), size, /*isVolatile=*/false);
        rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{});

        funcOp->walk([&](mlir::Operation *nested) { nested->setLoc(noLoc); });

        return funcOp;
    }

    // `void __ts_number_to_string(ptr out, f64 v)`, internal to the module (a public one in every
    // module collides when the modules link together), writing at most
    // NUMBER_TO_STRING_BUFFER_SIZE bytes. Most numbers have 15 digits or fewer: those are found by
    // arithmetic and written by __ts_decimal_to_string. The others' digits: for p = 0..16, `%.*e`
    // with p decimals until strtod reads the same double back, which gives the shortest correctly
    // rounded digit string (a shorter one ending in 0 would have matched first, so it has no
    // trailing zeros). The digits and the exponent are then laid out as JS does, by snprintf with
    // `%.*s` pieces.
    LLVM::LLVMFuncOp getOrCreateNumberToStringRoutine()
    {
        constexpr auto name = "__ts_number_to_string";
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (auto existing = LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return existing;
        }

        auto ptrTy = th.getPtrType();
        auto i8Ty = th.getI8Type();
        auto i32Ty = rewriter.getI32Type();
        auto f64Ty = rewriter.getF64Type();
        auto llvmIndexType = tch.convertType(th.getIndexType());
        auto noLoc = mlir::UnknownLoc::get(rewriter.getContext());

        // the target's CRT, not the host's, as ConvertF: sprintf_s is MSVC only
        auto printFunc = ch.getOrInsertFunction(compileOptions.isWindows ? "sprintf_s" : "snprintf",
                                                th.getFunctionType(i32Ty, {ptrTy, llvmIndexType, ptrTy}, true));
        auto strtodType = th.getFunctionType(f64Ty, {ptrTy, ptrTy});
        auto decimalRoutine = getOrCreateDecimalToStringRoutine();

        OpBuilder::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());

        auto funcOp = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, noLoc, name, th.getFunctionType(th.getVoidType(), {ptrTy, f64Ty}),
                                                        LLVM::Linkage::Internal);

        auto *entry = funcOp.addEntryBlock(rewriter);
        auto &body = funcOp.getBody();
        auto out = entry->getArgument(0);
        auto value = entry->getArgument(1);
        rewriter.setInsertionPointToStart(entry);

        auto newBlock = [&](TypeRange types = {}) {
            SmallVector<mlir::Location> locs(types.size(), noLoc);
            return rewriter.createBlock(&body, body.end(), types, locs);
        };

        auto i32Const = [&](int32_t v) { return clh.createI32ConstantOf(v); };
        auto text = [&](std::string s) { return ch.getOrCreateGlobalString(s); };
        auto bufferSize = clh.createIndexConstantOf(llvmIndexType, NUMBER_TO_STRING_BUFFER_SIZE);

        auto printTo = [&](mlir::Value dest, std::string format, ArrayRef<mlir::Value> args) {
            SmallVector<mlir::Value> values{dest, bufferSize, text(format)};
            values.append(args.begin(), args.end());
            rewriter.create<LLVM::CallOp>(noLoc, printFunc, values);
        };
        auto print = [&](std::string format, ArrayRef<mlir::Value> args) {
            printTo(out, format, args);
            rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{});
        };
        auto strtod = [&](mlir::Value str) {
            auto nullPtr = rewriter.create<LLVM::ZeroOp>(noLoc, ptrTy);
            return ch.callOrInsertFunction(noLoc, "strtod", strtodType, ValueRange{str, nullPtr}).getResult();
        };
        auto at = [&](mlir::Value base, mlir::Value index) -> mlir::Value {
            return rewriter.create<LLVM::GEPOp>(noLoc, ptrTy, i8Ty, base, ArrayRef<LLVM::GEPArg>{index});
        };
        auto icmp = [&](LLVM::ICmpPredicate predicate, mlir::Value l, mlir::Value r) -> mlir::Value {
            return rewriter.create<LLVM::ICmpOp>(noLoc, predicate, l, r);
        };
        auto fcmp = [&](LLVM::FCmpPredicate predicate, mlir::Value l, mlir::Value r) -> mlir::Value {
            return rewriter.create<LLVM::FCmpOp>(noLoc, predicate, l, r);
        };

        // entry: the scratch buffers, then NaN
        auto scratchSize = i32Const(NUMBER_TO_STRING_BUFFER_SIZE);
        auto scientific = rewriter.create<LLVM::AllocaOp>(noLoc, ptrTy, i8Ty, scratchSize);
        auto digits = rewriter.create<LLVM::AllocaOp>(noLoc, ptrTy, i8Ty, scratchSize);
        auto zero = clh.createF64ConstantOf(0.0);
        auto isNegative = fcmp(LLVM::FCmpPredicate::olt, value, zero);

        auto *nanBlock = newBlock();
        auto *notNanBlock = newBlock();
        auto *infinityBlock = newBlock();
        auto *finiteBlock = newBlock();
        auto *zeroBlock = newBlock();
        auto *searchBlock = newBlock();
        auto *loopBlock = newBlock({i32Ty});
        auto *foundBlock = newBlock();
        auto *plainIntegerBlock = newBlock();
        auto *notPlainIntegerBlock = newBlock();
        auto *plainFractionBlock = newBlock();
        auto *notPlainFractionBlock = newBlock();
        auto *smallFractionBlock = newBlock();
        auto *exponentBlock = newBlock();

        rewriter.setInsertionPointToEnd(entry);
        rewriter.create<LLVM::CondBrOp>(noLoc, fcmp(LLVM::FCmpPredicate::uno, value, value), nanBlock, notNanBlock);

        rewriter.setInsertionPointToEnd(nanBlock);
        print("NaN", {});

        rewriter.setInsertionPointToEnd(notNanBlock);
        mlir::Value magnitude = rewriter.create<LLVM::FAbsOp>(noLoc, f64Ty, value);
        auto infinity = clh.createF64ConstantOf(std::numeric_limits<double>::infinity());
        rewriter.create<LLVM::CondBrOp>(noLoc, fcmp(LLVM::FCmpPredicate::oeq, magnitude, infinity), infinityBlock,
                                        finiteBlock);

        rewriter.setInsertionPointToEnd(infinityBlock);
        print("%s", {rewriter.create<LLVM::SelectOp>(noLoc, isNegative, text("-Infinity"), text("Infinity"))});

        // -0 is "0" as well
        rewriter.setInsertionPointToEnd(finiteBlock);
        rewriter.create<LLVM::CondBrOp>(noLoc, fcmp(LLVM::FCmpPredicate::oeq, value, zero), zeroBlock, searchBlock);

        rewriter.setInsertionPointToEnd(zeroBlock);
        print("0", {});

        // an integer below 2^53 is its own shortest digits (its neighbours are whole numbers too), written plainly
        // as JS does up to 1e21: not the search below - which took up to 17 rounds of formatting and
        // reading back, 5 us a conversion (`"a" + k` of a `k: number` ran 20 times slower than of an s32, TSLANG 218)
        auto *maybeIntegerBlock = newBlock();
        auto *integerBlock = newBlock();
        auto *notIntegerBlock = newBlock();
        rewriter.setInsertionPointToEnd(searchBlock);
        auto twoTo53 = clh.createF64ConstantOf(9007199254740992.0);
        rewriter.create<LLVM::CondBrOp>(noLoc, fcmp(LLVM::FCmpPredicate::olt, magnitude, twoTo53), maybeIntegerBlock,
                                        notIntegerBlock);

        rewriter.setInsertionPointToEnd(maybeIntegerBlock);
        auto i64Ty = rewriter.getI64Type();
        mlir::Value whole = rewriter.create<LLVM::FPToSIOp>(noLoc, i64Ty, value);
        mlir::Value wholeBack = rewriter.create<LLVM::SIToFPOp>(noLoc, f64Ty, whole);
        rewriter.create<LLVM::CondBrOp>(noLoc, fcmp(LLVM::FCmpPredicate::oeq, wholeBack, value), integerBlock,
                                        notIntegerBlock);

        auto printDecimal = [&](mlir::Value digitsValue, mlir::Value decimalsValue) {
            rewriter.create<LLVM::CallOp>(noLoc, decimalRoutine, ValueRange{out, digitsValue, decimalsValue, isNegative});
            rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{});
        };

        rewriter.setInsertionPointToEnd(integerBlock);
        printDecimal(rewriter.create<LLVM::FPToSIOp>(noLoc, i64Ty, magnitude), i32Const(0));

        auto *fractionLoopBlock = newBlock({i32Ty, f64Ty});
        auto *fractionTryBlock = newBlock();
        auto *fractionBlock = newBlock();
        auto *nextFractionBlock = newBlock();
        auto *probeBlock = newBlock();
        rewriter.setInsertionPointToEnd(notIntegerBlock);
        mlir::Value sign = rewriter.create<LLVM::SelectOp>(noLoc, isNegative, text("-"), text(""));
        auto tenTo15 = clh.createF64ConstantOf(1e15);
        auto inPlainRange = rewriter.create<LLVM::AndOp>(
            noLoc, fcmp(LLVM::FCmpPredicate::oge, magnitude, clh.createF64ConstantOf(1e-6)),
            fcmp(LLVM::FCmpPredicate::olt, magnitude, tenTo15));
        rewriter.create<LLVM::CondBrOp>(noLoc, inPlainRange, fractionLoopBlock,
                                        ValueRange{i32Const(1), clh.createF64ConstantOf(10.0)}, probeBlock, ValueRange{});

        // fraction(d, 10^d): a number of at most 15 digits, d of them after the point, is m / 10^d for a whole m below
        // 10^15. Both are exact doubles (d <= 21) and a division rounds as reading the text does, so the text reads
        // back as this number when the division gives it; a double has at most one such text, but for zeros at its end,
        // which the smallest d has none of. (The product is off by less than 0.23, so adding a half finds m.)
        rewriter.setInsertionPointToEnd(fractionLoopBlock);
        mlir::Value fractionDigits = fractionLoopBlock->getArgument(0);
        mlir::Value power = fractionLoopBlock->getArgument(1);
        mlir::Value scaled = rewriter.create<LLVM::FMulOp>(noLoc, magnitude, power);
        rewriter.create<LLVM::CondBrOp>(noLoc, fcmp(LLVM::FCmpPredicate::olt, scaled, tenTo15), fractionTryBlock, ValueRange{},
                                        loopBlock, ValueRange{i32Const(15)});

        rewriter.setInsertionPointToEnd(fractionTryBlock);
        mlir::Value candidate = rewriter.create<LLVM::FPToSIOp>(
            noLoc, i64Ty, rewriter.create<LLVM::FAddOp>(noLoc, scaled, clh.createF64ConstantOf(0.5)));
        mlir::Value divided = rewriter.create<LLVM::FDivOp>(noLoc, rewriter.create<LLVM::SIToFPOp>(noLoc, f64Ty, candidate), power);
        rewriter.create<LLVM::CondBrOp>(noLoc, fcmp(LLVM::FCmpPredicate::oeq, divided, magnitude), fractionBlock, nextFractionBlock);

        rewriter.setInsertionPointToEnd(fractionBlock);
        printDecimal(candidate, fractionDigits);

        rewriter.setInsertionPointToEnd(nextFractionBlock);
        rewriter.create<LLVM::BrOp>(
            noLoc,
            ValueRange{rewriter.create<LLVM::AddOp>(noLoc, fractionDigits, i32Const(1)),
                       rewriter.create<LLVM::FMulOp>(noLoc, power, clh.createF64ConstantOf(10.0))},
            fractionLoopBlock);

        // very large or small: 15 digits that do not read back leave 16 and 17 to try; those that do may be fewer
        rewriter.setInsertionPointToEnd(probeBlock);
        printTo(scientific, "%.*e", {i32Const(14), magnitude});
        auto has15Digits = fcmp(LLVM::FCmpPredicate::oeq, strtod(scientific), magnitude);
        mlir::Value firstDecimals = rewriter.create<LLVM::SelectOp>(noLoc, has15Digits, i32Const(0), i32Const(15));
        rewriter.create<LLVM::BrOp>(noLoc, ValueRange{firstDecimals}, loopBlock);

        // loop(p): `d.ddd...e+NN` with p decimals; 17 digits (p = 16) always read back
        rewriter.setInsertionPointToEnd(loopBlock);
        mlir::Value decimals = loopBlock->getArgument(0);
        printTo(scientific, "%.*e", {decimals, magnitude});
        auto readBack = strtod(scientific);
        auto exact = fcmp(LLVM::FCmpPredicate::oeq, readBack, magnitude);
        auto last = icmp(LLVM::ICmpPredicate::sge, decimals, i32Const(16));
        auto done = rewriter.create<LLVM::OrOp>(noLoc, exact, last);
        auto nextDecimals = rewriter.create<LLVM::AddOp>(noLoc, decimals, i32Const(1));
        rewriter.create<LLVM::CondBrOp>(noLoc, done, foundBlock, ValueRange{}, loopBlock, ValueRange{nextDecimals});

        // found: k digits, the first at [0] and the rest from [2]; the exponent after the 'e' at
        // [1] (no decimals) or [p + 2], read by strtod whatever its width ("e+08", MSVC's "e+008")
        rewriter.setInsertionPointToEnd(foundBlock);
        auto digitCount = rewriter.create<LLVM::AddOp>(noLoc, decimals, i32Const(1));
        auto noDecimals = icmp(LLVM::ICmpPredicate::eq, decimals, i32Const(0));
        auto exponentIndex = rewriter.create<LLVM::SelectOp>(noLoc, noDecimals, i32Const(2),
                                                             rewriter.create<LLVM::AddOp>(noLoc, decimals, i32Const(3)));
        auto exponent = rewriter.create<LLVM::FPToSIOp>(noLoc, i32Ty, strtod(at(scientific, exponentIndex)));
        // n: the position of the decimal point relative to the digits
        mlir::Value n = rewriter.create<LLVM::AddOp>(noLoc, exponent, i32Const(1));
        mlir::Value firstDigit = rewriter.create<LLVM::SExtOp>(noLoc, i32Ty, rewriter.create<LLVM::LoadOp>(noLoc, i8Ty, scientific));
        printTo(digits, "%c%.*s", {firstDigit, decimals, at(scientific, i32Const(2))});
        auto zeros = text("000000000000000000000");
        auto upTo21 = icmp(LLVM::ICmpPredicate::sle, n, i32Const(21));
        auto plainInteger = rewriter.create<LLVM::AndOp>(noLoc, icmp(LLVM::ICmpPredicate::sle, digitCount, n), upTo21);
        rewriter.create<LLVM::CondBrOp>(noLoc, plainInteger, plainIntegerBlock, notPlainIntegerBlock);

        // k <= n <= 21: the digits, then n - k zeros
        rewriter.setInsertionPointToEnd(plainIntegerBlock);
        print("%s%s%.*s", {sign, digits, rewriter.create<LLVM::SubOp>(noLoc, n, digitCount), zeros});

        rewriter.setInsertionPointToEnd(notPlainIntegerBlock);
        auto plainFraction = rewriter.create<LLVM::AndOp>(noLoc, icmp(LLVM::ICmpPredicate::sgt, n, i32Const(0)), upTo21);
        rewriter.create<LLVM::CondBrOp>(noLoc, plainFraction, plainFractionBlock, notPlainFractionBlock);

        // 0 < n < k: the first n digits, '.', the rest
        rewriter.setInsertionPointToEnd(plainFractionBlock);
        print("%s%.*s.%s", {sign, n, digits, at(digits, n)});

        rewriter.setInsertionPointToEnd(notPlainFractionBlock);
        auto smallFraction = rewriter.create<LLVM::AndOp>(noLoc, icmp(LLVM::ICmpPredicate::sgt, n, i32Const(-6)),
                                                          icmp(LLVM::ICmpPredicate::sle, n, i32Const(0)));
        rewriter.create<LLVM::CondBrOp>(noLoc, smallFraction, smallFractionBlock, exponentBlock);

        // -6 < n <= 0: "0.", -n zeros, the digits
        rewriter.setInsertionPointToEnd(smallFractionBlock);
        print("%s0.%.*s%s", {sign, rewriter.create<LLVM::SubOp>(noLoc, i32Const(0), n), zeros, digits});

        // otherwise d[.ddd]e+N / e-N
        rewriter.setInsertionPointToEnd(exponentBlock);
        auto dot = rewriter.create<LLVM::SelectOp>(noLoc, icmp(LLVM::ICmpPredicate::sgt, digitCount, i32Const(1)), text("."), text(""));
        print("%s%c%s%se%+d", {sign, firstDigit, dot, at(digits, i32Const(1)), rewriter.create<LLVM::SubOp>(noLoc, n, i32Const(1))});

        // the helpers above take the user's location for the constants and the string addresses;
        // a routine of its own has no debug scope to name
        funcOp->walk([&](mlir::Operation *nested) { nested->setLoc(noLoc); });

        return funcOp;
    }

    mlir::Value sprintfOfInt(mlir::Value valueIn, int width, bool isSigned)
    {
        mlir::Value value = valueIn;

        if (width <= 64)
        {
            auto i64Ty = rewriter.getI64Type();
            if (width < 64)
            {
                value = isSigned ? rewriter.create<LLVM::SExtOp>(loc, i64Ty, value).getResult()
                                 : rewriter.create<LLVM::ZExtOp>(loc, i64Ty, value).getResult();
            }

            mlir::Value zero = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, rewriter.getI64IntegerAttr(0));
            mlir::Value negative = isSigned
                                       ? rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, value, zero).getResult()
                                       : rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI1Type(), rewriter.getBoolAttr(false)).getResult();
            mlir::Value magnitude =
                rewriter.create<LLVM::SelectOp>(loc, negative, rewriter.create<LLVM::SubOp>(loc, zero, value), value);

            auto routine = getOrCreateDecimalToStringRoutine();
            auto buffer = ch.StringAlloc(clh.createIndexConstantOf(tch.convertType(th.getIndexType()), INTEGER_TO_STRING_BUFFER_SIZE));
            rewriter.create<LLVM::CallOp>(loc, routine, ValueRange{buffer, magnitude, clh.createI32ConstantOf(0), negative});
            ch.setStringLength(loc, buffer, ch.measureText(loc, buffer));
            return buffer;
        }

        std::string frm = "%";

        if (isSigned)
        {
            frm += "-";
        }

        switch (width)
        {
            case 8: 
                frm += "hh";
                break;
            case 16: 
                frm += "h";
                break;
            case 64: 
                frm += "ll";
                break;
            default:
                break;
        }

        if (isSigned)
        {
            frm += "i";
        }
        else
        {
            frm += "u";
        }

        if (width < 32)
        {
            if (isSigned)
            {
                value = rewriter.create<LLVM::SExtOp>(loc, tch.convertType(rewriter.getIntegerType(32)), value);
            }
            else
            {
                value = rewriter.create<LLVM::ZExtOp>(loc, tch.convertType(rewriter.getIntegerType(32)), value);
            }
        }

        return sprintf(50, frm, value);
    }

    mlir::Value intToString(mlir::Value value, int width, bool isSigned)
    {
        return sprintfOfInt(value, width, isSigned);
    }

    mlir::Value f64ToString(mlir::Value value)
    {
        return sprintfOfF64(value);
    }
};
} // namespace typescript

#endif // MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_CONVERTERLOGIC_H_
