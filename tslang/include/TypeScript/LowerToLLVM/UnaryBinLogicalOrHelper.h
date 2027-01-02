#ifndef MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_LOGICALORHELPER_H_
#define MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_LOGICALORHELPER_H_

#include "TypeScript/StringHash.h"
#include "TypeScript/Config.h"
#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "TypeScript/LowerToLLVM/LLVMTypeConverterHelper.h"
#include "TypeScript/LowerToLLVM/TypeConverterHelper.h"
#include "TypeScript/LowerToLLVM/TypeDescriptorLogic.h"
#include "TypeScript/MLIRLogic/TypeOfOpHelper.h"
#include "TypeScript/LowerToLLVM/LLVMCodeHelperBase.h"

#include "scanner_enums.h"

#define DEBUG_TYPE "llvm"

using namespace mlir;
namespace mlir_ts = mlir::typescript;

namespace typescript
{

template <typename StdIOpTy, typename V1, V1 v1, typename StdFOpTy, typename V2, V2 v2>
mlir::Value OptionalTypeLogicalOp(Operation *, SyntaxKind, PatternRewriter &, const LLVMTypeConverter &, CompileOptions&);

template <typename StdIOpTy, typename V1, V1 v1, typename StdFOpTy, typename V2, V2 v2>
mlir::Value UndefTypeLogicalOp(Operation *, SyntaxKind, PatternRewriter &, const LLVMTypeConverter &, CompileOptions&);

template <typename UnaryOpTy, typename StdIOpTy, typename StdFOpTy>
void UnaryOp(UnaryOpTy &unaryOp, mlir::Value oper, PatternRewriter &builder)
{
    auto type = oper.getType();
    if (type.isIntOrIndex())
    {
        builder.replaceOpWithNewOp<StdIOpTy>(unaryOp, type, oper);
    }
    else if (!type.isIntOrIndex() && type.isIntOrIndexOrFloat())
    {
        builder.replaceOpWithNewOp<StdFOpTy>(unaryOp, type, oper);
    }
    else
    {
        emitError(unaryOp.getLoc()) << TSLANG_CODE(20011) << "Not implemented operator for type 1: '" << type << "'";
        llvm_unreachable("not implemented");
    }
}

template <typename BinOpTy, typename StdIOpTy, typename StdFOpTy, typename UnsignedStdIOpTy = StdIOpTy>
LogicalResult BinOp(BinOpTy &binOp, mlir::Value left, mlir::Value right, PatternRewriter &builder)
{
    auto loc = binOp->getLoc();

    auto leftType = left.getType();
    if (leftType.isIntOrIndex())
    {
        if (leftType.isUnsignedInteger())
        {
            builder.replaceOpWithNewOp<UnsignedStdIOpTy>(binOp, left, right);
        }
        else
        {
            builder.replaceOpWithNewOp<StdIOpTy>(binOp, left, right);
        }
    }
    else if (!leftType.isIntOrIndex() && leftType.isIntOrIndexOrFloat())
    {
        builder.replaceOpWithNewOp<StdFOpTy>(binOp, left, right);
    }
    else if (dyn_cast_or_null<mlir_ts::NumberType>(leftType))
    {
        auto castLeft = builder.create<mlir_ts::CastOp>(loc, leftType, left);
        auto castRight = builder.create<mlir_ts::CastOp>(loc, leftType, right);
        builder.replaceOpWithNewOp<StdFOpTy>(binOp, castLeft, castRight);
    }
    else
    {
        emitError(binOp.getLoc()) << TSLANG_CODE(20012) << "Binary operation is not supported for type: " << leftType;
        return failure();
    }

    return success();
}

template <typename T>
std::string to_print(mlir::Type type)
{
    SmallString<128> exportType;
    raw_svector_ostream rso(exportType);        

    MLIRPrinter mp{};
    mp.printType<raw_svector_ostream>(rso, type);
    return exportType.str().str();      
}

template <typename StdIOpTy, typename V1, V1 v1, typename StdFOpTy, typename V2, V2 v2>
mlir::Value LogicOp(Operation *binOp, SyntaxKind op, mlir::Value left, mlir::Type leftType, mlir::Value right, mlir::Type rightType,
                    PatternRewriter &builder, const LLVMTypeConverter &typeConverter, CompileOptions &compileOptions)
{
    auto loc = binOp->getLoc();

    LLVMTypeConverterHelper llvmtch(&typeConverter);

    // A union's tag is read out of its LLVM struct. The lowering pattern hands over its operands
    // converted already, but an optional's unwrapped value (OptionalLogicHelper) is still a ts.union.
    auto asLLVMUnion = [&](mlir::Value value, mlir_ts::UnionType unionType) -> mlir::Value {
        auto llvmUnionType = typeConverter.convertType(unionType);
        return value.getType() == llvmUnionType
            ? value
            : builder.create<mlir_ts::DialectCastOp>(loc, llvmUnionType, value).getResult();
    };

    // Compared with null, a tagged union tells by its tag when its actual type (isUnionTypeNeedsTag)
    // has a null member. Without one, and with members that all hold null in their own pointer
    // (`A | B | null`), it is null when its value's pointer is null, whichever member's tag it
    // carries: a null `Handle` is a Handle holding a null pointer.
    auto nullCompare = [&](mlir::Value unionValue, mlir_ts::UnionType unionType) -> mlir::Value {
        ::typescript::MLIRTypeHelper mth(builder.getContext(), compileOptions);
        auto llvmUnion = asLLVMUnion(unionValue, unionType);

        // a union of classes is the object's pointer alone: null when it is null
        if (::typescript::MLIRTypeHelper::isClassesOnlyUnion(unionType, binOp))
        {
            auto zero = builder.create<LLVM::ZeroOp>(loc, llvmUnion.getType());
            return builder.create<StdIOpTy>(loc, v1, llvmUnion, zero);
        }

        // shapes told apart by their first field: no member is null, and there is no tag to read
        if (::typescript::MLIRTypeHelper::isFirstFieldDiscriminatedUnion(unionType))
        {
            auto falseValue = builder.create<LLVM::ConstantOp>(loc, builder.getI1Type(), builder.getBoolAttr(false));
            auto trueValue = builder.create<LLVM::ConstantOp>(loc, builder.getI1Type(), builder.getBoolAttr(true));
            return builder.create<StdIOpTy>(loc, v1, falseValue, trueValue);
        }

        mlir::Type actualType;
        mth.isUnionTypeNeedsTag(loc, unionType, actualType);
        auto actualUnionType = dyn_cast<mlir_ts::UnionType>(actualType);
        if (actualUnionType && mth.isNullAbsorbingUnion(actualUnionType))
        {
            // the first word of the value field: the pointer every member holds there
            auto pointerWord = builder.create<LLVM::ExtractValueOp>(loc, llvmUnion, ArrayRef<int64_t>{UNION_VALUE_INDEX, 0, 0});
            auto zero = builder.create<LLVM::ZeroOp>(loc, pointerWord.getType());
            return builder.create<StdIOpTy>(loc, v1, pointerWord, zero);
        }

        // The tag points into the type's descriptor (TypeOfOpHelper::typeDescriptorValue), whose kind
        // says null in one load and one compare - not a strcmp of the name with "null", which every
        // `Intersection | null` result paid for. A tag never set (a zeroed union) is not null, as it
        // was not equal to "null": it reads the descriptor of undefined instead.
        auto tagValue = builder.create<LLVM::ExtractValueOp>(loc, llvmtch.typeConverter->convertType(mth.getStringType()),
                            llvmUnion, MLIRHelper::getStructIndex(builder, UNION_TAG_INDEX));
        auto tagIsSet = builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, tagValue,
                                                     builder.create<LLVM::ZeroOp>(loc, tagValue.getType()));
        TypeOfOpHelper toh(builder);
        auto undefinedTag = builder.create<mlir_ts::DialectCastOp>(
            loc, tagValue.getType(), toh.typeDescriptorValue(loc, mlir_ts::UndefinedType::get(builder.getContext())));
        auto readTag = builder.create<LLVM::SelectOp>(loc, tagIsSet, tagValue, undefinedTag);
        TypeConverterHelper tch(&typeConverter);
        TypeDescriptorLogic tdl(builder, tch, loc, compileOptions);
        auto isNull = tdl.isKind(readTag, TYPE_KIND_NULL);
        auto trueValue = builder.create<LLVM::ConstantOp>(loc, isNull.getType(), builder.getBoolAttr(true));
        return builder.create<StdIOpTy>(loc, v1, isNull, trueValue);
    };

    // `T | null` of a @value type T that holds null in a pointer of its own (MLIRTypeHelper::
    // getValueNullNiche) is stored as T: it is null when that pointer is
    auto valueNullCompare = [&](mlir::Value unionValue, mlir_ts::UnionType unionType) -> mlir::Value {
        auto valueType = ::typescript::MLIRTypeHelper::getMissingValueElement(unionType);
        if (!valueType)
        {
            return mlir::Value();
        }

        auto niche = ::typescript::MLIRTypeHelper::getValueNullNiche(valueType);
        if (niche.empty())
        {
            return mlir::Value();
        }

        auto llvmValue = asLLVMUnion(unionValue, unionType);
        llvm::SmallVector<int64_t> path(niche.begin(), niche.end());
        auto pointerWord = builder.create<LLVM::ExtractValueOp>(loc, llvmValue, path);
        auto zero = builder.create<LLVM::ZeroOp>(loc, pointerWord.getType());
        return builder.create<StdIOpTy>(loc, v1, pointerWord, zero).getResult();
    };

    // `(() => void) | null`, which is held as the function
    auto isFunctionOrNull = [&](mlir::Location loc, mlir_ts::UnionType unionType) {
        ::typescript::MLIRTypeHelper mth(builder.getContext(), compileOptions);
        mlir::Type baseType;
        return !mth.isUnionTypeNeedsTag(loc, unionType, baseType) && mth.isAnyFunctionType(baseType);
    };

    // a value of a literal type (`false` out of a `false | undefined`, "s" out of a `"s" | undefined`) is compared as what it
    // is a literal of: no case below is a literal's, and the comparison was constant false
    auto withoutLiteral = [&](mlir::Value &value, mlir::Type &type) {
        auto literalType = dyn_cast<mlir_ts::LiteralType>(type);
        if (!literalType)
        {
            return;
        }

        type = literalType.getElementType();
        if (isa<mlir_ts::LiteralType>(value.getType()))
        {
            value = builder.create<mlir_ts::DialectCastOp>(loc, type, value);
        }
    };
    withoutLiteral(left, leftType);
    withoutLiteral(right, rightType);

    if (isa<mlir_ts::OptionalType>(leftType) || isa<mlir_ts::OptionalType>(rightType))
    {
        return OptionalTypeLogicalOp<StdIOpTy, V1, v1, StdFOpTy, V2, v2>(binOp, op, builder, typeConverter, compileOptions);
    }
    else if (isa<mlir_ts::UndefinedType>(leftType) || isa<mlir_ts::UndefinedType>(rightType))
    {
        return UndefTypeLogicalOp<StdIOpTy, V1, v1, StdFOpTy, V2, v2>(binOp, op, builder, typeConverter, compileOptions);
    }
    // a bigint is an i64; without it here a comparison of two bigints fell to the "not
    // applicable" warning at the bottom and was constant false - `u == v` of equal values
    // included (comparing against a literal went through the literal's own integer type)
    else if (leftType.isIntOrIndex() || isa<mlir_ts::BooleanType>(leftType) || isa<mlir_ts::CharType>(leftType) ||
             isa<mlir_ts::BigIntType>(leftType))
    {
        auto value = builder.create<StdIOpTy>(loc, v1, left, right);
        return value;
    }
    else if (!leftType.isIntOrIndex() && leftType.isIntOrIndexOrFloat())
    {
        auto value = builder.create<StdFOpTy>(loc, v2, left, right);
        return value;
    }
    else if (isa<mlir_ts::NumberType>(leftType))
    {
        auto castLeft = builder.create<mlir_ts::CastOp>(loc, leftType, left);
        auto castRight = builder.create<mlir_ts::CastOp>(loc, leftType, right);
        auto value = builder.create<StdFOpTy>(loc, v2, castLeft, castRight);
        return value;
    }
    // an enum is its element type once lowered: compared as that type. Without it two enum values
    // (`a == b`, `held == other` with `held: E | undefined`) fell to the "not applicable" warning
    // at the bottom and were constant false; only a member (a literal) compared, as an integer
    else if (auto leftEnumType = dyn_cast<mlir_ts::EnumType>(leftType))
    {
        auto rightElementType = isa<mlir_ts::EnumType>(rightType) ? cast<mlir_ts::EnumType>(rightType).getElementType() : rightType;
        return LogicOp<StdIOpTy, V1, v1, StdFOpTy, V2, v2>(binOp, op, left, leftEnumType.getElementType(), right, rightElementType, builder, typeConverter, compileOptions);
    }
    else if (isa<mlir_ts::StringType>(leftType))
    {
        if (left.getType() != right.getType())
        {
            right = builder.create<mlir_ts::CastOp>(loc, left.getType(), right);
        }

        auto boolType = mlir_ts::BooleanType::get(builder.getContext());
        auto llvmBoolType = typeConverter.convertType(boolType);
        mlir::Value value = builder.create<mlir_ts::StringCompareOp>(loc, boolType, left, right,
                                                              builder.getI32IntegerAttr((int)op));

        value = builder.create<mlir_ts::DialectCastOp>(loc, llvmBoolType, value);

        return value;
    }
    else if (isa<mlir_ts::AnyType>(leftType))
    {
        // the operands are lowered already, so an `any` and a string (or null) are both a `ptr`
        // and comparing their types said nothing: the string itself was handed over as the box,
        // and its bytes read as one - `let t: any = "text"; t == "text"` was false. Box it by
        // its TypeScript type, as a cast to `any` does - on the stack: the box lives for this
        // comparison only, and one on the heap was never freed under reference counting.
        auto rightElementType = isa<mlir_ts::LiteralType>(rightType) ? cast<mlir_ts::LiteralType>(rightType).getElementType() : rightType;
        if (!isa<mlir_ts::AnyType>(rightElementType) && !isa<mlir_ts::UnionType>(rightElementType))
        {
            auto ctx = builder.getContext();
            auto ptrTy = LLVM::LLVMPointerType::get(ctx);
            auto llvmIndexType = typeConverter.convertType(builder.getIndexType());
            auto boxType = LLVM::LLVMStructType::getLiteral(ctx, {llvmIndexType, ptrTy, right.getType()}, false);

            LLVMCodeHelperBase ch(binOp, builder, &typeConverter, compileOptions);
            auto box = ch.Alloca(boxType, 1);

            auto sizeMLIR = builder.create<mlir_ts::SizeOfOp>(loc, builder.getIndexType(), right.getType());
            auto size = builder.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, sizeMLIR);

            TypeOfOpHelper toh(builder);
            auto typeOfValue = builder.create<mlir_ts::DialectCastOp>(loc, ptrTy, toh.typeOfLogic(loc, rightElementType));

            auto fieldAddress = [&](int index) {
                return builder.create<LLVM::GEPOp>(loc, ptrTy, boxType, box, ArrayRef<LLVM::GEPArg>{0, index});
            };
            builder.create<LLVM::StoreOp>(loc, size, fieldAddress(ANY_SIZE));
            builder.create<LLVM::StoreOp>(loc, typeOfValue, fieldAddress(ANY_TYPE));
            builder.create<LLVM::StoreOp>(loc, right, fieldAddress(ANY_DATA));

            right = box;
        }
        else if (left.getType() != right.getType())
        {
            right = builder.create<mlir_ts::CastOp>(loc, left.getType(), right);
        }

        auto boolType = mlir_ts::BooleanType::get(builder.getContext());
        auto llvmBoolType = typeConverter.convertType(boolType);
        mlir::Value value = builder.create<mlir_ts::AnyCompareOp>(loc, boolType, left, right,
                                                              builder.getI32IntegerAttr((int)op));

        value = builder.create<mlir_ts::DialectCastOp>(loc, llvmBoolType, value);

        return value;
    }    
    else if (MLIRTypeCore::isNullableTypeNoUnion(leftType))
    {
        // in case of UnionType
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(rightType))
        {
            ::typescript::MLIRTypeHelper mth(builder.getContext(), compileOptions);
            mlir::Type baseType;
            if (mth.isUnionTypeNeedsTag(loc, unionType, baseType))
            {
                return nullCompare(right, unionType);
            }

            if (auto compared = valueNullCompare(right, unionType))
            {
                return compared;
            }

            // the union is the right operand, so it is the right type that becomes its base type:
            // passing the base type as the left type and the union again as the right one came
            // straight back here, until the compiler's stack ran out (`opaque != (opaque | null)`)
            return LogicOp<StdIOpTy, V1, v1, StdFOpTy, V2, v2>(binOp, op, left, leftType, right, baseType, builder, typeConverter, compileOptions);
        }

        // excluded string
        auto intPtrType = llvmtch.getIntPtrType(0);

        mlir::Value leftAsLLVMType = builder.create<mlir_ts::DialectCastOp>(loc, typeConverter.convertType(left.getType()), left);
        mlir::Value rightAsLLVMType = builder.create<mlir_ts::DialectCastOp>(loc, typeConverter.convertType(right.getType()), right);

        mlir::Value leftPtrValue = builder.create<LLVM::PtrToIntOp>(loc, intPtrType, leftAsLLVMType);
        mlir::Value rightPtrValue = builder.create<LLVM::PtrToIntOp>(loc, intPtrType, rightAsLLVMType);

        auto value = builder.create<StdIOpTy>(loc, v1, leftPtrValue, rightPtrValue);
        return value;
    }
    else if (isa<mlir_ts::SymbolType>(MLIRHelper::stripLiteralType(leftType))
             && isa<mlir_ts::SymbolType>(MLIRHelper::stripLiteralType(rightType)))
    {
        // a symbol is the address of a constant string, `Symbol(d)`, followed past its end by the symbol's
        // name (ConstantOpLowering): two symbols are the same when their names are. Not when their addresses
        // are - each module, and each library, holds its own copy of the string of `Symbol.for("d")`
        auto ctx = builder.getContext();
        auto stringType = mlir_ts::StringType::get(ctx);
        auto llvmPtrType = LLVM::LLVMPointerType::get(ctx);
        auto llvmIndexType = typeConverter.convertType(builder.getIndexType());

        auto nameOf = [&](mlir::Value symbol, mlir::Type symbolType) -> mlir::Value {
            mlir::Value text = builder.create<mlir_ts::DialectCastOp>(loc, typeConverter.convertType(symbolType), symbol);
            mlir::Value textAsString = builder.create<mlir_ts::DialectCastOp>(loc, stringType, text);
            mlir::Value length = builder.create<mlir_ts::StringLengthOp>(loc, builder.getIndexType(), textAsString);
            mlir::Value llvmLength = builder.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, length);
            // (past the text's hash, which follows its end: StringHash.h)
            auto constantOf = [&](int64_t number) -> mlir::Value {
                return builder.create<LLVM::ConstantOp>(loc, llvmIndexType, builder.getIntegerAttr(llvmIndexType, number));
            };
            mlir::Value hashAt = builder.create<LLVM::AndOp>(
                loc, llvmIndexType, ValueRange{builder.create<LLVM::AddOp>(loc, llvmLength, constantOf(4)), constantOf(-4)});
            mlir::Value offset = builder.create<LLVM::AddOp>(loc, hashAt, constantOf(ts_stringhash::HashBytes));
            mlir::Value name = builder.create<LLVM::GEPOp>(loc, llvmPtrType, builder.getI8Type(), text, ValueRange{offset});
            return builder.create<mlir_ts::DialectCastOp>(loc, stringType, name);
        };

        auto boolType = mlir_ts::BooleanType::get(ctx);
        mlir::Value value = builder.create<mlir_ts::StringCompareOp>(loc, boolType, nameOf(left, leftType), nameOf(right, rightType),
                                                                     builder.getI32IntegerAttr((int)op));
        // (a name is the end of another text: there is no length in front of it)
        value.getDefiningOp()->setAttr(C_TEXT_ATTR_NAME, builder.getUnitAttr());
        return builder.create<mlir_ts::DialectCastOp>(loc, typeConverter.convertType(boolType), value);
    }
    else if (isa<mlir_ts::InterfaceType>(leftType))
    {
        // an interface is the object it is made over: compared by its `this`. A null interface's
        // `this` is null whatever vtable it is seen through (the interface's null vtable, whose
        // methods throw - mlirGenNullInterfaceVTable - or none at all, zeroed storage)
        auto leftThisValue =
            left.getDefiningOp<mlir_ts::NullOp>() || left.getDefiningOp<LLVM::ZeroOp>() || matchPattern(left, m_Zero())
                ? left
                : builder.create<mlir_ts::ExtractInterfaceThisOp>(loc, mlir_ts::OpaqueType::get(leftType.getContext()), left);
        auto rightThisValue =
            right.getDefiningOp<mlir_ts::NullOp>() || right.getDefiningOp<LLVM::ZeroOp>() || matchPattern(right, m_Zero())
                ? right
                : builder.create<mlir_ts::ExtractInterfaceThisOp>(loc, mlir_ts::OpaqueType::get(rightType.getContext()), right);

        // excluded string
        auto intPtrType = llvmtch.getIntPtrType(0);

        mlir::Value leftThisValueAsLLVMType = builder.create<mlir_ts::DialectCastOp>(loc, typeConverter.convertType(leftThisValue.getType()), leftThisValue);
        mlir::Value rightThisValueAsLLVMType = builder.create<mlir_ts::DialectCastOp>(loc, typeConverter.convertType(rightThisValue.getType()), rightThisValue);

        mlir::Value leftPtrValue = builder.create<LLVM::PtrToIntOp>(loc, intPtrType, leftThisValueAsLLVMType);
        mlir::Value rightPtrValue = builder.create<LLVM::PtrToIntOp>(loc, intPtrType, rightThisValueAsLLVMType);

        auto value = builder.create<StdIOpTy>(loc, v1, leftPtrValue, rightPtrValue);
        return value;
    }
    else if (auto leftArrayType = dyn_cast<mlir_ts::ArrayType>(leftType))
    {
        // TODO, extract array pointer to compare
        TypeHelper th(builder);
        LLVMCodeHelper ch(binOp, builder, &typeConverter, compileOptions);
        TypeConverterHelper tch(&typeConverter);

        CastLogicHelper castLogic(binOp, builder, tch, compileOptions);

        LLVM_DEBUG(llvm::dbgs() << "\n\t LogicOp: left: " << left << " right: " << right << "\n";);

        auto leftArrayPtrValue =
            left.getDefiningOp<mlir_ts::NullOp>() || left.getDefiningOp<LLVM::ZeroOp>() || matchPattern(left, m_Zero())
                ? left
                : castLogic.extractArrayPtr(left, leftArrayType);
        auto rightArrayPtrValue =
            right.getDefiningOp<mlir_ts::NullOp>() || right.getDefiningOp<LLVM::ZeroOp>() || matchPattern(right, m_Zero())
                ? right
                : castLogic.extractArrayPtr(right, dyn_cast<mlir_ts::ArrayType>(rightType));

        // excluded string
        auto intPtrType = llvmtch.getIntPtrType(0);

        mlir::Value leftArrayPtrValueAsLLVMType = builder.create<mlir_ts::DialectCastOp>(loc, typeConverter.convertType(leftArrayPtrValue.getType()), leftArrayPtrValue);
        mlir::Value rightArrayPtrValueAsLLVMType = builder.create<mlir_ts::DialectCastOp>(loc, typeConverter.convertType(rightArrayPtrValue.getType()), rightArrayPtrValue);

        mlir::Value leftPtrValue = builder.create<LLVM::PtrToIntOp>(loc, intPtrType, leftArrayPtrValueAsLLVMType);
        mlir::Value rightPtrValue = builder.create<LLVM::PtrToIntOp>(loc, intPtrType, rightArrayPtrValueAsLLVMType);

        auto value = builder.create<StdIOpTy>(loc, v1, leftPtrValue, rightPtrValue);
        return value;        
    }    
    // a function value compared with null (`f !== null` of a `(() => void) | null`, which is the
    // function's own value): it is null when it has no code to run. Without it the comparison fell
    // to the "not applicable" warning at the bottom and was constant false
    else if (isa<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(leftType)
             && (right.getDefiningOp<mlir_ts::NullOp>() || right.getDefiningOp<LLVM::ZeroOp>() || matchPattern(right, m_Zero())))
    {
        auto llvmFuncType = typeConverter.convertType(leftType);
        mlir::Value llvmFunc = left.getType() == llvmFuncType
            ? left
            : builder.create<mlir_ts::DialectCastOp>(loc, llvmFuncType, left).getResult();
        auto codePointer = builder.create<LLVM::ExtractValueOp>(loc, llvmFunc, ArrayRef<int64_t>{DATA_VALUE_INDEX});
        auto zero = builder.create<LLVM::ZeroOp>(loc, codePointer.getType());
        return builder.create<StdIOpTy>(loc, v1, codePointer, zero);
    }
    // two functions are the same one when they have the same code and the same `this` (a closure's captures, a bound
    // method's object): each was unlike itself, so a listener could not be found in a Set or an array (#1644)
    else if (isa<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType, mlir_ts::FunctionType>(leftType)
             && isa<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType, mlir_ts::FunctionType>(rightType)
             && (op == SyntaxKind::EqualsEqualsToken || op == SyntaxKind::EqualsEqualsEqualsToken
                 || op == SyntaxKind::ExclamationEqualsToken || op == SyntaxKind::ExclamationEqualsEqualsToken)
             && !left.getDefiningOp<mlir_ts::NullOp>() && !left.getDefiningOp<LLVM::ZeroOp>() && !matchPattern(left, m_Zero())
             && !right.getDefiningOp<mlir_ts::NullOp>() && !right.getDefiningOp<LLVM::ZeroOp>() && !matchPattern(right, m_Zero()))
    {
        auto intPtrType = llvmtch.getIntPtrType(0);
        auto partsOf = [&](mlir::Value value, mlir::Type type) -> std::pair<mlir::Value, mlir::Value> {
            auto llvmFuncType = typeConverter.convertType(type);
            mlir::Value llvmFunc = value.getType() == llvmFuncType
                ? value
                : builder.create<mlir_ts::DialectCastOp>(loc, llvmFuncType, value).getResult();
            mlir::Value code = llvmFunc;
            mlir::Value thisValue;
            if (!isa<mlir_ts::FunctionType>(type))
            {
                code = builder.create<LLVM::ExtractValueOp>(loc, llvmFunc, ArrayRef<int64_t>{DATA_VALUE_INDEX});
                thisValue = builder.create<LLVM::ExtractValueOp>(loc, llvmFunc, ArrayRef<int64_t>{THIS_VALUE_INDEX});
            }

            auto codeAsInt = builder.create<LLVM::PtrToIntOp>(loc, intPtrType, code);
            mlir::Value thisAsInt = thisValue
                ? mlir::Value(builder.create<LLVM::PtrToIntOp>(loc, intPtrType, thisValue))
                : mlir::Value(builder.create<LLVM::ConstantOp>(loc, intPtrType, builder.getIntegerAttr(intPtrType, 0)));
            return {codeAsInt, thisAsInt};
        };

        auto [leftCode, leftThis] = partsOf(left, leftType);
        auto [rightCode, rightThis] = partsOf(right, rightType);
        // one of them may be given as another function type, through an adapter (addSameFunction)
        if (auto sameFunction = binOp->getParentOfType<ModuleOp>().lookupSymbol<LLVM::LLVMFuncOp>(SAME_FUNCTION_NAME))
        {
            mlir::Value same = builder.create<LLVM::CallOp>(
                loc, sameFunction, ValueRange{leftCode, leftThis, rightCode, rightThis}).getResult();
            auto isEqual = op == SyntaxKind::EqualsEqualsToken || op == SyntaxKind::EqualsEqualsEqualsToken;
            auto expected = builder.create<LLVM::ConstantOp>(loc, builder.getI1Type(), builder.getBoolAttr(isEqual));
            return builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, same, expected);
        }

        auto differentCode = builder.create<LLVM::XOrOp>(loc, leftCode, rightCode);
        auto differentThis = builder.create<LLVM::XOrOp>(loc, leftThis, rightThis);
        mlir::Value different = builder.create<LLVM::OrOp>(loc, differentCode, differentThis);
        mlir::Value zero = builder.create<LLVM::ConstantOp>(loc, intPtrType, builder.getIntegerAttr(intPtrType, 0));
        return builder.create<StdIOpTy>(loc, v1, different, zero);
    }
    // `f === h` of a function and an `h: (() => void) | null`
    else if (auto rightUnionType = dyn_cast<mlir_ts::UnionType>(rightType);
             rightUnionType && isa<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType, mlir_ts::FunctionType>(leftType)
             && isFunctionOrNull(loc, rightUnionType))
    {
        mlir::Type rightBaseType;
        ::typescript::MLIRTypeHelper(builder.getContext(), compileOptions).isUnionTypeNeedsTag(loc, rightUnionType, rightBaseType);
        return LogicOp<StdIOpTy, V1, v1, StdFOpTy, V2, v2>(binOp, op, left, leftType, right, rightBaseType, builder, typeConverter, compileOptions);
    }
    // ...and a plain function's pointer (`h == null` of a `typeof f | null`): it was constant false (TSLANG 191)
    else if (isa<mlir_ts::FunctionType>(leftType)
             && (right.getDefiningOp<mlir_ts::NullOp>() || right.getDefiningOp<LLVM::ZeroOp>() || matchPattern(right, m_Zero())))
    {
        auto llvmFuncType = typeConverter.convertType(leftType);
        mlir::Value llvmFunc = left.getType() == llvmFuncType
            ? left
            : builder.create<mlir_ts::DialectCastOp>(loc, llvmFuncType, left).getResult();
        auto intPtrType = llvmtch.getIntPtrType(0);
        mlir::Value pointer = builder.create<LLVM::PtrToIntOp>(loc, intPtrType, llvmFunc);
        auto zero = builder.create<LLVM::ConstantOp>(loc, intPtrType, builder.getIntegerAttr(intPtrType, 0));
        return builder.create<StdIOpTy>(loc, v1, pointer, zero);
    }
    else if (auto unionType = dyn_cast<mlir_ts::UnionType>(leftType))
    {
        ::typescript::MLIRTypeHelper mth(builder.getContext(), compileOptions);
        mlir::Type baseType;
        if (mth.isUnionTypeNeedsTag(loc, unionType, baseType))
        {
            // add test to null value
            auto isRightNullValue =
                right.getDefiningOp<mlir_ts::NullOp>() || right.getDefiningOp<LLVM::ZeroOp>() || matchPattern(right, m_Zero());            
            if (isRightNullValue)
            {
                return nullCompare(left, unionType);
            }

            emitError(loc) << TSLANG_CODE(20013) << "Not applicable logical operator for type: '" << to_print<int>(leftType) << "'";
            return mlir::Value();
        }

        if (right.getDefiningOp<mlir_ts::NullOp>() || right.getDefiningOp<LLVM::ZeroOp>() || matchPattern(right, m_Zero()))
        {
            if (auto compared = valueNullCompare(left, unionType))
            {
                return compared;
            }
        }

        // (`a === b` of two `(() => void) | null`: a function and a function. It was constant false, #3081)
        mlir::Type rightBaseType;
        if (auto rightUnionType = dyn_cast<mlir_ts::UnionType>(rightType);
            rightUnionType && mth.isAnyFunctionType(baseType) && !mth.isUnionTypeNeedsTag(loc, rightUnionType, rightBaseType))
        {
            rightType = rightBaseType;
        }

        return LogicOp<StdIOpTy, V1, v1, StdFOpTy, V2, v2>(binOp, op, left, baseType, right, rightType, builder, typeConverter, compileOptions);
    }
    else if (auto leftTupleType = dyn_cast<mlir_ts::TupleType>(leftType))
    {        
        // TODO: finish comparing 2 the same tuples
    }

    emitWarning(loc) << TSLANG_CODE(20014) << "Not applicable logical operator for type: '" << to_print<int>(leftType) << "'";
    // false by default
    CodeLogicHelper clh(binOp, builder);
    return clh.createI1ConstantOf(false);            
}
} // namespace typescript

#undef DEBUG_TYPE

#endif // MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_LOGICALORHELPER_H_
