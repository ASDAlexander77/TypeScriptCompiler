#ifndef MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_CASTLOGICHELPER_H_
#define MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_CASTLOGICHELPER_H_

#include "TypeScript/Config.h"
#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "TypeScript/MLIRLogic/MLIRCodeLogic.h"
#include "TypeScript/MLIRLogic/MLIRTypeHelper.h"

#include "TypeScript/LowerToLLVM/TypeHelper.h"
#include "TypeScript/LowerToLLVM/TypeConverterHelper.h"
#include "TypeScript/LowerToLLVM/LLVMTypeConverterHelper.h"
#include "TypeScript/LowerToLLVM/CodeLogicHelper.h"
#include "TypeScript/LowerToLLVM/LLVMCodeHelper.h"
#include "TypeScript/LowerToLLVM/ConvertLogic.h"
#include "TypeScript/LowerToLLVM/AnyLogic.h"
#include "TypeScript/LowerToLLVM/LLVMCodeHelperBase.h"
#include "TypeScript/LowerToLLVM/ArrayLayout.h"

#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

#ifdef DEBUG_TYPE
#undef DEBUG_TYPE
#endif
#define DEBUG_TYPE "llvm"

using namespace mlir;
namespace mlir_ts = mlir::typescript;

namespace typescript
{

class CastLogicHelper
{
    Operation *op;
    PatternRewriter &rewriter;
    TypeConverterHelper &tch;
    TypeHelper th;
    LLVMCodeHelperBase ch;
    CodeLogicHelper clh;
    Location loc;
    CompileOptions &compileOptions;
    bool external;

  public:
    // null of a @value type that holds null in a pointer of its own: every pointer in it null, and
    // its numbers left undefined. Nothing reads a null's numbers (null is asked of the pointer), and
    // with every field zeroed a function returning null stored the whole record - the ray tracer's
    // `intersect` wrote nine words for a miss where the null takes two.
    mlir::Value nullOfValueType(mlir::Type llvmType)
    {
        mlir::Value value = rewriter.create<LLVM::UndefOp>(loc, llvmType);
        llvm::SmallVector<int64_t> path;
        std::function<void(mlir::Type)> clearPointers = [&](mlir::Type type) {
            if (auto structType = dyn_cast<LLVM::LLVMStructType>(type))
            {
                for (auto [index, field] : llvm::enumerate(structType.getBody()))
                {
                    path.push_back(index);
                    clearPointers(field);
                    path.pop_back();
                }
            }
            else if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type))
            {
                for (unsigned index = 0; index < arrayType.getNumElements(); index++)
                {
                    path.push_back(index);
                    clearPointers(arrayType.getElementType());
                    path.pop_back();
                }
            }
            else if (isa<LLVM::LLVMPointerType>(type))
            {
                value = rewriter.create<LLVM::InsertValueOp>(loc, value, rewriter.create<LLVM::ZeroOp>(loc, type), path);
            }
        };

        if (!isa<LLVM::LLVMStructType>(llvmType))
        {
            return rewriter.create<LLVM::ZeroOp>(loc, llvmType);
        }

        clearPointers(llvmType);
        return value;
    }

    CastLogicHelper(Operation *op, PatternRewriter &rewriter, TypeConverterHelper &tch, CompileOptions &compileOptions)
        : op(op), rewriter(rewriter), tch(tch), th(rewriter, compileOptions), ch(op, rewriter, tch.typeConverter, compileOptions), clh(op, rewriter), loc(op->getLoc()),
          compileOptions(compileOptions), external(false)
    {
    }

    void setExternal()
    {
        external = true;
    }

    // The address of the vtable a null interface is seen through: the one MLIRGen named on the cast
    // (mlirGenNullInterfaceVTableCast), whose methods throw; none when it named none, as for a cast
    // the lowering makes itself.
    mlir::Value nullInterfaceVTableAddress()
    {
        auto vtableRef = op ? op->getAttrOfType<mlir::FlatSymbolRefAttr>(NULL_INTERFACE_VTABLE_ATTR_NAME) : mlir::FlatSymbolRefAttr();
        if (!vtableRef)
        {
            return mlir::Value();
        }

        return rewriter.create<LLVM::AddressOfOp>(loc, th.getPtrType(), vtableRef.getValue());
    }

    // the same, as an operand of an interface made here, or `noVTable`
    mlir::Value nullInterfaceVTable(mlir::Value noVTable)
    {
        auto vtableAddress = nullInterfaceVTableAddress();
        if (!vtableAddress)
        {
            return noVTable;
        }

        return rewriter.create<mlir_ts::DialectCastOp>(loc, mlir_ts::OpaqueType::get(rewriter.getContext()), vtableAddress);
    }

    mlir::Value cast(mlir::Value in, mlir::Type inType, mlir::Type resType)
    {
        auto inLLVMType = tch.convertType(inType);
        auto resLLVMType = tch.convertType(resType);
        return cast(in, inType, inLLVMType, resType, resLLVMType);
    }

    mlir::Value cast(mlir::Value in, mlir::Type inType, mlir::Type inLLVMType, mlir::Type resType, mlir::Type resLLVMType)
    {
        auto val = castTypeScriptTypes(in, inType, inLLVMType, resType, resLLVMType);
        if (val)
        {
            return val;
        }

        return castLLVMTypes(in, inLLVMType, resType, resLLVMType);
    }

    mlir::Value castTypeScriptTypes(mlir::Value in, mlir::Type inType, mlir::Type inLLVMType, mlir::Type resType, mlir::Type resLLVMType)
    {
        if (inType == resType)
        {
            return in;
        }

        // A value seen as `null` (a narrowing to the null side: an interface, `null | V` of a @value V) is the null
        // pointer, whatever it was. Not a cast of its bytes: an interface's two words or a union's tag and payload
        // reached castLLVMTypes as a struct to a pointer, its "review usage" stop in a debug compiler
        if (isa<mlir_ts::NullType>(resType) && isa<LLVM::LLVMPointerType>(resLLVMType))
        {
            return rewriter.create<LLVM::ZeroOp>(loc, resLLVMType);
        }

        // `unknown` is the box `any` is (MLIRGenImpl::cast boxes into it and unboxes out of it)
        if ((isa<mlir_ts::AnyType>(inType) && isa<mlir_ts::UnknownType>(resType))
            || (isa<mlir_ts::UnknownType>(inType) && isa<mlir_ts::AnyType>(resType)))
        {
            return in;
        }

        // in every model but -mm=own an `object` is an `any` box (MLIRGenImpl::cast boxes into it): either way it is the same box
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            auto isObjectOfAny = [](mlir::Type t) {
                auto objectType = dyn_cast<mlir_ts::ObjectType>(t);
                return objectType && isa<mlir_ts::AnyType>(objectType.getStorageType());
            };

            if ((isa<mlir_ts::AnyType, mlir_ts::UnknownType>(inType) && isObjectOfAny(resType))
                || (isObjectOfAny(inType) && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(resType)))
            {
                return in;
            }
        }

        // a class value is its storage tuple, and the value of a base class is laid out as its subclass's
        if (isa<mlir_ts::ClassValueType>(inType) || isa<mlir_ts::ClassValueType>(resType))
        {
            if (isa<mlir_ts::ClassValueType, mlir_ts::TupleType>(inType) && isa<mlir_ts::ClassValueType, mlir_ts::TupleType>(resType))
            {
                return in;
            }
        }

        // a @value type is its storage tuple: the cast to or from that exact tuple changes nothing
        // (MLIRGenImpl::valueStorage, and the cast that makes a tuple a value)
        if (auto inValueType = dyn_cast<mlir_ts::ValueType>(inType); inValueType && inValueType.getStorageType() == resType)
        {
            return in;
        }

        if (auto resValueType = dyn_cast<mlir_ts::ValueType>(resType); resValueType && resValueType.getStorageType() == inType)
        {
            return in;
        }

        // ...and so is its place: a field of a @value value is read in place (GetReferenceFromValue)
        if (auto inRefType = dyn_cast<mlir_ts::RefType>(inType))
        {
            if (auto resRefType = dyn_cast<mlir_ts::RefType>(resType))
            {
                auto inValueType = dyn_cast<mlir_ts::ValueType>(inRefType.getElementType());
                if (inValueType && inValueType.getStorageType() == resRefType.getElementType())
                {
                    return in;
                }
            }
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(inType))
        {
            return cast(in, literalType.getElementType(), tch.convertType(literalType.getElementType()), resType, resLLVMType);
        }

        if (isa<mlir_ts::CharType>(inType) && isa<mlir_ts::StringType>(resType))
        {
            // types are equals
            return rewriter.create<mlir_ts::CharToStringOp>(loc, mlir_ts::StringType::get(rewriter.getContext()), in);
        }

        auto isResString = isa<mlir_ts::StringType>(resType);
        if (inLLVMType.isInteger(1) && isResString)
        {
            return castBoolToString(in);
        }

        if (inType.isIndex() && isResString)
        {
            // signed, as index compares and converts to number: `s.length - 3` is -1, not 18446744073709551615
            return castIntToString(in, tch.getIndexTypeBitwidth(), true);
        }

        // a sign-neutral iN prints signed, as it compares and converts to number: `let a: i32 = -1` is -1,
        // not 4294967295; only an unsigned uN prints unsigned
        if (isa<mlir::IntegerType>(inType) && isResString)
        {
            return castIntToString(in, inLLVMType.getIntOrFloatBitWidth(), !inType.isUnsignedInteger());
        }

        // a bigint is a signed i64; without this case it fell through to a bare inttoptr, and
        // printing one passed its value to puts as an address
        if (isa<mlir_ts::BigIntType>(inType) && isResString)
        {
            return castIntToString(in, inLLVMType.getIntOrFloatBitWidth(), true);
        }

        if ((inLLVMType.isF16() || inLLVMType.isF32() || inLLVMType.isF64() || inLLVMType.isF128()) && isResString)
        {
            if (inLLVMType.isF16())
            {
                in = cast(in, inType, rewriter.getF64Type());
            }
            else if (inLLVMType.isF32())
            {
                in = cast(in, inType, rewriter.getF64Type());
            }
            else if (inLLVMType.isF128())
            {
                in = cast(in, inType, rewriter.getF64Type());
            }

            return castF64ToString(in);
        }

        // TODO: should be in LLVM cast?
        // not to a float: index.casts only make integers (to f32 it lowered to a trunc); a float
        // falls through to the sitofp in castLLVMTypesLogic, as `number` always did
        if (inType.isIndex())
        {
            if (resType.isSignedInteger())
            {
                return rewriter.create<mlir::index::CastSOp>(loc, resLLVMType, in);
            }
            else if (resType.isUnsignedInteger() || resType.isInteger())
            {
                return rewriter.create<mlir::index::CastUOp>(loc, resLLVMType, in);
            }
        }

        // a wider integer keeps the value: a signed or sign-neutral (iN) one sign-extends, only an unsigned one
        // zero-extends (castLLVMTypesLogic, which sees signless LLVM types only). `let c: i64 = -7` held
        // 4294967289, `let n = s.length; n = -1` held 4294967295, and `i16` -300 compared as 65236.
        // A bigint is a signed i64 too: `const b: bigint = -5` held 4294967291, so `b < 0` was false.
        if (auto inIntType = dyn_cast<mlir::IntegerType>(inType))
        {
            if (!inIntType.isUnsigned() && inIntType.getWidth() > 1
                && (isa<mlir::IntegerType>(resType) || resType.isIndex() || isa<mlir_ts::BigIntType>(resType))
                && resLLVMType.getIntOrFloatBitWidth() > inLLVMType.getIntOrFloatBitWidth())
            {
                return rewriter.create<LLVM::SExtOp>(loc, resLLVMType, in);
            }
        }

        // an unsigned integer is converted to a float as unsigned: castLLVMTypesLogic only sees the
        // signless LLVM type, and its sitofp read a u32 of 0xFFFFFFFF as -1
        if (inType.isUnsignedInteger() && isFloat(resLLVMType))
        {
            auto inValue = in.getType() == inLLVMType ? in : rewriter.create<mlir_ts::DialectCastOp>(loc, inLLVMType, in);
            return rewriter.create<mlir::arith::UIToFPOp>(loc, resLLVMType, inValue);
        }

        auto isResAny = isa<mlir_ts::AnyType>(resType);
        if (isResAny)
        {
            return castToAny(in, inType, inLLVMType);
        }

        auto isInAny = isa<mlir_ts::AnyType>(inType);
        if (isInAny)
        {
            return castFromAny(in, resType);
        }

        if (auto numberType = dyn_cast<mlir_ts::NumberType>(resType))
        {
            if (auto boolType = dyn_cast<mlir_ts::BooleanType>(inType))
            {
                return castBoolToNumber(in);
            }
        }

        if (auto obj = dyn_cast<mlir_ts::ObjectType>(resType))
        {
            if (isa<mlir_ts::AnyType>(obj.getStorageType()))
            {
                // an object of a known shape, and a class object, is already the block's pointer: it was the
                // address of a stack slot holding it, which -mm=rc counted and a return left dangling (TSLANG 165)
                if (isa<mlir_ts::ObjectType, mlir_ts::ClassType>(inType))
                {
                    return in;
                }

                // ...and so is one that may be null, `object | null`, which has no tag (#2641)
                if (auto inUnionType = dyn_cast<mlir_ts::UnionType>(inType))
                {
                    MLIRTypeHelper mth(inUnionType.getContext(), compileOptions);
                    mlir::Type baseType;
                    if (!mth.isUnionTypeNeedsTag(loc, inUnionType, baseType) && isa<mlir_ts::ObjectType, mlir_ts::ClassType>(baseType))
                    {
                        return cast(in, baseType, tch.convertType(baseType), resType, resLLVMType);
                    }
                }

                // null (and undefined) as an `object` is the null pointer: it was the address of a stack slot
                // holding null, so `let n: object | null = null; n === null` was false (TSLANG 169)
                if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(inType))
                {
                    return rewriter.create<LLVM::ZeroOp>(loc, resLLVMType);
                }

                return castToOpaqueType(in, inLLVMType);
            }
        }

        if (auto obj = dyn_cast<mlir_ts::UnknownType>(resType))
        {
            return castToOpaqueType(in, inLLVMType);
        }

        auto isInString = dyn_cast<mlir_ts::StringType>(inType);
        if (isInString && (resLLVMType.isInteger(32) || resLLVMType.isInteger(64)))
        {
            auto castIntOp = rewriter.create<mlir_ts::ParseIntOp>(loc, resType, in);
            return rewriter.create<mlir_ts::DialectCastOp>(loc, resLLVMType, castIntOp);
        }

        if (isInString && (resLLVMType.isF32() || resLLVMType.isF64()))
        {
            auto castNumberOp = rewriter.create<mlir_ts::ParseFloatOp>(loc, resType, in);
            return rewriter.create<mlir_ts::DialectCastOp>(loc, resLLVMType, castNumberOp);
        }

        // array to ref of element
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(inType))
        {
            if (auto refType = dyn_cast<mlir_ts::RefType>(resType))
            {
                if (arrayType.getElementType() == refType.getElementType())
                {
                    return extractArrayData(in, arrayType);
                }
            }

            if (auto opaqueType = dyn_cast<mlir_ts::OpaqueType>(resType))
            {
                auto ptrOfElementValue = extractArrayData(in, arrayType);

                return rewriter.create<LLVM::BitcastOp>(loc, th.getPtrType(), ptrOfElementValue);
            }            
        }

        if (auto resFuncType = dyn_cast<mlir_ts::FunctionType>(resType))
        {
            // dropping a bound/hybrid value to a plain FunctionType only loses the
            // receiver when the target has no `this` slot of its own. A target
            // whose first input is opaque/object-typed (method-member convention,
            // see isBoundReference) keeps the this param in the funcptr signature
            // and the receiver is re-bound from the base object at every property
            // access - nothing is lost, so no warning.
            auto resKeepsThisParam = resFuncType.getNumInputs() > 0 &&
                                     MLIRTypeHelper::isThisParamType(resFuncType.getInput(0));

            if (auto inBoundFunc = dyn_cast<mlir_ts::BoundFunctionType>(inType))
            {
                // somehow llvm.trampoline accepts only direct method symbol
                /*
                auto thisVal = rewriter.create<mlir_ts::GetThisOp>(loc, mlir_ts::OpaqueType::get(rewriter.getContext()), in);
                auto methodVal = rewriter.create<mlir_ts::GetMethodOp>(loc, resFuncType, in);
                return rewriter.create<mlir_ts::TrampolineOp>(loc, resFuncType, methodVal, thisVal);
                */
                if (!resKeepsThisParam)
                {
                    op->emitWarning() << TSLANG_CODE(20001) << "losing this reference";
                }
                /*
                // you can wrap into () => {} lambda call to capture vars
                const user = {
                    firstName: "World",
                    sayHi() {
                        print(`Hello ${this.firstName}`);
                    },
                };

                let hi2 = user.sayHi;
                call_func_1(() => {
                     hi2();
                });
                */
                return rewriter.create<mlir_ts::GetMethodOp>(loc, resFuncType, in);
            }

            if (auto inHybridFunc = dyn_cast<mlir_ts::HybridFunctionType>(inType))
            {
                // same rationale as the BoundFunctionType case above: a plain FunctionType
                // value carries no slot for a bound `this`, so the receiver is dropped here
                // and re-supplied by the caller (e.g. an interface vtable call passes its own
                // thisVal) - this is the vtable-method-pointer path for a cross-module tuple
                // value cast to a method-bearing interface.
                if (!resKeepsThisParam)
                {
                    op->emitWarning() << TSLANG_CODE(20001) << "losing this reference";
                }
                return rewriter.create<mlir_ts::GetMethodOp>(loc, resFuncType, in);
            }
        }

        if (auto resHybridFunc = dyn_cast<mlir_ts::HybridFunctionType>(resType))
        {
            if (auto inFuncType = dyn_cast<mlir_ts::FunctionType>(inType))
            {
                // BoundFunction is the same as HybridFunction
                // null this
                auto thisNullVal = rewriter.create<mlir_ts::NullOp>(loc, mlir_ts::NullType::get(rewriter.getContext()));
                auto boundFuncVal = rewriter.create<mlir_ts::CreateBoundFunctionOp>(loc, resHybridFunc, thisNullVal, in);
                return boundFuncVal;
            }
        }

        if (auto resRefType = dyn_cast<mlir_ts::RefType>(resType))
        {
            if (auto inBoundRef = dyn_cast<mlir_ts::BoundRefType>(inType))
            {
                return castBoundRefToRef(in, inBoundRef, resRefType);
            }
        }

        if (auto tupleTypeRes = dyn_cast<mlir_ts::TupleType>(resType))
        {
            if (auto tupleTypeIn = dyn_cast<mlir_ts::ConstTupleType>(inType))
            {
                return castTupleToTuple(in, tupleTypeIn.getFields(), tupleTypeRes);
            }
            if (auto tupleTypeIn = dyn_cast<mlir_ts::TupleType>(inType))
            {
                return castTupleToTuple(in, tupleTypeIn.getFields(), tupleTypeRes);
            }
        }

        if (auto nullType = dyn_cast<mlir_ts::NullType>(inType))
        {
            if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(resType))
            {
                // create null interface
                return rewriter.create<mlir_ts::NewInterfaceOp>(loc, ifaceType, in, nullInterfaceVTable(in));
            }

            // the vtable a null class object is seen through as an interface (castToInterfaceSpecialCases)
            if (isa<mlir_ts::OpaqueType>(resType))
            {
                if (auto vtableAddress = nullInterfaceVTableAddress())
                {
                    return vtableAddress;
                }
            }

            if (auto resHybridFunc = dyn_cast<mlir_ts::HybridFunctionType>(resType))
            {
                // null this
                auto thisNullVal = rewriter.create<mlir_ts::NullOp>(loc, mlir_ts::NullType::get(rewriter.getContext()));
                auto funcType = mlir_ts::FunctionType::get(rewriter.getContext(), resHybridFunc.getInputs(), resHybridFunc.getResults(), resHybridFunc.isVarArg());
                auto castFuncNullVal = cast(in, inType, funcType);
                auto boundFuncVal = rewriter.create<mlir_ts::CreateBoundFunctionOp>(loc, resHybridFunc, thisNullVal, castFuncNullVal);
                return boundFuncVal;
            }
        }

        if (auto stringTypeRes = dyn_cast<mlir_ts::StringType>(resType))
        {
            if (auto tupleTypeIn = dyn_cast<mlir_ts::ConstTupleType>(inType))
            {
                return castTupleToString<mlir_ts::ConstTupleType>(in, inType, tupleTypeIn);
            }

            if (auto tupleTypeIn = dyn_cast<mlir_ts::TupleType>(inType))
            {
                return castTupleToString<mlir_ts::TupleType>(in, inType, tupleTypeIn);
            }

            // array-to-string (e.g. `<string>numberArray`, real JS array.toString() semantics)
            // confirmed to already work end-to-end via a JIT repro without ever reaching here -
            // it must be resolved by a dedicated MLIR-level pass/pattern before this generic LLVM-
            // lowering cast() helper runs, matching this branch's own "must be processed at MLIR
            // pass" comment. Fail cleanly instead of crashing on the off chance some other path
            // still reaches this with an unconverted array.
            if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(inType))
            {
                emitError(loc) << TSLANG_CODE(20002) << "cast from " << inType << " to " << resType << " is not supported";
                return mlir::Value();
            }

            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(inType))
            {
                emitError(loc) << TSLANG_CODE(20002) << "cast from " << inType << " to " << resType << " is not supported";
                return mlir::Value();
            }
        }

        if (auto interfaceTypeRes = dyn_cast<mlir_ts::InterfaceType>(resType))
        {
            // tuple-to-interface casting (`<SomeInterface>tupleValue`) confirmed to already work
            // end-to-end via a JIT repro without reaching here - like the array-to-string case
            // above, it must be resolved by a dedicated MLIR-level pass (interface construction/
            // vtable wiring) before this generic cast() helper runs. Fail cleanly instead of
            // crashing on the off chance some other path still reaches this unconverted.
            if (auto tupleTypeIn = dyn_cast<mlir_ts::ConstTupleType>(inType))
            {
                emitError(loc) << TSLANG_CODE(20002) << "cast from " << inType << " to " << resType << " is not supported";
                return mlir::Value();
            }

            if (auto tupleTypeIn = dyn_cast<mlir_ts::TupleType>(inType))
            {
                emitError(loc) << TSLANG_CODE(20002) << "cast from " << inType << " to " << resType << " is not supported";
                return mlir::Value();
            }
        }

        if (auto undefType = dyn_cast<mlir_ts::UndefinedType>(inType))
        {
            if (auto stringTypeRes = dyn_cast<mlir_ts::StringType>(resType))
            {
                return rewriter.create<mlir_ts::ConstantOp>(loc, stringTypeRes, rewriter.getStringAttr(UNDEFINED_NAME));
            }
        }

        if (auto boolType = dyn_cast<mlir_ts::BooleanType>(resType))
        {
            if (isa<mlir_ts::StringType>(inType))
            {
                return castStringToBool(in);
            }

            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(inType))
            {
                auto llvmBoolType = tch.convertType(boolType);
                return rewriter.create<mlir_ts::ConstantOp>(loc, llvmBoolType, rewriter.getBoolAttr(true));
            }

            if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(inType))
            {
                auto llvmBoolType = tch.convertType(boolType);
                return rewriter.create<mlir_ts::ConstantOp>(loc, llvmBoolType, rewriter.getBoolAttr(true));
            }

            // set when its `this` is: a null interface may be seen through a vtable (UnaryBinLogicalOrHelper)
            if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(inType))
            {
                auto ptrValue =
                    rewriter.create<mlir_ts::ExtractInterfaceThisOp>(loc, mlir_ts::OpaqueType::get(rewriter.getContext()), in);
                auto inLLVMType = tch.convertType(ptrValue.getType());
                auto llvmBoolType = tch.convertType(boolType);
                return castLLVMTypes(ptrValue, inLLVMType, boolType, llvmBoolType);
            }

            if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(inType))
            {
                auto funcType = mlir_ts::FunctionType::get(rewriter.getContext(), hybridFuncType.getInputs(), hybridFuncType.getResults(), hybridFuncType.isVarArg());
                auto ptrValue = rewriter.create<mlir_ts::GetMethodOp>(loc, funcType, in);
                auto inLLVMType = tch.convertType(ptrValue.getType());
                auto llvmBoolType = tch.convertType(boolType);
                return castLLVMTypes(ptrValue, inLLVMType, boolType, llvmBoolType);
            }

            if (auto boundFuncType = dyn_cast<mlir_ts::BoundFunctionType>(inType))
            {
                auto funcType = mlir_ts::FunctionType::get(rewriter.getContext(), boundFuncType.getInputs(), boundFuncType.getResults(), boundFuncType.isVarArg());
                auto ptrValue = rewriter.create<mlir_ts::GetMethodOp>(loc, funcType, in);
                auto inLLVMType = tch.convertType(ptrValue.getType());
                auto llvmBoolType = tch.convertType(boolType);
                return castLLVMTypes(ptrValue, inLLVMType, boolType, llvmBoolType);
            }

            if (auto funcType = dyn_cast<mlir_ts::FunctionType>(inType))
            {
                auto llvmBoolType = tch.convertType(boolType);
                return castLLVMTypes(in, inLLVMType, boolType, llvmBoolType);
            }

            if (auto optType = dyn_cast<mlir_ts::OptionalType>(inType))
            {
                // TODO: use cond switch
                auto hasValue = rewriter.create<mlir_ts::HasValueOp>(loc, boolType, in);
                mlir::Value val = rewriter.create<mlir_ts::ValueOp>(loc, optType.getElementType(), in);
                auto llvmBoolType = tch.convertType(boolType);
                if (isa<mlir_ts::StringType>(optType.getElementType()))
                {
                    // a string is tested by reading its first character, and the value of an undefined
                    // optional is no pointer at all: test null instead
                    auto llvmPtrType = tch.convertType(optType.getElementType());
                    mlir::Value hasValueAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmBoolType, hasValue);
                    mlir::Value valAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmPtrType, val);
                    mlir::Value nullPtr = rewriter.create<LLVM::ZeroOp>(loc, llvmPtrType);
                    return castStringToBool(rewriter.create<LLVM::SelectOp>(loc, hasValueAsLLVMType, valAsLLVMType, nullPtr));
                }

                auto valAsBool = cast(val, val.getType(), tch.convertType(val.getType()), boolType, llvmBoolType);
                if (valAsBool)
                {
                    mlir::Value hasValueAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmBoolType, hasValue);
                    mlir::Value valAsBoolAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmBoolType, valAsBool);
                    return rewriter.create<LLVM::AndOp>(loc, llvmBoolType, hasValueAsLLVMType, valAsBoolAsLLVMType);
                }
                else
                {
                    return hasValue;
                }
            }

            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(inType))
            {
                auto ptrValue = extractArrayPtr(in, arrayType);
                auto inLLVMType = tch.convertType(ptrValue.getType());
                auto llvmBoolType = tch.convertType(boolType);
                return castLLVMTypes(ptrValue, inLLVMType, boolType, llvmBoolType);
            }            

            if (auto unionType = dyn_cast<mlir_ts::UnionType>(inType))
            {
                MLIRTypeHelper mth(unionType.getContext(), compileOptions);
                mlir::Type baseType;
                bool needTag = mth.isUnionTypeNeedsTag(loc, unionType, baseType);
                if (!needTag)
                {
                    auto llvmBoolType = tch.convertType(boolType);
                    // `(() => void) | null` is the function's own value, and a function is true when
                    // it has code to run (GetMethodOp below): that op takes a function, not the union
                    if (isa<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(baseType) && isa<mlir_ts::UnionType>(in.getType()))
                    {
                        in = rewriter.create<mlir_ts::GetValueFromUnionOp>(loc, baseType, in);
                    }

                    auto valAsBool = cast(in, baseType, tch.convertType(baseType), boolType, llvmBoolType);
                    return valAsBool;
                }
                else
                {
                    // truthy-checking a union type that needs an RTTI tag (e.g. `if (x)` where
                    // `x: number | {a: number}`) confirmed to already fail cleanly one stage
                    // earlier - MLIRGen's own union-to-boolean cast dispatch (see
                    // MLIRGenCast.cpp's castFromUnion, §4.9 of docs/not-implemented-audit.md)
                    // rejects it before this LLVM-lowering helper ever runs. Fail cleanly here
                    // too rather than crash, in case some other path still reaches this.
                    // TODO: finish it, union type has RTTI field, test it first
                    emitError(loc) << TSLANG_CODE(20002) << "cast from " << unionType << " to " << boolType << " is not supported";
                    return mlir::Value();
                }
            }
        }

        // cast value value to optional value
        if (auto optType = dyn_cast<mlir_ts::OptionalType>(resType))
        {
            if (isa<mlir_ts::UndefinedType>(inType))
            {
                return rewriter.create<mlir_ts::OptionalUndefOp>(loc, resType);
            }

            auto valCasted = cast(in, inType, inLLVMType, optType.getElementType(), tch.convertType(optType.getElementType()));
            return rewriter.create<mlir_ts::OptionalValueOp>(loc, resType, valCasted);
        }

        if (auto optType = dyn_cast<mlir_ts::OptionalType>(inType))
        {
            if (optType.getElementType() == resType)
            {
                return rewriter.create<mlir_ts::ValueOrDefaultOp>(loc, optType.getElementType(), in);
            }

            LLVM_DEBUG(llvm::dbgs() << "\n\t opt cast: " << inType << "->" << resType << "\n";);

            // casting an optional to something other than its own element type: tried widening
            // to a broader union and casting through `any` as plausible triggers, neither
            // reached here (both resolved earlier in the pipeline) - matches this branch's own
            // "must be processed at MLIR pass" comment. Fail cleanly rather than crash.
            emitError(loc) << TSLANG_CODE(20002) << "cast from " << inType << " to " << resType << " is not supported";
            return mlir::Value();
        }

        if (isa<mlir_ts::UndefinedType>(inType))
        {
            if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(resType))
            {
                // create null interface
                auto nullVal = rewriter.create<mlir_ts::NullOp>(loc, mlir_ts::NullType::get(ifaceType.getContext()));
                return rewriter.create<mlir_ts::NewInterfaceOp>(loc, ifaceType, nullVal, nullInterfaceVTable(nullVal));
            }

            if (auto classType = dyn_cast<mlir_ts::ClassType>(resType))
            {
                // create null class
                auto nullVal = rewriter.create<mlir_ts::NullOp>(loc, mlir_ts::NullType::get(classType.getContext()));
                return cast(nullVal, nullVal.getType(), tch.convertType(nullVal.getType()), resType, resLLVMType);
            }
        }

        if (auto arrType = dyn_cast<mlir_ts::ArrayType>(resType))
        {
            // `number[] | null` has no tag - it is the array itself, null when it holds null (the
            // union below does the same for every other type, but an array never got that far)
            if (auto inUnionType = dyn_cast<mlir_ts::UnionType>(inType))
            {
                MLIRTypeHelper mth(inUnionType.getContext(), compileOptions);
                mlir::Type baseType;
                if (!mth.isUnionTypeNeedsTag(loc, inUnionType, baseType))
                {
                    return cast(in, baseType, tch.convertType(baseType), resType, resLLVMType);
                }
            }

            return castToArrayType(in, inType, resType);
        }

        if (auto opaqueType = dyn_cast<mlir_ts::OpaqueType>(resType))
        {
            if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(inType))
            {
                auto ptrValue = rewriter.create<mlir_ts::ExtractInterfaceThisOp>(loc, mlir_ts::OpaqueType::get(rewriter.getContext()), in);
                return ptrValue;
            }

            if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(inType))
            {
                auto funcType = mlir_ts::FunctionType::get(rewriter.getContext(), hybridFuncType.getInputs(), hybridFuncType.getResults(), hybridFuncType.isVarArg());
                auto ptrValue = rewriter.create<mlir_ts::GetMethodOp>(loc, funcType, in);

                auto ptrValueAdapt = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(ptrValue.getType()), ptrValue);
                auto bitcast = rewriter.create<LLVM::BitcastOp>(loc, tch.convertType(opaqueType), ptrValueAdapt);
                return bitcast;
            }

            if (auto boundFuncType = dyn_cast<mlir_ts::BoundFunctionType>(inType))
            {
                auto funcType = mlir_ts::FunctionType::get(rewriter.getContext(), boundFuncType.getInputs(), boundFuncType.getResults(), boundFuncType.isVarArg());
                auto ptrValue = rewriter.create<mlir_ts::GetMethodOp>(loc, funcType, in);

                auto ptrValueAdapt = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(ptrValue.getType()), ptrValue);
                auto bitcast = rewriter.create<LLVM::BitcastOp>(loc, tch.convertType(opaqueType), ptrValueAdapt);
                return bitcast;
            }
        }

        if (auto resUnionType = dyn_cast<mlir_ts::UnionType>(resType))
        {
            // TODO: do I need to test income types?
            if (auto inUnionType = dyn_cast<mlir_ts::UnionType>(inType))
            {
                // nothing to do
                LLVM_DEBUG(llvm::dbgs() << "\n\t cast union type to union type: " << inType << "->" << resType << "\n";);
            }
            else
            {
                MLIRTypeHelper mth(resUnionType.getContext(), compileOptions);
                mlir::Type baseType;
                bool needTag = mth.isUnionTypeNeedsTag(loc, resUnionType, baseType);
                if (needTag)
                {
                    auto stringType = mlir_ts::StringType::get(rewriter.getContext());
                    mlir::Value typeOfValue = rewriter.create<mlir_ts::TypeOfOp>(loc, stringType, in);

                    // A class, string, array or object value that holds null is null: where the union
                    // has a null member of its own, that member is what it becomes. Tagged as its type
                    // instead, a null `Handle | null` widened to `boolean | Handle | null` was a class
                    // holding a null pointer, which `=== null` did not see and `instanceof` read through.
                    auto storageTypes = mlir::cast<mlir_ts::UnionType>(baseType).getTypes();
                    // (an interface's value too: null when its `this` is)
                    if ((MLIRTypeHelper::isNullAbsorbingType(inType) || isa<mlir_ts::InterfaceType>(inType))
                        && llvm::any_of(storageTypes, [](mlir::Type type) { return isa<mlir_ts::NullType>(type); }))
                    {
                        auto llvmStringType = tch.convertType(stringType);
                        auto nullValue = rewriter.create<mlir_ts::NullOp>(loc, mlir_ts::NullType::get(rewriter.getContext()));
                        auto nullTag = rewriter.create<mlir_ts::TypeOfOp>(loc, stringType, nullValue);

                        mlir::Value pointer = in;
                        if (isa<mlir_ts::InterfaceType>(inType))
                        {
                            pointer = rewriter.create<mlir_ts::ExtractInterfaceThisOp>(loc, mlir_ts::OpaqueType::get(rewriter.getContext()), in);
                        }

                        if (!isa<LLVM::LLVMPointerType>(pointer.getType()))
                        {
                            pointer = rewriter.create<mlir_ts::DialectCastOp>(loc, th.getPtrType(), pointer);
                        }

                        auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, pointer,
                                                                    rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType()));
                        auto tag = rewriter.create<LLVM::SelectOp>(
                            loc, isNull, rewriter.create<mlir_ts::DialectCastOp>(loc, llvmStringType, nullTag),
                            rewriter.create<mlir_ts::DialectCastOp>(loc, llvmStringType, typeOfValue));
                        typeOfValue = rewriter.create<mlir_ts::DialectCastOp>(loc, stringType, tag);
                    }

                    auto unionValue = rewriter.create<mlir_ts::CreateUnionInstanceOp>(loc, resUnionType, in, typeOfValue);
                    return unionValue;
                }
                else
                {
                    // null into `T | null` of a @value type that holds null in a pointer of its own
                    // (MLIRTypeHelper::getValueNullNiche): T with every field zeroed, that pointer too
                    if (isa<mlir_ts::NullType>(inType) && isa<mlir_ts::ValueType>(baseType))
                    {
                        return nullOfValueType(tch.convertType(baseType));
                    }

                    return cast(in, inType, tch.convertType(inType), baseType, tch.convertType(baseType));
                }
            }
        }

        if (auto inUnionType = dyn_cast<mlir_ts::UnionType>(inType))
        {
            MLIRTypeHelper mth(inUnionType.getContext(), compileOptions);
            mlir::Type baseType;
            bool needTag = mth.isUnionTypeNeedsTag(loc, inUnionType, baseType);
            if (!needTag)
            {
                return cast(in, baseType, tch.convertType(baseType), resType, resLLVMType);
            }

            if (auto resUnionType = dyn_cast<mlir_ts::UnionType>(resType))
            {
                mlir::Type baseTypeRes;
                bool needTagRes = mth.isUnionTypeNeedsTag(loc, resUnionType, baseTypeRes);
                if (needTagRes)
                {
                    // carry the source's value field as it is stored - its bytes, whichever
                    // member they hold - not as one member's type, whose padding a value copy drops
                    LLVMTypeConverterHelper ltch((const LLVMTypeConverter *)tch.typeConverter);
                    auto storageType = ltch.getUnionStorageType(inUnionType);
                    auto value = rewriter.create<mlir_ts::GetValueFromUnionOp>(loc, storageType, in);
                    auto typeOfValue = rewriter.create<mlir_ts::GetTypeInfoFromUnionOp>(loc, mlir_ts::StringType::get(rewriter.getContext()), in);
                    auto unionValue = rewriter.create<mlir_ts::CreateUnionInstanceOp>(loc, resType, value, typeOfValue);
                    return unionValue;
                }
            }

            // fall into default case
        }       

        if (auto undefType = dyn_cast<mlir_ts::UndefinedType>(inType))
        {
            // (the value of `c ? undefined : undefined` is a block's argument: no op made it)
            emitWarning(in.getDefiningOp() ? in.getDefiningOp()->getLoc() : loc) << TSLANG_CODE(20003) << "using casting to undefined value";
            // the `mlir_ts::UndefOp` this makes is where an owning type is turned into null
            // instead of undef - see UndefOpLowering
            return rewriter.create<mlir_ts::UndefOp>(loc, resType);
        }

        return mlir::Value();
    }

    bool isBool(mlir::Type type)
    {
        return type.isInteger(1);
    }

    bool isIntOrBool(mlir::Type type)
    {
        return type.isIntOrIndex() && !type.isIndex();
    }

    bool isInt(mlir::Type type)
    {
        return isIntOrBool(type) && !isBool(type);
    }

    bool isFloat(mlir::Type type)
    {
        return type.isIntOrFloat() && !isIntOrBool(type);
    }

    std::pair<mlir::Value, bool> dialectCast(mlir::Value in, mlir::Type inType, mlir::Type resType)
    {
        auto inLLVMType = tch.convertType(inType);
        auto resLLVMType = tch.convertType(resType);
        if (inLLVMType == resLLVMType)
        {
            return {mlir::Value(), false};
        }

        return {castLLVMTypesLogic(in, inLLVMType, resLLVMType, true), true};
    }

    mlir::Value castLLVMTypesLogic(mlir::Value inParam, mlir::Type inLLVMType, mlir::Type resLLVMType, bool skipDialectCast = false)
    {
        if (inLLVMType == resLLVMType)
        {
            return inParam;
        }

        mlir::Value in = inParam;
        if (!skipDialectCast)
        {
            if (inLLVMType != in.getType())
            {
                in = rewriter.create<mlir_ts::DialectCastOp>(loc, inLLVMType, inParam);
            }
        }

        if (isInt(inLLVMType) && isFloat(resLLVMType))
        {
            return rewriter.create<mlir::arith::SIToFPOp>(loc, resLLVMType, in);
        }

        if (isFloat(inLLVMType) && isInt(resLLVMType))
        {
            // to a narrower integer through i64, then truncated: fptosi straight to i32 is poison
            // outside the signed range, so a number holding a u32 above 0x7FFFFFFF (2147483649,
            // say, which the unsigned int-to-float conversion now gives) came back as garbage.
            // Truncating wraps modulo 2^32, as ToInt32/ToUint32 do.
            auto width = resLLVMType.getIntOrFloatBitWidth();
            if (width < 64)
            {
                mlir::Value wideValue = rewriter.create<mlir::arith::FPToSIOp>(loc, rewriter.getI64Type(), in);
                // Infinity and NaN are 0, as ToInt32 has them (`n | 0`): of a constant one it was poison, any number (#2343)
                auto limit = rewriter.create<mlir::arith::ConstantOp>(loc, rewriter.getFloatAttr(inLLVMType, 9223372036854775808.0));
                auto size = rewriter.create<LLVM::FAbsOp>(loc, inLLVMType, in);
                auto fits = rewriter.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, size, limit);
                // A number of 2^63 or more wraps round too (#2532: `1e20 | 0` is 1661992960): its low 32 bits, from the
                // number's own bits. A call until the optimizer is done (NumberWrapPass writes it out, where the test
                // fails only): what reads the conversion reads one value there.
                mlir::Value number = in;
                if (inLLVMType.getIntOrFloatBitWidth() < 64)
                {
                    number = rewriter.create<LLVM::FPExtOp>(loc, rewriter.getF64Type(), in);
                }

                mlir::Value wrapped = ch.callOrInsertFunction(loc, "__ts_number_wrap_to_int32",
                                                              th.getFunctionType(rewriter.getI32Type(), {rewriter.getF64Type()}),
                                                              ValueRange{number})
                                          .getResult();
                mlir::Value narrowValue = rewriter.create<LLVM::TruncOp>(loc, resLLVMType, wideValue);
                if (width < 32)
                {
                    wrapped = rewriter.create<LLVM::TruncOp>(loc, resLLVMType, wrapped);
                }
                else if (width > 32)
                {
                    wrapped = rewriter.create<LLVM::SExtOp>(loc, resLLVMType, wrapped);
                }

                return rewriter.create<mlir::arith::SelectOp>(loc, fits, narrowValue, wrapped);
            }

            return rewriter.create<mlir::arith::FPToSIOp>(loc, resLLVMType, in);
        }

        if (isInt(inLLVMType) && isBool(resLLVMType))
        {
            return rewriter.create<mlir::arith::CmpIOp>(loc, arith::CmpIPredicate::ne, in, clh.createIConstantOf(inLLVMType.getIntOrFloatBitWidth(), 0));
        }

        if (isFloat(inLLVMType) && isBool(resLLVMType))
        {
            return rewriter.create<mlir::arith::CmpFOp>(loc, arith::CmpFPredicate::ONE, in, clh.createFConstantOf(inLLVMType.getIntOrFloatBitWidth(), 0.0));
        }

        // true -> 1.0, false -> 0.0 at any width; only boolean -> number had a path of its own
        // (castBoolToNumber), so boolean -> f32 fell through to a trunc - `___unbox<f32>` has one
        if (isBool(inLLVMType) && isFloat(resLLVMType))
        {
            return rewriter.create<mlir::arith::UIToFPOp>(loc, resLLVMType, in);
        }

        if (isa<LLVM::LLVMPointerType>(inLLVMType) && isBool(resLLVMType))
        {            
            // target-width: a ptrtoint of a real pointer - the integer it produces is as wide as the
            // target's pointer, and the zero it is compared against has to be the same width.
            auto ptrIntType = th.getPointerIntType();
            auto intVal = rewriter.create<LLVM::PtrToIntOp>(loc, ptrIntType, in);
            return rewriter.create<mlir::arith::CmpIOp>(loc, arith::CmpIPredicate::ne, intVal, clh.createIConstantOf(ptrIntType.getIntOrFloatBitWidth(), 0));
        }

        if (isa<LLVM::LLVMPointerType>(inLLVMType) && isInt(resLLVMType))
        {
            return rewriter.create<LLVM::PtrToIntOp>(loc, resLLVMType, in);
        }

        if (isa<LLVM::LLVMPointerType>(inLLVMType) && isFloat(resLLVMType))
        {
            // target-width: a ptrtoint of a real pointer; the integer handed to the fp conversion is
            // as wide as the target's pointer.
            // Unsigned, not signed: an address is an unsigned quantity, and once the integer is only
            // as wide as the pointer its top bit is reachable - any address >= 0x80000000 in a
            // /LARGEADDRESSAWARE i686 process or a large wasm32 memory would read back as a negative
            // float under sitofp. (Same reasoning as the ZExtOp used for int widening two branches
            // down.) While this produced a 64-bit integer from a 32-bit pointer the zero-extension
            // hid the question; it no longer does.
            auto intVal = rewriter.create<LLVM::PtrToIntOp>(loc, th.getPointerIntType(), in);
            return rewriter.create<mlir::arith::UIToFPOp>(loc, resLLVMType, intVal);
        }

        if (isInt(inLLVMType) && isa<LLVM::LLVMPointerType>(resLLVMType))
        {
            return rewriter.create<LLVM::IntToPtrOp>(loc, resLLVMType, in);
        }

        if (isIntOrBool(inLLVMType) && isInt(resLLVMType) && inLLVMType.getIntOrFloatBitWidth() < resLLVMType.getIntOrFloatBitWidth())
        {
            return rewriter.create<LLVM::ZExtOp>(loc, resLLVMType, in);
        }

        if (isInt(inLLVMType) && isInt(resLLVMType) && inLLVMType.getIntOrFloatBitWidth() > resLLVMType.getIntOrFloatBitWidth())
        {
            return rewriter.create<LLVM::TruncOp>(loc, resLLVMType, in);
        }

        if (isFloat(inLLVMType) && isFloat(resLLVMType) && inLLVMType.getIntOrFloatBitWidth() < resLLVMType.getIntOrFloatBitWidth())
        {
            return rewriter.create<LLVM::FPExtOp>(loc, resLLVMType, in);
        }

        if (isFloat(inLLVMType) && isFloat(resLLVMType) && inLLVMType.getIntOrFloatBitWidth() > resLLVMType.getIntOrFloatBitWidth())
        {
            return rewriter.create<LLVM::FPTruncOp>(loc, resLLVMType, in);
        }

        // ptrs cast
        if (isa<LLVM::LLVMPointerType>(inLLVMType) && isa<LLVM::LLVMPointerType>(resLLVMType))
        {
            return rewriter.create<LLVM::BitcastOp>(loc, resLLVMType, in);
        }

        return mlir::Value();
    }

    // `sizesMayDiffer`: the caller reinterprets on purpose between aggregates of different sizes
    // - a union member going into or out of a tagged union's storage - so a size mismatch is not
    // worth a warning.
    mlir::Value castLLVMTypes(mlir::Value in, mlir::Type inLLVMType, mlir::Type resType, mlir::Type resLLVMType,
                              bool sizesMayDiffer = false)
    {
        if (inLLVMType == resLLVMType)
        {
            return in;
        }

        auto res = castLLVMTypesLogic(in, inLLVMType, resLLVMType);
        if (res)
        {
            return res;
        }

        auto inType = in.getType();

        // review usage of ts.Type here
        // struct to struct. TODO: add validation
        if (isa<LLVM::LLVMStructType>(inLLVMType) && isa<LLVM::LLVMStructType>(resLLVMType))
        {
            LLVMTypeConverterHelper llvmtch((const LLVMTypeConverter *)tch.typeConverter);
            auto srcSize = llvmtch.getTypeAllocSizeInBytes(inLLVMType);
            auto dstSize = llvmtch.getTypeAllocSizeInBytes(resLLVMType);

            if (srcSize != dstSize && !sizesMayDiffer)
            {
                op->emitWarning() << TSLANG_CODE(20004) << "types have different sizes:\n "
                    << inLLVMType << " size of #" << srcSize << ",\n " << resLLVMType << " size of #" << dstSize;
            }

            auto srcAddr = rewriter.create<mlir_ts::VariableOp>(
                loc, mlir_ts::RefType::get(inType), in, rewriter.getBoolAttr(false), rewriter.getIndexAttr(0));
            auto dstAddr = rewriter.create<mlir_ts::VariableOp>(loc, mlir_ts::RefType::get(resType), 
                mlir::Value(), rewriter.getBoolAttr(false), rewriter.getIndexAttr(0));

            if (dstSize > srcSize)
            {
                // the copy fills only the first srcSize bytes: zero the rest rather than leave
                // it undefined - a union's storage is compared bytewise once boxed into `any`,
                // and stale bytes could look like pointers to a conservative collector
                auto dstPtr = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(dstAddr.getType()), dstAddr);
                auto zero = rewriter.create<LLVM::ZeroOp>(loc, resLLVMType);
                rewriter.create<LLVM::StoreOp>(loc, zero, dstPtr);
            }

            // copies min(srcSize, dstSize) bytes; LLVM turns a constant-size copy into plain
            // loads and stores
            rewriter.create<mlir_ts::CopyStructOp>(loc, dstAddr, srcAddr);

            auto val = rewriter.create<mlir_ts::LoadOp>(loc, resType, dstAddr);
            return val;
        }

        // a pointer and a struct, a union's storage read as a member or made of one (a union of classes is the
        // object's pointer alone, MLIRTypeHelper::isClassesOnlyUnion): their bytes, through memory
        if (sizesMayDiffer
            && ((isa<LLVM::LLVMPointerType>(inLLVMType) && isa<LLVM::LLVMStructType>(resLLVMType))
                || (isa<LLVM::LLVMStructType>(inLLVMType) && isa<LLVM::LLVMPointerType>(resLLVMType))))
        {
            LLVMTypeConverterHelper llvmtch((const LLVMTypeConverter *)tch.typeConverter);
            auto srcSize = llvmtch.getTypeAllocSizeInBytes(inLLVMType);
            auto dstSize = llvmtch.getTypeAllocSizeInBytes(resLLVMType);
            if (dstSize >= srcSize)
            {
                auto dstAddr = rewriter.create<mlir_ts::VariableOp>(loc, mlir_ts::RefType::get(resType),
                    mlir::Value(), rewriter.getBoolAttr(false), rewriter.getIndexAttr(0));
                auto dstPtr = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(dstAddr.getType()), dstAddr);
                rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::ZeroOp>(loc, resLLVMType), dstPtr);
                rewriter.create<LLVM::StoreOp>(loc, in, dstPtr);
                return rewriter.create<mlir_ts::LoadOp>(loc, resType, dstAddr);
            }

            auto srcAddr = rewriter.create<mlir_ts::VariableOp>(
                loc, mlir_ts::RefType::get(inType), in, rewriter.getBoolAttr(false), rewriter.getIndexAttr(0));
            auto srcPtr = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(srcAddr.getType()), srcAddr);
            return rewriter.create<LLVM::LoadOp>(loc, resLLVMType, srcPtr);
        }

        // value to ref of value
        if (auto destPtr = dyn_cast<LLVM::LLVMPointerType>(resLLVMType))
        {
            LLVM_DEBUG(llvm::dbgs() << "type 1: '" << inLLVMType << "', type 2: '" << resLLVMType << "'\n";);

            llvm_unreachable("review usage");
            // case1: cast of const_array to array
            // if (destPtr.getElementType() == inLLVMType)
            // {
            //     // alloc and return address
            //     auto valueAddr = rewriter.create<mlir_ts::VariableOp>(
            //         loc, mlir_ts::RefType::get(inType), in, rewriter.getBoolAttr(false), rewriter.getIndexAttr(0));
            //     return valueAddr;
            // }
        }

        LLVM_DEBUG(llvm::dbgs() << "invalid cast operator type 1: '" << inLLVMType << "', type 2: '" << resLLVMType << "'\n";);

        // TODO: we return undef bacause if "conditional compiling" we can have non compilable code with "cast" to bypass it we need to retun precompiled value
        emitWarning(loc) << TSLANG_CODE(20005) << "invalid cast from " << inLLVMType << " to " << resLLVMType;
        return rewriter.create<LLVM::UndefOp>(loc, resLLVMType);
        //emitError(loc, "invalid cast from ") << inLLVMType << " to " << resLLVMType;
        //return mlir::Value();
    }

    mlir::Value castTupleToTuple(mlir::Value in, ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields, mlir_ts::TupleType tupleTypeRes)
    {
        SmallVector<mlir::Type> types;
        for (auto &field : fields)
        {
            types.push_back(field.type);
        }

        auto results = rewriter.create<mlir_ts::DeconstructTupleOp>(loc, types, in);
        auto resultsCount = results.getNumResults();
        mlir::SmallVector<mlir::Value> mappedValues;

        auto error = false;
        auto addByIndex = [&](auto dstIndex, auto destField) {
            if (resultsCount > (unsigned) dstIndex)
            {
                mlir::Value srcValue = results.getResults()[dstIndex];
                if (srcValue.getType() != destField.type)
                {
                    srcValue = cast(srcValue, srcValue.getType(), tch.convertType(srcValue.getType()), destField.type,
                                    tch.convertType(destField.type));
                }

                if (!srcValue)
                {
                    // error
                    error = true;
                }

                mappedValues.push_back(srcValue);
            }
        };

        // map values
        auto dstIndex = -1;
        for (auto destField : tupleTypeRes.getFields())
        {
            dstIndex++;

            if (!destField.id)
            {
                addByIndex(dstIndex, destField);

                if (error)
                {
                    return mlir::Value();
                }

                continue;
            }

            auto found = false;
            auto anyFieldWithName = false;
            for (auto [index, srcField] : enumerate(fields))
            {
                if (!srcField.id)
                {
                    continue;
                }

                anyFieldWithName = true;
                if (srcField.id == destField.id)
                {
                    mlir::Value srcValue = results.getResults()[index];
                    if (srcValue.getType() != destField.type)
                    {
                        srcValue = cast(srcValue, srcValue.getType(), tch.convertType(srcValue.getType()), destField.type,
                                        tch.convertType(destField.type));
                    }

                    if (!srcValue)
                    {
                        // error
                        return mlir::Value();
                    }

                    mappedValues.push_back(srcValue);
                    found = true;
                    break;
                }
            }

            if (!found && !anyFieldWithName)
            {
                // find by index
                addByIndex(dstIndex, destField);
                continue;
            }

            // otherwise undef value
            if (!found)
            {
                auto undefVal = rewriter.create<mlir_ts::UndefOp>(loc, destField.type);
                mappedValues.push_back(undefVal);
            }
        }

        return rewriter.create<mlir_ts::CreateTupleOp>(loc, tupleTypeRes, mappedValues);
    }

    mlir::Value castBoolToString(mlir::Value in)
    {
        mlir::Value valueAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(in.getType()), in);

        return rewriter.create<LLVM::SelectOp>(loc, valueAsLLVMType, ch.getOrCreateGlobalString("__true__", std::string("true")),
                                               ch.getOrCreateGlobalString("__false__", std::string("false")));
    }

    // `""` is falsy: a string is true when it is not null and its first character is not the terminator.
    // A null string reads the terminator of a static "" instead, so there is no branch to make.
    mlir::Value castStringToBool(mlir::Value in)
    {
        auto llvmPtrType = tch.convertType(mlir_ts::StringType::get(rewriter.getContext()));
        mlir::Value ptr = in.getType() == llvmPtrType ? in : rewriter.create<mlir_ts::DialectCastOp>(loc, llvmPtrType, in);

        mlir::Value nullPtr = rewriter.create<LLVM::ZeroOp>(loc, llvmPtrType);
        auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, ptr, nullPtr);
        auto readPtr = rewriter.create<LLVM::SelectOp>(loc, isNull, ch.getOrCreateGlobalString(std::string()), ptr);

        auto i8Type = rewriter.getIntegerType(8);
        auto firstChar = rewriter.create<LLVM::LoadOp>(loc, i8Type, readPtr);
        return rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, firstChar, clh.createIConstantOf(8, 0));
    }

    mlir::Value castBoolToNumber(mlir::Value in)
    {
        mlir::Value valueAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(in.getType()), in);

#ifdef NUMBER_F64
        return rewriter.create<LLVM::SelectOp>(loc, valueAsLLVMType, clh.createF64ConstantOf(1),
                                               clh.createF64ConstantOf(0));
#else
        return rewriter.create<LLVM::SelectOp>(loc, valueAsLLVMType, clh.createF32ConstantOf(1),
                                               clh.createF32ConstantOf(0));
#endif
    }    

    mlir::Value castIntToString(mlir::Value in, int width, bool isSigned)
    {
        ConvertLogic cl(op, rewriter, tch, loc, compileOptions);
        return cl.intToString(in, width, isSigned);
    }

    mlir::Value castF64ToString(mlir::Value in)
    {
        ConvertLogic cl(op, rewriter, tch, loc, compileOptions);
        return cl.f64ToString(in);
    }

    // the class of an array's element: a class, or a class with null and/or undefined
    static mlir_ts::ClassType elementClass(mlir::Type elementType)
    {
        if (auto classType = dyn_cast<mlir_ts::ClassType>(elementType))
        {
            return classType;
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(elementType))
        {
            mlir_ts::ClassType found;
            for (auto member : unionType.getTypes())
            {
                if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member))
                {
                    continue;
                }

                auto classType = dyn_cast<mlir_ts::ClassType>(member);
                if (!classType || found)
                {
                    return mlir_ts::ClassType();
                }

                found = classType;
            }

            return found;
        }

        return mlir_ts::ClassType();
    }

    // two arrays of classes whose elements lower to the same pointer
    bool sameClassElements(mlir_ts::ArrayType srcArrayType, mlir::Type dstType)
    {
        auto dstArrayType = dyn_cast<mlir_ts::ArrayType>(dstType);
        // (arrays of arrays, `("a" | "b")[][]` given as `string[][]`: by what the inner ones hold)
        if (auto srcInner = dyn_cast<mlir_ts::ArrayType>(srcArrayType.getElementType());
            srcInner && dstArrayType && isa<mlir_ts::ArrayType>(dstArrayType.getElementType()))
        {
            return srcInner == dstArrayType.getElementType() || sameClassElements(srcInner, dstArrayType.getElementType());
        }

        // (arrays of objects, `{ k: "a" | "b" }[]` given as `{ k: string }[]`: by their fields)
        auto fieldsOf = [](mlir::Type type) {
            auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
            return objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
        };
        auto srcFields = fieldsOf(srcArrayType.getElementType());
        auto dstFields = dstArrayType ? fieldsOf(dstArrayType.getElementType()) : mlir_ts::TupleType();
        if (srcFields && dstFields)
        {
            return srcFields.getFields().size() == dstFields.getFields().size()
                   && llvm::all_of(llvm::zip(srcFields.getFields(), dstFields.getFields()), [&](auto fields) {
                          auto [srcField, dstField] = fields;
                          return srcField.id == dstField.id
                                 && (srcField.type == dstField.type
                                     || sameClassElements(mlir_ts::ArrayType::get(srcField.type), mlir_ts::ArrayType::get(dstField.type)));
                      });
        }

        // (`(Node | null)[]` given as `Node[]`, or back, of an interface: null is one of its values, #2993)
        auto elementInterface = [](mlir::Type type) {
            auto unionType = dyn_cast<mlir_ts::UnionType>(type);
            if (!unionType)
            {
                return dyn_cast<mlir_ts::InterfaceType>(type);
            }

            mlir_ts::InterfaceType found;
            for (auto member : unionType.getTypes())
            {
                auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(member);
                if (isa<mlir_ts::NullType>(member) || (interfaceType && !found))
                {
                    found = interfaceType ? interfaceType : found;
                    continue;
                }

                return mlir_ts::InterfaceType();
            }

            return found;
        };
        if (auto interfaceType = elementInterface(srcArrayType.getElementType());
            interfaceType && dstArrayType && interfaceType == elementInterface(dstArrayType.getElementType())
            && tch.convertType(srcArrayType.getElementType()) == tch.convertType(dstArrayType.getElementType()))
        {
            return true;
        }

        // (`any[]` given as `unknown[]`, or back: the same boxes)
        auto isBox = [](mlir::Type type) { return isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type); };
        if (dstArrayType && isBox(srcArrayType.getElementType()) && isBox(dstArrayType.getElementType()))
        {
            return true;
        }

        // (`string[]` given as `(string | null)[]`, an array of objects, functions or arrays too: a null is stored in the
        // element's own place, #3103)
        auto withoutNull = [](mlir::Type type) {
            auto unionType = dyn_cast<mlir_ts::UnionType>(type);
            SmallVector<mlir::Type> members;
            if (unionType)
            {
                llvm::copy_if(unionType.getTypes(), std::back_inserter(members), [](mlir::Type member) { return !isa<mlir_ts::NullType>(member); });
            }

            return members.size() == 1 ? members.front() : type;
        };
        if (dstArrayType && withoutNull(srcArrayType.getElementType()) == withoutNull(dstArrayType.getElementType())
            && tch.convertType(srcArrayType.getElementType()) == tch.convertType(dstArrayType.getElementType()))
        {
            return true;
        }

        // (`string[]` asserted to be a `("a" | "b")[]`: the same strings)
        auto isText = [](mlir::Type type) {
            auto isString = [](mlir::Type member) {
                auto literalType = dyn_cast<mlir_ts::LiteralType>(member);
                return isa<mlir_ts::StringType>(literalType ? literalType.getElementType() : member);
            };
            auto unionType = dyn_cast<mlir_ts::UnionType>(type);
            return unionType ? llvm::all_of(unionType.getTypes(), isString) : isString(type);
        };
        if (dstArrayType && isText(srcArrayType.getElementType()) && isText(dstArrayType.getElementType())
            && tch.convertType(srcArrayType.getElementType()) == tch.convertType(dstArrayType.getElementType()))
        {
            return true;
        }

        return dstArrayType && elementClass(srcArrayType.getElementType()) && elementClass(dstArrayType.getElementType())
               && tch.convertType(srcArrayType) == tch.convertType(dstArrayType);
    }

    mlir::Value castToArrayType(mlir::Value in, mlir::Type type, mlir::Type arrayType)
    {
        mlir::Type srcElementType;
        mlir::Type llvmSrcElementType;
        auto size = 0;
        bool byValue = true;
        bool isUndef = false;
        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
        {
            size = constArrayType.getSize();
            srcElementType = constArrayType.getElementType();
            llvmSrcElementType = tch.convertType(srcElementType);

            auto dstElementType = mlir::cast<mlir_ts::ArrayType>(arrayType).getElementType();
            auto llvmDstElementType = tch.convertType(dstElementType);
            if (size > 0 && llvmDstElementType != llvmSrcElementType)
            {
                emitError(loc) << TSLANG_CODE(20006) << "source array and destination array have different types, src: " << srcElementType
                               << " dst: " << dstElementType;
                return mlir::Value();
            }
        }
        else if (auto nullType = dyn_cast<mlir_ts::NullType>(type))
        {
            size = 0;
            srcElementType = mlir::cast<mlir_ts::ArrayType>(arrayType).getElementType();
            llvmSrcElementType = tch.convertType(srcElementType);         
            byValue = false;               
        }   
        else if (auto undefType = dyn_cast<mlir_ts::UndefinedType>(type))
        {
            size = 0;
            srcElementType = mlir::cast<mlir_ts::ArrayType>(arrayType).getElementType();
            llvmSrcElementType = tch.convertType(srcElementType);                  
            isUndef = true;      
        }
        else if (auto ptrValue = dyn_cast<LLVM::LLVMPointerType>(type))
        {
            llvm_unreachable("review usage");

            // auto elementType = ptrValue.getElementType();
            // if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(elementType))
            // {
            //     size = arrayType.getNumElements();
            //     llvmSrcElementType = tch.convertType(arrayType.getElementType());
            // }
            // else
            // {
            //     LLVM_DEBUG(llvm::dbgs() << "[castToArrayType(2)] from value: " << in << " as type: " << type
            //                             << " to type: " << elementType << "\n";);
            //     llvm_unreachable("not implemented");
            // }
        }        
        else if (auto srcArrayType = dyn_cast<mlir_ts::ArrayType>(type); srcArrayType && sameClassElements(srcArrayType, arrayType))
        {
            // `Derived[]` (or `(Derived | null)[]`) given as `Base[]`: arrays are covariant, as in TypeScript, and a
            // class element is a pointer either way - the array itself is the one given (TSLANG 261)
            return in;
        }
        else
        {
            // e.g. widening `number[]` to an `any[]` parameter: the source is itself a
            // (non-const, non-null, non-undefined) dynamic ArrayType, which this function never
            // handled - a real, easily-reachable gap (confirmed via a plain array-widening call),
            // not dead code. Properly supporting it needs a runtime per-element conversion loop
            // (`number` and boxed `any` aren't bit-compatible), which is a separate, scoped
            // feature - fail cleanly instead of crashing for now.
            LLVM_DEBUG(llvm::dbgs() << "[castToArrayType(1)] from value: " << in << " as type: " << type << " to type: " << arrayType
                                    << "\n";);
            emitError(loc) << TSLANG_CODE(20007) << "cast from " << (isa<mlir_ts::ArrayType>(type) ? "array type " : "type ") << type
                           << " to array type " << arrayType << " is not supported";
            return mlir::Value();
        }

        auto arrayTypeTs = mlir::cast<mlir_ts::ArrayType>(arrayType);
        ArrayLayout layout(op, rewriter, tch.typeConverter, compileOptions);
        auto llvmIndexType = tch.convertType(th.getIndexType());
        auto sizeValue = clh.createIndexConstantOf(llvmIndexType, size);

        if (isUndef)
        {
            // `undefined` as an array has to be an empty array rather than undef under
            // reference counting: whoever receives it retains it, and reaching an undef
            // pointer's block header is undefined behaviour. An iterator's final
            // `{ value: undefined, done: true }` is built exactly this way, and the caller
            // retains the result before it looks at `done`.
            if (compileOptions.tracksOwnership())
            {
                return layout.zero(arrayTypeTs);
            }

            return layout.undef(arrayTypeTs);
        }

        if (!byValue)
        {
            // `null` as an array: no array, which reads as empty (R1) and compares equal to null
            return layout.zero(arrayTypeTs);
        }

        // (no block for `[]`: its first growth makes one)
        if (size == 0)
        {
            return layout.make(arrayTypeTs, rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType()), sizeValue);
        }

        // a constant array's data is static: the array gets a copy of it, so a push reallocates
        // the copy and never the read-only original
        auto arrayValueSize = TypeHelper::arrayTypeOf(llvmSrcElementType, size);
        auto bytesSize = rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), arrayValueSize);
        auto copyAllocated = layout.allocateData(arrayTypeTs, bytesSize);
        rewriter.create<mlir_ts::MemoryCopyOp>(loc, copyAllocated, in, bytesSize);

        return layout.make(arrayTypeTs, copyAllocated, sizeValue);
    }

    mlir::Value castToAny(mlir::Value in, mlir::Type inType, mlir::Type inLLVMType)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! cast to any: " << inType << " value: " << in << "\n";);

        TypeOfOpHelper toh(rewriter);
        mlir::Value typeOfValue;
        auto valueForBoxing = in;

        // a value of an interface can be null without its type saying so (`v!` of an `I | null`)
        if (isa<mlir_ts::InterfaceType>(inType))
        {
            inType = mlir_ts::UnionType::get(inType.getContext(), {inType, mlir_ts::NullType::get(inType.getContext())});
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(inType))
        {
            MLIRTypeHelper mth(unionType.getContext(), compileOptions);
            mlir::Type baseType;
            bool needTag = mth.isUnionTypeNeedsTag(loc, unionType, baseType);
            if (needTag)
            {
                typeOfValue = toh.typeOfLogic(loc, valueForBoxing, unionType, compileOptions);

                LLVMTypeConverterHelper llvmtch((const LLVMTypeConverter *)tch.typeConverter);
                // box the union's value field whole, as its bytes: unboxing reads it back as
                // whichever member the tag names, and a member type's padding would drop bytes
                // another member keeps there
                auto storageType = llvmtch.getUnionStorageType(unionType);
                LLVM_DEBUG(llvm::dbgs() << "\n!! union storage type: " << storageType << "\n";);
                valueForBoxing = rewriter.create<mlir_ts::GetValueFromUnionOp>(loc, storageType, in);
            }
            else if (!isa<LLVM::LLVMPointerType>(inLLVMType) && !isa<mlir_ts::ValueType, mlir_ts::InterfaceType>(baseType))
            {
                // ...a union of literals of one type (`c ? 2 : 3`, `2 | 3`) is that type's value, no pointer to test
                // for null: it boxes under that type's descriptor (it compared an i32 with a null pointer)
                typeOfValue = toh.typeOfLogic(loc, baseType);
            }
            else
            {
                // a union without a tag (`Node | null`, `Shared<T> | null`) is one pointer: set, it
                // boxes under its base type's descriptor, null under null's, as an optional picks
                // its own or undefined's. The union itself has no `typeof` name, so it had no tag
                // at all (#455)
                TypeHelper th(rewriter);
                auto setTag = toh.typeOfLogic(loc, baseType);
                auto nullTag = toh.typeOfLogic(loc, mlir_ts::NullType::get(rewriter.getContext()));
                mlir::Value pointer =
                    in.getType() == inLLVMType ? in : rewriter.create<mlir_ts::DialectCastOp>(loc, inLLVMType, in);
                // ...or a @value type that holds null in a pointer of its own (MLIRTypeHelper::
                // getValueNullNiche): that pointer
                if (auto valueType = dyn_cast<mlir_ts::ValueType>(baseType))
                {
                    auto niche = MLIRTypeHelper::getValueNullNiche(valueType);
                    pointer = rewriter.create<LLVM::ExtractValueOp>(loc, pointer, llvm::SmallVector<int64_t>(niche.begin(), niche.end()));
                }
                // ...or an interface, two pointers: the object's (a null one may have a vtable). Boxed under the
                // interface's descriptor, `x === null` was false and its keys could not be read (#1742)
                else if (isa<mlir_ts::InterfaceType>(baseType))
                {
                    pointer = rewriter.create<LLVM::ExtractValueOp>(loc, th.getPtrType(), pointer,
                                                                    MLIRHelper::getStructIndex(rewriter, THIS_VALUE_INDEX));
                }

                auto isSet = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, pointer,
                                                           rewriter.create<LLVM::ZeroOp>(loc, th.getPtrType()));
                auto tagType = setTag.getType();
                auto tag = rewriter.create<LLVM::SelectOp>(
                    loc, isSet, rewriter.create<mlir_ts::DialectCastOp>(loc, th.getPtrType(), setTag),
                    rewriter.create<mlir_ts::DialectCastOp>(loc, th.getPtrType(), nullTag));
                typeOfValue = rewriter.create<mlir_ts::DialectCastOp>(loc, tagType, tag);
            }
        }
        else
        {
            typeOfValue = toh.typeOfLogic(loc, inType);
        }

        auto boxedValue = rewriter.create<mlir_ts::BoxOp>(loc, mlir_ts::AnyType::get(rewriter.getContext()),
                                                            valueForBoxing, typeOfValue);
        return boxedValue;
    }

    // TODO: should be casted from MLIRGen
    mlir::Value castFromAny(mlir::Value in, mlir::Type resType)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! cast from any: " << in << " to " << resType << "\n";);

        auto unboxedValue = rewriter.create<mlir_ts::UnboxOp>(loc, resType, in);
        return unboxedValue;
    }

    mlir::Value castToOpaqueType(mlir::Value in, mlir::Type inLLVMType)
    {
        MLIRTypeHelper mth(rewriter.getContext(), compileOptions);
        auto variableOp = mth.GetReferenceOfLoadOp(in);
        if (variableOp)
        {
            return variableOp;
        }

        auto valueAddr = rewriter.create<mlir_ts::VariableOp>(
            loc, mlir_ts::RefType::get(in.getType()), in, rewriter.getBoolAttr(false), rewriter.getIndexAttr(0));

        auto valueAddrAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(valueAddr.getType()), valueAddr);
        return valueAddrAsLLVMType;
    }

    template <typename TupleTy> mlir::Value castTupleToString(mlir::Value in, mlir::Type inType, TupleTy tupleTypeIn)
    {
        // calling method from object
        auto fieldId = MLIRHelper::TupleFieldName(TO_STRING, rewriter.getContext());
        auto fieldIndex = tupleTypeIn.getIndex(fieldId);
        if (fieldIndex < 0)
        {
            // can't cast
            return mlir::Value();
        }

        ::mlir::typescript::FieldInfo fieldInfo = tupleTypeIn.getFieldInfo(fieldIndex);

        auto inCasted = cast(in, inType, mlir_ts::ObjectType::get(tupleTypeIn));

        auto propField = rewriter.create<mlir_ts::PropertyRefOp>(loc, mlir_ts::RefType::get(fieldInfo.type), inCasted,
                                                                 rewriter.getI32IntegerAttr(fieldIndex));

        mlir::Value value = rewriter.create<mlir_ts::LoadOp>(loc, fieldInfo.type, propField);

        auto funcType = mlir::cast<mlir_ts::FunctionType>(fieldInfo.type);

        mlir::Value objTypeCasted = cast(inCasted, inCasted.getType(), funcType.getInput(0));

        if (external)
        {
            auto results = rewriter.create<mlir_ts::CallIndirectOp>(
                MLIRHelper::getCallSiteLocation(value, loc),
                value, 
                ValueRange(objTypeCasted));
            return results.getResult(0);
        }

        auto results = rewriter.create<mlir_ts::CallInternalOp>(loc, mlir_ts::StringType::get(rewriter.getContext()),
                                                                ValueRange{value, objTypeCasted});
        return results.getResult(0);
    }

    mlir::Value castBoundRefToRef(mlir::Value in, mlir_ts::BoundRefType boundRefTypeIn, mlir_ts::RefType refTypeOut)
    {
        auto llvmType = tch.convertType(boundRefTypeIn.getElementType());
        auto expectingLlvmType = tch.convertType(refTypeOut);
        auto ptrType = th.getPtrType();

        mlir::Value inAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(in.getType()), in);

        mlir::Value valueRefVal = rewriter.create<LLVM::ExtractValueOp>(loc, ptrType, inAsLLVMType, MLIRHelper::getStructIndex(rewriter, DATA_VALUE_INDEX));
        if (expectingLlvmType != ptrType)
        {
            valueRefVal = rewriter.create<LLVM::BitcastOp>(loc, expectingLlvmType, valueRefVal);
        }

        return valueRefVal;
    }

    mlir::Value extractArrayPtr(mlir::Value in, mlir_ts::ArrayType arrayType)
    {
        mlir::Value inAsLLVMType = rewriter.create<mlir_ts::DialectCastOp>(loc, tch.convertType(in.getType()), in);

        // only used for identity: truthiness and `===`
        return ArrayLayout(op, rewriter, tch.typeConverter, compileOptions).identity(arrayType, inAsLLVMType);
    }

    // the data pointer of an array value, for the casts to a ref of the element and to opaque
    mlir::Value extractArrayData(mlir::Value in, mlir_ts::ArrayType arrayType)
    {
        auto llvmArrayType = tch.convertType(arrayType);
        mlir::Value inAsLLVMType =
            in.getType() == llvmArrayType ? in : rewriter.create<mlir_ts::DialectCastOp>(loc, llvmArrayType, in);
        return ArrayLayout(op, rewriter, tch.typeConverter, compileOptions).data(arrayType, inAsLLVMType);
    }

};

template <typename T>
mlir::Value castLogic(mlir::Value size, mlir::Type sizeType, mlir::Operation *op, PatternRewriter &rewriter, TypeConverterHelper tch, CompileOptions &compileOptions)
{
    CastLogicHelper castLogic(op, rewriter, tch, compileOptions);
    return castLogic.cast(size, size.getType(), sizeType);
}

} // namespace typescript

#undef DEBUG_TYPE

#endif // MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_CASTLOGICHELPER_H_
