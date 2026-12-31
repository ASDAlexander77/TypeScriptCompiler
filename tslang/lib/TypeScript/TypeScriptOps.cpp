#include "TypeScript/Config.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/Defines.h"
#include "TypeScript/TypeScriptDialect.h"

#include "TypeScript/MLIRLogic/MLIRTypeHelper.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "mlir"

using namespace mlir;
namespace mlir_ts = mlir::typescript;

CompileOptions &getCompileOptions(mlir::MLIRContext *context);

/// Default callback for IfOp builders. Inserts a yield without arguments.
void mlir_ts::buildTerminatedBody(OpBuilder &builder, Location loc)
{
    builder.create<mlir_ts::ResultOp>(loc);
}

// util
bool mlir_ts::isTrue(mlir::Region &condtion)
{
    if (!condtion.hasOneBlock())
    {
        return false;
    }

    if (auto condOp = dyn_cast<mlir_ts::ConditionOp>(condtion.back().back()))
    {
        mlir::Value condVal = condOp.getCondition();
        if (auto castVal = condVal.getDefiningOp<mlir_ts::CastOp>())
        {
            condVal = castVal.getIn();
        }

        if (auto constOp = condVal.getDefiningOp<mlir_ts::ConstantOp>())
        {
            if (auto boolAttr = dyn_cast<mlir::BoolAttr>(constOp.getValueAttr()))
            {
                return boolAttr.getValue();
            }
        }
    }

    return false;
}

bool mlir_ts::isEmpty(mlir::Region &condtion)
{
    if (!condtion.hasOneBlock())
    {
        return false;
    }

    if (auto noCondOp = dyn_cast<mlir_ts::NoConditionOp>(condtion.back().back()))
    {
        return true;
    }

    return false;
}

// Only the printing conversions do: `ConvertLogic`'s intToString and f64ToString, and `ts.CharToString`,
// each allocate a buffer and write into it. Everything else that reaches the plain cast - a
// boolean, `undefined`, a string literal - hands back a global, which is immortal and owns
// nothing. A literal is asked about by its element type, since that is what the lowering unwraps
// it to before choosing.
bool mlir_ts::castToStringAllocates(mlir::Type valueType)
{
    if (auto literalType = dyn_cast<mlir_ts::LiteralType>(valueType))
    {
        valueType = literalType.getElementType();
    }

    // a bigint and a float (f32, f64) are written into a buffer too: left out, the string a cast made of one
    // was given back nowhere (`print(5n)`, `"" + b` leaked it under rc and own)
    return isa<mlir_ts::NumberType, mlir_ts::CharType, mlir_ts::BigIntType, mlir::FloatType>(valueType) ||
           valueType.isIntOrIndex();
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// OptionalType
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// EnumType
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// ConstArrayType
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// ArrayType
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
/// ConstTupleType
//===----------------------------------------------------------------------===//

/// Return the number of element types.
size_t mlir_ts::ConstTupleType::size() const
{
    return getFields().size();
}

//===----------------------------------------------------------------------===//
/// TupleType
//===----------------------------------------------------------------------===//

/// Return the number of element types.
size_t mlir_ts::TupleType::size() const
{
    return getFields().size();
}

//===----------------------------------------------------------------------===//
/// FunctionType
//===----------------------------------------------------------------------===//

bool mlir_ts::FunctionType::isVarArg() const
{
    return getIsVarArg();
}

unsigned mlir_ts::FunctionType::getNumInputs() const
{
    return getInputs().size();
}

unsigned mlir_ts::FunctionType::getNumResults() const
{
    return getResults().size();
}

mlir::Type mlir_ts::FunctionType::getReturnType()
{
    return getResults().empty() ? mlir::Type() : getResults().front();
}

unsigned mlir_ts::FunctionType::getNumParams()
{
    return getNumInputs();
}

mlir::Type mlir_ts::FunctionType::getParamType(unsigned i)
{
    return getInputs()[i];
}

ArrayRef<mlir::Type> mlir_ts::FunctionType::getParams()
{
    return getInputs();
}

mlir_ts::FunctionType mlir_ts::FunctionType::clone(mlir::TypeRange inputs, mlir::TypeRange results) const {
    SmallVector<mlir::Type> clonedInputs;
    for (auto type : inputs)
    {
        clonedInputs.push_back(type);
    }

    SmallVector<mlir::Type> clonedResults;
    for (auto type : results)
    {
        clonedResults.push_back(type);
    }

    return get(getContext(), clonedInputs, clonedResults, isVarArg(), isCVarArg());
}

/// Returns a new function type with the specified arguments and results
/// inserted.
mlir_ts::FunctionType mlir_ts::FunctionType::getWithArgsAndResults(ArrayRef<unsigned> argIndices, TypeRange argTypes,
                                                                   ArrayRef<unsigned> resultIndices,
                                                                   TypeRange resultTypes)
{
    SmallVector<Type> argStorage, resultStorage;
    TypeRange newArgTypes = insertTypesInto(getInputs(), argIndices, argTypes, argStorage);
    TypeRange newResultTypes = insertTypesInto(getResults(), resultIndices, resultTypes, resultStorage);
    return clone(newArgTypes, newResultTypes);
}

/// Returns a new function type without the specified arguments and results.
mlir_ts::FunctionType mlir_ts::FunctionType::getWithoutArgsAndResults(const BitVector &argIndices,
                                                                      const BitVector &resultIndices)
{
    SmallVector<Type> argStorage, resultStorage;
    TypeRange newArgTypes = filterTypesOut(getInputs(), argIndices, argStorage);
    TypeRange newResultTypes = filterTypesOut(getResults(), resultIndices, resultStorage);
    return clone(newArgTypes, newResultTypes);
}

//===----------------------------------------------------------------------===//
/// HybridFunctionType
//===----------------------------------------------------------------------===//
bool mlir_ts::HybridFunctionType::isVarArg() const
{
    return getIsVarArg();
}

unsigned mlir_ts::HybridFunctionType::getNumInputs() const
{
    return getInputs().size();
}

unsigned mlir_ts::HybridFunctionType::getNumResults() const
{
    return getResults().size();
}

//===----------------------------------------------------------------------===//
/// BoundFunctionType
//===----------------------------------------------------------------------===//
bool mlir_ts::BoundFunctionType::isVarArg() const
{
    return getIsVarArg();
}

unsigned mlir_ts::BoundFunctionType::getNumInputs() const
{
    return getInputs().size();
}

unsigned mlir_ts::BoundFunctionType::getNumResults() const
{
    return getResults().size();
}

//===----------------------------------------------------------------------===//
/// ConstructFunctionType
//===----------------------------------------------------------------------===//
bool mlir_ts::ConstructFunctionType::isVarArg() const
{
    return getIsVarArg();
}

unsigned mlir_ts::ConstructFunctionType::getNumInputs() const
{
    return getInputs().size();
}

unsigned mlir_ts::ConstructFunctionType::getNumResults() const
{
    return getResults().size();
}

//===----------------------------------------------------------------------===//
/// ExtensionFunctionType
//===----------------------------------------------------------------------===//
bool mlir_ts::ExtensionFunctionType::isVarArg() const
{
    return getIsVarArg();
}

unsigned mlir_ts::ExtensionFunctionType::getNumInputs() const
{
    return getInputs().size();
}

unsigned mlir_ts::ExtensionFunctionType::getNumResults() const
{
    return getResults().size();
}

//===----------------------------------------------------------------------===//
/// ClassStorageType
//===----------------------------------------------------------------------===//

/// Return the number of element types.
size_t mlir_ts::ClassStorageType::size() const
{
    return getFields().size();
}

//===----------------------------------------------------------------------===//
// ConstantOp
//===----------------------------------------------------------------------===//
OpFoldResult mlir_ts::ConstantOp::fold(FoldAdaptor adaptor)
{
    ArrayRef<Attribute> operands = adaptor.getOperands();
    assert(operands.empty() && "constant has no operands");
    return getValue();
}

//===----------------------------------------------------------------------===//
// SafeCastOp
//===----------------------------------------------------------------------===//
OpFoldResult mlir_ts::SafeCastOp::fold(FoldAdaptor adaptor)
{
    ArrayRef<Attribute> operands = adaptor.getOperands();
    // TODO: investigate why it is empty
    //assert(operands.empty() && "safeCast has no operands");
    return getSafe();
}


namespace
{
// a load of an interface's field, which the object may give by a getter (read through a cell of accessors)
bool mayCallGetter(Operation *op)
{
    auto loadOp = dyn_cast<mlir_ts::LoadOp>(op);
    return loadOp && loadOp.getReference().getDefiningOp<mlir_ts::InterfaceSymbolRefOp>() && !op->hasAttr(GETTER_PLACE_ATTR);
}

template <typename T> struct RemoveUnused : public OpRewritePattern<T>
{
    using OpRewritePattern<T>::OpRewritePattern;

    LogicalResult matchAndRewrite(T op, PatternRewriter &rewriter) const override
    {
        // report failure when nothing was erased: the greedy driver re-scans after every success
        if (!op->getResult(0).use_empty() || mayCallGetter(op))
        {
            return failure();
        }

        rewriter.eraseOp(op);
        return success();
    }
};
} // end anonymous namespace.

//===----------------------------------------------------------------------===//
// SymbolRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::SymbolRefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::SymbolRefOp>>(context);
}

//===----------------------------------------------------------------------===//
// ThisSymbolRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::ThisSymbolRefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::ThisSymbolRefOp>>(context);
}

//===----------------------------------------------------------------------===//
// VirtualSymbolRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::VirtualSymbolRefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::VirtualSymbolRefOp>>(context);
}

//===----------------------------------------------------------------------===//
// ThisVirtualSymbolRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::ThisVirtualSymbolRefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::ThisVirtualSymbolRefOp>>(context);
}

namespace
{
template <typename T> struct RemoveUnusedAccessor : public OpRewritePattern<T>
{
    using OpRewritePattern<T>::OpRewritePattern;

    LogicalResult matchAndRewrite(T op, PatternRewriter &rewriter) const override
    {
        // a getter is code of the program, called whether or not its value is used (#2877); only the read made for the left
        // side of an assignment is none
        if (op.getSetValue() || !op.getValue().use_empty() || !op->hasAttr(GETTER_PLACE_ATTR))
        {
            return failure();
        }

        rewriter.eraseOp(op);
        return success();
    }
};
} // end anonymous namespace.

//===----------------------------------------------------------------------===//
// AccessorRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::AccessorOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnusedAccessor<mlir_ts::AccessorOp>>(context);
}

//===----------------------------------------------------------------------===//
// ThisAccessorOp
//===----------------------------------------------------------------------===//

void mlir_ts::ThisAccessorOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnusedAccessor<mlir_ts::ThisAccessorOp>>(context);
}

//===----------------------------------------------------------------------===//
// ThisIndirectAccessorOp
//===----------------------------------------------------------------------===//

void mlir_ts::ThisIndirectAccessorOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnusedAccessor<mlir_ts::ThisIndirectAccessorOp>>(context);
}

//===----------------------------------------------------------------------===//
// ThisIndexAccessorOp
//===----------------------------------------------------------------------===//

void mlir_ts::ThisIndexAccessorOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnusedAccessor<mlir_ts::ThisIndexAccessorOp>>(context);
}

//===----------------------------------------------------------------------===//
// ThisIndirectIndexAccessorOp
//===----------------------------------------------------------------------===//

void mlir_ts::ThisIndirectIndexAccessorOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnusedAccessor<mlir_ts::ThisIndirectIndexAccessorOp>>(context);
}

//===----------------------------------------------------------------------===//
// BoundIndirectAccessorOp
//===----------------------------------------------------------------------===//

void mlir_ts::BoundIndirectAccessorOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnusedAccessor<mlir_ts::BoundIndirectAccessorOp>>(context);
}

//===----------------------------------------------------------------------===//
// BoundIndirectIndexAccessorOp
//===----------------------------------------------------------------------===//

void mlir_ts::BoundIndirectIndexAccessorOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnusedAccessor<mlir_ts::BoundIndirectIndexAccessorOp>>(context);
}

//===----------------------------------------------------------------------===//
// InterfaceSymbolRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::InterfaceSymbolRefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::InterfaceSymbolRefOp>>(context);
}

/*
void mlir_ts::InterfaceSymbolRefOp::getAsmResultNames(llvm::function_ref<void(Value, StringRef)> setNameFn)
{
    SmallString<4> buffer;
    llvm::raw_svector_ostream os(buffer);
    os << "func";
    setNameFn(getResult(0), os.str());
    SmallString<4> buffer2;
    llvm::raw_svector_ostream os2(buffer2);
    os2 << "this";
    setNameFn(getResult(1), os2.str());
}
*/

//===----------------------------------------------------------------------===//
// TypeRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::TypeRefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::TypeRefOp>>(context);
}

//===----------------------------------------------------------------------===//
// ClassRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::ClassRefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::ClassRefOp>>(context);
}

//===----------------------------------------------------------------------===//
// InterfaceRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::InterfaceRefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::InterfaceRefOp>>(context);
}

//===----------------------------------------------------------------------===//
// NamespaceRefOp
//===----------------------------------------------------------------------===//

void mlir_ts::NamespaceRefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::NamespaceRefOp>>(context);
}

//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

void mlir_ts::LoadOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::LoadOp>>(context);
}

// A load reads its reference. A field of an interface may be a cell of accessors, and then the load calls
// the getter: it says it writes as well, or one nothing uses was dead, and two of a field became one read.
void mlir_ts::LoadOp::getEffects(SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &effects)
{
    effects.emplace_back(MemoryEffects::Read::get(), &getOperation()->getOpOperand(0), 0, false,
                         SideEffects::DefaultResource::get());
    if (mayCallGetter(getOperation()))
    {
        effects.emplace_back(MemoryEffects::Write::get(), SideEffects::DefaultResource::get());
    }
}

//===----------------------------------------------------------------------===//
// ValueOp
//===----------------------------------------------------------------------===//

void mlir_ts::ValueOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::ValueOp>>(context);
}

//===----------------------------------------------------------------------===//
// NullOp
//===----------------------------------------------------------------------===//

void mlir_ts::NullOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::NullOp>>(context);
}

//===----------------------------------------------------------------------===//
// CreateExtensionFunction
//===----------------------------------------------------------------------===//

void mlir_ts::CreateExtensionFunctionOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<RemoveUnused<mlir_ts::CreateExtensionFunctionOp>>(context);
}

//===----------------------------------------------------------------------===//
// UndefOp
//===----------------------------------------------------------------------===//

/*
namespace
{
struct NormalizeUndefTypes : public OpRewritePattern<mlir_ts::UndefOp>
{
    using OpRewritePattern<mlir_ts::UndefOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(mlir_ts::UndefOp undefOp, PatternRewriter &rewriter) const override
    {
        if (undefOp.getType() == mlir_ts::UndefinedType::get(rewriter.getContext()))
        {
            for (auto user : undefOp.getResult().getUsers())
            {
                for (auto operand : user->getOperands())
                {
                    if (operand == undefOp && operand.getType() != undefOp.getType())
                    {
                        // replace
                        auto newOp = rewriter.create<mlir_ts::UndefOp>(undefOp.getLoc(), operand.getType());
                        operand.replaceAllUsesWith(newOp);
                    }
                }
            }

            if (undefOp->use_empty())
            {
                rewriter.eraseOp(undefOp);
            }
        }        
        else if (undefOp->getResult(0).use_empty())
        {
            // remove unsed
            rewriter.eraseOp(undefOp);
        }

        return success();
    }
};

} // end anonymous namespace.
*/

void mlir_ts::UndefOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    //results.insert<NormalizeUndefTypes>(context);
    results.insert<RemoveUnused<mlir_ts::UndefOp>>(context);
}

//===----------------------------------------------------------------------===//
// CastOp
//===----------------------------------------------------------------------===//

LogicalResult mlir_ts::CastOp::verify()
{
    auto inType = getIn().getType();
    auto resType = getRes().getType();

    // funcType -> funcType
    auto inFuncType = dyn_cast<mlir_ts::FunctionType>(inType);
    auto resFuncType = dyn_cast<mlir_ts::FunctionType>(resType);
    if (inFuncType && resFuncType)
    {
        ::typescript::MLIRTypeHelper mth(getContext(), getCompileOptions(getContext()));
        auto result = mth.TestFunctionTypesMatchWithObjectMethods(getLoc(), inFuncType, resFuncType);
        if (::typescript::MatchResultType::Match != result.result)
        {
            emitError() << TSLANG_CODE(20867) << "can't cast function type " << inFuncType << "[" << inFuncType.getNumInputs() << "] to type " << resFuncType
                                                       << "[" << resFuncType.getNumInputs() << "]";
            return failure();
        }

        return success();
    }

    // optional<T> -> <T>
    if (auto inOptType = dyn_cast<mlir_ts::OptionalType>(inType))
    {
        if (inOptType.getElementType() == resType)
        {
            return success();
        }
    }

    if (auto resOptType = dyn_cast<mlir_ts::OptionalType>(resType))
    {
        if (resOptType.getElementType() == inType)
        {
            return success();
        }
    }

    if (isa<mlir_ts::AnyType>(resType))
    {
        return success();
    }

    // check if we can cast type to union type
    auto inUnionType = dyn_cast<mlir_ts::UnionType>(inType);
    auto resUnionType = dyn_cast<mlir_ts::UnionType>(resType);
    if (inUnionType || resUnionType)
    {
        ::typescript::MLIRTypeHelper mth(getContext(), getCompileOptions(getContext()));
        auto cmpTypes = [&](mlir::Type t1, mlir::Type t2) { return mth.canCastFromTo(getLoc(), t1, t2); };

        if (inUnionType && !resUnionType)
        {
            auto pred = [&](auto &item) { 
                return cmpTypes(item, resType); 
            };
            auto types = inUnionType.getTypes();
            if (!std::all_of(types.begin(), types.end(), pred))
            {
                ::typescript::MLIRTypeHelper mth(getContext(), getCompileOptions(getContext()));
                mlir::Type baseType;
                if (!mth.isUnionTypeNeedsTag(getLoc(), inUnionType, baseType)/* && mth.canCastFromTo(baseType, resType)*/)
                {
                    // we need to ignore this case, for example if union<int, int, int> -> string, we need cast int to string
                    return success();
                }

                return emitOpError("not all types in [") << inUnionType << "] can be casted to [" << resType << "] type";
            }

            return success();
        }

        if (!inUnionType && resUnionType)
        {
            ::typescript::MLIRTypeHelper mth(getContext(), getCompileOptions(getContext()));
            mlir::Type baseType;
            if (!mth.isUnionTypeNeedsTag(getLoc(), resUnionType, baseType)/* && mth.canCastFromTo(baseType, resType)*/)
            {
                // we need to ignore this case, for example if union<int, int, int> -> string, we need cast int to string
                return success();
            }

            // TODO: review using "undefined", use proper union type
            auto effectiveInType = mth.stripOptionalType(inType);
            if (!isa<mlir_ts::UndefinedType>(effectiveInType))
            {
                auto pred = [&](auto &item) { 
                    return cmpTypes(effectiveInType, item); 
                };
                auto types = resUnionType.getTypes();
                if (std::find_if(types.begin(), types.end(), pred) == types.end())
                {
                    LLVM_DEBUG(llvm::dbgs() << "!! Location of CastOp: " << getLoc() << "\n";);

                    return emitOpError("type [") << inType << "] can't be stored in [" << resUnionType << "]";
                }
            }

            return success();
        }

        auto resUnionTypes = resUnionType.getTypes();

        auto predForInUnion = [&](auto &inUnionItem) {
            auto pred = [&](auto &resUnionItem) { return cmpTypes(inUnionItem, resUnionItem); };
            return std::find_if(resUnionTypes.begin(), resUnionTypes.end(), pred) != resUnionTypes.end();
        };

        auto inUnionTypes = inUnionType.getTypes();
        if (std::find_if(inUnionTypes.begin(), inUnionTypes.end(), predForInUnion) == inUnionTypes.end())
        {
            return emitOpError("type [") << inUnionType << "] can't be stored in [" << resUnionType << ']';
        }

        return success();
    }

    return success();
}

namespace
{
struct NormalizeCast : public OpRewritePattern<mlir_ts::CastOp>
{
    using OpRewritePattern<mlir_ts::CastOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(mlir_ts::CastOp castOp, PatternRewriter &rewriter) const override
    {
        auto location = castOp.getLoc();

        // TODO: finish it
        auto in = castOp.getIn();
        auto res = castOp.getRes();

        if (in.getType() == res.getType())
        {
            rewriter.replaceOp(castOp, in);
            return success();
        }

        auto loc = castOp->getLoc();

        // remove chain calls
        /*
        for (auto user : res.getUsers())
        {
            auto any = false;
            if (auto chainCast = dyn_cast_or_null<mlir_ts::CastOp>(user))
            {
                if (chainCast.getIn().getType() == res.getType())
                {
                    // we need to 
                    auto newCastOp = rewriter.create<mlir_ts::CastOp>(loc, chainCast.getRes().getType(), in);
                    rewriter.replaceOp(chainCast, ValueRange{newCastOp});
                    if (castOp.getRes().use_empty())
                    {
                        rewriter.eraseOp(castOp);
                    }

                    any = true;
                }
            }

            if (any)
            {
                return success();
            }
        } 
        */            

        // union support
        // TODO: review this code, should it be in "cast" logic?
        // a pattern must report failure when it leaves the IR unchanged, otherwise the greedy driver
        // treats every cast as a rewrite and keeps re-running until its iteration limit
        if (isa<mlir_ts::AnyType>(res.getType()))
        {
            return failure();
        }

        auto resUnionType = dyn_cast<mlir_ts::UnionType>(res.getType());
        auto inUnionType = dyn_cast<mlir_ts::UnionType>(in.getType());
        if (resUnionType && !inUnionType)
        {
            ::typescript::MLIRTypeHelper mth(rewriter.getContext(), getCompileOptions(rewriter.getContext()));
            if (mth.isUnionTypeNeedsTag(location, resUnionType))
            {
                // TODO: boxing, finish it, need to send TypeOf
                auto typeOfValue = rewriter.create<mlir_ts::TypeOfOp>(loc, mlir_ts::StringType::get(rewriter.getContext()), in);
                auto unionValue = rewriter.create<mlir_ts::CreateUnionInstanceOp>(loc, res.getType(), in, typeOfValue);
                rewriter.replaceOp(castOp, ValueRange{unionValue});
                return success();
            }

            return failure();
        }

        // TODO: review it, if you still need it as we are should be using "safeCast"
        if (inUnionType && !resUnionType)
        {
            ::typescript::MLIRTypeHelper mth(rewriter.getContext(), getCompileOptions(rewriter.getContext()));
            if (mth.isUnionTypeNeedsTag(location, inUnionType))
            {
                auto value = rewriter.create<mlir_ts::GetValueFromUnionOp>(loc, res.getType(), in);
                rewriter.replaceOp(castOp, ValueRange{value});
                return success();
            }

            return failure();
        }

        return failure();
    }
};

} // end anonymous namespace.

void mlir_ts::CastOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<NormalizeCast>(context);
}

/// Returns true if the given set of input and result types are compatible with
/// this cast operation. This is required by the `CastOpInterface` to verify
/// this operation and provide other additional utilities.
bool mlir_ts::CastOp::areCastCompatible(TypeRange inputs, TypeRange outputs)
{
    if (inputs.size() != 1 || outputs.size() != 1)
    {
        // not supporting N->N cast
        return false;
    }

    // for now all are true
    return true;
}

// Casting a ConstArrayType (e.g. the `[]` empty-array literal sentinel) to a heap-backed
// ArrayType materializes a fresh GC allocation during lowering (see
// CastLogicHelper::castToArrayType's `byValue` branch, which calls MemoryAlloc). Reporting no
// effects here (as the previous blanket `Pure` trait did) let generic CSE - which runs on the
// `ts` dialect before this op is ever lowered to the actual allocation call - treat two such
// casts with the same (identical, CSE'd) constant operand as redundant and merge them into one,
// silently aliasing what should be two distinct backing arrays.
//
// Casting anything to AnyType is the second allocating shape, and for the same reason: the
// lowering boxes the value, and CastLogicHelper::castToAny always calls MemoryAlloc. Merging two
// identical boxing casts is what made `00mixed_type_ops.ts` a double free under `-mm=rc` - `a =
// true` twice with another value in between produced two structurally identical casts, so the
// second assignment stored a pointer to the box the first had already released, and the block was
// freed once there and again at the end of the block. It is inert under `gc` (a box is immutable
// and equality unboxes rather than comparing box pointers, so an alias is unobservable and nothing
// frees it) but it is an allocation being reported as pure either way. See
// docs/reference-counting-evaluation.md section 9.48.
//
// A number or a char cast to `string` is the third: it prints into a new string. `switch (c)` on
// a char with string cases casts `c` once per case, and merged into one, the first case's release
// freed the string every later case then compared (RegExp's flags loop under `-mm=rc`).
//
// All other CastOp shapes are true value-preserving casts with no allocation, so they keep
// reporting no effects.
void mlir_ts::CastOp::getEffects(SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &effects)
{
    auto allocates = (isa<mlir_ts::ConstArrayType>(getIn().getType()) && isa<mlir_ts::ArrayType>(getRes().getType())) ||
                     isa<mlir_ts::AnyType>(getRes().getType()) ||
                     (isa<mlir_ts::StringType>(getRes().getType()) && castToStringAllocates(getIn().getType()));
    if (allocates)
    {
        auto result = cast<OpResult>(getRes());
        effects.emplace_back(MemoryEffects::Allocate::get(), result);
        effects.emplace_back(MemoryEffects::Write::get(), result);
    }
}

//===----------------------------------------------------------------------===//
// ArithmeticBinaryOp
//===----------------------------------------------------------------------===//

// `a + b` of texts, not yet a StringConcatOp (an operand is a literal's cast, or a union of literals), makes a new text. With no
// effect told, two of the same operands were merged into one, and -mm=rc read and freed the text the first statement had
// released: `take(r + "a" + sep()); take(r + "a" + sep())` (#2917)
void mlir_ts::ArithmeticBinaryOp::getEffects(SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &effects)
{
    if (isa<mlir_ts::StringType, mlir_ts::AnyType>(getResult().getType()))
    {
        auto result = cast<OpResult>(getResult());
        effects.emplace_back(MemoryEffects::Allocate::get(), result);
        effects.emplace_back(MemoryEffects::Write::get(), result);
    }
}

//===----------------------------------------------------------------------===//
// BoxOp
//===----------------------------------------------------------------------===//

// BoxOp's lowering (AnyLogic::castToAny) unconditionally allocates a fresh "any" container via
// MemoryAlloc on every execution - it is not a value-preserving reinterpretation like a real
// cast. Reporting it as Pure (as before) would let CSE merge two structurally-identical Box ops
// into one, aliasing what must be two distinct boxed values - the same bug fixed for CastOp
// above. Always report the effect: unlike CastOp, every BoxOp shape allocates.
void mlir_ts::BoxOp::getEffects(SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &effects)
{
    auto result = cast<OpResult>(getRes());
    effects.emplace_back(MemoryEffects::Allocate::get(), result);
    effects.emplace_back(MemoryEffects::Write::get(), result);
}

//===----------------------------------------------------------------------===//
// DialectCastOp
//===----------------------------------------------------------------------===//

/// Returns true if the given set of input and result types are compatible with
/// this cast operation. This is required by the `CastOpInterface` to verify
/// this operation and provide other additional utilities.
bool mlir_ts::DialectCastOp::areCastCompatible(TypeRange inputs, TypeRange outputs)
{
    if (inputs.size() != 1 || outputs.size() != 1)
    {
        // not supporting N->N cast
        return false;
    }

    // for now all are true
    return true;
}

//===----------------------------------------------------------------------===//
// SafeCastOp
//===----------------------------------------------------------------------===//

/// Returns true if the given set of input and result types are compatible with
/// this cast operation. This is required by the `CastOpInterface` to verify
/// this operation and provide other additional utilities.
bool mlir_ts::SafeCastOp::areCastCompatible(TypeRange inputs, TypeRange outputs)
{
    if (inputs.size() != 2 || outputs.size() != 1)
    {
        // not supporting N->N cast
        return false;
    }

    // for now all are true
    return inputs.front() == outputs.front();
}

//===----------------------------------------------------------------------===//
// FuncOp
//===----------------------------------------------------------------------===//

mlir::Block *mlir_ts::FuncOp::addEntryBlock()
{
    assert(empty() && "function already has an entry block");
    // assert(!isVarArg() && "unimplemented: non-external variadic functions");

    auto *entry = new Block;
    push_back(entry);

    mlir_ts::FunctionType type = getFunctionType();
    for (unsigned i = 0, e = type.getNumParams(); i < e; ++i)
    {
        entry->addArgument(type.getParamType(i), getLoc());
    }

    return entry;
}

mlir_ts::FuncOp mlir_ts::FuncOp::create(Location location, StringRef name, FunctionType type, ArrayRef<NamedAttribute> attrs)
{
    OperationState state(location, mlir_ts::FuncOp::getOperationName());
    OpBuilder builder(location->getContext());
    mlir_ts::FuncOp::build(builder, state, name, type, attrs);
    return cast<mlir_ts::FuncOp>(Operation::create(state));
}

mlir_ts::FuncOp mlir_ts::FuncOp::create(Location location, StringRef name, FunctionType type, ArrayRef<NamedAttribute> attrs,
                                        ArrayRef<DictionaryAttr> argAttrs)
{
    auto func = create(location, name, type, attrs);
    func.setAllArgAttrs(argAttrs);
    return func;
}

void mlir_ts::FuncOp::build(OpBuilder &builder, OperationState &state, StringRef name, FunctionType type, ArrayRef<NamedAttribute> attrs,
                            ArrayRef<DictionaryAttr> argAttrs)
{
    state.addAttribute(SymbolTable::getSymbolAttrName(),
                        builder.getStringAttr(name));
    state.addAttribute(getFunctionTypeAttrName(state.name), TypeAttr::get(type));

    state.attributes.append(attrs.begin(), attrs.end());
    state.addRegion();

    if (argAttrs.empty())
    {
        return;
    }

    assert(type.getNumInputs() == argAttrs.size());
    call_interface_impl::addArgAndResultAttrs(
        builder, state, argAttrs, /*resultAttrs=*/{},
        getArgAttrsAttrName(state.name), getResAttrsAttrName(state.name));
}

/// Clone the internal blocks from this function into dest and all attributes
/// from this function to dest.
void mlir_ts::FuncOp::cloneInto(FuncOp dest, IRMapping &mapper)
{
    // Add the attributes of this function to dest.
    llvm::MapVector<StringAttr, Attribute> newAttrMap;
    for (const auto &attr : dest->getAttrs())
        newAttrMap.insert({attr.getName(), attr.getValue()});
    for (const auto &attr : (*this)->getAttrs())
        newAttrMap.insert({attr.getName(), attr.getValue()});

    auto newAttrs = llvm::to_vector(llvm::map_range(newAttrMap, [](std::pair<StringAttr, Attribute> attrPair) {
        return NamedAttribute(attrPair.first, attrPair.second);
    }));
    dest->setAttrs(DictionaryAttr::get(getContext(), newAttrs));

    // Clone the body.
    getBody().cloneInto(&dest.getBody(), mapper);
}

/// Create a deep copy of this function and all of its blocks, remapping
/// any operands that use values outside of the function using the map that is
/// provided (leaving them alone if no entry is present). Replaces references
/// to cloned sub-values with the corresponding value that is copied, and adds
/// those mappings to the mapper.
mlir_ts::FuncOp mlir_ts::FuncOp::clone(IRMapping &mapper)
{
    // Create the new function.
    FuncOp newFunc = cast<FuncOp>(getOperation()->cloneWithoutRegions());

    // If the function has a body, then the user might be deleting arguments to
    // the function by specifying them in the mapper. If so, we don't add the
    // argument to the input type vector.
    if (!isExternal())
    {
        FunctionType oldType = getFunctionType();

        unsigned oldNumArgs = oldType.getNumInputs();
        SmallVector<Type, 4> newInputs;
        newInputs.reserve(oldNumArgs);
        for (unsigned i = 0; i != oldNumArgs; ++i)
            if (!mapper.contains(getArgument(i)))
                newInputs.push_back(oldType.getInput(i));

        /// If any of the arguments were dropped, update the type and drop any
        /// necessary argument attributes.
        if (newInputs.size() != oldNumArgs)
        {
            newFunc.setType(FunctionType::get(oldType.getContext(), newInputs, oldType.getResults(), oldType.isVarArg()));

            if (ArrayAttr argAttrs = getAllArgAttrs())
            {
                SmallVector<Attribute> newArgAttrs;
                newArgAttrs.reserve(newInputs.size());
                for (unsigned i = 0; i != oldNumArgs; ++i)
                    if (!mapper.contains(getArgument(i)))
                        newArgAttrs.push_back(argAttrs[i]);
                newFunc.setAllArgAttrs(newArgAttrs);
            }
        }
    }

    /// Clone the current function into the new one and return it.
    cloneInto(newFunc, mapper);
    return newFunc;
}

mlir_ts::FuncOp mlir_ts::FuncOp::clone()
{
    IRMapping mapper;
    return clone(mapper);
}

LogicalResult mlir_ts::FuncOp::verify()
{
    // If this function is external there is nothing to do.
    if (isExternal())
        return success();

    // Verify that the argument list of the function and the arg list of the entry
    // block line up.  The trait already verified that the number of arguments is
    // the same between the signature and the block.
    auto fnInputTypes = getFunctionType().getInputs();
    Block &entryBlock = front();
    for (unsigned i = 0, e = entryBlock.getNumArguments(); i != e; ++i)
        if (fnInputTypes[i] != entryBlock.getArgument(i).getType())
            return emitOpError("type of entry block argument #")
                   << i << '(' << entryBlock.getArgument(i).getType() << ") must match the type of the corresponding argument in "
                   << "function signature(" << fnInputTypes[i] << ')';

    return success();
}

//===----------------------------------------------------------------------===//
// ArrayPushOp
//===----------------------------------------------------------------------===//

LogicalResult mlir_ts::ArrayPushOp::verify()
{
    auto elementType = mlir::cast<mlir_ts::ArrayType>(mlir::cast<mlir_ts::RefType>(getOp().getType()).getElementType()).getElementType();
    for (auto item : getItems())
    {
        if (item.getType() != elementType)
        {
            return emitOpError("item of type ") << item.getType() << " does not match array element type " << elementType;
        }
    }

    return success();
}

//===----------------------------------------------------------------------===//
// InvokeOp
//===----------------------------------------------------------------------===//

LogicalResult mlir_ts::InvokeOp::verify()
{
    if (getNumResults() > 1)
    {
        return emitOpError("must have 0 or 1 result");
    }

    Block *unwindDestBlock = getUnwindDest();
    if (unwindDestBlock->empty())
    {
        return emitError() << TSLANG_CODE(20868) << "must have at least one operation in unwind destination";
    }

    // In unwind destination, first operation must be LandingpadOp
    /*
    if (!isa<LandingpadOp>(unwindDestBlock->front()))
    {
        return emitError("first operation in unwind destination should be a "
                            "llvm.landingpad operation");
    }
    */

    return success();
}

SuccessorOperands mlir_ts::InvokeOp::getSuccessorOperands(unsigned index)
{
    assert(index <= 1 && "invalid successor index");
    if (index == 1)
        return SuccessorOperands(getNormalDestOperandsMutable());
    return SuccessorOperands(getUnwindDestOperandsMutable());
}

//===----------------------------------------------------------------------===//
// AccessorUnwindEdgeOp
//===----------------------------------------------------------------------===//

SuccessorOperands mlir_ts::AccessorUnwindEdgeOp::getSuccessorOperands(unsigned index)
{
    assert(index <= 1 && "invalid successor index");
    return SuccessorOperands(MutableOperandRange(getOperation(), 0, 0));
}

//===----------------------------------------------------------------------===//
// InvokeHybridOp
//===----------------------------------------------------------------------===//

SuccessorOperands mlir_ts::InvokeHybridOp::getSuccessorOperands(unsigned index)
{
    assert(index <= 1 && "invalid successor index");
    if (index == 1)
        return SuccessorOperands(getNormalDestOperandsMutable());
    return SuccessorOperands(getUnwindDestOperandsMutable());
}

//===----------------------------------------------------------------------===//
// AssertOp
//===----------------------------------------------------------------------===//

namespace
{
struct EraseRedundantAssertions : public OpRewritePattern<mlir_ts::AssertOp>
{
    using OpRewritePattern<mlir_ts::AssertOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(mlir_ts::AssertOp op, PatternRewriter &rewriter) const override
    {
        // Erase assertion if argument is constant true.
        if (matchPattern(op.getArg(), m_One()))
        {
            rewriter.eraseOp(op);
            return success();
        }

        return failure();
    }
};
} // namespace

void mlir_ts::AssertOp::getCanonicalizationPatterns(RewritePatternSet &patterns, MLIRContext *context)
{
    patterns.insert<EraseRedundantAssertions>(context);
}

//===----------------------------------------------------------------------===//
// CallOp
//===----------------------------------------------------------------------===//

LogicalResult mlir_ts::CallOp::verifySymbolUses(SymbolTableCollection &symbolTable)
{
    // Check that the callee attribute was specified.
    auto fnAttr = (*this)->getAttrOfType<FlatSymbolRefAttr>("callee");
    if (!fnAttr)
    {
        return emitOpError("requires a 'callee' symbol reference attribute");
    }

    auto fn = symbolTable.lookupNearestSymbolFrom<mlir_ts::FuncOp>(*this, fnAttr);
    if (!fn)
    {
        return emitOpError() << "'" << fnAttr.getValue() << "' does not reference a valid function";
    }

    // Verify that the operand and result types match the callee.
    auto fnType = fn.getFunctionType();
    auto isVarArgAttr = fn->getAttrOfType<BoolAttr>("func.varargs");
    auto isVarArg = (isVarArgAttr) ? isVarArgAttr.getValue() : false;

    if (!isVarArg && fnType.getNumInputs() != getNumOperands())
    {
        return emitOpError("Expected ") << fnType.getNumInputs() << " arguments, but got " << getNumOperands() << ".";
    }

    auto e = (int) fnType.getNumInputs();
    for (auto i = 0; i < e; ++i)
    {
        if (getOperand(i).getType() != fnType.getInput(i))
        {
            return emitOpError("operand type mismatch: expected operand type ")
                   << fnType.getInput(i) << ", but provided " << getOperand(i).getType() << " for operand number " << i;
        }
    }

    e = fnType.getNumResults();
    for (auto i = 0; i < e; ++i)
    {
        if (getResult(i).getType() != fnType.getResult(i))
        {
            return emitOpError("result type mismatch");
        }
    }

    return success();
}

//===----------------------------------------------------------------------===//
// CallIndirectOp
//===----------------------------------------------------------------------===//

LogicalResult mlir_ts::CallIndirectOp::verifySymbolUses(SymbolTableCollection &symbolTable)
{
    mlir::ArrayRef<mlir::Type> input;
    mlir::ArrayRef<mlir::Type> results;

    // Verify that the operand and result types match the callee.
    if (auto funcType = dyn_cast<mlir_ts::FunctionType>(getCallee().getType()))
    {
        input = funcType.getInputs();
        results = funcType.getResults();
    }
    else if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(getCallee().getType()))
    {
        input = hybridFuncType.getInputs();
        results = hybridFuncType.getResults();
    }

    auto e = (int)input.size();
    if ((int)getNumOperands() - 1 < e)
    {
        return emitOpError("expected ") << e << " operands after the callee, but provided " << (getNumOperands() - 1);
    }

    for (auto i = 0; i < e; ++i)
    {
        if (getOperand(i + 1).getType() != input[i])
        {
            return emitOpError("operand type mismatch: expected operand type ")
                   << input[i] << ", but provided " << getOperand(i + 1).getType() << " for operand number " << i;
        }
    }

    // it is matched in TypesMatchWith in .td file
    /*
    for (auto i = 0, e = results.size(); i != e; ++i)
    {
        if (getResult(i).getType() != results[i])
        {
            return emitOpError("result type mismatch");
        }
    }
    */

    return success();
}

namespace
{
/// Fold indirect calls that have a constant function as the callee operand.
struct SimplifyIndirectCallWithKnownCallee : public OpRewritePattern<mlir_ts::CallIndirectOp>
{
    using OpRewritePattern<mlir_ts::CallIndirectOp>::OpRewritePattern;

    // a `const` holding the call's result as its value (`const B = mk()`) stays one once the call is direct:
    // -mm=own lets a closure that does not escape borrow such a const (TSLANG 246, the loop form of 238)
    static void keepNamedResult(mlir::Attribute named, mlir_ts::CallOp callOp)
    {
        if (named)
        {
            callOp->setAttr(OWNED_RESULT_NAMED_CALL_ATTR_NAME, named);
        }
    }

    LogicalResult matchAndRewrite(mlir_ts::CallIndirectOp indirectCall, PatternRewriter &rewriter) const override
    {
        // (read before the call is replaced: the replacement erases it)
        auto named = indirectCall->getAttr(OWNED_RESULT_NAMED_ATTR_NAME);

        // Check that the callee is a constant callee.
        if (auto symbolRefOp = indirectCall.getCallee().getDefiningOp<mlir_ts::SymbolRefOp>())
        {
            // Replace with a direct call.
            keepNamedResult(named, rewriter.replaceOpWithNewOp<mlir_ts::CallOp>(indirectCall, symbolRefOp.getIdentifierAttr(), indirectCall.getResultTypes(),
                                                         indirectCall.getArgOperands()));
            return success();
        }

        if (auto thisSymbolRefOp = indirectCall.getCallee().getDefiningOp<mlir_ts::ThisSymbolRefOp>())
        {
            SmallVector<mlir::Value> args;
            args.push_back(thisSymbolRefOp.getThisVal());
            args.append(indirectCall.getArgOperands().begin(), indirectCall.getArgOperands().end());

            // Replace with a direct call.
            keepNamedResult(named, rewriter.replaceOpWithNewOp<mlir_ts::CallOp>(indirectCall, thisSymbolRefOp.getIdentifierAttr(), indirectCall.getResultTypes(),
                                                         args));
            return success();
        }

        // a hybrid function cast from a plain function carries a null `this` (CastLogicHelper builds
        // CreateBoundFunction(null, func)), so call the plain function and skip the runtime `this` test
        if (auto castOp = indirectCall.getCallee().getDefiningOp<mlir_ts::CastOp>())
        {
            // (only of the same signature: a function returning a closure, `bound_func`, given as one returning a
            // `hybrid_func`, called directly, was "'ts.Call' op result type mismatch")
            auto hybridType = dyn_cast<mlir_ts::HybridFunctionType>(castOp.getRes().getType());
            auto plainType = dyn_cast<mlir_ts::FunctionType>(castOp.getIn().getType());
            if (hybridType && plainType && hybridType.getInputs() == plainType.getInputs()
                && hybridType.getResults() == plainType.getResults())
            {
                rewriter.modifyOpInPlace(indirectCall, [&] { indirectCall->setOperand(0, castOp.getIn()); });

                if (castOp->use_empty())
                {
                    rewriter.eraseOp(castOp);
                }

                return success();
            }
        }

        // supporting trumpoline
        if (auto getMethodOp = indirectCall.getCallee().getDefiningOp<mlir_ts::GetMethodOp>())
        {
            if (auto createBoundFunctionOp = getMethodOp.getBoundFunc().getDefiningOp<mlir_ts::CreateBoundFunctionOp>())
            {
                if (auto symbolRefOp = createBoundFunctionOp.getFunc().getDefiningOp<mlir_ts::SymbolRefOp>())
                {
                    auto getThisVal = indirectCall.getArgOperands().front().getDefiningOp<mlir_ts::GetThisOp>();

                    auto thisVal = createBoundFunctionOp.getThisVal();
                    auto thisValStripedCast = thisVal;
                    if (auto castOp = thisVal.getDefiningOp<mlir_ts::CastOp>())
                    {
                        thisValStripedCast = castOp.getIn();
                    }

                    auto hasThis = !isa<mlir_ts::NullOp>(thisValStripedCast.getDefiningOp());

                    // Replace with a direct call.
                    SmallVector<mlir::Value> args;
                    if (hasThis)
                    {
                        auto neededThisForCall = 
                            cast<mlir_ts::BoundFunctionType>(createBoundFunctionOp.getType()).getInput(0) == thisValStripedCast.getType() 
                                ? thisValStripedCast 
                                : thisVal;

                        args.push_back(neededThisForCall);
                    }

                    args.append(indirectCall.getArgOperands().begin() + (hasThis ? 1 : 0), indirectCall.getArgOperands().end());
                    keepNamedResult(named, rewriter.replaceOpWithNewOp<mlir_ts::CallOp>(indirectCall, symbolRefOp.getIdentifierAttr(), indirectCall.getResultTypes(),
                                                                 args));

                    // LLVM_DEBUG(for (auto &arg : args) { llvm::dbgs() << "\n\n SimplifyIndirectCallWithKnownCallee arg: " << arg << "\n"; });

                    // LLVM_DEBUG(llvm::dbgs() << "\nSimplifyIndirectCallWithKnownCallee: args: " << args.size() << "\n";);
                    // LLVM_DEBUG(
                    //     for (auto &use
                    //          : createBoundFunctionOp->getUses()) { llvm::dbgs() << "\n use number:" << use.getOperandNumber() << "\n"; });

                    if (getMethodOp.use_empty())
                    {
                        rewriter.eraseOp(getMethodOp);
                    }

                    if (getThisVal)
                    {
                        if (getThisVal.use_empty())
                        {
                            rewriter.eraseOp(getThisVal);
                        }
                    }

                    if (createBoundFunctionOp.use_empty())
                    {
                        rewriter.eraseOp(createBoundFunctionOp);
                    }

                    return success();
                }
            }
            else if (auto thisSymbolRef = getMethodOp.getBoundFunc().getDefiningOp<mlir_ts::ThisSymbolRefOp>())
            {
                auto getThisVal = indirectCall.getArgOperands().front().getDefiningOp<mlir_ts::GetThisOp>();

                auto thisVal = thisSymbolRef.getThisVal();

                // Replace with a direct call.
                SmallVector<mlir::Value> args;
                args.push_back(thisVal);
                args.append(indirectCall.getArgOperands().begin() + 1, indirectCall.getArgOperands().end());
                keepNamedResult(named, rewriter.replaceOpWithNewOp<mlir_ts::CallOp>(indirectCall, thisSymbolRef.getIdentifierAttr(), indirectCall.getResultTypes(),
                                                             args));

                // LLVM_DEBUG(for (auto &arg : args) { llvm::dbgs() << "\n\n SimplifyIndirectCallWithKnownCallee arg: " << arg << "\n"; });

                // LLVM_DEBUG(llvm::dbgs() << "\nSimplifyIndirectCallWithKnownCallee: args: " << args.size() << "\n";);
                // LLVM_DEBUG(for (auto &use
                //                 : thisSymbolRef->getUses()) { llvm::dbgs() << "\n use number:" << use.getOperandNumber() << "\n"; });

                if (getMethodOp.use_empty())
                {
                    rewriter.eraseOp(getMethodOp);
                }

                if (getThisVal.use_empty())
                {
                    rewriter.eraseOp(getThisVal);
                }

                if (thisSymbolRef.use_empty())
                {
                    rewriter.eraseOp(thisSymbolRef);
                }

                return success();
            }
        }

        return failure();
    }
};
} // end anonymous namespace.

void mlir_ts::CallIndirectOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<SimplifyIndirectCallWithKnownCallee>(context);
}

//===----------------------------------------------------------------------===//
// SymbolCallInternalOp
//===----------------------------------------------------------------------===//

LogicalResult mlir_ts::SymbolCallInternalOp::verifySymbolUses(SymbolTableCollection &symbolTable)
{
    // nothing to do here
    return success();
}

//===----------------------------------------------------------------------===//
// CallHybridInternalOp
//===----------------------------------------------------------------------===//

LogicalResult mlir_ts::CallHybridInternalOp::verifySymbolUses(SymbolTableCollection &symbolTable)
{
    // nothing to do here
    return success();
}

//===----------------------------------------------------------------------===//
// IfOp
//===----------------------------------------------------------------------===//

void mlir_ts::IfOp::build(OpBuilder &builder, OperationState &result, Value cond, bool withElseRegion)
{
    build(builder, result, /*resultTypes=*/TypeRange(), cond, withElseRegion);
}

void mlir_ts::IfOp::build(OpBuilder &builder, OperationState &result, TypeRange resultTypes, Value cond, bool withElseRegion)
{
    auto addTerminator = [&](OpBuilder &nested, Location loc) {
        if (resultTypes.empty())
        {
            mlir_ts::IfOp::ensureTerminator(*nested.getInsertionBlock()->getParent(), nested, loc);
        }
    };

    build(builder, result, resultTypes, cond, addTerminator, withElseRegion ? addTerminator : function_ref<void(OpBuilder &, Location)>());
}

void mlir_ts::IfOp::build(OpBuilder &builder, OperationState &result, TypeRange resultTypes, Value cond,
                          function_ref<void(OpBuilder &, Location)> thenBuilder, function_ref<void(OpBuilder &, Location)> elseBuilder)
{
    assert(thenBuilder && "the builder callback for 'then' must be present");

    result.addOperands(cond);
    result.addTypes(resultTypes);

    OpBuilder::InsertionGuard guard(builder);
    Region *thenRegion = result.addRegion();
    builder.createBlock(thenRegion);
    thenBuilder(builder, result.location);

    Region *elseRegion = result.addRegion();
    if (!elseBuilder)
        return;

    builder.createBlock(elseRegion);
    elseBuilder(builder, result.location);
}

void mlir_ts::IfOp::build(OpBuilder &builder, OperationState &result, Value cond, function_ref<void(OpBuilder &, Location)> thenBuilder,
                          function_ref<void(OpBuilder &, Location)> elseBuilder)
{
    build(builder, result, TypeRange(), cond, thenBuilder, elseBuilder);
}

/// Replaces the given op with the contents of the given single-block region,
/// using the operands of the block terminator to replace operation results.
static void replaceOpWithRegion(PatternRewriter &rewriter, Operation *op, Region &region, ValueRange blockArgs = {})
{
    assert(llvm::hasSingleElement(region) && "expected single-region block");
    mlir::Block *block = &region.front();
    Operation *terminator = block->getTerminator();
    ValueRange results = terminator->getOperands();
    rewriter.inlineBlockBefore(block, op, blockArgs);
    rewriter.replaceOp(op, results);
    rewriter.eraseOp(terminator);
}

ValueRange mlir_ts::IfOp::getSuccessorInputs(RegionSuccessor successor)
{
    // LLVM 23 queries successor inputs separately from the control-flow edges.
    return successor.isOperation() ? ValueRange(getResults()) : ValueRange();
}

/// Return the possible successor regions from the parent operation or a
/// terminator in one of its regions.
void mlir_ts::IfOp::getSuccessorRegions(RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions)
{
    // If the predecessor is an IfOp, then branching into both `then` and
    // `else` region is valid.
    if (point.isParent()) {
        regions.reserve(2);
        regions.push_back(
            RegionSuccessor(&getThenRegion()));
        // If the "else" region is empty, branch back into parent.
        if (getElseRegion().empty()) {
            regions.push_back(RegionSuccessor(getOperation()));
        } else {
            regions.push_back(
                RegionSuccessor(&getElseRegion()));
        }
        return;
    }

    // If the predecessor is the `else`/`then` region, then branching into parent
    // op is valid.
    regions.push_back(RegionSuccessor(getOperation()));
}

//===----------------------------------------------------------------------===//
// WhileOp
//===----------------------------------------------------------------------===//

ValueRange mlir_ts::WhileOp::getSuccessorInputs(RegionSuccessor successor)
{
    return successor.isOperation() ? ValueRange(getResults())
                                   : ValueRange(successor.getSuccessor()->getArguments());
}

OperandRange mlir_ts::WhileOp::getEntrySuccessorOperands(RegionSuccessor successor)
{
    return getInits();
}

void mlir_ts::WhileOp::getSuccessorRegions(RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions)
{
    // The parent op always branches to the condition region.
    if (point.isParent()) {
        regions.emplace_back(&getCond());
        return;
    }

    // The body region always branches back to the condition region.
    if (point.getTerminatorPredecessorOrNull()->getParentRegion() == &getBody()) {
        regions.emplace_back(&getCond());
        return;
    }

    regions.emplace_back(getOperation());
    regions.emplace_back(&getBody());
}

//===----------------------------------------------------------------------===//
// DoWhileOp
//===----------------------------------------------------------------------===//

ValueRange mlir_ts::DoWhileOp::getSuccessorInputs(RegionSuccessor successor)
{
    return successor.isOperation() ? ValueRange(getResults())
                                   : ValueRange(successor.getSuccessor()->getArguments());
}

OperandRange mlir_ts::DoWhileOp::getEntrySuccessorOperands(RegionSuccessor successor)
{
    return getInits();
}

void mlir_ts::DoWhileOp::getSuccessorRegions(RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions)
{
    // The parent op always branches to the condition region.
    if (point.isParent()) {
        regions.emplace_back(&getBody());
        return;
    }

    // The body region always branches back to the condition region.
    if (point.getTerminatorPredecessorOrNull()->getParentRegion() == &getCond()) {
        regions.emplace_back(&getBody());
        return;
    }

    regions.emplace_back(getOperation());
    regions.emplace_back(&getCond());
}

//===----------------------------------------------------------------------===//
// ForOp
//===----------------------------------------------------------------------===//

ValueRange mlir_ts::ForOp::getSuccessorInputs(RegionSuccessor successor)
{
    return successor.isOperation() ? ValueRange(getResults())
                                   : ValueRange(successor.getSuccessor()->getArguments());
}

OperandRange mlir_ts::ForOp::getEntrySuccessorOperands(RegionSuccessor successor)
{
    return getInits();
}

void mlir_ts::ForOp::getSuccessorRegions(RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions)
{
    // Both the operation itself and the region may be branching into the body or
    // back into the operation itself. It is possible for loop not to enter the
    // body.
    regions.push_back(RegionSuccessor(&getRegion(0)));
    regions.push_back(RegionSuccessor(getOperation()));
}

//===----------------------------------------------------------------------===//
// SwitchOp
//===----------------------------------------------------------------------===//

// LLVM 23: a RegionSuccessor no longer carries its inputs; the op answers getSuccessorInputs.
// A region's inputs are its entry block's arguments, the op's are its results (as the loops above
// say). Switch/Label/Try regions take no arguments today, so this answers what 22's
// `RegionSuccessor(&region)` (empty inputs) did; it stays right if one ever gets arguments.
static ValueRange regionSuccessorInputs(Operation *op, RegionSuccessor successor)
{
    return successor.isOperation() ? ValueRange(op->getResults())
                                   : ValueRange(successor.getSuccessor()->getArguments());
}

ValueRange mlir_ts::SwitchOp::getSuccessorInputs(RegionSuccessor successor)
{
    return regionSuccessorInputs(getOperation(), successor);
}

void mlir_ts::SwitchOp::getSuccessorRegions(RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions)
{
    regions.push_back(RegionSuccessor(&getCasesRegion()));
}

mlir::Block *mlir_ts::SwitchOp::getHeaderBlock()
{
    assert(!getCasesRegion().empty() && "op region should not be empty!");
    // The first block is the loop header block.
    return &getCasesRegion().front();
}

mlir::Block *mlir_ts::SwitchOp::getMergeBlock()
{
    assert(!getCasesRegion().empty() && "op region should not be empty!");
    // The last block is the loop merge block.
    return &getCasesRegion().back();
}

void mlir_ts::SwitchOp::addMergeBlock()
{
    assert(getCasesRegion().empty() && "entry and merge block already exist");
    auto *mergeBlock = new Block();
    getCasesRegion().push_back(mergeBlock);
    OpBuilder builder = OpBuilder::atBlockEnd(mergeBlock);

    // Add a ts.merge op into the merge block.
    builder.create<mlir_ts::MergeOp>(getLoc());
}

namespace
{
// !!! Results should be removed when IfOp is processed as it is terminator
/*
// Pattern to remove unused IfOp results.
struct RemoveUnusedResults : public OpRewritePattern<mlir_ts::IfOp>
{
    using OpRewritePattern<mlir_ts::IfOp>::OpRewritePattern;

    void transferBody(Block *source, Block *dest, ArrayRef<OpResult> usedResults, PatternRewriter &rewriter) const
    {
        // Move all operations to the destination block.
        rewriter.mergeBlocks(source, dest);
        // Replace the yield op by one that returns only the used values.
        auto yieldOp = cast<mlir_ts::ResultOp>(dest->getTerminator());
        SmallVector<Value, 4> usedOperands;
        llvm::transform(usedResults, std::back_inserter(usedOperands),
                        [&](OpResult result) { return yieldOp.getOperand(result.getResultNumber()); });
        rewriter.updateRootInPlace(yieldOp, [&]() { yieldOp->setOperands(usedOperands); });
    }

    LogicalResult matchAndRewrite(mlir_ts::IfOp op, PatternRewriter &rewriter) const override
    {
        // Compute the list of used results.
        SmallVector<OpResult, 4> usedResults;
        llvm::copy_if(op.getResults(), std::back_inserter(usedResults), [](OpResult result) { return !result.use_empty(); });

        // Replace the operation if only a subset of its results have uses.
        if (usedResults.size() == op.getNumResults())
        {
            return failure();
        }

        // Compute the result types of the replacement operation.
        SmallVector<Type, 4> newTypes;
        llvm::transform(usedResults, std::back_inserter(newTypes), [](OpResult result) { return result.getType(); });

        // Create a replacement operation with empty then and else regions.
        auto emptyBuilder = [](OpBuilder &, Location) {};
        auto newOp = rewriter.create<mlir_ts::IfOp>(op.getLoc(), newTypes, op.condition(), emptyBuilder, emptyBuilder);

        // Move the bodies and replace the terminators (note there is a then and
        // an else region since the operation returns results).
        transferBody(op.getBody(0), newOp.getBody(0), usedResults, rewriter);
        transferBody(op.getBody(1), newOp.getBody(1), usedResults, rewriter);

        // Replace the operation by the new one.
        SmallVector<Value, 4> repResults(op.getNumResults());
        for (auto en : llvm::enumerate(usedResults))
        {
            repResults[en.value().getResultNumber()] = newOp.getResult(en.getIndex());
        }

        rewriter.replaceOp(op, repResults);
        return success();
    }
};
*/

struct RemoveStaticCondition : public OpRewritePattern<mlir_ts::IfOp>
{
    using OpRewritePattern<mlir_ts::IfOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(mlir_ts::IfOp op, PatternRewriter &rewriter) const override
    {
        LLVM_DEBUG(llvm::dbgs() << "\n\n\t IfOp RemoveStaticCondition: \n\n" << op << "'\n";);

        auto constant = op.getCondition().getDefiningOp<mlir_ts::ConstantOp>();
        if (!constant)
        {
            return failure();
        }

        // the scope exit a `return` or a jump left at the end of a `finally`: TryOpLowering still
        // has to find it by its tag, to keep it in that jump's copy of the finally alone
        if (op->hasAttr(RETURN_ONLY_ATTR_NAME) || op->hasAttr(JUMP_ONLY_ATTR_NAME))
        {
            return failure();
        }

        if (cast<BoolAttr>(constant.getValue()).getValue())
        {
            replaceOpWithRegion(rewriter, op, op.getThenRegion());
        }
        else if (!op.getElseRegion().empty())
        {
            replaceOpWithRegion(rewriter, op, op.getElseRegion());
        }
        else
        {
            rewriter.eraseOp(op);
        }

        return success();
    }
};
} // namespace

void mlir_ts::IfOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert</*RemoveUnusedResults,*/ RemoveStaticCondition>(context);
}

namespace
{

struct SimplifyStaticExpression : public OpRewritePattern<mlir_ts::LogicalBinaryOp>
{
    using OpRewritePattern<mlir_ts::LogicalBinaryOp>::OpRewritePattern;

    mlir::Attribute UnwrapConstant(mlir::Value op1) const
    {
        mlir::Value opConst = op1;
        while (opConst && opConst.getDefiningOp() && llvm::isa<mlir_ts::CastOp>(opConst.getDefiningOp())) 
        {
            opConst = opConst.getDefiningOp<mlir_ts::CastOp>().getOperand();
        }

        if (!opConst || !opConst.getDefiningOp())
        {
            return mlir::Attribute();
        }

        if (auto constOp = opConst.getDefiningOp<mlir_ts::ConstantOp>())
        {
            return constOp.getValue();
        }

        return mlir::Attribute();
    }

    // TODO: complete it
    std::optional<bool> logicalOpResultOfConstants(unsigned int opCode, mlir::Attribute op1, mlir::Attribute op2) const {

        auto op1Typed = dyn_cast<mlir::TypedAttr>(op1);
        auto op2Typed = dyn_cast<mlir::TypedAttr>(op2);
        if (!op1Typed || !op2Typed)
        {
            return {};
        }
        
        if (op1Typed.getType() != op2Typed.getType())
        {
            return {};
        }

        // strings
        if (isa<mlir::StringAttr>(op1Typed))
        {
            switch ((SyntaxKind)opCode)
            {
            case SyntaxKind::EqualsEqualsToken:
            case SyntaxKind::EqualsEqualsEqualsToken:
                return mlir::cast<mlir::StringAttr>(op1Typed).getValue().compare(cast<mlir::StringAttr>(op2Typed).getValue()) == 0;
            case SyntaxKind::ExclamationEqualsToken:
            case SyntaxKind::ExclamationEqualsEqualsToken:
                return !cast<mlir::StringAttr>(op1Typed).getValue().compare(cast<mlir::StringAttr>(op2Typed).getValue()) == 0;
            }
        }

        return {};
    }

    LogicalResult matchAndRewrite(mlir_ts::LogicalBinaryOp op, PatternRewriter &rewriter) const override
    {
        auto op1 = op.getOperand1();
        auto op2 = op.getOperand2();
        
        auto attrVal1 = UnwrapConstant(op1);
        if (!attrVal1)
        {
            return mlir::failure();
        }

        auto attrVal2 = UnwrapConstant(op2);
        if (!attrVal2)
        {
            return mlir::failure();
        }

        auto result = logicalOpResultOfConstants(op.getOpCode(), attrVal1, attrVal2);
        if (result.has_value())
        {
            rewriter.replaceOpWithNewOp<mlir_ts::ConstantOp>(op, mlir_ts::BooleanType::get(rewriter.getContext()), rewriter.getBoolAttr(result.value()));
            return mlir::success();
        }

        return mlir::failure();        
    }
};
} // namespace

void mlir_ts::LogicalBinaryOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)
{
    results.insert<SimplifyStaticExpression>(context);
}

bool mlir_ts::GlobalOp::canDiscardOnUseEmpty()
{
    if (getVisibility() == mlir::SymbolTable::Visibility::Public)
    {
        return false;
    }

    // a store into what the initializer itself makes is its own business
    auto isOwnPlace = [](mlir::Value place) {
        while (auto *op = place.getDefiningOp())
        {
            if (isa<mlir_ts::VariableOp, mlir_ts::AllocaOp, mlir_ts::NewOp, mlir_ts::NewArrayOp, mlir_ts::NewEmptyArrayOp,
                    mlir_ts::CreateArrayOp>(op))
            {
                return true;
            }

            if (op->getNumOperands() == 0 || isa<mlir_ts::LoadOp>(op))
            {
                return false;
            }

            place = op->getOperand(0);
        }

        return false;
    };

    auto result = getInitializerRegion().walk([&](mlir::Operation *op) {
        if (isa<mlir::CallOpInterface, mlir_ts::CallOp, mlir_ts::CallIndirectOp, mlir_ts::CallInternalOp, mlir_ts::CallHybridInternalOp,
                mlir_ts::SymbolCallInternalOp, mlir_ts::InvokeOp, mlir_ts::InvokeHybridOp, mlir_ts::ThrowOp, mlir_ts::DeleteOp,
                mlir_ts::ArrayPushOp, mlir_ts::ArrayPopOp, mlir_ts::ArrayShiftOp, mlir_ts::ArrayUnshiftOp, mlir_ts::ArraySpliceOp,
                mlir_ts::SetLengthOfOp, mlir_ts::LoadLibraryPermanentlyOp, mlir_ts::PrintOp, mlir_ts::AssertOp>(op))
        {
            return mlir::WalkResult::interrupt();
        }

        if (auto storeOp = dyn_cast<mlir_ts::StoreOp>(op); storeOp && !isOwnPlace(storeOp.getReference()))
        {
            return mlir::WalkResult::interrupt();
        }

        return mlir::WalkResult::advance();
    });

    return !result.wasInterrupted();
}

void mlir_ts::GlobalOp::build(OpBuilder &builder, OperationState &result, Type type, bool isConstant, StringRef name, LLVM::Linkage linkage)
{
    mlir_ts::GlobalOp::build(builder, result, type, isConstant, name, linkage, Attribute{});
}

void mlir_ts::GlobalOp::build(OpBuilder &builder, OperationState &result, Type type, bool isConstant, StringRef name, LLVM::Linkage linkage, Attribute value)
{
    mlir_ts::GlobalOp::build(builder, result, type, isConstant, name, linkage, value, ArrayRef<NamedAttribute>{});
}

void mlir_ts::GlobalOp::build(OpBuilder &builder, OperationState &result, Type type, bool isConstant, StringRef name, LLVM::Linkage linkage, ArrayRef<NamedAttribute> attrs)
{
    mlir_ts::GlobalOp::build(builder, result, type, isConstant, name, linkage, Attribute{}, attrs);
}

void mlir_ts::GlobalOp::build(OpBuilder &builder, OperationState &odsState, Type type, bool isConstant, StringRef sym_name, LLVM::Linkage linkage, Attribute value, ArrayRef<NamedAttribute> attrs)
{
    auto& prop = odsState.getOrAddProperties<Properties>();
    prop.type = mlir::TypeAttr::get(type);
    if (isConstant)
    {
        prop.constant = builder.getUnitAttr();
    }

    prop.sym_name = builder.getStringAttr(sym_name);
    prop.linkage = LLVM::LinkageAttr::get(builder.getContext(), linkage);
    if (value)
    {
        prop.value = value;
    }

    // if (comdat)
    // {
    //     prop.comdat = comdat;
    // }

    odsState.attributes.append(attrs.begin(), attrs.end());

    (void)odsState.addRegion();
}

//===----------------------------------------------------------------------===//
// TryOp
//===----------------------------------------------------------------------===//

OperandRange mlir_ts::TryOp::getEntrySuccessorOperands(RegionSuccessor successor)
{
    return getOperation()->getOperands();
}

ValueRange mlir_ts::TryOp::getSuccessorInputs(RegionSuccessor successor)
{
    return regionSuccessorInputs(getOperation(), successor);
}

void mlir_ts::TryOp::getSuccessorRegions(RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions)
{
    regions.push_back(RegionSuccessor(&getCleanup()));
    regions.push_back(RegionSuccessor(&getCatches()));
    regions.push_back(RegionSuccessor(&getFinally()));
}

//===----------------------------------------------------------------------===//
// LabelOp
//===----------------------------------------------------------------------===//

ValueRange mlir_ts::LabelOp::getSuccessorInputs(RegionSuccessor successor)
{
    return regionSuccessorInputs(getOperation(), successor);
}

void mlir_ts::LabelOp::getSuccessorRegions(RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions)
{
    regions.push_back(RegionSuccessor(&getLabelRegion()));
}

mlir::Block *mlir_ts::LabelOp::getMergeBlock()
{
    assert(!getLabelRegion().empty() && "op region should not be empty!");
    // The last block is the loop merge block.
    return &getLabelRegion().back();
}

void mlir_ts::LabelOp::addMergeBlock()
{
    assert(getLabelRegion().empty() && "entry and merge block already exist");
    auto *mergeBlock = new Block();
    getLabelRegion().push_back(mergeBlock);
    OpBuilder builder = OpBuilder::atBlockEnd(mergeBlock);

    // Add a ts.merge op into the merge block.
    builder.create<mlir_ts::MergeOp>(getLoc());
}
