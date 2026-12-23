#ifndef MLIR_TYPESCRIPT_LOWERTOLLVM_ALIASTAGS_H_
#define MLIR_TYPESCRIPT_LOWERTOLLVM_ALIASTAGS_H_

#include "TypeScript/DataStructs.h"
#include "TypeScript/TypeScriptOps.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace typescript
{

// Alias tags (TBAA) for the memory whose kind lowering knows for certain (GitHub #1144 part b,
// docs/superpowers/specs/2026-12-08-array-loop-vectorization-design.md). With them LLVM knows that a store
// into an array's elements does not change the array's header or a class's fields, so a loop over an array
// reads the header once and can be vectorized.
//
// One root, "tslang", and four kinds of memory under it, none inside another. A kind names a region of memory,
// not an operation: every tagged access to a region carries the same kind. An access whose region is not
// certain carries no tag, which LLVM reads as "may be any memory": locals, globals, references and pointer
// casts (Reference<T>, Opaque, DataView's bytes), strings, block headers and counts, vtables, boxes, `any`, a
// field of a tuple or an object literal (whose `this` may be an array element or a local), memcpy and memset.
enum class AliasClass
{
    None,
    // { data, length, capacity } of an array (ArrayLayout)
    ArrayHeader,
    // an array's data block, reached through ElementRefOp
    ArrayElement,
    // a field of a class instance, reached through PropertyRefOp on a class reference
    ObjectField,
    // the payload of a Shared<T> box, reached through SharedValueRefOp
    SharedValue,
};

inline const char *aliasClassName(AliasClass aliasClass)
{
    switch (aliasClass)
    {
    case AliasClass::ArrayHeader:
        return "array header";
    case AliasClass::ArrayElement:
        return "array element";
    case AliasClass::ObjectField:
        return "object field";
    case AliasClass::SharedValue:
        return "shared value";
    case AliasClass::None:
        break;
    }

    return nullptr;
}

// the kind of memory a ts.load or ts.store reaches through `reference`, the op's own (not yet lowered) operand
inline AliasClass classifyReference(mlir::Value reference)
{
    auto *definingOp = reference.getDefiningOp();
    if (!definingOp)
    {
        return AliasClass::None;
    }

    if (auto elementRefOp = mlir::dyn_cast<mlir_ts::ElementRefOp>(definingOp))
    {
        return mlir::isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(elementRefOp.getArray().getType())
                   ? AliasClass::ArrayElement
                   : AliasClass::None;
    }

    if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(definingOp))
    {
        // a class reference points at the instance's own storage on the heap (or a stack slot standing for it);
        // a ClassValueType, a tuple or an object literal may be stored inside an array element or a local
        return mlir::isa<mlir_ts::ClassType>(propertyRefOp.getObjectRef().getType()) ? AliasClass::ObjectField
                                                                                     : AliasClass::None;
    }

    if (mlir::isa<mlir_ts::SharedValueRefOp>(definingOp))
    {
        return AliasClass::SharedValue;
    }

    return AliasClass::None;
}

// gives the LLVM load or store `access` the tag of `aliasClass`; nothing for None or without alias tags
inline void tagAccess(mlir::Operation *access, AliasClass aliasClass, const CompileOptions &compileOptions)
{
    if (aliasClass == AliasClass::None || !compileOptions.aliasTags || !access)
    {
        return;
    }

    auto aliasAnalysisOp = mlir::dyn_cast<mlir::LLVM::AliasAnalysisOpInterface>(access);
    if (!aliasAnalysisOp)
    {
        return;
    }

    auto *context = access->getContext();
    auto root = mlir::LLVM::TBAARootAttr::get(context, mlir::StringAttr::get(context, "tslang"));
    auto type = mlir::LLVM::TBAATypeDescriptorAttr::get(context, aliasClassName(aliasClass),
                                                        {mlir::LLVM::TBAAMemberAttr::get(root, 0)});
    auto tag = mlir::LLVM::TBAATagAttr::get(type, type, 0);
    aliasAnalysisOp.setTBAATags(mlir::ArrayAttr::get(context, {tag}));
}

inline void tagAccess(mlir::Value accessResult, AliasClass aliasClass, const CompileOptions &compileOptions)
{
    tagAccess(accessResult ? accessResult.getDefiningOp() : nullptr, aliasClass, compileOptions);
}

// marks a call of strlen as the length of a string value, whose text does not change while it lives, for
// StringLengthPass. The tag has a root of its own, and TBAA takes accesses of different roots as possibly the same
// memory: LLVM's own passes learn nothing from it (they could move the call past the string's release)
inline void tagStringLength(mlir::LLVM::CallOp call, const CompileOptions &compileOptions)
{
    if (!compileOptions.aliasTags)
    {
        return;
    }

    auto *context = call->getContext();
    auto root = mlir::LLVM::TBAARootAttr::get(context, mlir::StringAttr::get(context, "tslang strings"));
    auto type = mlir::LLVM::TBAATypeDescriptorAttr::get(context, "string text", {mlir::LLVM::TBAAMemberAttr::get(root, 0)});
    auto tag = mlir::LLVM::TBAATagAttr::get(type, type, 0);
    call.setTBAATags(mlir::ArrayAttr::get(context, {tag}));
}

} // namespace typescript

#endif // MLIR_TYPESCRIPT_LOWERTOLLVM_ALIASTAGS_H_
