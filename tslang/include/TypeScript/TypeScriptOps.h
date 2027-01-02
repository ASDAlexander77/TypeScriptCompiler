#ifndef TYPESCRIPT_TYPESCRIPTOPS_H
#define TYPESCRIPT_TYPESCRIPTOPS_H

#include "TypeScript/Config.h"
#include "TypeScript/DiagnosticCode.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir
{
namespace typescript
{

/// FieldInfo represents a field in the TupleType(StructType) data type. It is used as a
/// parameter in TestTypeDefs.td.

enum AccessLevel
{
    Public, // default
    Protected,
    Private,
    Any // an access only, of no member: `o["name"]`, which reaches a private member, of a base class too
};

struct FieldInfo
{
    Attribute id;
    Type type;
    bool isConditional = false;
    AccessLevel accessLevel = AccessLevel::Public;
    // of a tuple's last field: it is the tuple's rest element (`[name: string, ...nums: number[]]`), an array of the
    // values after the others (#2018); part of the type's identity
    bool isRest = false;
    // an optional field the program asserts to be there, `o as Required<T>`: laid out as the object has it, and read as a
    // value of its type (sameObjectAsserted); part of the type's identity
    bool isAsserted = false;

    FieldInfo() = default;
    //FieldInfo(Attribute id, Type type) : id{id}, type{type}, isConditional{false}, accessLevel{AccessLevel::Public} {};
    //FieldInfo(Attribute id, Type type, bool isConditional) : id{id}, type{type}, isConditional{isConditional}, accessLevel{AccessLevel::Public} {};
    FieldInfo(Attribute id, Type type, bool isConditional, AccessLevel accessLevel, bool isRest = false, bool isAsserted = false)
        : id{id}, type{type}, isConditional{isConditional}, accessLevel{accessLevel}, isRest{isRest}, isAsserted{isAsserted} {};

    // Custom allocation called from generated constructor code
    FieldInfo allocateInto(TypeStorageAllocator &alloc) const
    {
        // return FieldInfo{alloc.copyInto(name), type};
        return FieldInfo{id, type, isConditional, accessLevel, isRest, isAsserted};
    }
};

void buildTerminatedBody(OpBuilder &builder, Location loc);

bool isTrue(mlir::Region &);
bool isEmpty(mlir::Region &);

// Does a cast from this type to `string` build a new string (a number or a char printed into one)?
bool castToStringAllocates(mlir::Type valueType);

namespace detail
{
struct ObjectStorageTypeStorage : public ::mlir::TypeStorage
{
    ObjectStorageTypeStorage(FlatSymbolRefAttr name) : name(name), fields({})
    {
    }

    /// The hash key is a tuple of the parameter types.
    using KeyTy = FlatSymbolRefAttr;
    bool operator==(const KeyTy &tblgenKey) const
    {
        if (!(name == tblgenKey))
            return false;
        return true;
    }
    static ::llvm::hash_code hashKey(const KeyTy &tblgenKey)
    {
        return ::llvm::hash_combine(tblgenKey);
    }

    /// Define a construction method for creating a new instance of this storage.
    static ObjectStorageTypeStorage *construct(::mlir::TypeStorageAllocator &allocator, const KeyTy &tblgenKey)
    {
        auto name = tblgenKey;

        return new (allocator.allocate<ObjectStorageTypeStorage>()) ObjectStorageTypeStorage(name);
    }

    LogicalResult mutate(TypeStorageAllocator &allocator, ::llvm::ArrayRef<::mlir::typescript::FieldInfo> newFields)
    {
        // Cannot set a different body than before.
        llvm::SmallVector<::mlir::typescript::FieldInfo, 4> tmpFields;

        for (size_t i = 0, e = newFields.size(); i < e; ++i)
            tmpFields.push_back(newFields[i].allocateInto(allocator));
        auto copiedFields = allocator.copyInto(ArrayRef<::mlir::typescript::FieldInfo>(tmpFields));

        fields = copiedFields;

        return success();
    }
    
    FlatSymbolRefAttr name;
    ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields;
};

struct RecursiveAliasTypeStorage : public ::mlir::TypeStorage
{
    RecursiveAliasTypeStorage(StringAttr name) : name(name)
    {
    }

    using KeyTy = StringAttr;
    bool operator==(const KeyTy &key) const
    {
        return name == key;
    }
    static ::llvm::hash_code hashKey(const KeyTy &key)
    {
        return ::llvm::hash_combine(key);
    }

    static RecursiveAliasTypeStorage *construct(::mlir::TypeStorageAllocator &allocator, const KeyTy &key)
    {
        return new (allocator.allocate<RecursiveAliasTypeStorage>()) RecursiveAliasTypeStorage(key);
    }

    LogicalResult mutate(TypeStorageAllocator &, ::mlir::Type newBody)
    {
        if (body && body != newBody)
        {
            return failure();
        }

        body = newBody;
        return success();
    }

    StringAttr name;
    ::mlir::Type body;
};

struct ClassStorageTypeStorage : public ::mlir::TypeStorage
{
    ClassStorageTypeStorage(FlatSymbolRefAttr name) : name(name), fields({})
    {
    }

    /// The hash key is a tuple of the parameter types.
    using KeyTy = FlatSymbolRefAttr;
    bool operator==(const KeyTy &tblgenKey) const
    {
        if (!(name == tblgenKey))
            return false;
        return true;
    }
    static ::llvm::hash_code hashKey(const KeyTy &tblgenKey)
    {
        return ::llvm::hash_combine(tblgenKey);
    }

    /// Define a construction method for creating a new instance of this storage.
    static ClassStorageTypeStorage *construct(::mlir::TypeStorageAllocator &allocator, const KeyTy &tblgenKey)
    {
        auto name = tblgenKey;

        return new (allocator.allocate<ClassStorageTypeStorage>()) ClassStorageTypeStorage(name);
    }

    LogicalResult mutate(TypeStorageAllocator &allocator, ::llvm::ArrayRef<::mlir::typescript::FieldInfo> newFields)
    {
        // Cannot set a different body than before.
        llvm::SmallVector<::mlir::typescript::FieldInfo, 4> tmpFields;

        for (size_t i = 0, e = newFields.size(); i < e; ++i)
            tmpFields.push_back(newFields[i].allocateInto(allocator));
        auto copiedFields = allocator.copyInto(ArrayRef<::mlir::typescript::FieldInfo>(tmpFields));

        fields = copiedFields;

        return success();
    }

    LogicalResult mutate(TypeStorageAllocator &, bool newCpp)
    {
        cpp = newCpp;
        return success();
    }

    FlatSymbolRefAttr name;
    ::llvm::ArrayRef<::mlir::typescript::FieldInfo> fields;
    // a @cpp class: its references are C++ pointers, which no memory model counts
    bool cpp = false;
};
} // namespace detail

} // namespace typescript

} // namespace mlir

#define GET_TYPEDEF_CLASSES
#include "TypeScript/TypeScriptOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "TypeScript/TypeScriptOps.h.inc"

#endif // TYPESCRIPT_TYPESCRIPTOPS_H
