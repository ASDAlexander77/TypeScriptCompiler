#ifndef MLIR_TYPESCRIPT_COMMONGENLOGIC_MLIRTYPEHELPER_H_
#define MLIR_TYPESCRIPT_COMMONGENLOGIC_MLIRTYPEHELPER_H_

#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/DOM.h"
#include "TypeScript/DataStructs.h"
#include "TypeScript/MLIRLogic/MLIRGenStore.h"
#include "TypeScript/MLIRLogic/MLIRTypeIterator.h"
#include "TypeScript/MLIRLogic/MLIRHelper.h"
#include "TypeScript/MLIRLogic/MLIRPrinter.h"
#include "TypeScript/MLIRLogic/MLIRTypeCore.h"

#include "llvm/Support/Debug.h"
#include "llvm/ADT/APSInt.h"

#include <functional>

#define DEBUG_TYPE "mlir"

namespace mlir_ts = mlir::typescript;

namespace typescript
{

class MLIRTypeHelper
{
    mlir::MLIRContext *context;
    CompileOptions compileOptions;

  public:

    MLIRTypeHelper(
        mlir::MLIRContext *context,
        CompileOptions compileOptions)
        : context(context), 
          compileOptions(compileOptions),           
          getClassInfoByFullName{},
          getGenericClassInfoByFullName{},
          getInterfaceInfoByFullName{},
          getGenericInterfaceInfoByFullName{}
    {
    }

    // the options are a copy, taken before a file's `// @strict-null` pragma is read: the pragma
    // has to reach this copy too, or unions are built strict in a file compiled non-strict
    void setStrictNullChecks(bool strictNullChecks)
    {
        compileOptions.strictNullChecks = strictNullChecks;
    }

    MLIRTypeHelper(
        mlir::MLIRContext *context, 
        CompileOptions compileOptions,
        std::function<ClassInfo::TypePtr(StringRef)> getClassInfoByFullName,
        std::function<GenericClassInfo::TypePtr(StringRef)> getGenericClassInfoByFullName,
        std::function<InterfaceInfo::TypePtr(StringRef)> getInterfaceInfoByFullName,
        std::function<GenericInterfaceInfo::TypePtr(StringRef)> getGenericInterfaceInfoByFullName) 
        : context(context), 
          compileOptions(compileOptions),
          getClassInfoByFullName(getClassInfoByFullName),
          getGenericClassInfoByFullName(getGenericClassInfoByFullName),
          getInterfaceInfoByFullName(getInterfaceInfoByFullName),
          getGenericInterfaceInfoByFullName(getGenericInterfaceInfoByFullName)
    {
    }

    // types
    mlir::IntegerType getI8Type()
    {
        return mlir::IntegerType::get(context, 8);
    }

    mlir::IntegerType getI32Type()
    {
        return mlir::IntegerType::get(context, 32);
    }

    mlir::IntegerType getI64Type()
    {
        return mlir::IntegerType::get(context, 64);
    }

    mlir::IntegerType getU64Type()
    {
        return mlir::IntegerType::get(context, 64, mlir::IntegerType::Unsigned);
    }

    mlir_ts::StringType getStringType()
    {
        return mlir_ts::StringType::get(context);
    }

    mlir_ts::OpaqueType getOpaqueType()
    {
        return mlir_ts::OpaqueType::get(context);
    }

    mlir_ts::OpaqueType getInterfaceVTableType(mlir_ts::InterfaceType ifaceType)
    {
        return mlir_ts::OpaqueType::get(context);
    }

    mlir_ts::BooleanType getBooleanType()
    {
        return mlir_ts::BooleanType::get(context);
    }

    mlir_ts::NullType getNullType()
    {
        return mlir_ts::NullType::get(context);
    }

    mlir_ts::RefType getRefType(mlir::Type type)
    {
        return mlir_ts::RefType::get(type);
    }

    mlir_ts::ConstArrayValueType getConstArrayValueType(mlir::Type elementType, unsigned size)
    {
        assert(elementType);
        return mlir_ts::ConstArrayValueType::get(elementType, size);
    }

    mlir_ts::ConstArrayType getConstArrayType(mlir::Type elementType, unsigned size)
    {
        assert(elementType);
        return mlir_ts::ConstArrayType::get(elementType, size);
    }

    mlir_ts::ConstArrayValueType getI8Array(unsigned size)
    {
        return getConstArrayValueType(getI8Type(), size);
    }

    mlir_ts::ConstArrayValueType getI32Array(unsigned size)
    {
        return getConstArrayValueType(getI32Type(), size);
    }

    mlir_ts::TupleType getTupleType(mlir::SmallVector<mlir_ts::FieldInfo> &fieldInfos)
    {
        return mlir_ts::TupleType::get(context, fieldInfos);
    }    

    mlir_ts::TupleType getTupleType(mlir::ArrayRef<mlir::Type> types)
    {
        llvm::SmallVector<mlir_ts::FieldInfo> fields;
        for (auto type : types)
        {
            fields.push_back(mlir_ts::FieldInfo{nullptr, type, false, mlir_ts::AccessLevel::Public});
        }

        return mlir_ts::TupleType::get(context, fields);
    }

    mlir::IntegerAttr getI32AttrValue(int32_t value)
    {
        return mlir::IntegerAttr::get(getI32Type(), mlir::APInt(32, value, true));
    }

    // 64-bit whatever the target: like getI64Type() above, this helper's contract is its name - an
    // attribute of the 64-bit integer type. Sites needing a pointer-wide constant build the type from
    // compileOptions.sizeBits() and use builder.getIntegerAttr() instead.
    mlir::IntegerAttr getI64AttrValue(int64_t value)
    {
        return mlir::IntegerAttr::get(getI64Type(), mlir::APInt(64, value, true));
    }

    mlir::IntegerAttr getU64AttrValue(int64_t value)
    {
        return mlir::IntegerAttr::get(getU64Type(), mlir::APInt(64, value));
    }

    mlir::Type getIndexType()
    {
        return mlir::IndexType::get(context);
    }

    mlir::IntegerAttr getIndexAttrValue(int64_t value)
    {
        return mlir::IntegerAttr::get(getIndexType(), mlir::APInt(64, value));
    }

    mlir::Type getStructIndexType()
    {
        return getI32Type();
    }

    mlir::IntegerAttr getStructIndexAttrValue(int32_t value)
    {
        return mlir::IntegerAttr::get(getI32Type(), mlir::APInt(32, value));
    }

#ifdef ENABLE_TYPED_GC
    // NOT YET target-width, deliberately: this models GC_word, the element type of the bitmap array
    // handed to GC_make_descriptor(const GC_word *, size_t), so by the same contract as the
    // descriptor itself it is pointer-wide rather than a fixed 64 bits. Left at u64 for a later
    // phase - it is the one remaining width gap in the typed-GC path, which is inert anyway while
    // Config.h has ENABLE_TYPED_GC false.
    mlir::IntegerType getTypeBitmapValueType()
    {
        return getU64Type();
    }
#endif    

    // A @value type (ValueType) is laid out as its storage tuple: a walker that looks at the fields
    // of a value - their types, sizes, what they own - sees the tuple. Anything else is unchanged.
    // Sites that box or re-represent a tuple do not call this: a ValueType reaches them only as the
    // tuple it is cast to (MLIRGenImpl::valueStorage), where a conversion of it is allowed.
    // A class value's layout (ClassValueType): the class's vtable (null for an abstract class, which has
    // none), the function that allocates an instance of it, its constructor (null for none), and its
    // rtti, which tells one class from another, each an opaque pointer.
    static mlir_ts::TupleType getClassValueStorageType(mlir::MLIRContext *context)
    {
        auto opaqueType = mlir_ts::OpaqueType::get(context);
        return mlir_ts::TupleType::get(
            context, {mlir_ts::FieldInfo{MLIRHelper::TupleFieldName(CLASS_VALUE_VTABLE_NAME, context), opaqueType, false, mlir_ts::AccessLevel::Public},
                      mlir_ts::FieldInfo{MLIRHelper::TupleFieldName(NEW_METHOD_NAME, context), opaqueType, false, mlir_ts::AccessLevel::Public},
                      mlir_ts::FieldInfo{MLIRHelper::TupleFieldName(CLASS_VALUE_CONSTRUCTOR_NAME, context), opaqueType, false, mlir_ts::AccessLevel::Public},
                      mlir_ts::FieldInfo{MLIRHelper::TupleFieldName(CLASS_VALUE_RTTI_NAME, context), opaqueType, false, mlir_ts::AccessLevel::Public}});
    }

    static mlir::Type stripValueType(mlir::Type type)
    {
        if (auto valueType = dyn_cast_or_null<mlir_ts::ValueType>(type))
        {
            return valueType.getStorageType();
        }

        return type;
    }

    // `this` of a @value class's constructor captured by a closure: a `ref` to the class's value named
    // `this`. Its storage is the slot `new` made in the caller's frame, not a cell, so a capture box
    // borrows it: nothing counts it in or out (MLIRGenImpl::mlirGenResolveCapturedVars,
    // OwnershipRoutineLogic::releaseCapturedFields), and a closure holding it may only be called
    // inside the constructor (MLIRGenImpl::checkValueConstructorClosures).
    // A generator's variable captured by reference: the address of a field of the generator object, named
    // `<variable>.gen` in the capture box (GENERATOR_FIELD_CAPTURE_SUFFIX). Not a cell: the box borrows it.
    static bool isGeneratorFieldCapture(mlir::Attribute name, mlir::Type type)
    {
        auto nameAttr = dyn_cast_or_null<mlir::StringAttr>(name);
        return nameAttr && nameAttr.getValue().ends_with(GENERATOR_FIELD_CAPTURE_SUFFIX) &&
               isa_and_nonnull<mlir_ts::RefType>(type);
    }

    static bool isValueConstructorThisCapture(mlir::Attribute name, mlir::Type type)
    {
        auto nameAttr = dyn_cast_or_null<mlir::StringAttr>(name);
        auto refType = dyn_cast_or_null<mlir_ts::RefType>(type);
        return nameAttr && nameAttr.getValue() == THIS_NAME && refType && isa<mlir_ts::ValueType>(refType.getElementType());
    }

    // A @value type has no null pointer. Each way of writing that one may be missing - `T | null`,
    // `T | undefined`, `T | null | undefined`, `v?: T`, `f?: T` - is this one type, an optional of
    // `T | null`: undefined is the empty optional, null the union's null member, a value otherwise.
    // So converting between the spellings changes nothing, and null stays apart from undefined.
    // The union's members are ordered as normalizeUnionType orders them.
    static mlir::Type getMissingValueType(mlir_ts::ValueType valueType)
    {
        mlir::SmallVector<mlir::Type> members{valueType, mlir_ts::NullType::get(valueType.getContext())};
        sortUnionMembers(members);
        return mlir_ts::OptionalType::get(mlir_ts::UnionType::get(valueType.getContext(), members));
    }

    // The one order of a union's members, so `A | B` and `B | A` are one type. By the members'
    // printed text, which is the same in every compiler run: a declaration written out by one run
    // (the default library's) has to match the type another run makes of its source. The address
    // of a type, used before, differs between runs. Members that print alike are ordered by
    // address, as they cannot be told apart in text anyway.
    static void sortUnionMembers(mlir::SmallVectorImpl<mlir::Type> &members)
    {
        if (members.size() < 2)
        {
            return;
        }

        mlir::SmallVector<std::pair<std::string, mlir::Type>> keyed;
        keyed.reserve(members.size());
        for (auto member : members)
        {
            std::string text;
            llvm::raw_string_ostream os(text);
            member.print(os);
            os.flush();
            keyed.emplace_back(std::move(text), member);
        }

        std::sort(keyed.begin(), keyed.end(), [](const auto &a, const auto &b) {
            if (a.first != b.first)
            {
                return a.first < b.first;
            }

            return a.second.getAsOpaquePointer() < b.second.getAsOpaquePointer();
        });

        for (size_t i = 0; i < members.size(); i++)
        {
            members[i] = keyed[i].second;
        }
    }

    // Where null of a @value type T is in T itself: the index path, into T's storage, of a pointer no
    // value of T holds as null - the `this` of a field of an interface type (`{vtable, this}`, null
    // exactly when the interface is), or a field of a class type - so `T | null` needs no tag: null is
    // T with that pointer null (zeroed). Fields of a @value type T holds are looked into as well.
    // Empty when T has no such field (only numbers, say), and its null keeps a tag of its own.
    static llvm::SmallVector<int32_t> getValueNullNiche(mlir_ts::ValueType valueType)
    {
        llvm::SmallVector<int32_t> path;
        auto storageType = dyn_cast<mlir_ts::TupleType>(valueType.getStorageType());
        if (!storageType)
        {
            return path;
        }

        for (auto [index, field] : llvm::enumerate(storageType.getFields()))
        {
            auto fieldType = field.type;
            if (isa<mlir_ts::InterfaceType>(fieldType))
            {
                return {static_cast<int32_t>(index), THIS_VALUE_INDEX};
            }

            if (isa<mlir_ts::ClassType>(fieldType))
            {
                return {static_cast<int32_t>(index)};
            }

            if (auto innerValueType = dyn_cast<mlir_ts::ValueType>(fieldType))
            {
                auto inner = getValueNullNiche(innerValueType);
                if (!inner.empty())
                {
                    path.push_back(static_cast<int32_t>(index));
                    path.append(inner.begin(), inner.end());
                    return path;
                }
            }
        }

        return path;
    }

    // `T | null` of a @value type T, which getMissingValueType wraps in the optional
    static bool isMissingValueUnion(mlir_ts::UnionType unionType)
    {
        auto types = unionType.getTypes();
        return types.size() == 2 && llvm::any_of(types, [](mlir::Type type) { return isa<mlir_ts::ValueType>(type); })
               && llvm::any_of(types, [](mlir::Type type) { return isa<mlir_ts::NullType>(type); });
    }

    // The @value type a value that may be missing holds when it holds one: of getMissingValueType, or
    // of its `T | null` alone (what is left of it once undefined is ruled out)
    static mlir_ts::ValueType getMissingValueElement(mlir::Type type)
    {
        if (auto optType = dyn_cast_or_null<mlir_ts::OptionalType>(type))
        {
            type = optType.getElementType();
        }

        auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(type);
        if (!unionType || !isMissingValueUnion(unionType))
        {
            return mlir_ts::ValueType();
        }

        for (auto member : unionType.getTypes())
        {
            if (auto valueType = dyn_cast<mlir_ts::ValueType>(member))
            {
                return valueType;
            }
        }

        return mlir_ts::ValueType();
    }

    // A plain `f: T` field (of a class or a literal) where an interface's optional member of the @value
    // type T is: the member is read as the optional value a `f?: T` field stores (getMissingValueType),
    // and a T is not laid out as one, so it cannot stand in for it
    static mlir_ts::ValueType getPlainValueForOptionalMember(mlir::Type memberType, mlir::Type fieldType)
    {
        auto valueType = isa_and_nonnull<mlir_ts::OptionalType>(memberType) ? getMissingValueElement(memberType) : mlir_ts::ValueType();
        return valueType && fieldType == valueType ? valueType : mlir_ts::ValueType();
    }

    static void emitPlainValueForOptionalMemberError(mlir::Location location, mlir::Attribute id, mlir_ts::ValueType valueType,
                                                     StringRef interfaceName)
    {
        auto name = isa<mlir::StringAttr>(id) ? mlir::cast<mlir::StringAttr>(id).getValue() : StringRef();
        emitError(location) << TSLANG_CODE(20044) << "field '" << name << "' must be declared '" << name << "?: " << valueType.getName().getValue()
                            << "' to implement the optional @" VALUE_DECORATOR " member '" << name << "' of '" << interfaceName << "'";
    }

    // What an object made for an interface stores its `n?: T` as: an optional, as a class does, so there is a place to
    // say it is undefined. A function is only read through the interface, an `any` holds undefined itself, and a @value
    // type has its own missing value
    static mlir::Type storageTypeOfOptionalMember(mlir::Type type)
    {
        if (!type || isa<mlir_ts::OptionalType, mlir_ts::ValueType, mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::FunctionType,
                         mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType, mlir_ts::NamedGenericType>(type)
            || getMissingValueElement(type))
        {
            return type;
        }

        return mlir_ts::OptionalType::get(type);
    }

    // A @value type, or one that may be missing (getMissingValueType)
    static bool holdsValueType(mlir::Type type)
    {
        if (auto optType = dyn_cast_or_null<mlir_ts::OptionalType>(type))
        {
            type = optType.getElementType();
        }

        if (auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(type))
        {
            return llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::ValueType>(member); });
        }

        return isa_and_nonnull<mlir_ts::ValueType>(type);
    }

    bool isValueType(mlir::Type typeIn)
    {
        auto type = stripValueType(getBaseType(typeIn));
        return type && (type.isIntOrIndexOrFloat() || isa<mlir_ts::NumberType>(type) || isa<mlir_ts::BooleanType>(type) || isa<mlir_ts::CharType>(type) ||
            isa<mlir_ts::TupleType>(type) || isa<mlir_ts::ConstTupleType>(type) || isa<mlir_ts::ConstArrayType>(type));
    }

    bool isNumericType(mlir::Type type)
    {
        return type && (type.isIntOrIndexOrFloat() || isa<mlir_ts::NumberType>(type));
    }

    // What a function type's first parameter is when it is a method's `this`: opaque (a type's method), or an object
    // that is not one of the program's object types - the object a literal's methods take (`object<object_storage>`),
    // `object`. An object type (`object<tuple>`, object-literal references) is a parameter like any other: the
    // field `f: (o: { a: number }) => number` is a function, not a method of an object `{ a: number }`
    static bool isThisParamType(mlir::Type type)
    {
        // (a parameter whose type is not known yet, while a body is only tried)
        if (!type)
        {
            return false;
        }

        if (isa<mlir_ts::OpaqueType>(type))
        {
            return true;
        }

        auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
        return objectType && !isa<mlir_ts::TupleType>(objectType.getStorageType());
    }

    mlir::Type isBoundReference(mlir::Type elementType, bool &isBound)
    {
#ifdef USE_BOUND_FUNCTION_FOR_OBJECTS
        if (auto funcType = dyn_cast<mlir_ts::FunctionType>(elementType))
        {
            if (funcType.getNumInputs() > 0 &&
                isThisParamType(funcType.getInput(0)))
            {
                isBound = true;
                return mlir_ts::BoundFunctionType::get(context, funcType);
            }
        }
#endif

        isBound = false;
        return elementType;
    }

    mlir::Type getElementTypeOrSelf(mlir::Type type)
    {
        return MLIRHelper::getElementTypeOrSelf(type);
    }

    mlir::StringAttr getLabelName(mlir::Type typeIn)
    {
        if (typeIn.isIndex())
        {
            return mlir::StringAttr::get(context, std::string("index"));
        }
        else if (typeIn.isIntOrIndex())
        {
            return mlir::StringAttr::get(
                context, 
                std::string((typeIn.isSignlessInteger() 
                    ? "i" 
                    : typeIn.isSignedInteger() 
                        ? "s" 
                        : "u")) + std::to_string(typeIn.getIntOrFloatBitWidth()));
        }
        else if (typeIn.isIntOrFloat())
        {
            return mlir::StringAttr::get(context, std::string("f") + std::to_string(typeIn.getIntOrFloatBitWidth()));
        }
        else if (isa<mlir_ts::NullType>(typeIn))
        {
            return mlir::StringAttr::get(context, "null");
        }
        else if (isa<mlir_ts::UndefinedType>(typeIn)) 
        {
            return mlir::StringAttr::get(context, "undefined");
        }
        else if (isa<mlir_ts::NumberType>(typeIn))
        {
            return mlir::StringAttr::get(context, "number");
        }
        else if (isa<mlir_ts::TupleType>(typeIn))
        {
            return mlir::StringAttr::get(context, "tuple");
        }
        else if (isa<mlir_ts::ObjectType>(typeIn))
        {
            return mlir::StringAttr::get(context, "object");
        }
        else if (isa<mlir_ts::StringType>(typeIn)) 
        {
            return mlir::StringAttr::get(context, "string");
        }
        else if (isa<mlir_ts::ObjectType>(typeIn))
        {
            return mlir::StringAttr::get(context, "object");
        }
        else if (isa<mlir_ts::ClassType>(typeIn)) 
        {
            return mlir::StringAttr::get(context, "class");
        }
        else if (isa<mlir_ts::InterfaceType>(typeIn))
        {
            return mlir::StringAttr::get(context, "interface");
        }
        else if (isa<mlir_ts::OptionalType>(typeIn))
        {
            return mlir::StringAttr::get(context, "optional");
        }
        else if (isa<mlir_ts::AnyType>(typeIn))
        {
            return mlir::StringAttr::get(context, "any");
        }
        else if (isa<mlir_ts::UnknownType>(typeIn))
        {
            return mlir::StringAttr::get(context, "unknown");
        }
        else if (isa<mlir_ts::RefType>(typeIn))
        {
            return mlir::StringAttr::get(context, "ref");
        }
        else if (isa<mlir_ts::ValueRefType>(typeIn))
        {
            return mlir::StringAttr::get(context, "valueRef");
        }
        else if (isa<mlir_ts::UnionType>(typeIn))
        {
            return mlir::StringAttr::get(context, "union");
        }                

        return mlir::StringAttr::get(context, "<uknown>");
    }

    mlir::Attribute convertFromFloatAttrIntoType(mlir::Attribute attr, mlir::Type destType, mlir::OpBuilder &builder)
    {
        mlir::Type srcType;
        if (auto typedAttr = dyn_cast<mlir::TypedAttr>(attr))
        {
            srcType = typedAttr.getType();
        }

        auto isFloat = !destType.isIntOrIndex() && destType.isIntOrIndexOrFloat();
        if (!isFloat)
        {
            return mlir::Attribute();
        }

        mlir::Type type;
        auto width = destType.getIntOrFloatBitWidth();
        switch (width)
        {
            case 16: type = builder.getF16Type();
                break;
            case 32: type = builder.getF32Type();
                break;
            case 64: type = builder.getF64Type();
                break;
            case 128: type = builder.getF128Type();
                break;
        }
        
        // this is Int
        if (srcType.isIntOrIndex())
        {
            return builder.getFloatAttr(type, mlir::cast<mlir::IntegerAttr>(attr).getValue().signedRoundToDouble());
        }

        // this is Float
        if (srcType.isIntOrIndexOrFloat())
        {
            return builder.getFloatAttr(type, mlir::cast<mlir::FloatAttr>(attr).getValue().convertToDouble());
        }        

        return mlir::Attribute();
    }    

    mlir::Attribute convertAttrIntoType(mlir::Attribute attr, mlir::Type destType, mlir::OpBuilder &builder)
    {
        mlir::Type srcType;
        if (auto typedAttr = dyn_cast<mlir::TypedAttr>(attr))
        {
            srcType = typedAttr.getType();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! attr from type: " << srcType << " to: " << destType << "\n";);      

        if (srcType == destType)
        {
            return attr;
        }

        if (isa<mlir_ts::NumberType>(destType))
        {
#ifdef NUMBER_F64
            return convertFromFloatAttrIntoType(attr, builder.getF64Type(), builder);
#else
            return convertFromFloatAttrIntoType(attr, builder.getF32Type(), builder);
#endif                
        }

        // this is Int
        if (destType.isIntOrIndex())
        {
            if (srcType.isIndex())
            {
                // index
                auto val = mlir::cast<mlir::IntegerAttr>(attr).getValue();
                APInt newVal(
                    destType.getIntOrFloatBitWidth(), 
                    val.getZExtValue());
                auto attrVal = builder.getIntegerAttr(destType, newVal);
                return attrVal;                
            }            
            else if (srcType.isIntOrIndex())
            {
                // integer
                auto val = mlir::cast<mlir::IntegerAttr>(attr).getValue();
                APInt newVal(
                    destType.getIntOrFloatBitWidth(), 
                    destType.isSignedInteger() ? val.getSExtValue() : val.getZExtValue(), 
                    destType.isSignedInteger());
                return builder.getIntegerAttr(destType, newVal);                
            }
            else if (srcType.isIntOrIndexOrFloat())
            {
                // float/double
                bool lossy;
                APSInt newVal(destType.getIntOrFloatBitWidth(), !destType.isIndex());
                mlir::cast<mlir::FloatAttr>(attr).getValue().convertToInteger(newVal, llvm::APFloatBase::rmNearestTiesToEven, &lossy);
                return builder.getIntegerAttr(destType, newVal);
            }
            else
            {
                return mlir::Attribute();
            }
        }

        // this is Float
        if (destType.isIntOrIndexOrFloat())
        {
            return convertFromFloatAttrIntoType(attr, destType, builder);
        }

        return mlir::Attribute();
    }

    // A tuple literal folded to a constant (`[1, [6, 7]]`, `{ items: [1, 2] }`) keeps each array
    // in it as a static header over constant data (#479): such a tuple has to be rebuilt with
    // heap copies before anything can change one of its arrays.
    static bool constTupleHoldsArray(mlir::Type typeIn)
    {
        auto type = stripValueType(typeIn);
        ArrayRef<mlir_ts::FieldInfo> fields;
        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            fields = constTupleType.getFields();
        }
        else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            fields = tupleType.getFields();
        }

        return llvm::any_of(fields, [](auto &field) {
            return isa<mlir_ts::ArrayType>(field.type) || constTupleHoldsArray(field.type);
        });
    }

    // a `const` of such a tuple gets storage and is widened to a tuple, as a `const` of a constant
    // array is widened to an array (processConstRef, adjustLocalVariableType)
    static bool isConstTupleHoldingArray(mlir::Type type)
    {
        return isa<mlir_ts::ConstTupleType>(type) && constTupleHoldsArray(type);
    }

    // a field that can hold no value: `never`, or `f?: never`, which is stored as an optional of the empty tuple
    bool isNeverField(mlir::Type type)
    {
        auto fieldType = stripOptionalType(type);
        if (isa<mlir_ts::NeverType>(fieldType))
        {
            return true;
        }

        auto tupleType = dyn_cast<mlir_ts::TupleType>(fieldType);
        return tupleType && tupleType.size() == 0 && isa<mlir_ts::OptionalType>(type);
    }

    mlir::Type wideStorageType(mlir::Type type)
    {
        auto actualType = type;
        if (actualType)
        {
            // we do not need to do it for UnionTypes to be able to validate which values it can have
            //actualType = mergeUnionType(actualType);
            actualType = stripLiteralType(actualType);
            actualType = removeConstType(actualType);
        }

        return actualType;
    }    

    // the type of a place made for a value (a field, an element, what a function returns) with no type written for it: a
    // character of a string is a string in TypeScript, and a place of type char held one byte of a string put there
    // later (#1547)
    mlir::Type characterAsString(mlir::Type type)
    {
        if (auto optionalType = dyn_cast_or_null<mlir_ts::OptionalType>(type); optionalType && isa<mlir_ts::CharType>(optionalType.getElementType()))
        {
            // (`let [a, b] = s`, whose elements may be missing)
            return mlir_ts::OptionalType::get(mlir_ts::StringType::get(context));
        }

        return isa_and_nonnull<mlir_ts::CharType>(type) ? mlir::Type(mlir_ts::StringType::get(context)) : type;
    }

    mlir::Type removeConstType(mlir::Type type)
    {
        auto actualType = type;
        if (actualType)
        {
            // we do not need to do it for UnionTypes to be able to validate which values it can have
            //actualType = mergeUnionType(actualType);
            actualType = convertConstArrayTypeToArrayType(actualType);
            actualType = convertConstTupleTypeToTupleType(actualType);
        }

        return actualType;
    }    

    mlir::Type mergeUnionType(mlir::Location location, mlir::Type type)
    {
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            return getUnionTypeWithMerge(location, unionType);
        }

        return type;
    }

    // `literalType` ("bar", or "bar" | "baz") is one of the members of `unionType` ("foo" | "bar" | "baz"), all of one
    // base type that the union, needing no tag, is stored as: a value of the one is a value of the other
    bool isLiteralOfUntaggedUnion(mlir::Location location, mlir::Type literalType, mlir::Type unionTypeIn)
    {
        auto unionType = dyn_cast<mlir_ts::UnionType>(unionTypeIn);
        if (!unionType)
        {
            return false;
        }

        mlir::Type baseType;
        if (isUnionTypeNeedsTag(location, unionType, baseType) || !baseType)
        {
            return false;
        }

        auto isMember = [&](mlir::Type member) {
            return isa<mlir_ts::LiteralType>(member) && stripLiteralType(member) == baseType
                   && llvm::is_contained(unionType.getTypes(), member);
        };

        if (auto literalUnion = dyn_cast<mlir_ts::UnionType>(literalType))
        {
            return llvm::all_of(literalUnion.getTypes(), isMember);
        }

        return isMember(literalType);
    }

    mlir::Type stripLiteralType(mlir::Type type)
    {
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            return literalType.getElementType();
        }

        return type;
    }

    // TODO: can be static;
    // (none of a type not known yet: a variable declared further down, #3030)
    // The T of a `T | null`, or null
    static mlir::Type memberBesideNull(mlir::Type type)
    {
        auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(type);
        if (!unionType || unionType.getTypes().size() != 2)
        {
            return mlir::Type();
        }

        auto first = unionType.getTypes()[0];
        auto second = unionType.getTypes()[1];
        return isa<mlir_ts::NullType>(second) ? first : isa<mlir_ts::NullType>(first) ? second : mlir::Type();
    }

    mlir::Type stripOptionalType(mlir::Type type)
    {
        if (auto optType = dyn_cast_or_null<mlir_ts::OptionalType>(type))
        {
            return optType.getElementType();
        }

        return type;
    }    

    mlir::Type stripRefType(mlir::Type type)
    {
        if (auto refType = dyn_cast<mlir_ts::RefType>(type))
        {
            return refType.getElementType();
        }

        return type;
    }   

    mlir::Type convertConstArrayTypeToArrayType(mlir::Type type)
    {
        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
        {
            return mlir_ts::ArrayType::get(constArrayType.getElementType());
        }

        return type;
    }

    mlir_ts::TupleType convertConstTupleTypeToTupleType(mlir_ts::ConstTupleType constTupleType)
    {
        return mlir_ts::TupleType::get(context, constTupleType.getFields());
    }

    mlir_ts::ConstTupleType convertTupleTypeToConstTupleType(mlir_ts::TupleType tupleType)
    {
        return mlir_ts::ConstTupleType::get(context, tupleType.getFields());
    }

    mlir::Type convertConstTupleTypeToTupleType(mlir::Type type)
    {
        // tuple is value and copied already
        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            return mlir_ts::TupleType::get(context, constTupleType.getFields());
        }

        return type;
    }

    mlir::Type convertTupleTypeToConstTupleType(mlir::Type type)
    {
        // tuple is value and copied already
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            return mlir_ts::ConstTupleType::get(context, tupleType.getFields());
        }

        return type;
    }

    mlir_ts::FunctionType getFunctionTypeWithThisType(mlir_ts::FunctionType funcType, mlir::Type thisType, bool replace = false)
    {
        mlir::SmallVector<mlir::Type> args;
        args.push_back(thisType);
        auto offset = replace || funcType.getNumInputs() > 0 && funcType.getInput(0) == mlir_ts::OpaqueType::get(context) ? 1 : 0;
        auto sliced = funcType.getInputs().slice(offset);
        args.append(sliced.begin(), sliced.end());
        auto newFuncType = mlir_ts::FunctionType::get(context, args, funcType.getResults(), funcType.isVarArg());
        return newFuncType;
    }

    mlir_ts::FunctionType getFunctionTypeWithOpaqueThis(mlir_ts::FunctionType funcType, bool replace = false)
    {
        return getFunctionTypeWithThisType(funcType, mlir_ts::OpaqueType::get(context), replace);
    }

    // an interface's function-typed field (`f: (v: T) => void`, a function taking the object as an opaque
    // `this`) as a class field of that type stores it: a hybrid of the function without the `this`
    mlir_ts::HybridFunctionType getInterfaceFieldFunctionAsHybrid(mlir_ts::FunctionType fieldType)
    {
        auto offset = fieldType.getNumInputs() > 0 && isa<mlir_ts::OpaqueType>(fieldType.getInput(0)) ? 1 : 0;
        auto funcType = mlir_ts::FunctionType::get(context, fieldType.getInputs().slice(offset), fieldType.getResults(),
                                                   fieldType.isVarArg());
        return mlir_ts::HybridFunctionType::get(context, funcType);
    }

    // Is `type` what a field that fills an interface's function field is stored as, a function with its captures (one that
    // gives nothing either way, `() => {}` for a `() => void`)? Then a write through the interface has a place (#2954)
    bool isInterfaceFieldFunctionPlace(mlir::Type type, mlir_ts::FunctionType fieldType)
    {
        auto held = dyn_cast_or_null<mlir_ts::HybridFunctionType>(type);
        auto wanted = getInterfaceFieldFunctionAsHybrid(fieldType);
        auto results = [](mlir_ts::HybridFunctionType funcType) {
            auto results = funcType.getResults();
            return results.size() == 1 && isa<mlir_ts::VoidType>(results.front()) ? ArrayRef<mlir::Type>() : results;
        };
        return held && held.getInputs() == wanted.getInputs() && held.isVarArg() == wanted.isVarArg() && results(held) == results(wanted);
    }

    mlir_ts::FunctionType getFunctionTypeAddingFirstArgType(mlir_ts::FunctionType funcType, mlir::Type firstArgType)
    {
        mlir::SmallVector<mlir::Type> funcArgTypes(funcType.getInputs().begin(), funcType.getInputs().end());
        funcArgTypes.insert(funcArgTypes.begin(), firstArgType);
        return mlir_ts::FunctionType::get(context, funcArgTypes, funcType.getResults(), funcType.isVarArg());
    }

    mlir_ts::FunctionType getFunctionTypeReplaceOpaqueWithThisType(mlir_ts::FunctionType funcType, mlir::Type opaqueReplacementType)
    {
        mlir::SmallVector<mlir::Type> funcArgTypes(funcType.getInputs().begin(), funcType.getInputs().end());
        for (auto &type : funcArgTypes)
        {
            if (isa<mlir_ts::OpaqueType>(type))
            {
                type = opaqueReplacementType;
                break;
            }
        }

        return mlir_ts::FunctionType::get(context, funcArgTypes, funcType.getResults(), funcType.isVarArg());
    }

    mlir_ts::BoundFunctionType getBoundFunctionTypeReplaceOpaqueWithThisType(mlir_ts::BoundFunctionType funcType,
                                                                             mlir::Type opaqueReplacementType)
    {
        mlir::SmallVector<mlir::Type> funcArgTypes(funcType.getInputs().begin(), funcType.getInputs().end());
        for (auto &type : funcArgTypes)
        {
            if (isa<mlir_ts::OpaqueType>(type))
            {
                type = opaqueReplacementType;
                break;
            }
        }

        return mlir_ts::BoundFunctionType::get(context, funcArgTypes, funcType.getResults(), funcType.isVarArg());
    }

    // TODO: review virtual calls
    bool isNoneType(mlir::Type type)
    {
        return !type || isa<mlir::NoneType>(type);
    }

    bool isEmptyTuple(mlir::Type type)
    {
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            return tupleType.getFields().size() == 0;
        }

        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            return constTupleType.getFields().size() == 0;
        }

        return false;
    }

    bool isBuiltinFunctionType(mlir::Value actualFuncRefValue) 
    {
        auto attrName = StringRef(IDENTIFIER_ATTR_NAME);
        auto virtAttrName = StringRef(BUILTIN_FUNC_ATTR_NAME);
        auto definingOp = actualFuncRefValue.getDefiningOp();
        return (isNoneType(actualFuncRefValue.getType()) || definingOp->hasAttrOfType<mlir::BoolAttr>(virtAttrName)) 
            && definingOp->hasAttrOfType<mlir::FlatSymbolRefAttr>(attrName);
    }

    // TODO: how about multi-index?
    std::pair<mlir::Type, mlir::Type> getIndexSignatureArgumentAndResultTypes(mlir::Type indexSignatureType)
    {
        if (auto funcType = dyn_cast_or_null<mlir_ts::FunctionType>(indexSignatureType))
        {
            if (funcType.getNumInputs() == 1 && funcType.getNumResults() == 1 
                && (isNumericType(funcType.getInput(0)) || isa<mlir_ts::StringType>(funcType.getInput(0))))
            {
                return {funcType.getInput(0), funcType.getResult(0)};
            }

            // in case if first parameter is Opaque
            if (funcType.getNumInputs() == 2 && funcType.getNumResults() == 1 
                && (isNumericType(funcType.getInput(1)) || isa<mlir_ts::StringType>(funcType.getInput(1))))
            {
                return {funcType.getInput(1), funcType.getResult(0)};
            }            
        }

        assert(false);

        return {mlir::Type(), mlir::Type()};
    }

    mlir::Type getIndexSignatureType(mlir::Type elementType)
    {
        if (!elementType)
        {
            return mlir::Type();
        }

        return mlir_ts::FunctionType::get(context, {mlir_ts::NumberType::get(context)}, {elementType}, false);
    }

    mlir_ts::FunctionType getIndexGetFunctionType(mlir::Type indexSignature)
    {
        auto [arg, res] = getIndexSignatureArgumentAndResultTypes(indexSignature);
        return mlir_ts::FunctionType::get(
            indexSignature.getContext(), 
            {getOpaqueType(), arg}, 
            {res}, 
            false);    
    }

    mlir_ts::FunctionType getIndexSetFunctionType(mlir::Type indexSignature)
    {
        auto [arg, res] = getIndexSignatureArgumentAndResultTypes(indexSignature);        
        return mlir_ts::FunctionType::get(
            indexSignature.getContext(), 
            {getOpaqueType(), arg, res}, 
            {}, 
            false);    
    }    

    bool isAnyFunctionType(mlir::Type funcType, bool stripRefTypeOpt = false)
    {
        funcType = stripOptionalType(funcType);    
        if (stripRefTypeOpt)
        {
            funcType = stripRefType(funcType);    
        }

        bool isFuncType = true;
        mlir::TypeSwitch<mlir::Type>(funcType)
            .Case<mlir_ts::FunctionType>([&](auto) {})
            .Case<mlir_ts::HybridFunctionType>([&](auto) {})
            .Case<mlir_ts::BoundFunctionType>([&](auto) {})
            .Case<mlir_ts::ConstructFunctionType>([&](auto) {})
            .Case<mlir_ts::ExtensionFunctionType>([&](auto) {})
            .Default([&](auto type) {
                isFuncType = false;
            });

        //LLVM_DEBUG(llvm::dbgs() << "\n!! isAnyFunctionType for " << funcType << " = " << isFuncType << "\n";);

        return isFuncType;
    }

    mlir::Type getReturnTypeFromFuncRef(mlir::Type funcType)
    {
        auto types = getReturnsFromFuncRef(funcType);
        if (types.size() > 0)
        {
            return types.front();
        }

        return mlir::Type();
    }

    bool hasReturnTypeFromFuncRef(mlir::Type funcType)
    {
        return getReturnsFromFuncRef(funcType).size() > 0;
    }

    mlir::ArrayRef<mlir::Type> getReturnsFromFuncRef(mlir::Type funcType)
    {
        mlir::ArrayRef<mlir::Type> returnTypes;

        funcType = stripOptionalType(funcType);    

        auto f = [&](auto calledFuncType) { returnTypes = calledFuncType.getResults(); };

        mlir::TypeSwitch<mlir::Type>(funcType)
            .Case<mlir_ts::FunctionType>([&](auto calledFuncType) { f(calledFuncType); })
            .Case<mlir_ts::HybridFunctionType>([&](auto calledFuncType) { f(calledFuncType); })
            .Case<mlir_ts::BoundFunctionType>([&](auto calledFuncType) { f(calledFuncType); })
            .Case<mlir_ts::ConstructFunctionType>([&](auto calledFuncType) { f(calledFuncType); })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto calledFuncType) { f(calledFuncType); })
            .Default([&](auto type) {
                // not a function-like type (e.g. ReturnType<T> used with a non-function T) -
                // fail gracefully by returning no results rather than crashing; the caller
                // (embedded-utility-type resolution) already treats an empty/null result as
                // "generic type can't be found", matching getParamsTupleTypeFromFuncRef's sibling behavior.
                LLVM_DEBUG(llvm::dbgs() << "\n!! getReturnTypeFromFuncRef is not implemented for " << type << "\n";);
            });

        return returnTypes;
    }

    mlir::Type getParamFromFuncRef(mlir::Type funcType, int index)
    {
        mlir::Type paramType;

        funcType = stripOptionalType(funcType);          

        auto f = [&](auto calledFuncType) { return (index >= (int) calledFuncType.getNumInputs()) ? mlir::Type() : calledFuncType.getInput(index); };

        mlir::TypeSwitch<mlir::Type>(funcType)
            .Case<mlir_ts::FunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir_ts::HybridFunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir_ts::BoundFunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir_ts::ConstructFunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir::NoneType>([&](auto calledFuncType) { paramType = mlir::NoneType::get(context); })
            .Default([&](auto type) {
                // not a function-like type - fail gracefully (null param type), see getReturnsFromFuncRef
                LLVM_DEBUG(llvm::dbgs() << "\n!! getParamFromFuncRef is not implemented for " << type << "\n";);
            });

        return paramType;
    }

    // TODO: rename and put in helper class
    mlir::Type getFirstParamFromFuncRef(mlir::Type funcType)
    {
        mlir::Type paramType;

        funcType = stripOptionalType(funcType);    

        auto f = [&](auto calledFuncType) { return calledFuncType.getInputs().size() > 0 ? calledFuncType.getInputs().front() : mlir::Type(); };

        mlir::TypeSwitch<mlir::Type>(funcType)
            .Case<mlir_ts::FunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir_ts::HybridFunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir_ts::BoundFunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir_ts::ConstructFunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto calledFuncType) { paramType = f(calledFuncType); })
            .Case<mlir::NoneType>([&](auto calledFuncType) { paramType = mlir::NoneType::get(context); })
            .Default([&](auto type) {
                // not a function-like type (e.g. ThisParameterType<T> used with a non-function T) -
                // fail gracefully (null param type), see getReturnsFromFuncRef
                LLVM_DEBUG(llvm::dbgs() << "\n!! getFirstParamFromFuncRef is not implemented for " << type << "\n";);
            });

        return paramType;
    }

    // TODO: rename and put in helper class
    mlir::ArrayRef<mlir::Type> getParamsFromFuncRef(mlir::Type funcType)
    {
        mlir::ArrayRef<mlir::Type> paramsType;
        if (!funcType)
        {
            return paramsType;
        }

        funcType = stripOptionalType(funcType);       

        mlir::TypeSwitch<mlir::Type>(funcType)
            .Case<mlir_ts::FunctionType>([&](auto calledFuncType) { paramsType = calledFuncType.getInputs(); })
            .Case<mlir_ts::HybridFunctionType>([&](auto calledFuncType) { paramsType = calledFuncType.getInputs(); })
            .Case<mlir_ts::BoundFunctionType>([&](auto calledFuncType) { paramsType = calledFuncType.getInputs(); })
            .Case<mlir_ts::ConstructFunctionType>([&](auto calledFuncType) { paramsType = calledFuncType.getInputs(); })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto calledFuncType) { paramsType = calledFuncType.getInputs(); })
            .Case<mlir::NoneType>([&](auto calledFuncType) {
                // (a list of one that outlives the call: of the type itself, it was of a value gone by then)
                static thread_local mlir::Type none;
                none = calledFuncType;
                paramsType = none;
            })
            .Default([&](auto type) {
                // not a function-like type - fail gracefully (empty param list), see getReturnsFromFuncRef
                LLVM_DEBUG(llvm::dbgs() << "\n!! getParamsFromFuncRef is not implemented for " << type << "\n";);
            });

        return paramsType;
    }

    mlir::Type getParamsTupleTypeFromFuncRef(mlir::Type funcType)
    {
        mlir::Type paramsType;
        if (!funcType)
        {
            return paramsType;
        }

        funcType = stripOptionalType(funcType);     

        auto f = [&](auto calledFuncType) {
            SmallVector<mlir_ts::FieldInfo> fieldInfos;
            for (auto param : calledFuncType.getInputs())
            {
                fieldInfos.push_back({mlir::Attribute(), param, false, mlir_ts::AccessLevel::Public});
            }

            return getTupleType(fieldInfos);
        };

        mlir::TypeSwitch<mlir::Type>(funcType)
            .Case<mlir_ts::FunctionType>([&](auto calledFuncType) { paramsType = f(calledFuncType); })
            .Case<mlir_ts::HybridFunctionType>([&](auto calledFuncType) { paramsType = f(calledFuncType); })
            .Case<mlir_ts::BoundFunctionType>([&](auto calledFuncType) { paramsType = f(calledFuncType); })
            .Case<mlir_ts::ConstructFunctionType>([&](auto calledFuncType) { paramsType = f(calledFuncType); })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto calledFuncType) { paramsType = f(calledFuncType); })
            .Case<mlir::NoneType>([&](auto calledFuncType) { paramsType = mlir::NoneType::get(context); })
            .Default([&](auto type) {
                LLVM_DEBUG(llvm::dbgs() << "\n!! getParamsTupleTypeFromFuncRef is not implemented for " << type
                                        << "\n";);
                // TODO: uncomment it when rewrite code "5.ToString()"
                //llvm_unreachable("not implemented");
            });

        return paramsType;
    }

    bool getVarArgFromFuncRef(mlir::Type funcType)
    {
        bool isVarArg = false;

        funcType = stripOptionalType(funcType);    

        mlir::TypeSwitch<mlir::Type>(funcType)
            .Case<mlir_ts::FunctionType>([&](auto calledFuncType) { isVarArg = calledFuncType.isVarArg(); })
            .Case<mlir_ts::HybridFunctionType>([&](auto calledFuncType) { isVarArg = calledFuncType.isVarArg(); })
            .Case<mlir_ts::BoundFunctionType>([&](auto calledFuncType) { isVarArg = calledFuncType.isVarArg(); })
            .Case<mlir_ts::ConstructFunctionType>([&](auto calledFuncType) { isVarArg = calledFuncType.isVarArg(); })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto calledFuncType) { isVarArg = calledFuncType.isVarArg(); })
            .Case<mlir::NoneType>([&](auto calledFuncType) {})
            .Default([&](auto type) {
                // not a function-like type - fail gracefully (not vararg), see getReturnsFromFuncRef
                LLVM_DEBUG(llvm::dbgs() << "\n!! getVarArgFromFuncRef is not implemented for " << type << "\n";);
            });

        LLVM_DEBUG(llvm::dbgs() << "\n!! getVarArgFromFuncRef for " << funcType << " = " << isVarArg << "\n";);

        return isVarArg;
    }

    // a C variadic function (`@varargs`), held as a function or a hybrid function
    bool getCVarArgFromFuncRef(mlir::Type funcType)
    {
        funcType = stripOptionalType(funcType);
        if (auto func = dyn_cast<mlir_ts::FunctionType>(funcType))
        {
            return func.isCVarArg();
        }

        if (auto hybridFunc = dyn_cast<mlir_ts::HybridFunctionType>(funcType))
        {
            return hybridFunc.isCVarArg();
        }

        return false;
    }

    mlir::Type getOmitThisFunctionTypeFromFuncRef(mlir::Type funcType)
    {
        mlir::Type paramsType;

        auto isOptType = isa<mlir_ts::OptionalType>(funcType);

        funcType = stripOptionalType(funcType);    

        auto f = [&](auto calledFuncType) {
            using t = decltype(calledFuncType);
            SmallVector<mlir::Type> newInputTypes;
            if (calledFuncType.getInputs().size() > 0)
            {
                newInputTypes.append(calledFuncType.getInputs().begin() + 1, calledFuncType.getInputs().end());
            }

            auto newType = t::get(context, newInputTypes, calledFuncType.getResults(), calledFuncType.isVarArg());
            return newType;
        };

        mlir::TypeSwitch<mlir::Type>(funcType)
            .Case<mlir_ts::FunctionType>([&](auto calledFuncType) { paramsType = f(calledFuncType); })
            .Case<mlir_ts::HybridFunctionType>([&](auto calledFuncType) { paramsType = f(calledFuncType); })
            .Case<mlir_ts::BoundFunctionType>([&](auto calledFuncType) { paramsType = f(calledFuncType); })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto calledFuncType) { paramsType = f(calledFuncType); })
            .Case<mlir::NoneType>([&](auto calledFuncType) { paramsType = mlir::NoneType::get(context); })
            .Default([&](auto type) {
                // not a function-like type (e.g. OmitThisParameter<T> used with a non-function T) -
                // fail gracefully (null result), see getReturnsFromFuncRef
                LLVM_DEBUG(llvm::dbgs() << "\n!! getOmitThisFunctionTypeFromFuncRef is not implemented for " << type << "\n";);
            });

        return isOptType ? mlir_ts::OptionalType::get(paramsType) : paramsType;
    }

    MatchResult TestFunctionTypesMatch(
        mlir::ArrayRef<mlir::Type> inInputs, 
        mlir::ArrayRef<mlir::Type> resInputs, 
        mlir::ArrayRef<mlir::Type> inResults, 
        mlir::ArrayRef<mlir::Type> resResults, 
        bool inVarArgs, 
        bool resVarArgs, 
        unsigned startParam = 0)
    {
        // TODO: make 1 common function
        if (inInputs.size() != resInputs.size())
        {
            return {MatchResultType::NotMatchArgCount, 0};
        }

        for (unsigned i = startParam, e = inInputs.size(); i != e; ++i)
        {
            if (inInputs[i] != resInputs[i])
            {
                /*
                if (i == 0 && (isa<mlir_ts::OpaqueType>(inFuncType.getInput(i)) || isa<mlir_ts::OpaqueType>(resFuncType.getInput(i))))
                {
                    // allow not to match opaque time at first position
                    continue;
                }
                */

                return {MatchResultType::NotMatchArg, i};
            }
        }

        auto inRetCount = inResults.size();
        auto resRetCount = resResults.size();

        auto noneType = mlir::NoneType::get(context);
        auto voidType = mlir_ts::VoidType::get(context);

        for (auto retType : inResults)
        {
            auto isVoid = !retType || retType == noneType || retType == voidType;
            if (isVoid)
            {
                inRetCount--;
            }
        }

        for (auto retType : resResults)
        {
            auto isVoid = !retType || retType == noneType || retType == voidType;
            if (isVoid)
            {
                resRetCount--;
            }
        }

        if (inRetCount != resRetCount)
        {
            return {MatchResultType::NotMatchResultCount, 0};
        }

        for (unsigned i = 0, e = inRetCount; i != e; ++i)
        {
            auto inRetType = inResults[i];
            auto resRetType = resResults[i];

            auto isInVoid = !inRetType || inRetType == noneType || inRetType == voidType;
            auto isResVoid = !resRetType || resRetType == noneType || resRetType == voidType;
            if (!isInVoid && !isResVoid && inRetType != resRetType)
            {
                return {MatchResultType::NotMatchResult, i};
            }
        }

        return {MatchResultType::Match, 0};        
    }    

    MatchResult TestFunctionTypesMatch(mlir_ts::FunctionType inFuncType, mlir_ts::FunctionType resFuncType, unsigned startParam = 0)
    {
        return TestFunctionTypesMatch(
            inFuncType.getInputs(), 
            resFuncType.getInputs(), 
            inFuncType.getResults(), 
            resFuncType.getResults(), 
            inFuncType.isVarArg(),
            resFuncType.isVarArg(),
            startParam);
    }

    mlir_ts::FunctionType GetFunctionType(mlir_ts::HybridFunctionType hybridFuncType) {
        return mlir_ts::FunctionType::get(hybridFuncType.getContext(), hybridFuncType.getInputs(), hybridFuncType.getResults(), hybridFuncType.isVarArg());
    }

    mlir_ts::FunctionType GetFunctionType(mlir_ts::BoundFunctionType boundFuncType) {
        return mlir_ts::FunctionType::get(boundFuncType.getContext(), boundFuncType.getInputs(), boundFuncType.getResults(), boundFuncType.isVarArg());
    }

    mlir_ts::FunctionType GetFunctionType(mlir_ts::ExtensionFunctionType extFuncType) {
        return mlir_ts::FunctionType::get(extFuncType.getContext(), extFuncType.getInputs(), extFuncType.getResults(), extFuncType.isVarArg());
    }

    mlir_ts::FunctionType GetFunctionType(mlir::Type inFuncType) {
        inFuncType = stripOptionalType(inFuncType);    
        
        mlir_ts::FunctionType funcType;
        mlir::TypeSwitch<mlir::Type>(inFuncType)
            .Case<mlir_ts::FunctionType>([&](auto functionType) { funcType = functionType; })
            .Case<mlir_ts::HybridFunctionType>([&](auto hybridFunctionType) { funcType = GetFunctionType(hybridFunctionType); })
            .Case<mlir_ts::BoundFunctionType>([&](auto boundFunctionType) { funcType = GetFunctionType(boundFunctionType); })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto extensionFunctionType) { funcType = GetFunctionType(extensionFunctionType); })
            .Default([&](auto type) { funcType = mlir::cast<mlir_ts::FunctionType>(inFuncType); });
            
        return funcType;
    }

    bool CanCastFunctionTypeToFunctionType(mlir::Type inFuncType, mlir::Type resFuncType) {
        inFuncType = stripOptionalType(inFuncType);    
        resFuncType = stripOptionalType(resFuncType);    

        bool result = false;
        mlir::TypeSwitch<mlir::Type>(inFuncType)
            .Case<mlir_ts::FunctionType>([&](auto functionType) { result = CanCastFunctionTypeToFunctionType(functionType, resFuncType); })
            .Case<mlir_ts::HybridFunctionType>([&](auto hybridFunctionType) { result = CanCastFunctionTypeToFunctionType(hybridFunctionType, resFuncType); })
            .Case<mlir_ts::BoundFunctionType>([&](auto boundFunctionType) { result = CanCastFunctionTypeToFunctionType(boundFunctionType, resFuncType); })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto extensionFunctionType) { result = CanCastFunctionTypeToFunctionType(extensionFunctionType, resFuncType); });
            
        return result;
    }    

    bool CanCastFunctionTypeToFunctionType(mlir_ts::FunctionType inFuncType, mlir::Type resFuncType) {
        bool result = false;
        mlir::TypeSwitch<mlir::Type>(resFuncType)
            .Case<mlir_ts::FunctionType>([&](auto functionType) { result = true; })
            .Case<mlir_ts::HybridFunctionType>([&](auto hybridFunctionType) { result = true; })
            .Case<mlir_ts::BoundFunctionType>([&](auto boundFunctionType) { result = false; })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto extensionFunctionType) { result = false; });
            
        return result;
    }    

    bool CanCastFunctionTypeToFunctionType(mlir_ts::HybridFunctionType inFuncType, mlir::Type resFuncType) {
        bool result = false;
        mlir::TypeSwitch<mlir::Type>(resFuncType)
            .Case<mlir_ts::FunctionType>([&](auto functionType) { result = true; /*TODO: extra checking at runtime should be performed */ })
            .Case<mlir_ts::HybridFunctionType>([&](auto hybridFunctionType) { result = true; })
            .Case<mlir_ts::BoundFunctionType>([&](auto boundFunctionType) { result = true; /*TODO: extra checking at runtime should be performed */ }) 
            .Case<mlir_ts::ExtensionFunctionType>([&](auto extensionFunctionType) { result = true; /*TODO: extra checking at runtime should be performed */ });
            
        return result;
    }      

    bool CanCastFunctionTypeToFunctionType(mlir_ts::BoundFunctionType inFuncType, mlir::Type resFuncType) {
        bool result = false;
        mlir::TypeSwitch<mlir::Type>(resFuncType)
            .Case<mlir_ts::FunctionType>([&](auto functionType) { 
                result = true; // yes, it is allowable. to be able to create objects with functionsi
            })
            .Case<mlir_ts::HybridFunctionType>([&](auto hybridFunctionType) { result = true; })
            .Case<mlir_ts::BoundFunctionType>([&](auto boundFunctionType) { result = true; }) 
            .Case<mlir_ts::ExtensionFunctionType>([&](auto extensionFunctionType) { result = true; });
            
        return result;
    }     

    bool CanCastFunctionTypeToFunctionType(mlir_ts::ExtensionFunctionType inFuncType, mlir::Type resFuncType) {
        bool result = false;
        mlir::TypeSwitch<mlir::Type>(resFuncType)
            .Case<mlir_ts::FunctionType>([&](auto functionType) { result = false; })
            .Case<mlir_ts::HybridFunctionType>([&](auto hybridFunctionType) { result = true; })
            .Case<mlir_ts::BoundFunctionType>([&](auto boundFunctionType) { result = true; }) 
            .Case<mlir_ts::ExtensionFunctionType>([&](auto extensionFunctionType) { result = true; });
            
        return result;
    }          

    bool ShouldThisParamBeIgnored(mlir::Type inFuncType, mlir::Type resFuncType) {
        if (inFuncType == resFuncType) return false;
        return isa<mlir_ts::BoundFunctionType>(inFuncType) || isa<mlir_ts::ExtensionFunctionType>(inFuncType);
    }

    // An object's field holding a function an interface slot can't call with the object as its `this`:
    // a bound function (a capturing closure, its `this` is the captures), a hybrid one (a type-literal
    // annotated field) or a plain function without a `this` parameter (`{ add: plusOne }`). Only an
    // object-literal method (`fn() {...}`, `fn: () => ...` written in the literal) takes the object.
    static bool isObjectFieldFunctionWithoutThis(mlir::Type fieldType)
    {
        if (isa<mlir_ts::BoundFunctionType>(fieldType) || isa<mlir_ts::HybridFunctionType>(fieldType))
        {
            return true;
        }

        if (auto funcType = dyn_cast<mlir_ts::FunctionType>(fieldType))
        {
            return funcType.getNumInputs() == 0
                || !isThisParamType(funcType.getInput(0));
        }

        return false;
    }

    // A function field without `this` (isObjectFieldFunctionWithoutThis) whose result is an integer where the
    // interface's member returns a number (`{ produce: () => 45 }`, a `() => s32`, for `produce: () => number`): the
    // slot's thunk calls it and converts the result (generateSynthMethodToCallField), as it calls a closure field. The
    // parameters have to match (TSLANG 208)
    bool isResultWideningFieldFunction(mlir::Location location, mlir::Type fieldType, mlir::Type memberType)
    {
        if (!isObjectFieldFunctionWithoutThis(fieldType) || isa<mlir_ts::BoundFunctionType>(fieldType))
        {
            return false;
        }

        auto srcType = GetFunctionType(fieldType);
        auto destType = dyn_cast<mlir_ts::FunctionType>(memberType);
        if (!srcType || !destType || srcType.getNumResults() != 1 || destType.getNumResults() != 1
            || !isa<mlir::IntegerType>(srcType.getResult(0)) || !isa<mlir_ts::NumberType>(destType.getResult(0)))
        {
            return false;
        }

        // the field as if it returned the member's number: then it has to match
        mlir::Type aligned = isa<mlir_ts::HybridFunctionType>(fieldType)
            ? mlir::Type(mlir_ts::HybridFunctionType::get(context, srcType.getInputs(), destType.getResults(), srcType.isVarArg()))
            : mlir::Type(mlir_ts::FunctionType::get(context, srcType.getInputs(), destType.getResults(), srcType.isVarArg()));
        return TestFunctionTypesMatchWithObjectMethods(location, aligned, memberType).result == MatchResultType::Match;
    }

    // the type a literal, or a union of literals of one type (`1 | 2`), is held as; any other type is its own
    static mlir::Type literalsBaseType(mlir::Type type)
    {
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            return literalType.getElementType();
        }

        auto unionType = dyn_cast<mlir_ts::UnionType>(type);
        if (!unionType || unionType.getTypes().empty())
        {
            return type;
        }

        mlir::Type baseType;
        for (auto memberType : unionType.getTypes())
        {
            auto literalType = dyn_cast<mlir_ts::LiteralType>(memberType);
            if (!literalType || (baseType && literalType.getElementType() != baseType))
            {
                return type;
            }

            baseType = literalType.getElementType();
        }

        return baseType;
    }

    // whether the parameter `srcInput` takes every value of `valueType` and more: `any` and `unknown` anything, a union its
    // members (`(a: string | null) => ...` given as `(s: string) => void`), and a string or a number its literals
    static bool takesWiderType(mlir::Type srcInput, mlir::Type valueType)
    {
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(srcInput))
        {
            return true;
        }

        if (literalsBaseType(valueType) == srcInput)
        {
            return true;
        }

        // the optional of a wider type (`(x: number | string | undefined) => ...` given the `s32 | string | undefined`
        // elements of `[1, "a", undefined]`, #2053): what the optionals hold
        if (auto srcOptional = dyn_cast<mlir_ts::OptionalType>(srcInput))
        {
            auto valueOptional = dyn_cast<mlir_ts::OptionalType>(valueType);
            auto valueElement = valueOptional ? valueOptional.getElementType() : valueType;
            if (valueElement != valueType || !isa<mlir_ts::UndefinedType>(valueType))
            {
                return srcOptional.getElementType() == valueElement || takesWiderType(srcOptional.getElementType(), valueElement);
            }
        }

        // an interface, an object of a class (`(b: I) => ...` given as `(s: P) => void`, #1527): the cast of the argument
        // says whether the class has the interface's members
        if (isa<mlir_ts::InterfaceType>(srcInput) && isa<mlir_ts::ClassType>(valueType))
        {
            return true;
        }

        // ...and a class, one of several classes (`(a: Animal) => ...` given as `(x: Dog | Cat) => void`, #2956): the cast says
        // whether each derives from it
        if (auto givenUnion = dyn_cast<mlir_ts::UnionType>(valueType); givenUnion && isa<mlir_ts::ClassType>(srcInput))
        {
            return llvm::all_of(givenUnion.getTypes(), llvm::IsaPred<mlir_ts::ClassType>);
        }

        // an object type, one with more fields (`(o: { a: number }) => ...` given as `(s: { a: number, b: string }) =>
        // void`): the same object, or a copy of the fields it names with the "Cloned object" warning, as any object given
        // for another layout is
        auto srcObject = dyn_cast<mlir_ts::ObjectType>(srcInput);
        auto valueObject = dyn_cast<mlir_ts::ObjectType>(valueType);
        if (srcObject && valueObject)
        {
            auto srcTuple = dyn_cast<mlir_ts::TupleType>(srcObject.getStorageType());
            auto valueTuple = dyn_cast<mlir_ts::TupleType>(valueObject.getStorageType());
            return srcTuple && valueTuple && srcTuple.size() > 0
                   && llvm::all_of(srcTuple.getFields(), [&](mlir_ts::FieldInfo field) {
                          auto index = field.id ? valueTuple.getIndex(field.id) : -1;
                          return index >= 0 && valueTuple.getFieldInfo(index).type == field.type;
                      });
        }

        auto unionType = dyn_cast<mlir_ts::UnionType>(srcInput);
        if (!unionType)
        {
            return false;
        }

        // (a function as it is written, `() => {}`, or as an element of an array of it, and the function type `() => void`,
        // which holds a closure too)
        auto sameFunction = [](mlir::Type type, mlir::Type member) {
            auto hybridType = dyn_cast<mlir_ts::HybridFunctionType>(type);
            auto funcType = hybridType
                ? mlir_ts::FunctionType::get(type.getContext(), hybridType.getInputs(), hybridType.getResults(), hybridType.isVarArg())
                : dyn_cast<mlir_ts::FunctionType>(type);
            auto memberType = dyn_cast<mlir_ts::HybridFunctionType>(member);
            if (!funcType || !memberType || funcType.isVarArg() || memberType.isVarArg()
                || funcType.getInputs() != memberType.getInputs())
            {
                return false;
            }

            auto isVoid = [](mlir::ArrayRef<mlir::Type> results) { return results.empty() || isa<mlir_ts::VoidType>(results.front()); };
            return funcType.getResults() == memberType.getResults()
                   || (isVoid(funcType.getResults()) && isVoid(memberType.getResults()));
        };
        auto hasMember = [&](mlir::Type type) {
            return llvm::is_contained(unionType.getTypes(), type)
                   || llvm::any_of(unionType.getTypes(), [&](mlir::Type member) { return sameFunction(type, member); })
                   || llvm::is_contained(unionType.getTypes(), literalsBaseType(type))
                   || (isa<mlir::IntegerType>(type) && llvm::any_of(unionType.getTypes(), [](mlir::Type member) {
                          return isa<mlir_ts::NumberType>(member);
                      }))
                   // (and any object where it takes an `object` - `[1, {}].map(d)` of `d(v: number | object)`, #2325)
                   || (isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ClassType>(type)
                       && llvm::any_of(unionType.getTypes(), [](mlir::Type member) {
                              auto objectMember = dyn_cast<mlir_ts::ObjectType>(member);
                              return objectMember && isa<mlir_ts::AnyType>(objectMember.getStorageType());
                          }))
                   // (and an array of integers where it takes an array of numbers - `[null, "a", 3, [1, 2]].map(d)` of
                   // `d(x: string | number | null | number[])`: the cast copies it, #1971)
                   || (isa<mlir_ts::ArrayType>(type) && isa<mlir::IntegerType>(cast<mlir_ts::ArrayType>(type).getElementType())
                       && llvm::any_of(unionType.getTypes(), [](mlir::Type member) {
                              auto arrayMember = dyn_cast<mlir_ts::ArrayType>(member);
                              return arrayMember && isa<mlir_ts::NumberType>(arrayMember.getElementType());
                          }));
        };
        auto valueUnion = dyn_cast<mlir_ts::UnionType>(valueType);
        return hasMember(valueType) || (valueUnion && llvm::all_of(valueUnion.getTypes(), hasMember));
    }

    // whether each value of the result `given` is one of the result `wanted`: the same, a member of its union, an integer
    // where it has a number
    bool isOneOfResults(mlir::Type given, mlir::Type wanted)
    {
        given = stripLiteralType(given);
        if (auto givenUnion = dyn_cast<mlir_ts::UnionType>(given))
        {
            return llvm::all_of(givenUnion.getTypes(), [&](mlir::Type member) { return isOneOfResults(member, wanted); });
        }

        if (auto wantedOptional = dyn_cast<mlir_ts::OptionalType>(wanted))
        {
            auto givenOptional = dyn_cast<mlir_ts::OptionalType>(given);
            return isa<mlir_ts::UndefinedType>(given)
                || isOneOfResults(givenOptional ? givenOptional.getElementType() : given, wantedOptional.getElementType());
        }

        auto wantedUnion = dyn_cast<mlir_ts::UnionType>(wanted);
        return llvm::any_of(wantedUnion ? wantedUnion.getTypes() : llvm::ArrayRef<mlir::Type>(wanted), [&](mlir::Type member) {
            member = stripLiteralType(member);
            return member == given || (isa<mlir_ts::NumberType>(member) && isa<mlir::IntegerType, mlir::IndexType>(given));
        });
    }

    // An object-literal method (`this` first) an interface's function member can call through a thunk that gives
    // it as many arguments as it takes: it takes fewer parameters than the member (`next()` for `next(value?)`,
    // the rest ignored, as JavaScript does), or more, each of them optional (`next(value?)` for `next()`). The
    // parameters both have, and the results, match. A generator's `next` is given as an iterator's this way. So is one
    // whose parameter takes a wider type than the member's (`{ w: (a: any) => ... }` for `w: (s: string) => void`, #1526):
    // the thunk's call converts the argument.
    bool isArityAdaptableObjectMethod(mlir::Location location, mlir::Type methodType, mlir::Type memberType)
    {
        auto srcType = dyn_cast<mlir_ts::FunctionType>(methodType);
        auto destType = dyn_cast<mlir_ts::FunctionType>(memberType);
        if (!srcType || !destType || srcType == destType || isObjectFieldFunctionWithoutThis(srcType)
            || destType.getNumInputs() == 0 || (srcType.isVarArg() && destType.isVarArg()))
        {
            return false;
        }

        // ...and one without, for a member with a rest parameter (`on(a: any)` for `on(...r: any[])`, #1532): as if the member
        // gave an element of it for each parameter past its fixed ones
        if (destType.isVarArg())
        {
            auto restType = dyn_cast<mlir_ts::ArrayType>(destType.getInputs().back());
            if (!restType)
            {
                return false;
            }

            SmallVector<mlir::Type> expanded(destType.getInputs().drop_back());
            while (expanded.size() < srcType.getNumInputs())
            {
                expanded.push_back(restType.getElementType());
            }

            auto expandedType = mlir_ts::FunctionType::get(context, expanded, destType.getResults(), false);
            return TestFunctionTypesMatchWithObjectMethods(location, srcType, expandedType).result == MatchResultType::Match
                || isArityAdaptableObjectMethod(location, srcType, expandedType);
        }

        // one with a rest parameter (`on(...r: any[])` for `on(a: string, b: number)`): as if it took an element of it for
        // each argument past its fixed ones. Even `on(a: any[])` is not the same: its array is the rest array's element
        // (#1531). The thunk's call makes the rest array.
        if (srcType.isVarArg())
        {
            auto restType = dyn_cast<mlir_ts::ArrayType>(srcType.getInputs().back());
            if (!restType)
            {
                return false;
            }

            SmallVector<mlir::Type> expanded(srcType.getInputs().drop_back());
            while (expanded.size() < destType.getNumInputs())
            {
                expanded.push_back(restType.getElementType());
            }

            auto expandedType = mlir_ts::FunctionType::get(context, expanded, srcType.getResults(), false);
            return TestFunctionTypesMatchWithObjectMethods(location, expandedType, destType).result == MatchResultType::Match
                || isArityAdaptableObjectMethod(location, expandedType, destType);
        }

        // (after `this`)
        auto common = std::min(srcType.getNumInputs(), destType.getNumInputs());
        SmallVector<mlir::Type> inputs(srcType.getInputs().take_front(common));
        auto takesWider = false;
        for (auto index = 1u; index < common; index++)
        {
            if (inputs[index] != destType.getInput(index) && takesWiderType(inputs[index], destType.getInput(index)))
            {
                inputs[index] = destType.getInput(index);
                takesWider = true;
            }
        }

        // ...and one whose result is a tuple of the member's fields with integers where the member has numbers - a
        // generator's `next` of `yield i++` (`{ value: s32, done }`) for an Iterator<number>'s (#2058): the thunk returns
        // it as the member's, converted
        auto widensResult = false;
        if (srcType.getNumResults() == 1 && destType.getNumResults() == 1 && srcType.getResult(0) != destType.getResult(0))
        {
            auto fromTuple = dyn_cast<mlir_ts::TupleType>(srcType.getResult(0));
            auto toTuple = dyn_cast<mlir_ts::TupleType>(destType.getResult(0));
            widensResult = fromTuple && toTuple && fromTuple.size() == toTuple.size()
                && llvm::all_of(llvm::zip(fromTuple.getFields(), toTuple.getFields()), [](auto pair) {
                       auto &[fromField, toField] = pair;
                       return fromField.id == toField.id
                              && (fromField.type == toField.type
                                  || (isa<mlir::IntegerType, mlir::IndexType>(fromField.type) && isa<mlir_ts::NumberType>(toField.type)));
                   });
            // (and one of the member's results: `run() { return 2; }` for `run: () => number`, `"s"` for `number | string`, #2705)
            widensResult = widensResult || isOneOfResults(srcType.getResult(0), destType.getResult(0));
        }

        if (srcType.getNumInputs() == destType.getNumInputs() && !takesWider && !widensResult)
        {
            return false;
        }

        for (auto extra : srcType.getInputs().drop_front(common))
        {
            auto unionType = dyn_cast<mlir_ts::UnionType>(extra);
            if (!isa<mlir_ts::OptionalType, mlir_ts::UndefinedType, mlir_ts::AnyType, mlir_ts::UnknownType>(extra)
                && !(unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type t) { return isa<mlir_ts::UndefinedType>(t); })))
            {
                return false;
            }
        }

        // the method as if it took the member's parameters past the common ones: then it has to match
        inputs.append(destType.getInputs().begin() + common, destType.getInputs().end());
        auto aligned = mlir_ts::FunctionType::get(context, inputs, widensResult ? destType.getResults() : srcType.getResults(), false);
        return TestFunctionTypesMatchWithObjectMethods(location, aligned, destType).result == MatchResultType::Match;
    }

    MatchResult TestFunctionTypesMatchWithObjectMethods(mlir::Location location, mlir::Type inFuncType, mlir::Type resFuncType, unsigned startParamIn = 0,
                                                        unsigned startParamRes = 0)
    {
        return TestFunctionTypesMatchWithObjectMethods(
            location,
            GetFunctionType(inFuncType), 
            GetFunctionType(resFuncType), 
            startParamIn + ShouldThisParamBeIgnored(inFuncType, resFuncType) ? 1 : 0, 
            startParamRes + ShouldThisParamBeIgnored(resFuncType, inFuncType) ? 1 : 0);
    }

    // `T | undefined`: undefined is one of its values
    bool takesUndefined(mlir::Type type)
    {
        auto unionType = dyn_cast<mlir_ts::UnionType>(type);
        return isa<mlir_ts::OptionalType, mlir_ts::UndefinedType>(type)
            || (unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::UndefinedType>(member); }));
    }

    bool isBoolType(mlir::Type type) {
        if (isa<mlir_ts::BooleanType>(type) || isa<mlir_ts::TypePredicateType>(type)) return true;
        return isa<mlir::IntegerType>(type) && type.getIntOrFloatBitWidth() == 1;
    }

    bool isAnyOrUnknownOrObjectType(mlir::Type type) {
        return isa<mlir_ts::AnyType>(type) || isa<mlir_ts::UnknownType>(type) || isa<mlir_ts::ObjectType>(type);
    }

    // TODO: add types such as opt, reference, array as they may have nested types Is which is not equal
    // TODO: add travel logic and match only simple types
    bool canMatch(mlir::Location location, mlir::Type left, mlir::Type right) {
        if (left == right) return true;

        // a type not known yet, or never: `(x) => a` beside a name nobody declared is reported as that name
        if (!left || !right) return false;

        left = stripLiteralType(left);
        right = stripLiteralType(right);

        if (left == right) return true;

        if (isBoolType(left) && isBoolType(right)) return true;

        // two of the program's object types (`object<tuple>`, object-literal references) match by their fields, as the
        // tuples they were: `(o: { a: number }) => number` is not a `(o: { b: string }) => number`. Any other object -
        // `object`, a literal's own - matches as `any` does
        {
            auto leftObject = dyn_cast<mlir_ts::ObjectType>(left);
            auto rightObject = dyn_cast<mlir_ts::ObjectType>(right);
            auto leftTuple = leftObject ? dyn_cast<mlir_ts::TupleType>(leftObject.getStorageType()) : mlir_ts::TupleType();
            auto rightTuple = rightObject ? dyn_cast<mlir_ts::TupleType>(rightObject.getStorageType()) : mlir_ts::TupleType();
            if (leftTuple && rightTuple)
            {
                if (leftTuple.size() != rightTuple.size())
                {
                    return false;
                }

                for (auto index = 0u; index < leftTuple.size(); index++)
                {
                    auto leftField = leftTuple.getFieldInfo(index);
                    auto rightField = rightTuple.getFieldInfo(index);
                    if (leftField.id != rightField.id || !canMatch(location, leftField.type, rightField.type))
                    {
                        return false;
                    }
                }

                return true;
            }

            // ...and one of them is not an `any`: the address of its fields, where an `any` is a box with a type in front.
            // Taken for a match, `(p: { n: string }) => void` given as `(p: any) => void` read the box as the object
            // (#2741). An adapter converts it
            if ((leftTuple && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(right))
                || (rightTuple && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(left)))
            {
                return false;
            }
        }

        if (isAnyOrUnknownOrObjectType(left) && isAnyOrUnknownOrObjectType(right)) return true;

        // opts
        auto leftOpt = dyn_cast<mlir_ts::OptionalType>(left);
        auto rightOpt = dyn_cast<mlir_ts::OptionalType>(right);
        if (leftOpt && rightOpt)
        {
            return canMatch(location, leftOpt.getElementType(), rightOpt.getElementType());
        }

        // array 
        auto leftArray = dyn_cast<mlir_ts::ArrayType>(left);
        auto rightArray = dyn_cast<mlir_ts::ArrayType>(right);
        if (leftArray && rightArray)
        {
            return canMatch(location, leftArray.getElementType(), rightArray.getElementType());
        }

        // funcs
        if (isAnyFunctionType(left) && isAnyFunctionType(right)) {        
            return TestFunctionTypesMatchWithObjectMethods(location, left, right).result == MatchResultType::Match;
        }

        auto leftClass = dyn_cast<mlir_ts::ClassType>(left);
        auto rightClass = dyn_cast<mlir_ts::ClassType>(right);
        if (leftClass && rightClass)
        {
            llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> typeParamsWithArgs;
            return extendsType(location, rightClass, leftClass, typeParamsWithArgs) == ExtendsResult::True;
        }

        auto leftInteface = dyn_cast<mlir_ts::InterfaceType>(left);
        auto rightInteface = dyn_cast<mlir_ts::InterfaceType>(right);
        if (leftInteface && rightInteface)
        {
            llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> typeParamsWithArgs;
            return extendsType(location, leftInteface, rightInteface, typeParamsWithArgs) == ExtendsResult::True;
        }        

        return false;
    }

    bool isRefTuple(mlir::Type type)
    {
        if (auto refType = dyn_cast_or_null<mlir_ts::RefType>(type))
        {
            return isa<mlir_ts::TupleType>(refType.getElementType()) || isa<mlir_ts::ConstTupleType>(refType.getElementType());
        }

        return false;
    }

    MatchResult TestFunctionTypesMatchWithObjectMethods(mlir::Location location, mlir_ts::FunctionType inFuncType, mlir_ts::FunctionType resFuncType,
                                                        unsigned startParamIn = 0, unsigned startParamRes = 0, bool asGiven = false)
    {
        // The parameters as they are first: a leading `Opaque` may be a real one, not a receiver -
        // `(a: Opaque, b: Opaque) => s32`, a C comparator, given a closure over a variable
        if (!asGiven)
        {
            auto plain = TestFunctionTypesMatchWithObjectMethods(location, inFuncType, resFuncType, startParamIn, startParamRes, true);
            if (plain.result == MatchResultType::Match)
            {
                return plain;
            }
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!!"
                                << "@ TestFunctionTypesMatchWithObjectMethods:" << inFuncType << " -> " << resFuncType << "\n";);

        // A function of a closure takes its captures first, a reference to their tuple (`ref<tuple<...>>`): no parameter
        // a caller gives, so it is skipped as a receiver is below (generic_arrow_any: an arrow given where a function of
        // `any` is expected, asserted in a debug compiler and compared the captures with the first parameter)
        // (the same captures on both sides are compared as they are, as any parameters)
        auto inCaptures = startParamIn == 0 && inFuncType.getNumInputs() > 0 && isRefTuple(inFuncType.getInput(0));
        auto resCaptures = startParamRes == 0 && resFuncType.getNumInputs() > 0 && isRefTuple(resFuncType.getInput(0));
        if (inCaptures && !resCaptures)
        {
            startParamIn = 1;
        }

        // 1 we need to skip opaque and objects
        // TODO: we need to refactor func types the way that we can understand if this is func with "captured var", bound to object etc
        if (!asGiven && startParamIn <= 0 && inFuncType.getNumInputs() > 0 &&
            isThisParamType(inFuncType.getInput(0)))
        {
            startParamIn = 1;
        }

        if (!asGiven && startParamIn <= 1 && inFuncType.getNumInputs() > 1 &&
            isThisParamType(inFuncType.getInput(1)))
        {
            startParamIn = 2;
        }

        if (!asGiven && startParamRes <= 0 && resFuncType.getNumInputs() > 0 &&
            isThisParamType(resFuncType.getInput(0)))
        {
            startParamRes = 1;
        }

        if (!asGiven && startParamRes <= 1 && resFuncType.getNumInputs() > 1 &&
            isThisParamType(resFuncType.getInput(1)))
        {
            startParamRes = 2;
        }

        if (inFuncType.getInputs().size() - startParamIn != resFuncType.getInputs().size() - startParamRes)
        {
            return {MatchResultType::NotMatchArgCount, 0};
        }

        for (unsigned i = 0, e = inFuncType.getInputs().size() - startParamIn; i != e; ++i)
        {
            if (!canMatch(location, inFuncType.getInput(i + startParamIn), resFuncType.getInput(i + startParamRes)))
            {
                // allow certan unmatches such as object & unknown
                return {MatchResultType::NotMatchArg, i};
            }
        }

        auto inRetCount = inFuncType.getResults().size();
        auto resRetCount = resFuncType.getResults().size();

        auto noneType = mlir::NoneType::get(context);
        auto voidType = mlir_ts::VoidType::get(context);

        for (auto retType : inFuncType.getResults())
        {
            auto isVoid = !retType || retType == noneType || retType == voidType;
            if (isVoid)
            {
                inRetCount--;
            }
        }

        for (auto retType : resFuncType.getResults())
        {
            auto isVoid = !retType || retType == noneType || retType == voidType;
            if (isVoid)
            {
                resRetCount--;
            }
        }

        if (inRetCount != resRetCount)
        {
            return {MatchResultType::NotMatchResultCount, 0};
        }

        for (unsigned i = 0, e = inRetCount; i != e; ++i)
        {
            auto inRetType = inFuncType.getResult(i);
            auto resRetType = resFuncType.getResult(i);

            auto isInVoid = !inRetType || inRetType == noneType || inRetType == voidType;
            auto isResVoid = !resRetType || resRetType == noneType || resRetType == voidType;
            if (!isInVoid && !isResVoid && !canMatch(location, inRetType, resRetType))
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! return types do not match [" << inRetType << "] and [" << resRetType << "]\n";);

                return {MatchResultType::NotMatchResult, i};
            }
        }

        return {MatchResultType::Match, 0};
    }

    // it has different code to MLIRCodeLogic - GetReferenceOfLoadOp
    mlir::Value GetReferenceOfLoadOp(mlir::Value value)
    {
        if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(value.getDefiningOp()))
        {
            // this LoadOp will be removed later as unused
            auto refValue = loadOp.getReference();
            return refValue;
        }

        return mlir::Value();
    }
    
    // `["ok", number]` and `["err", string]`: an element of one is another literal than the other's, so neither is the other, nor
    // are they one tuple of `"ok" | "err"` and `number | string` (#2974). Where nothing else tells them apart (`["a", n]` and
    // `["b", n]`) they are one: a union of the two could not be told apart when the program runs
    bool otherLiterals(ArrayRef<mlir_ts::FieldInfo> left, ArrayRef<mlir_ts::FieldInfo> right)
    {
        auto isNumeric = [](mlir::Type type) { return isa<mlir::IntegerType, mlir::IndexType, mlir_ts::NumberType>(type); };
        auto otherLiteral = false;
        auto otherType = false;
        for (auto [leftField, rightField] : llvm::zip(left, right))
        {
            auto leftLiteral = dyn_cast<mlir_ts::LiteralType>(leftField.type);
            auto rightLiteral = dyn_cast<mlir_ts::LiteralType>(rightField.type);
            otherLiteral |= leftLiteral && rightLiteral && !leftField.id && !rightField.id && leftLiteral.getValue() != rightLiteral.getValue();
            auto leftWide = wideStorageType(leftField.type);
            auto rightWide = wideStorageType(rightField.type);
            otherType |= leftWide != rightWide && !(isNumeric(leftWide) && isNumeric(rightWide));
        }

        return otherLiteral && otherType;
    }

    // the type a function returns where it says none: wide, but for the literals of a tuple's elements (`["ok", n] as const`), by
    // which the members of a union of them are told apart
    mlir::Type wideReturnType(mlir::Type type)
    {
        auto hasTag = [](mlir::Type member) {
            auto tupleType = dyn_cast<mlir_ts::TupleType>(member);
            return tupleType && llvm::any_of(tupleType.getFields(), [](auto &field) { return !field.id && isa<mlir_ts::LiteralType>(field.type); });
        };
        auto unionType = dyn_cast<mlir_ts::UnionType>(type);
        return hasTag(type) || (unionType && llvm::all_of(unionType.getTypes(), hasTag)) ? type : wideStorageType(type);
    }

    template <typename T1, typename T2> bool canCastFromToLogic(T1 type, T2 matchType)
    {
        if (type.getFields().size() != matchType.getFields().size())
        {
            return false;
        }

        // TODO: review code in case of using "undefined" & "null"
        auto undefType = mlir_ts::UndefinedType::get(context);
        auto nullType = mlir_ts::NullType::get(context);

        std::function<bool(mlir::Type)> testType;
        testType = [&](mlir::Type type) {
            if (type == undefType || type == nullType)
            {
                return true;
            }

            if (auto optType = dyn_cast<mlir_ts::OptionalType>(type))
            {
                return testType(optType.getElementType());
            }

            return false;
        };

        if (otherLiterals(type.getFields(), matchType.getFields()))
        {
            return false;
        }

        if (!llvm::all_of(llvm::zip(type.getFields(), matchType.getFields()),
                          [&](std::tuple<const ::mlir::typescript::FieldInfo &, const ::mlir::typescript::FieldInfo &> pair) {
                              return isSizeEqual(std::get<0>(pair).type, std::get<1>(pair).type) || testType(std::get<0>(pair).type);
                          }))
        {
            return false;
        }

        return true;
    }

    template <typename T1, typename T2> bool isSizeEqualLogic(T1 type, T2 matchType)
    {
        if (type.getFields().size() != matchType.getFields().size())
        {
            return false;
        }

        if (!llvm::all_of(llvm::zip(type.getFields(), matchType.getFields()),
                          [&](std::tuple<const ::mlir::typescript::FieldInfo &, const ::mlir::typescript::FieldInfo &> pair) {
                              return isSizeEqual(std::get<0>(pair).type, std::get<1>(pair).type);
                          }))
        {
            return false;
        }

        return true;
    }

    // can an object's accessor of the type fill an interface's field (`name?: T` where it is optional)? One of another type does by
    // an accessor made for the slot (`get size() { return 3; }` for a `size: number`, #3043)
    bool isAccessorTypeFor(mlir::Type accessorType, mlir::Type fieldType, bool isConditional)
    {
        accessorType = stripLiteralType(isConditional ? stripOptionalType(accessorType) : accessorType);
        fieldType = stripLiteralType(isConditional ? stripOptionalType(fieldType) : fieldType);
        return accessorType == fieldType || (isNumericType(accessorType) && isa<mlir_ts::NumberType>(fieldType));
    }

    // the indexes of the object's `get_<name>` and `set_<name>` (its accessors of `name`), -1 for one it has not; both -1
    // when it has a field of the name
    std::pair<int, int> objectAccessorsForField(mlir_ts::TupleType tupleStorageType, mlir::Attribute id)
    {
        auto name = dyn_cast_if_present<mlir::StringAttr>(id);
        if (!name || tupleStorageType.getIndex(id) >= 0)
        {
            return {-1, -1};
        }

        auto context = tupleStorageType.getContext();
        auto getIndex = tupleStorageType.getIndex(MLIRHelper::TupleFieldName(("get_" + name.getValue()).str(), context));
        auto setIndex = tupleStorageType.getIndex(MLIRHelper::TupleFieldName(("set_" + name.getValue()).str(), context));
        return {getIndex, setIndex};
    }

    mlir::LogicalResult canCastTupleToInterface(mlir::Location location, mlir_ts::TupleType tupleStorageType,
                                                InterfaceInfo::TypePtr newInterfacePtr, bool suppressErrors = false)
    {
        SmallVector<VirtualMethodOrFieldInfo, 1> virtualTable;
        return getInterfaceVirtualTableForObject(location, tupleStorageType, newInterfacePtr, virtualTable, suppressErrors);
    }

    std::string to_print(mlir::Type type)
    {
        SmallString<128> exportType;
        raw_svector_ostream rso(exportType);        

        MLIRPrinter mp{};
        mp.printType<raw_svector_ostream>(rso, type);
        return exportType.str().str();      
    }

    mlir::LogicalResult getInterfaceVirtualTableForObject(mlir::Location location, mlir_ts::TupleType tupleStorageType,
                                                          InterfaceInfo::TypePtr newInterfacePtr,
                                                          SmallVector<VirtualMethodOrFieldInfo, 1> &virtualTable,
                                                          bool suppressErrors = false)
    {
        // an interface not declared (yet) has no vtable to lay out
        if (!newInterfacePtr)
        {
            return mlir::failure();
        }

        MethodInfo emptyMethod;
        mlir_ts::FieldInfo emptyFieldInfo;
        mlir_ts::FieldInfo missingFieldInfo;

        auto result = newInterfacePtr->getVirtualTable(
            virtualTable,
            [&](mlir::Attribute id, mlir::Type fieldType, bool isConditional) -> std::pair<mlir_ts::FieldInfo, mlir::LogicalResult> {
                auto foundIndex = tupleStorageType.getIndex(id);
                if (foundIndex >= 0)
                {
                    auto foundField = tupleStorageType.getFieldInfo(foundIndex);

                    // a function the slot can't hand out as one taking the object as its `this` is called
                    // through a thunk reading the field (isObjectFieldFunctionWithoutThis): the slot has the
                    // interface's type
                    if (isa<mlir_ts::FunctionType>(fieldType) && fieldType != foundField.type
                        && isObjectFieldFunctionWithoutThis(foundField.type))
                    {
                        if (TestFunctionTypesMatchWithObjectMethods(location, foundField.type, fieldType).result == MatchResultType::Match
                            || isResultWideningFieldFunction(location, foundField.type, fieldType))
                        {
                            return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
                        }
                    }

                    // (an optional one with a place of its own, a function and its flag, #2954)
                    if (auto funcType = dyn_cast<mlir_ts::FunctionType>(fieldType);
                        funcType && isConditional && isa<mlir_ts::OptionalType>(foundField.type)
                        && isInterfaceFieldFunctionPlace(stripOptionalType(foundField.type), funcType))
                    {
                        return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
                    }

                    // a method taking fewer parameters, or more optional ones, is called through a thunk too
                    // (isArityAdaptableObjectMethod)
                    if (isArityAdaptableObjectMethod(location, foundField.type, fieldType))
                    {
                        return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
                    }

                    auto test = isa<mlir_ts::FunctionType>(foundField.type) && isa<mlir_ts::FunctionType>(fieldType)
                                    ? TestFunctionTypesMatchWithObjectMethods(location, foundField.type, fieldType).result == MatchResultType::Match
                                    : stripLiteralType(fieldType) == stripLiteralType(foundField.type);

                    // a `?` member is read through the vtable as its T, and an optional<T> field (`v?: T` of a
                    // type literal) holds T first: the slot points at that value, and is patched to absent when
                    // the field has none (mlirGenCreateInterfaceVTableForObject)
                    // the inherited slot of a field an interface narrows (`type: "foo" | "bar"` of a base, `type:
                    // "bar"` of it): the object holds the narrower literal, stored as the union is when it needs no tag
                    if (!test)
                    {
                        test = isLiteralOfUntaggedUnion(location, foundField.type, fieldType);
                    }

                    if (!test && isConditional)
                    {
                        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(foundField.type))
                        {
                            test = stripLiteralType(fieldType) == stripLiteralType(optionalType.getElementType());
                        }
                    }

                    // return() and throw() of a generator with no type written take and give an `any`: a `return?(value?: number)`
                    // of an interface (an Iterable's) is not one of these, and is absent (#2106)
                    if (!test && isConditional && tupleStorageType.getIndex(MLIRHelper::TupleFieldName(GENERATOR_STEP, id.getContext())) >= 0)
                    {
                        if (auto name = dyn_cast<mlir::StringAttr>(id); name && (name.getValue() == "return" || name.getValue() == "throw"))
                        {
                            return {missingFieldInfo, mlir::success()};
                        }
                    }

                    if (!test)
                    {
                        LLVM_DEBUG(llvm::dbgs() << "field " << id << " not matching type: " << fieldType << " and "
                                            << foundField.type << " in interface '" << newInterfacePtr->fullName
                                            << "' for object '" << to_print(tupleStorageType) << "'";);                                    

                        if (!suppressErrors)
                        {
                            if (auto valueType = getPlainValueForOptionalMember(fieldType, stripLiteralType(foundField.type)))
                            {
                                emitPlainValueForOptionalMemberError(location, id, valueType, newInterfacePtr->fullName);
                                return {emptyFieldInfo, mlir::failure()};
                            }

                            emitError(location) << TSLANG_CODE(20045) << "field " << id << " not matching type: " << fieldType << " and "
                                                << foundField.type << " in interface '" << newInterfacePtr->fullName
                                                << "' for object '" << to_print(tupleStorageType) << "'";

                            return {emptyFieldInfo, mlir::failure()};
                        }

                        // asked whether the object can stand for the interface as it is: not when an optional member's
                        // value has to be converted (`d?: string | number` given `{ d: "b" }`), which was taken for an
                        // absent one here, so no converted copy was made and the member was refused later (#2832)
                        // (a plain @value given for an optional member of its type is an error, which is said later)
                        if (isConditional && !getPlainValueForOptionalMember(fieldType, stripLiteralType(foundField.type)))
                        {
                            llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;
                            auto valueType = stripLiteralType(foundField.type);
                            // (a whole number for `string | number`)
                            auto unionType = dyn_cast<mlir_ts::UnionType>(fieldType);
                            if (extendsType(location, valueType, fieldType, typeParamsWithArgs) == ExtendsResult::True
                                || (unionType && llvm::any_of(unionType.getTypes(), [&](auto item) {
                                       return canWideTypeWithoutDataLoss(valueType, item); })))
                            {
                                return {emptyFieldInfo, mlir::failure()};
                            }
                        }

                        return {emptyFieldInfo, mlir::success()};
                    }

                    return {foundField, mlir::success()};
                }

                // a field the object fills with accessors (`get f() { ... }` for `f: number`, #1884): its slot names a
                // cell of them (objectAccessorsForField, mlirGenObjectVirtualTableDefinitionForInterface)
                if (auto accessors = objectAccessorsForField(tupleStorageType, id); accessors.first >= 0 || accessors.second >= 0)
                {
                    auto getType = accessors.first >= 0
                        ? dyn_cast<mlir_ts::FunctionType>(tupleStorageType.getFieldInfo(accessors.first).type) : mlir_ts::FunctionType();
                    auto setType = accessors.second >= 0
                        ? dyn_cast<mlir_ts::FunctionType>(tupleStorageType.getFieldInfo(accessors.second).type) : mlir_ts::FunctionType();
                    // (`{ get name() { return "x"; } }` for a `name?: string`, an accessor made for the slot gives the optional, #3025)
                    auto matches = !isa<mlir_ts::FunctionType>(fieldType) && !(isConditional && getMissingValueElement(fieldType))
                        && (accessors.first < 0 || (getType && getType.getNumResults() == 1
                                                     && isAccessorTypeFor(getType.getResult(0), fieldType, isConditional)))
                        && (accessors.second < 0 || (setType && setType.getNumInputs() > 0
                                                      // (`set name(v) { ... }`, no type written, takes an `any`)
                                                      && (isa<mlir_ts::AnyType>(setType.getInputs().back())
                                                          || isAccessorTypeFor(setType.getInputs().back(), fieldType, isConditional))));
                    if (matches)
                    {
                        return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
                    }

                    if (!suppressErrors)
                    {
                        emitError(location) << TSLANG_CODE(20877) << "the object's accessors of '" << id
                                            << "' are not of the type of the field of interface '" << newInterfacePtr->fullName
                                            << "', " << to_print(fieldType);
                        return {emptyFieldInfo, mlir::failure()};
                    }

                    return {emptyFieldInfo, mlir::success()};
                }

                LLVM_DEBUG(llvm::dbgs() << id << " field can't be found for interface '"
                                    << newInterfacePtr->fullName << "' in object '" << to_print(tupleStorageType) << "'";);

                if (!isConditional && !suppressErrors)
                {
                    emitError(location) << TSLANG_CODE(20046) << id << " field can't be found for interface '"
                                        << newInterfacePtr->fullName << "' in object '" << to_print(tupleStorageType) << "'";
                    return {emptyFieldInfo, mlir::failure()};
                }

                return {emptyFieldInfo, mlir::success()};
            },
            [&](std::string methodName, mlir_ts::FunctionType funcType, bool isConditional, int interfacePosIndex) -> std::pair<MethodInfo &, mlir::LogicalResult> {
                auto id = MLIRHelper::TupleFieldName(methodName, funcType.getContext());
                auto foundIndex = tupleStorageType.getIndex(id);
                if (foundIndex >= 0)
                {
                    auto foundField = tupleStorageType.getFieldInfo(foundIndex);
                    auto test = isa<mlir_ts::FunctionType>(foundField.type)
                                    ? TestFunctionTypesMatchWithObjectMethods(location, foundField.type, funcType).result ==
                                          MatchResultType::Match
                                    : funcType == foundField.type;
                    if (!test)
                    {
                        LLVM_DEBUG(llvm::dbgs() << "method " << id << " not matching type: " << to_print(funcType) << " and "
                                            << to_print(foundField.type) << " in interface '" << newInterfacePtr->fullName
                                            << "' for object '" << to_print(tupleStorageType) << "'";);                                    

                        if (!suppressErrors)
                        {
                            emitError(location) << TSLANG_CODE(20047) << "method " << id << " not matching type: " << to_print(funcType) << " and "
                                                << to_print(foundField.type) << " in interface '" << newInterfacePtr->fullName
                                                << "' for object '" << to_print(tupleStorageType) << "'";

                            return {emptyMethod, mlir::failure()};
                        }

                        return {emptyMethod, mlir::success()};
                    }         

                    // TODO: we do not return method, as it should be resolved in fields request
                }

                return {emptyMethod, mlir::success()};
            },
            true);

        return result;
    }

    bool equalFunctionTypes(mlir::Type srcType, mlir::Type destType, bool ignoreThisType = false)
    {
        auto srcTypeUnwrapped = stripOptionalType(srcType);
        auto destTypeUnwrapped = stripOptionalType(destType);

        auto isSrcTypeFunc = isa<mlir_ts::FunctionType>(srcTypeUnwrapped);
        auto isDstTypeFunc = isa<mlir_ts::FunctionType>(destTypeUnwrapped);
        if (!isSrcTypeFunc && isDstTypeFunc)
        {
            // because of data loss we need to return false;
            return false;
        }

        auto srcInputs = getParamsFromFuncRef(srcType);
        auto destInputs = getParamsFromFuncRef(destType);
        auto srcResults = getReturnsFromFuncRef(srcType);
        auto destResults = getReturnsFromFuncRef(destType);
        auto srcIsVarArg = getVarArgFromFuncRef(srcType);
        auto destIsVarArg = getVarArgFromFuncRef(destType);

        if (ignoreThisType)
        {
            if (!isSrcTypeFunc)
            {
                srcInputs = srcInputs.drop_back();
            }

            if (!isDstTypeFunc)
            {
                destInputs = destInputs.drop_back();
            }
        }

        return TestFunctionTypesMatch(srcInputs, destInputs, srcResults, destResults, srcIsVarArg, destIsVarArg).result == MatchResultType::Match;
    }

    bool canCastFromTo(mlir::Location location, mlir::Type srcType, mlir::Type destType)
    {
        if (srcType == destType)
        {
            return true;
        }

        if (auto body = boxedAliasBody(destType))
        {
            return canCastFromTo(location, srcType, body);
        }

        if (auto body = boxedAliasBody(srcType))
        {
            return canCastFromTo(location, body, destType);
        }
        
        if (canWideTypeWithoutDataLoss(srcType, destType))
        {
            return true;
        }

        // a @value interface is structural: it converts as its fields do
        if (isa<mlir_ts::ValueType>(srcType) || isa<mlir_ts::ValueType>(destType))
        {
            return canCastFromTo(location, stripValueType(srcType), stripValueType(destType));
        }

        if (auto constTuple = dyn_cast<mlir_ts::ConstTupleType>(srcType))
        {
            if (auto matchConstTuple = dyn_cast<mlir_ts::ConstTupleType>(destType))
            {
                return canCastFromToLogic(constTuple, matchConstTuple);
            }

            if (auto matchTuple = dyn_cast<mlir_ts::TupleType>(destType))
            {
                return canCastFromToLogic(constTuple, matchTuple);
            }

            if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(destType))
            {
                if (getInterfaceInfoByFullName)
                {
                    if (auto ifaceTypeInfo = getInterfaceInfoByFullName(ifaceType.getName().getValue()))
                    {
                        return mlir::succeeded(canCastTupleToInterface(location, convertConstTupleTypeToTupleType(constTuple), ifaceTypeInfo));
                    }
                    else
                    {
                        assert(false);                    
                    }
                }                
                else
                {
                    // TODO: we have Cast verification which does not have connected getInterfaceInfoByFullName
                    return false;
                }
            }
        }

        if (auto tuple = dyn_cast<mlir_ts::TupleType>(srcType))
        {
            if (auto matchTuple = dyn_cast<mlir_ts::TupleType>(destType))
            {
                return canCastFromToLogic(tuple, matchTuple);
            }

            if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(destType))
            {
                if (getInterfaceInfoByFullName)
                {
                    if (auto ifaceTypeInfo = getInterfaceInfoByFullName(ifaceType.getName().getValue()))
                    {
                        return mlir::succeeded(canCastTupleToInterface(location, tuple, ifaceTypeInfo));
                    }
                    else
                    {
                        assert(false);                    
                    }
                }
                else
                {
                    // TODO: we have Cast verification which does not have connected getInterfaceInfoByFullName
                    return false;
                }
            }
        }

        if (isAnyFunctionType(srcType) && isAnyFunctionType(destType))
        {
            return equalFunctionTypes(srcType, destType);
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(destType))
        {
            // calculate store size
            auto pred = [&](auto &item) { return canCastFromTo(location, item, srcType); };
            auto types = unionType.getTypes();
            if (std::find_if(types.begin(), types.end(), pred) == types.end())
            {
                return false;
            }
        }

        return false;
    }

    template <typename T> bool hasUndefinesLogic(T type)
    {
        auto undefType = mlir_ts::UndefinedType::get(context);
        auto nullType = mlir_ts::NullType::get(context);

        std::function<bool(mlir::Type)> testType;
        testType = [&](mlir::Type type) {
            if (type == undefType || type == nullType)
            {
                return true;
            }

            if (auto optType = dyn_cast<mlir_ts::OptionalType>(type))
            {
                return testType(optType.getElementType());
            }

            return false;
        };

        return llvm::any_of(type.getFields(), [&](::mlir::typescript::FieldInfo fi) { return testType(fi.type); });
    }

    bool hasUndefines(mlir::Type typeIn)
    {
        auto type = stripValueType(typeIn);
        if (auto constTuple = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            return hasUndefinesLogic(constTuple);
        }

        if (auto tuple = dyn_cast<mlir_ts::TupleType>(type))
        {
            return hasUndefinesLogic(tuple);
        }

        return false;
    }

    template <typename T> bool hasBoundMethodFieldLogic(T type)
    {
        return llvm::any_of(type.getFields(), [&](::mlir::typescript::FieldInfo fi) {
            bool isBound = false;
            isBoundReference(fi.type, isBound);
            return isBound;
        });
    }

    // true if `type` is a value-typed aggregate (tuple/const-tuple) with at least
    // one bound-method field (e.g. the generator wrapper's `next`). Such a value
    // has mutable state (advanced by calling the bound method) but, unlike
    // class/array/object types, is NOT already pointer-like at the LLVM level --
    // so a binding of this type needs real storage (an address) to let mutation
    // be visible across property accesses / call sites, even when declared `const`.
    bool hasBoundMethodField(mlir::Type typeIn)
    {
        auto type = stripValueType(typeIn);
        if (auto constTuple = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            return hasBoundMethodFieldLogic(constTuple);
        }

        if (auto tuple = dyn_cast<mlir_ts::TupleType>(type))
        {
            return hasBoundMethodFieldLogic(tuple);
        }

        return false;
    }

    mlir::Type mergeIntTypes(mlir::Type typeLeft, mlir::Type typeRight, bool& found)
    {
        found = false;
        auto intTypeLeft = dyn_cast<mlir::IntegerType>(typeLeft);
        auto intTypeRight = dyn_cast<mlir::IntegerType>(typeRight);

        if (typeLeft.isIndex())
        {
            intTypeLeft = mlir::IntegerType::get(typeLeft.getContext(), compileOptions.sizeBits());
        }

        if (typeRight.isIndex())
        {
            intTypeRight = mlir::IntegerType::get(typeRight.getContext(), compileOptions.sizeBits());
        }

        if (intTypeLeft && intTypeRight)
        {
            auto width = std::max(intTypeLeft.getIntOrFloatBitWidth(), intTypeRight.getIntOrFloatBitWidth());
            auto maxSignedWidth = std::max(
                intTypeLeft.isSigned() ? intTypeLeft.getIntOrFloatBitWidth() : 0, 
                intTypeRight.isSigned() ? intTypeRight.getIntOrFloatBitWidth() : 0);
            auto maxUnsignedWidth = std::max(
                intTypeLeft.isUnsigned() ? intTypeLeft.getIntOrFloatBitWidth() : 0, 
                intTypeRight.isUnsigned() ? intTypeRight.getIntOrFloatBitWidth() : 0);

            auto anySigned = intTypeLeft.isSigned() || intTypeRight.isSigned();
            auto anyUnsigned = intTypeLeft.isUnsigned() || intTypeRight.isUnsigned();

            if (anySigned && anyUnsigned && maxSignedWidth <= maxUnsignedWidth)
            {
                // if we have 64 - we can't extend it
                if (width > 32)
                    return mlir::Type();

                width *= 2;
            }

            found = true;
            return mlir::IntegerType::get(context, 
                width, 
                    anySigned 
                        ? mlir::IntegerType::Signed 
                        : anyUnsigned 
                            ? mlir::IntegerType::Unsigned 
                            : mlir::IntegerType::Signless);
        }

        return mlir::Type();
    }

    // index or a signless integer (a constant string's folded length is i32) with a signed integer (or a
    // signed integer literal) merges to a signed integer that holds both
    mlir::Type mergeIndexWithSignedInt(mlir::Type typeLeft, mlir::Type typeRight, bool& found)
    {
        found = false;

        auto intOf = [](mlir::Type type) -> mlir::IntegerType {
            if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
            {
                type = literalType.getElementType();
            }

            return dyn_cast<mlir::IntegerType>(type);
        };

        auto isIndexOrSignless = [&](mlir::Type type) {
            auto intType = intOf(type);
            return type.isIndex() || (intType && intType.isSignless());
        };

        auto signedIntOf = [&](mlir::Type type) {
            auto intType = intOf(type);
            return intType && intType.isSigned() ? intType : mlir::IntegerType();
        };

        mlir::IntegerType signedType;
        if (isIndexOrSignless(typeLeft))
        {
            signedType = signedIntOf(typeRight);
        }
        else if (isIndexOrSignless(typeRight))
        {
            signedType = signedIntOf(typeLeft);
        }

        if (!signedType)
        {
            return mlir::Type();
        }

        found = true;
        return mlir::IntegerType::get(context, std::max(64u, signedType.getIntOrFloatBitWidth()), mlir::IntegerType::Signed);
    }

    mlir::Type mergeFuncTypes(mlir::Type typeLeft, mlir::Type typeRight, bool& found)
    {
        found = false;

        if (!isAnyFunctionType(typeLeft) || !isAnyFunctionType(typeRight))
        {
            return mlir::Type();
        }

        auto leftTypeUnwrapped = stripOptionalType(typeLeft);
        auto rightTypeUnwrapped = stripOptionalType(typeRight);

        auto isLeftTypeFunc = isa<mlir_ts::FunctionType>(leftTypeUnwrapped);
        auto isRightTypeFunc = isa<mlir_ts::FunctionType>(rightTypeUnwrapped);

        auto leftInputs = getParamsFromFuncRef(typeLeft);
        auto rightInputs = getParamsFromFuncRef(typeRight);
        auto leftResults = getReturnsFromFuncRef(typeLeft);
        auto rightResults = getReturnsFromFuncRef(typeRight);
        auto leftIsVarArg = getVarArgFromFuncRef(typeLeft);
        auto rightIsVarArg = getVarArgFromFuncRef(typeRight);

        // a C variadic function and a TypeScript one are called differently: no common type
        auto isCVarArg = getCVarArgFromFuncRef(typeLeft);
        if (isCVarArg != getCVarArgFromFuncRef(typeRight))
        {
            return mlir::Type();
        }

        // a bound function or method type has its `this` first among its inputs, to drop; a hybrid has none (`[() => k,
        // () => m]` of two closures is two `hybrid_func<, s32>`: they failed to merge, and the literal was a tuple)
        auto isLeftBound = isa<mlir_ts::BoundFunctionType>(leftTypeUnwrapped);
        auto isRightBound = isa<mlir_ts::BoundFunctionType>(rightTypeUnwrapped);
        if ((isLeftBound && leftInputs.empty()) || (isRightBound && rightInputs.empty()))
        {
            return mlir::Type();
        }

        auto hybridFuncIsNeeded = false;
        if (!isLeftTypeFunc)
        {
            leftInputs = isLeftBound ? leftInputs.drop_front() : leftInputs;
            hybridFuncIsNeeded = true;
        }

        if (!isRightTypeFunc)
        {
            rightInputs = isRightBound ? rightInputs.drop_front() : rightInputs;
            hybridFuncIsNeeded = true;
        }

        // ...and an integer result beside a number one (`[() => s.length, () => k + 0.5]`) is a number: the integer's
        // function is adapted to it where it is stored (resultWidensTo)
        llvm::SmallVector<mlir::Type> widenedResults;
        if (leftResults.size() == 1 && rightResults.size() == 1 && leftResults.front() != rightResults.front())
        {
            // (an `index` too: `s.length`)
            auto isInteger = [](mlir::Type type) { return isa<mlir::IntegerType, mlir::IndexType>(type); };
            auto left = leftResults.front();
            auto right = rightResults.front();
            if ((isInteger(left) && isa<mlir_ts::NumberType>(right)) || (isa<mlir_ts::NumberType>(left) && isInteger(right)) ||
                (isInteger(left) && isInteger(right)))
            {
                widenedResults.push_back(mlir_ts::NumberType::get(context));
                if (TestFunctionTypesMatch(leftInputs, rightInputs, widenedResults, widenedResults, leftIsVarArg, rightIsVarArg).result
                    == MatchResultType::Match)
                {
                    found = true;
                    return mlir_ts::HybridFunctionType::get(context, leftInputs, widenedResults, leftIsVarArg, isCVarArg);
                }
            }
        }

        auto equalFuncs = TestFunctionTypesMatch(leftInputs, rightInputs, leftResults, rightResults, leftIsVarArg, rightIsVarArg).result == MatchResultType::Match;
        if (equalFuncs)
        {
            found = true;
            
            if (isa<mlir_ts::BoundFunctionType>(leftTypeUnwrapped) && isa<mlir_ts::BoundFunctionType>(rightTypeUnwrapped))
            {
                return typeLeft;
            }

            if (isa<mlir_ts::FunctionType>(leftTypeUnwrapped) && isa<mlir_ts::FunctionType>(rightTypeUnwrapped))
            {
                return typeLeft;
            }

            if (isa<mlir_ts::HybridFunctionType>(leftTypeUnwrapped) && isa<mlir_ts::HybridFunctionType>(rightTypeUnwrapped))
            {
                return typeLeft;
            }

            if (isa<mlir_ts::ExtensionFunctionType>(leftTypeUnwrapped) && isa<mlir_ts::ExtensionFunctionType>(rightTypeUnwrapped))
            {
                return typeLeft;
            }

            return mlir_ts::HybridFunctionType::get(context, leftInputs, leftResults, leftIsVarArg, isCVarArg);
        }

        return mlir::Type();
    }

    // whether a function of the type `from` can be given as one of the type `to`, of as many parameters: each takes what
    // the type's gives or more, or the type's is an `any`; the same result, or one the type drops or takes as an `any`
    bool isFunctionGivenAs(mlir::Type from, mlir::Type to)
    {
        if (!isa<mlir_ts::HybridFunctionType, mlir_ts::FunctionType>(from) || !isa<mlir_ts::HybridFunctionType, mlir_ts::FunctionType>(to)
            || isGenericType(from) || isGenericType(to))
        {
            return false;
        }

        auto fromType = GetFunctionType(from);
        auto toType = GetFunctionType(to);
        if (!fromType || !toType || fromType.getNumInputs() != toType.getNumInputs() || fromType.isVarArg() != toType.isVarArg()
            || fromType.isCVarArg() || toType.isCVarArg() || fromType.getNumResults() > 1 || toType.getNumResults() > 1)
        {
            return false;
        }

        for (auto [fromInput, toInput] : llvm::zip(fromType.getInputs(), toType.getInputs()))
        {
            if (!fromInput || !toInput
                || (fromInput != toInput && !isa<mlir_ts::AnyType, mlir_ts::UnknownType>(toInput) && !takesWiderType(fromInput, toInput)))
            {
                return false;
            }
        }

        auto toResult = toType.getNumResults() == 0 ? mlir::Type() : toType.getResult(0);
        return !toResult || isa<mlir_ts::VoidType, mlir_ts::AnyType, mlir_ts::UnknownType>(toResult)
            || fromType.getResults() == toType.getResults();
    }

    // of two function types of values given for one T, the one the other can be given as: null where there is none. Where
    // each can, the one with an `any` (`handlers.indexOf(f)`, of `(p: any) => void`s and an `f: (p: number) => void`)
    mlir::Type functionTypeOfBoth(mlir::Type first, mlir::Type second)
    {
        auto secondAsFirst = isFunctionGivenAs(second, first);
        auto firstAsSecond = isFunctionGivenAs(first, second);
        if (secondAsFirst && firstAsSecond)
        {
            auto takesAny = [&](mlir::Type type) {
                return llvm::any_of(GetFunctionType(type).getInputs(), llvm::IsaPred<mlir_ts::AnyType, mlir_ts::UnknownType>);
            };
            if (takesAny(first) || takesAny(second))
            {
                return takesAny(first) ? first : second;
            }

            // (and the one that may hold a closure too: `hs.indexOf(f)` of a `(() => void)[]` and a function f, #3081)
            return isa<mlir_ts::HybridFunctionType>(first) ? first : second;
        }

        return secondAsFirst ? first : firstAsSecond ? second : mlir::Type();
    }

    // Function types a value may have, as one type it can be called as (`c ? f : g`, `type H = (() => void) |
    // (() => number)`). Each one's parameters must be the first of the widest one's. With the same results, the
    // one taking the most parameters (when the counts differ; with the same counts the types stay as they were);
    // with different results, the widest parameters returning the union of the results (`(() => string) | (() =>
    // number)` is `() => string | number`), or `any` when one returns `void`: the value of the one that gives one
    // (undefined, before #2686), and any function's, as each is a `() => void`. Each one is given as it through an
    // adapter (adaptableSignature): fewer parameters ignore the rest, a result is widened. Null when they
    // are not that: a union of them could not be called ("not a function to call"), its tag being "function" for
    // each.
    mlir::Type getMergedFunctionType(mlir::ArrayRef<mlir::Type> types)
    {
        if (types.size() < 2)
        {
            return mlir::Type();
        }

        auto isVoid = [](mlir::TypeRange results) {
            return results.empty() || (results.size() == 1 && isa<mlir_ts::VoidType>(results.front()));
        };

        // the parameters a caller gives: a bound function's own `this` is not one of them
        auto visibleInputs = [](mlir::Type type, mlir_ts::FunctionType funcType) {
            mlir::ArrayRef<mlir::Type> inputs = funcType.getInputs();
            return isa<mlir_ts::BoundFunctionType>(type) && !inputs.empty() ? inputs.drop_front() : inputs;
        };

        mlir::Type widest;
        mlir::ArrayRef<mlir::Type> widestInputs;
        for (auto type : types)
        {
            if (!type || !isAnyFunctionType(type) || isGenericType(type))
            {
                return mlir::Type();
            }

            auto funcType = GetFunctionType(type);
            if (!funcType || funcType.isVarArg() || funcType.isCVarArg() || funcType.getNumResults() > 1)
            {
                return mlir::Type();
            }

            // a type not resolved yet (a declaration file being read): nothing to merge, and `isa` on it crashed
            auto isNull = [](mlir::Type t) { return !t; };
            if (llvm::any_of(funcType.getInputs(), isNull) || llvm::any_of(funcType.getResults(), isNull))
            {
                return mlir::Type();
            }

            auto inputs = visibleInputs(type, funcType);
            if (!widest || inputs.size() > widestInputs.size())
            {
                widest = type;
                widestInputs = inputs;
            }
        }

        auto anyVoid = false;
        auto sameResults = true;
        auto sameCounts = true;
        auto widestResults = GetFunctionType(widest).getResults();
        mlir::Type resultsUnion;
        for (auto type : types)
        {
            auto funcType = GetFunctionType(type);
            auto inputs = visibleInputs(type, funcType);
            if (!llvm::equal(inputs, widestInputs.take_front(inputs.size())))
            {
                return mlir::Type();
            }

            sameCounts &= inputs.size() == widestInputs.size();
            anyVoid |= isVoid(funcType.getResults());
            sameResults &= funcType.getResults() == widestResults
                           || (isVoid(funcType.getResults()) && isVoid(widestResults));
            if (!isVoid(funcType.getResults()))
            {
                auto result = funcType.getResult(0);
                resultsUnion = resultsUnion
                    ? getUnionType(mlir::UnknownLoc::get(context), resultsUnion, result, false)
                    : result;
            }
        }

        if (sameResults)
        {
            return sameCounts ? mlir::Type() : widest;
        }

        // the widest one's parameters, returning what any of them returns
        if (!resultsUnion)
        {
            return mlir::Type();
        }

        mlir::SmallVector<mlir::Type, 1> results{anyVoid ? mlir::Type(mlir_ts::AnyType::get(context)) : resultsUnion};

        return mlir_ts::HybridFunctionType::get(
            context, mlir_ts::FunctionType::get(context, widestInputs, results, false));
    }
    mlir::Type findBaseType(mlir::Type typeLeft, mlir::Type typeRight, bool& found, mlir::Type defaultType = mlir::Type())
    {
        if (!typeLeft && !typeRight)
        {
            return mlir::Type();
        }

        found = true;
        if (typeLeft && !typeRight)
        {
            return typeLeft;
        }

        if (typeRight && !typeLeft)
        {
            return typeRight;
        }

        // `c ? s.length : -1` - see mergeType
        auto mergedIndex = false;
        auto resIndexType = mergeIndexWithSignedInt(typeLeft, typeRight, mergedIndex);
        if (mergedIndex)
        {
            return resIndexType;
        }

        if (canWideTypeWithoutDataLoss(typeLeft, typeRight))
        {
            return typeRight;
        }

        if (canWideTypeWithoutDataLoss(typeRight, typeLeft))
        {
            return typeLeft;
        }

        // two tuples of the same fields (`c ? { done: false, value: n } : { done: true, value: 0 }`, an iterator's
        // results, which stay tuples): one tuple whose fields are each the base of the two. Left a union, a field was
        // read through the union's first member, `value` as an s32 of a number's bits (#1999)
        if (auto mergedTuple = findBaseTupleType(typeLeft, typeRight))
        {
            return mergedTuple;
        }

        found = false;
        if (defaultType)
        {
            return defaultType;
        }

        return typeLeft;
    }

    // `s32[]` and `number[]`, `s32[][]` and `number[][]`: arrays alike but for their elements, integers and numbers
    static bool arrayIntegersWiden(mlir::Type from, mlir::Type to)
    {
        auto elementOf = [](mlir::Type type) {
            auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
            auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type);
            return arrayType ? arrayType.getElementType() : constArrayType ? constArrayType.getElementType() : mlir::Type();
        };

        auto fromElement = elementOf(from);
        auto toElement = elementOf(to);
        if (!fromElement || !toElement)
        {
            return false;
        }

        return isa<mlir::IntegerType>(fromElement) && isa<mlir_ts::NumberType>(toElement) || arrayIntegersWiden(fromElement, toElement);
    }

    mlir::Type findBaseTupleType(mlir::Type typeLeft, mlir::Type typeRight)
    {
        auto fieldsOf = [](mlir::Type type) -> std::optional<mlir::ArrayRef<mlir_ts::FieldInfo>> {
            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                return tupleType.getFields();
            }

            if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
            {
                return constTupleType.getFields();
            }

            return std::nullopt;
        };

        auto leftFields = fieldsOf(typeLeft);
        auto rightFields = fieldsOf(typeRight);
        if (!leftFields || !rightFields || leftFields->size() != rightFields->size() || leftFields->empty())
        {
            return mlir::Type();
        }

        mlir::SmallVector<mlir_ts::FieldInfo> fields;
        for (auto [left, right] : llvm::zip(*leftFields, *rightFields))
        {
            if (!left.id || left.id != right.id || left.isConditional != right.isConditional)
            {
                return mlir::Type();
            }

            auto fieldFound = false;
            auto fieldType = findBaseType(left.type, right.type, fieldFound);
            if (!fieldFound)
            {
                return mlir::Type();
            }

            auto field = left;
            field.type = fieldType;
            fields.push_back(field);
        }

        return mlir_ts::TupleType::get(typeLeft.getContext(), fields);
    }

    // TODO: review using canCast in detecting base Type. index, int, number
    // The element of a nested array literal is an array itself (`[[1, 2]]` holds `array<si32>`), so what
    // has to widen is the element type inside it. Only a constant array asks this: MLIRGen rebuilds one
    // element by element (castConstArrayToArray), which is what makes the wider element type reachable -
    // an array that is not a literal is still not converted element-wise.
    bool canWideConstArrayElementWithoutDataLoss(mlir::Type srcElementType, mlir::Type dstElementType)
    {
        if (auto srcArrayType = dyn_cast<mlir_ts::ArrayType>(srcElementType))
        {
            if (auto dstArrayType = dyn_cast<mlir_ts::ArrayType>(dstElementType))
            {
                return canWideConstArrayElementWithoutDataLoss(srcArrayType.getElementType(), dstArrayType.getElementType());
            }
        }

        return canWideTypeWithoutDataLoss(srcElementType, dstElementType);
    }

    // the alias a tuple's element holds in a box (recursiveAliasTupleElement), none for any other type
    static mlir::Type boxedAliasBody(mlir::Type type)
    {
        auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(type);
        auto alias = arrayType ? dyn_cast<mlir_ts::RecursiveAliasType>(arrayType.getStoredElement()) : mlir_ts::RecursiveAliasType();
        return alias && alias.getName().getValue().ends_with(RECURSIVE_ALIAS_BOX_SUFFIX) ? alias.getBody() : mlir::Type();
    }

    bool canWideTypeWithoutDataLoss(mlir::Type srcType, mlir::Type dstType)
    {
        if (!srcType || !dstType)
        {
            return false;
        }

        if (srcType == dstType)
        {
            return true;
        }

        if (auto body = boxedAliasBody(dstType))
        {
            return canWideTypeWithoutDataLoss(srcType, body);
        }

        if (auto body = boxedAliasBody(srcType))
        {
            return canWideTypeWithoutDataLoss(body, dstType);
        }

        if (isa<mlir::IntegerType>(srcType) || isa<mlir::IndexType>(srcType))
        {
            if (isa<mlir_ts::NumberType>(dstType))
            {
                return true;
            }
        }

        // we should not treat boolean as integer
        // if (isa<mlir_ts::BooleanType>(srcType))
        // {
        //     if (isa<mlir::IntegerType>(dstType) && dstType.getIntOrFloatBitWidth() > 0)
        //     {
        //         return true;
        //     }

        //     if (isa<mlir_ts::NumberType>(dstType))
        //     {
        //         return true;
        //     }
        // }

        // but we can't cast TypePredicate to boolean as we will lose the information about type
        if (isa<mlir_ts::BooleanType>(srcType))
        {
            if (isa<mlir_ts::TypePredicateType>(dstType))
            {
                return true;
            }
        }        

        if (auto dstEnumType = dyn_cast<mlir_ts::EnumType>(dstType))
        {
            if (dstEnumType.getElementType() == srcType)
            {
                return true;
            }
        }          

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(srcType))
        {
            auto litType = literalType.getElementType();
            if (auto litIntType = dyn_cast<mlir::IntegerType>(litType))
            {
                if (isa<mlir::IndexType>(dstType) && litIntType.getIntOrFloatBitWidth() <= (unsigned int)compileOptions.sizeBits())
                {
                    return true;
                }
            }

            return canWideTypeWithoutDataLoss(litType, dstType);
        }

        if (auto enumType = dyn_cast<mlir_ts::EnumType>(srcType))
        {
            return canWideTypeWithoutDataLoss(enumType.getElementType(), dstType);
        }        

        // wide range type can't be stored into literal
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(dstType))
        {
            if (auto srcOptionalType = dyn_cast<mlir_ts::OptionalType>(srcType))
            {
                return canWideTypeWithoutDataLoss(srcOptionalType.getElementType(), optionalType.getElementType());
            }

            if (auto undefType = dyn_cast<mlir_ts::UndefinedType>(srcType))
            {
                return true;
            }

            return canWideTypeWithoutDataLoss(srcType, optionalType.getElementType());
        }

        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(dstType))
        {
            if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(srcType))
            {
                if (constArrayType.getSize() == 0)
                {
                    return true;
                }

                return canWideConstArrayElementWithoutDataLoss(constArrayType.getElementType(), arrayType.getElementType());
            }
        }

        // native types
        auto destIntType = dyn_cast<mlir::IntegerType>(dstType);
        auto srcIntType = dyn_cast<mlir::IntegerType>(srcType);

        if (dstType.isIndex())
        {
            destIntType = mlir::IntegerType::get(dstType.getContext(), compileOptions.sizeBits());
        }

        if (srcType.isIndex())
        {
            srcIntType = mlir::IntegerType::get(srcType.getContext(), compileOptions.sizeBits());
        }

        if (destIntType && srcIntType)
        {
            if ((srcIntType.getSignedness() == destIntType.getSignedness() || srcIntType.isSignless() || destIntType.isSignless())
                && srcIntType.getIntOrFloatBitWidth() <= destIntType.getIntOrFloatBitWidth())
            {
                return true;
            }

            if (destIntType.getIntOrFloatBitWidth() > srcIntType.getIntOrFloatBitWidth() && (destIntType.getIntOrFloatBitWidth() - srcIntType.getIntOrFloatBitWidth()) > 1)
            {
                return true;
            }

            if (srcIntType.getIntOrFloatBitWidth() == destIntType.getIntOrFloatBitWidth()
                && srcIntType.isSigned() == destIntType.isSigned())
            {
                return true;
            }

            return false;
        }          

        if (auto destFloatType = dyn_cast<mlir::FloatType>(dstType))
        {
            if (auto srcFloatType = dyn_cast<mlir::FloatType>(srcType))
            {
                if (srcFloatType.getIntOrFloatBitWidth() <= destFloatType.getIntOrFloatBitWidth())
                {
                    return true;
                }
            }

            if (auto srcIntType = dyn_cast<mlir::IntegerType>(srcType))
            {
                return true;
            }            
        }           

        return false;
    }

    bool isSizeEqual(mlir::Type srcTypeIn, mlir::Type dstTypeIn)
    {
        if (!srcTypeIn || !dstTypeIn)
        {
            return false;
        }

        auto srcType = stripValueType(srcTypeIn);
        auto dstType = stripValueType(dstTypeIn);
        if (srcType == dstType)
        {
            return true;
        }

        if (srcType == getBaseType(dstType))
        {
            return true;
        }

        if (auto constTuple = dyn_cast<mlir_ts::ConstTupleType>(srcType))
        {
            if (auto matchConstTuple = dyn_cast<mlir_ts::ConstTupleType>(dstType))
            {
                return isSizeEqualLogic(constTuple, matchConstTuple);
            }

            if (auto matchTuple = dyn_cast<mlir_ts::TupleType>(dstType))
            {
                return isSizeEqualLogic(constTuple, matchTuple);
            }
        }

        if (auto tuple = dyn_cast<mlir_ts::TupleType>(srcType))
        {
            if (auto matchTuple = dyn_cast<mlir_ts::TupleType>(dstType))
            {
                return isSizeEqualLogic(tuple, matchTuple);
            }
        }

        // TODO: finish it

        return false;
    }

    // TODO: obsolete, review usage (use stripLiteralType etc)
    mlir::Type getBaseType(mlir::Type type)
    {
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            return literalType.getElementType();
        }

        if (auto enumType = dyn_cast<mlir_ts::EnumType>(type))
        {
            return enumType.getElementType();
        }

        return type;
    }

    bool isUnionTypeNeedsTag(mlir::Location location, mlir_ts::UnionType unionType)
    {
        mlir::Type baseType;
        return isUnionTypeNeedsTag(location, unionType, baseType);
    }

    // Does a value of this type own heap memory, directly or through its fields? The same
    // question decides both directions: a type with nothing to release has nothing to retain.
    //
    // Lives here rather than beside the routines it drives (OwnershipRoutineLogic) because
    // MLIRGen has to ask it too - it is what decides whether a local is an owner - and the two
    // sides disagreeing about which types own memory would place retains that never pair with
    // a release.
    bool ownsHeapMemory(mlir::Location location, mlir::Type type)
    {
        llvm::SmallPtrSet<mlir::Type, 8> visiting;
        return ownsHeapMemory(location, type, visiting);
    }

    // A WeakRef<T> (own spec 84), an optional of one, or a union of one with members that own no
    // heap memory (`WeakRef<Node> | null`). Under own it is counted on its target's header.
    static bool isWeakRefType(mlir::Type type)
    {
        if (isa<mlir_ts::WeakRefType>(type))
        {
            return true;
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            return isWeakRefType(optionalType.getElementType());
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            auto weak = false;
            for (auto member : unionType.getTypes())
            {
                if (isa<mlir_ts::WeakRefType>(member))
                {
                    weak = true;
                    continue;
                }

                if (ownsHeapMemoryOfUnionMember(member))
                {
                    return false;
                }
            }

            return weak;
        }

        return false;
    }

    // A handle (own spec 23.2): a value counted in every model that tracks ownership. That is a
    // Shared<T>, an optional of a handle, or a union of at least one Shared<T> whose other members
    // own no heap memory: null, undefined, a number, a boolean, a literal, another Shared<U>.
    // `Shared<T> | null` is one pointer; `Shared<T> | number` is tagged, and its routines dispatch
    // on the tag through descriptors, each Shared member's counting and the others' doing nothing.
    //
    // A WeakRef<T> (own spec 84) is a handle too: own leaves its retains and releases, and they
    // count on its target's header (isWeakRefType).
    static bool isSharedHandleType(mlir::Type type)
    {
        if (isa<mlir_ts::SharedType>(type) || isWeakRefType(type))
        {
            return true;
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            return isSharedHandleType(optionalType.getElementType());
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            auto shared = false;
            for (auto member : unionType.getTypes())
            {
                if (isa<mlir_ts::SharedType>(member))
                {
                    shared = true;
                    continue;
                }

                if (ownsHeapMemoryOfUnionMember(member))
                {
                    return false;
                }
            }

            return shared;
        }

        return false;
    }

    // A union with a Shared<T> member that is not a handle: another member owns a block of its own
    // (`Shared<T> | string`, `Shared<T> | Node`), which -mm=own does not count (spec 23.2).
    static bool isSharedInOwningUnionType(mlir::Type type)
    {
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            return isSharedInOwningUnionType(optionalType.getElementType());
        }

        auto unionType = dyn_cast<mlir_ts::UnionType>(type);
        return unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::SharedType>(member); }) &&
               !isSharedHandleType(unionType);
    }

    static bool ownsHeapMemoryOfUnionMember(mlir::Type member)
    {
        if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member))
        {
            return false;
        }

        MLIRTypeHelper mth(member.getContext(), CompileOptions{});
        return mth.ownsHeapMemory(mlir::UnknownLoc::get(member.getContext()), member);
    }

    // Field types of a record-shaped type, empty for anything else.
    llvm::SmallVector<mlir::Type> getOwnershipFieldTypes(mlir::Type typeIn)
    {
        llvm::SmallVector<mlir::Type> result;
        auto type = stripValueType(typeIn);

        auto addFields = [&](auto fields) {
            for (auto &field : fields)
            {
                result.push_back(field.type);
            }
        };

        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            addFields(tupleType.getFields());
        }
        else if (auto classStorageType = dyn_cast<mlir_ts::ClassStorageType>(type))
        {
            addFields(classStorageType.getFields());
        }
        else if (auto objectStorageType = dyn_cast<mlir_ts::ObjectStorageType>(type))
        {
            addFields(objectStorageType.getFields());
        }

        return result;
    }

    bool isUnionTypeNeedsTag(mlir::Location location, mlir_ts::UnionType unionType, mlir::Type &baseType)
    {
        // `T | null` of a @value type is a tagged union of its own (getMissingValueType): its members
        // merged again would be the optional around it, not it
        if (isMissingValueUnion(unionType))
        {
            // ...unless T holds null in a pointer of its own (getValueNullNiche): then it is T
            auto valueType = getMissingValueElement(unionType);
            if (valueType && !getValueNullNiche(valueType).empty())
            {
                baseType = valueType;
                return false;
            }

            baseType = unionType;
            return true;
        }

        auto storeType = getUnionTypeWithMerge(location, unionType.getTypes(), true, true, true);

        // shapes with the same field names merge into one (tupleMergeType), stored as the largest and read as the
        // merged shape: right only while each field is stored alike in every member. `{ label: string } |
        // { label: object }` merges `label` into `object | string`, stored with a tag of its own - neither
        // member's field - so the shapes stay a union, told apart by its tag (TSLANG 112)
        if (auto mergedTuple = dyn_cast<mlir_ts::TupleType>(storeType); mergedTuple && !mergedShapesStoredAlike(location, unionType, mergedTuple))
        {
            baseType = unionType;
            return true;
        }

        baseType = storeType;
        return isa<mlir_ts::UnionType>(storeType);
    }

    // A union of object shapes told apart by their first field: every member a shape whose first field, of the
    // same name and type in each, is a literal of its own (`{ kind: "sq"; size: number } | { kind: "ci"; r: number }`).
    // That field is the tag: the union is stored as its largest shape alone, with no tag in front (user ruling
    // 2026-11-23). MLIRGen still sees a tagged union - the tag is read from the field (DiscriminatedUnionLogic).
    static bool isFirstFieldDiscriminatedUnion(mlir_ts::UnionType unionType)
    {
        auto types = unionType.getTypes();
        if (types.size() < 2)
        {
            return false;
        }

        mlir::Attribute id;
        mlir::Type elementType;
        llvm::SmallVector<mlir::Attribute> values;
        for (auto member : types)
        {
            auto tuple = dyn_cast<mlir_ts::TupleType>(member);
            if (!tuple || tuple.getFields().empty())
            {
                return false;
            }

            auto &field = tuple.getFields().front();
            auto literal = dyn_cast<mlir_ts::LiteralType>(field.type);
            if (!literal || field.isConditional)
            {
                return false;
            }

            // a string's or a number's literal, compared where the tag is read
            auto memberElementType = literal.getElementType();
            if (!isa<mlir_ts::StringType, mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType>(memberElementType))
            {
                return false;
            }

            if (!id)
            {
                id = field.id;
                elementType = memberElementType;
            }
            else if (field.id != id || memberElementType != elementType)
            {
                return false;
            }

            if (llvm::is_contained(values, literal.getValue()))
            {
                return false;
            }

            values.push_back(literal.getValue());
        }

        return true;
    }

    // A union of classes, null perhaps among them (`A | B | null`), every one able to say which it is: stored as the
    // object's pointer alone, the class asked of the object (`.instanceOf`) where the tag is read (user ruling
    // 2026-11-23). Not one with a class of CLASSES_WITHOUT_RTTI_ATTR_NAME in it. MLIRGen still sees a tagged union.
    static bool isClassesOnlyUnion(mlir_ts::UnionType unionType, mlir::Operation *inModule)
    {
        auto module = inModule ? (mlir::isa<mlir::ModuleOp>(inModule) ? mlir::cast<mlir::ModuleOp>(inModule)
                                                                     : inModule->getParentOfType<mlir::ModuleOp>())
                               : mlir::ModuleOp();
        auto withoutRtti = module ? module->getAttrOfType<mlir::ArrayAttr>(CLASSES_WITHOUT_RTTI_ATTR_NAME) : mlir::ArrayAttr();

        auto classes = 0;
        for (auto member : unionType.getTypes())
        {
            if (isa<mlir_ts::NullType>(member))
            {
                continue;
            }

            auto classType = dyn_cast<mlir_ts::ClassType>(member);
            if (!classType)
            {
                return false;
            }

            if (withoutRtti && llvm::any_of(withoutRtti, [&](mlir::Attribute attr) {
                    auto other = dyn_cast<mlir_ts::ClassType>(mlir::cast<mlir::TypeAttr>(attr).getValue());
                    return other && other.getName() == classType.getName();
                }))
            {
                return false;
            }

            classes++;
        }

        return classes >= 2;
    }

    // stored without a tag of its own (isFirstFieldDiscriminatedUnion, isClassesOnlyUnion)
    static bool isTaglessUnion(mlir_ts::UnionType unionType, mlir::Operation *inModule)
    {
        return isFirstFieldDiscriminatedUnion(unionType) || isClassesOnlyUnion(unionType, inModule);
    }

    // the type a field of `type` is stored as: a literal as its type, a union without a tag as its base
    mlir::Type fieldStorageType(mlir::Location location, mlir::Type type)
    {
        type = stripLiteralType(type);
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            mlir::Type baseType;
            if (!isUnionTypeNeedsTag(location, unionType, baseType))
            {
                return stripLiteralType(baseType);
            }
        }

        return type;
    }

    bool mergedShapesStoredAlike(mlir::Location location, mlir_ts::UnionType unionType, mlir_ts::TupleType mergedTuple)
    {
        auto mergedFields = mergedTuple.getFields();
        for (auto member : unionType.getTypes())
        {
            auto tuple = dyn_cast<mlir_ts::TupleType>(member);
            if (!tuple)
            {
                continue;
            }

            auto fields = tuple.getFields();
            if (fields.size() != mergedFields.size())
            {
                return false;
            }

            for (auto [field, mergedField] : llvm::zip(fields, mergedFields))
            {
                if (fieldStorageType(location, field.type) != fieldStorageType(location, mergedField.type))
                {
                    return false;
                }
            }
        }

        return true;
    }

    ExtendsResult appendInferTypeToContext(mlir::Location location, mlir::Type srcType, mlir_ts::InferType inferType, llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> &typeParamsWithArgs, bool useTupleType = false)
    {
        auto name = cast<mlir_ts::NamedGenericType>(inferType.getElementType()).getName().getValue();
        auto currentType = srcType;

        auto existType = typeParamsWithArgs.lookup(name);
        if (existType.second)
        {
            auto namedType = dyn_cast<mlir_ts::NamedGenericType>(existType.second);
            if (namedType && namedType.getName().getValue().compare(name) == 0)
            {
                // replace generic type
                typeParamsWithArgs[name].second = currentType;
            }
            else
            {
                if (useTupleType)
                {
                    SmallVector<mlir_ts::FieldInfo> fieldInfos;

                    if (auto tupleType = dyn_cast<mlir_ts::TupleType>(existType.second))
                    {
                        for (auto param : tupleType.getFields())
                        {
                            fieldInfos.push_back(param);
                        }
                    }
                    else
                    {
                        fieldInfos.push_back({mlir::Attribute(), existType.second, false, mlir_ts::AccessLevel::Public});    
                    }

                    fieldInfos.push_back({mlir::Attribute(), currentType, false, mlir_ts::AccessLevel::Public});

                    currentType = getTupleType(fieldInfos);                    
                }
                else
                {
                    auto defaultUnionType = getUnionType(location, existType.second, currentType);

                    LLVM_DEBUG(llvm::dbgs() << "\n!! existing type: " << existType.second << " default type: " << defaultUnionType
                                            << "\n";);

                    auto merged = false;
                    // (`s32[]` and `number[]`: numbers, #2090)
                    currentType = arrayIntegersWiden(existType.second, currentType) ? currentType
                                  : arrayIntegersWiden(currentType, existType.second)
                                      ? existType.second
                                      : findBaseType(existType.second, currentType, merged, defaultUnionType);
                }

                LLVM_DEBUG(llvm::dbgs() << "\n!! result type: " << currentType << "\n";);
                typeParamsWithArgs[name].second = currentType;
            }
        }
        else
        {
            // TODO: uncomment this line and find out what is the bug (+one more line)
            auto typeParam = std::make_shared<ts::TypeParameterDOM>(name.str());
            typeParamsWithArgs.insert({name, std::make_pair(typeParam, srcType)});
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! inferred type for '" << name << "' = [" << typeParamsWithArgs[name].second << "]\n";);

        return ExtendsResult::True;        
    }

    mlir::Type getAttributeType(mlir::Attribute attr)
    {
        if (!attr)
        {
            return mlir_ts::UnknownType::get(context);
        }

        if (isa<mlir::StringAttr>(attr))
        {
            return mlir_ts::StringType::get(context);
        }

        if (isa<mlir::FloatAttr>(attr))
        {
            return mlir_ts::NumberType::get(context);
        }

        if (isa<mlir::IntegerAttr>(attr))
        {
            return mlir_ts::NumberType::get(context);
        }

        if (auto typedAttr = dyn_cast<mlir::TypedAttr>(attr))
        {
            return typedAttr.getType();
        }

        return mlir_ts::UnknownType::get(context);
    }

    mlir::Type getFieldNames(mlir::Type srcType)
    { 
        llvm::SmallVector<mlir_ts::FieldInfo> destTupleFields;
        if (mlir::failed(getFields(srcType, destTupleFields)))
        {
            return mlir::Type();
        }

        SmallVector<mlir::Type> literalTypes;
        for (auto field : destTupleFields)
        {
            auto litType = field.id && isa<mlir::StringAttr>(field.id) 
                ? mlir_ts::LiteralType::get(field.id, mlir_ts::StringType::get(context))
                : getAttributeType(field.id);
            literalTypes.push_back(litType);
        }

        if (literalTypes.size() == 1)
        {
            return literalTypes.front();
        }

        if (literalTypes.size() == 0)
        {
            return mlir_ts::NeverType::get(context);
        }

        return getUnionType(literalTypes);    
    }

    mlir::Type getFieldTypeByIndexType(mlir::Type srcType, mlir::Type index)
    { 
        llvm::SmallVector<mlir_ts::FieldInfo> destTupleFields;
        if (mlir::failed(getFields(srcType, destTupleFields)))
        {
            return mlir::Type();
        }

        for (auto field : destTupleFields)
        {
            auto litType = field.id && isa<mlir::StringAttr>(field.id) 
                ? mlir_ts::LiteralType::get(field.id, mlir_ts::StringType::get(context))
                : getAttributeType(field.id);
            if (litType == index)
            {
                return field.type;
            }
        }

        return mlir_ts::NeverType::get(context);    
    }    

    mlir::LogicalResult getFields(mlir::Type srcTypeIn, llvm::SmallVector<mlir_ts::FieldInfo> &destTupleFields, bool noError = false)
    {       
        if (!srcTypeIn)
        {
            return mlir::failure();
        }

        auto srcType = stripValueType(srcTypeIn);

        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(srcType))
        {
            for (auto &fieldInfo : constTupleType.getFields())
            {
                destTupleFields.push_back(fieldInfo);
            }

            return mlir::success();
        }          
        else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(srcType))
        {
            for (auto &fieldInfo : tupleType.getFields())
            {
                destTupleFields.push_back(fieldInfo);
            }

            return mlir::success();
        }         
        else if (auto srcInterfaceType = dyn_cast<mlir_ts::InterfaceType>(srcType))
        {
            if (getInterfaceInfoByFullName)
            {
                if (auto srcInterfaceInfo = getInterfaceInfoByFullName(srcInterfaceType.getName().getValue()))
                {
                    if (mlir::succeeded(srcInterfaceInfo->getTupleTypeFields(destTupleFields, context)))
                    {
                        return mlir::success();
                    }
                }
            }

            return mlir::failure();
        } 
        else if (auto srcClassType = dyn_cast<mlir_ts::ClassType>(srcType))
        {
            for (auto &fieldInfo : cast<mlir_ts::ClassStorageType>(srcClassType.getStorageType()).getFields())
            {
                destTupleFields.push_back(fieldInfo);
            }       
            
            return mlir::success();         
        }         
        else if (auto srcClassStorageType = dyn_cast<mlir_ts::ClassStorageType>(srcType))
        {
            for (auto &fieldInfo : srcClassStorageType.getFields())
            {
                destTupleFields.push_back(fieldInfo);
            }

            return mlir::success();
        }
        else if (auto srcObjectType = dyn_cast<mlir_ts::ObjectType>(srcType))
        {
            // boxed object literal (see docs/object-literal-boxing-design.md): storage type
            // is the tuple/const-tuple it wraps, so look through and reuse that logic.
            return getFields(srcObjectType.getStorageType(), destTupleFields, noError);
        }
        else if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(srcType))
        {
            // TODO: do not break the order as it is used in Debug info
            destTupleFields.push_back({ MLIRHelper::TupleFieldName("data", context), mlir_ts::RefType::get(arrayType.getElementType()), false, mlir_ts::AccessLevel::Public });
            destTupleFields.push_back({ MLIRHelper::TupleFieldName(LENGTH_FIELD_NAME, context), mlir::IndexType::get(context), false, mlir_ts::AccessLevel::Public });
            return mlir::success();

        }
        else if (auto stringType = dyn_cast<mlir_ts::StringType>(srcType))
        {
            // TODO: do not break the order as it is used in Debug info
            destTupleFields.push_back({ MLIRHelper::TupleFieldName("data", context), mlir_ts::RefType::get(mlir_ts::CharType::get(context)), false, mlir_ts::AccessLevel::Public });
            destTupleFields.push_back({ MLIRHelper::TupleFieldName(LENGTH_FIELD_NAME, context), mlir::IndexType::get(context), false, mlir_ts::AccessLevel::Public });
            return mlir::success();

        }
        else if (auto optType = dyn_cast<mlir_ts::OptionalType>(srcType))
        {
            // TODO: do not break the order as it is used in Debug info
            destTupleFields.push_back({ MLIRHelper::TupleFieldName("value", context), optType.getElementType(), false, mlir_ts::AccessLevel::Public });
            destTupleFields.push_back({ MLIRHelper::TupleFieldName("hasValue", context), mlir_ts::BooleanType::get(context), false, mlir_ts::AccessLevel::Public });
            return mlir::success();
        }

        if (noError)
        {
            return mlir::failure();
        }

        LLVM_DEBUG(llvm::dbgs() << "!! getFields is not implemented for type [" << srcType << "]\n";);
        return mlir::failure();
    }

    mlir::LogicalResult getFieldTypes(mlir::Type srcType, llvm::SmallVector<mlir::Type> &destTupleTypes)
    {  
        llvm::SmallVector<mlir_ts::FieldInfo> destTupleFields;
        if (mlir::failed(getFields(srcType, destTupleFields)))
        {
            return mlir::failure();
        }

        for (auto fieldInfo : destTupleFields)
        {
            destTupleTypes.push_back(fieldInfo.type);
        }

        return mlir::success();
    }

    int getFieldIndexByFieldName(mlir::Type srcTypeIn, mlir::Attribute fieldName)
    {
        auto srcType = stripValueType(srcTypeIn);
        LLVM_DEBUG(llvm::dbgs() << "!! get index of field '" << fieldName << "' of '" << srcType << "'\n";);

        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(srcType))
        {
            return constTupleType.getIndex(fieldName);
        }          
        
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(srcType))
        {
            return tupleType.getIndex(fieldName);
        }

        return -1;
    }

    mlir::typescript::FieldInfo getFieldInfoByIndex(mlir::Type srcTypeIn, int index)
    {
        auto srcType = stripValueType(srcTypeIn);
        LLVM_DEBUG(llvm::dbgs() << "!! get #" << index << " of '" << srcType << "'\n";);

        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(srcType))
        {
            return constTupleType.getFieldInfo(index);
        }

        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(srcType))
        {
            return tupleType.getFieldInfo(index);
        }

        return mlir::typescript::FieldInfo();
    }

    mlir::Type getFieldTypeByFieldName(mlir::Type srcType, mlir::Attribute fieldName)
    {
        LLVM_DEBUG(llvm::dbgs() << "!! get type of field '" << fieldName << "' of '" << srcType << "'\n";);

        srcType = stripValueType(stripLiteralType(srcType));

        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(srcType))
        {
            auto index = constTupleType.getIndex(fieldName);
            if (index < 0)
            {
                return mlir::Type();
            }

            return constTupleType.getFieldInfo(index).type;
        }          
        
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(srcType))
        {
            auto index = tupleType.getIndex(fieldName);
            if (index < 0)
            {
                return mlir::Type();
            }

            return tupleType.getFieldInfo(index).type;
        }

        if (auto objectStorageType = dyn_cast<mlir_ts::ObjectStorageType>(srcType))
        {
            auto index = objectStorageType.getIndex(fieldName);
            if (index < 0)
            {
                return mlir::Type();
            }

            return objectStorageType.getFieldInfo(index).type;
        }

        // a generator/boxed-object return type (e.g. `function*`'s BoxAsObject
        // wrapper) is not itself a tuple - unwrap to its underlying storage type
        // (TupleType/ConstTupleType/ObjectStorageType) so structural constraint
        // matching (e.g. `TIter extends { next(): ... }`) can see its fields.
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(srcType))
        {
            return getFieldTypeByFieldName(objectType.getStorageType(), fieldName);
        }

        if (auto srcInterfaceType = dyn_cast<mlir_ts::InterfaceType>(srcType))
        {
            if (auto srcInterfaceInfo = getInterfaceInfoByFullName(srcInterfaceType.getName().getValue()))
            {
                auto fieldInfo = srcInterfaceInfo->findField(fieldName);
                if (fieldInfo)
                {
                    return fieldInfo->type;
                }

                if (auto strName = dyn_cast<mlir::StringAttr>(fieldName))
                {
                    auto methodInfo = srcInterfaceInfo->findMethod(strName);
                    if (methodInfo)
                    {
                        return methodInfo->funcType;
                    }
                }
            }

            return mlir::Type();
        }

        if (auto srcClassType = dyn_cast<mlir_ts::ClassType>(srcType))
        {
            if (auto srcClassInfo = getClassInfoByFullName(srcClassType.getName().getValue()))
            {
                auto foundField = false;
                auto fieldInfo = srcClassInfo->findField(fieldName, foundField);
                if (foundField)
                {
                    return fieldInfo.type;
                }

                if (auto strName = dyn_cast<mlir::StringAttr>(fieldName))
                {
                    auto methodInfo = srcClassInfo->findMethod(strName);
                    if (methodInfo)
                    {
                        return methodInfo->funcType;
                    }
                }
            }

            return mlir::Type();
        }

        // TODO: read fields info from class Array
        // TODO: sync it with getFields
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(srcType))
        {
            if (fieldName == MLIRHelper::TupleFieldName(LENGTH_FIELD_NAME, context))
            {
                return mlir_ts::NumberType::get(context);
            }

            // TODO: temp hack to support extends { readonly length: number; readonly [n: number]: ElementOfArray<A>; }
            if (fieldName == MLIRHelper::TupleFieldName(INDEX_ACCESS_GET_FIELD_NAME, context))
            {
                return mlir_ts::AnyType::get(context);
            }

            // TODO: temp hack to support extends { readonly length: number; readonly [n: number]: ElementOfArray<A>; }
            if (fieldName == MLIRHelper::TupleFieldName(INDEX_ACCESS_SET_FIELD_NAME, context))
            {
                return mlir_ts::AnyType::get(context);
            }

            // any other field (e.g. an extension method name like "push"/"pop") is not a data field of the array
            return mlir::Type();
        }

        // TODO: read fields info from class Array
        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(srcType))
        {
            if (fieldName == MLIRHelper::TupleFieldName(LENGTH_FIELD_NAME, context))
            {
                return mlir_ts::NumberType::get(context);
            }

            // TODO: temp hack to support extends { readonly length: number; readonly [n: number]: ElementOfArray<A>; }
            if (fieldName == MLIRHelper::TupleFieldName(INDEX_ACCESS_GET_FIELD_NAME, context))
            {
                return mlir_ts::AnyType::get(context);
            }

            // any other field (e.g. an extension method name like "push"/"pop") is not a data field of the array
            return mlir::Type();
        }

        // TODO: read data from String class
        if (auto stringType = dyn_cast<mlir_ts::StringType>(srcType))
        {
            if (fieldName == MLIRHelper::TupleFieldName(LENGTH_FIELD_NAME, context))
            {
                return mlir_ts::NumberType::get(context);
            }

            // any other field (e.g. a method name like "fromCharCode"/"charAt") is not a data field of String
            return mlir::Type();
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(srcType))
        {
            llvm::SmallVector<mlir::Type> types;
            for (auto &item : unionType.getTypes())
            {
                auto fieldType = getFieldTypeByFieldName(item, fieldName);
                if (fieldType)
                {
                    types.push_back(fieldType);
                }
            }

            if (types.size() == 0)
            {
                return mlir::Type();
            }

            return mlir_ts::UnionType::get(context, types);
        }        

        if (auto namedGenericType = dyn_cast<mlir_ts::NamedGenericType>(srcType))
        {
            auto typedAttr = dyn_cast<mlir::TypedAttr>(fieldName);
            // TODO: make common function
            auto fieldNameLiteralType = mlir_ts::LiteralType::get(fieldName, typedAttr && !isNoneType(typedAttr.getType()) ? typedAttr.getType() : mlir_ts::StringType::get(context));
            return mlir_ts::IndexAccessType::get(srcType, fieldNameLiteralType);
        }

        if (auto anyType = dyn_cast<mlir_ts::AnyType>(srcType))
        {
            return anyType;
        }        

        if (auto unknownType = dyn_cast<mlir_ts::UnknownType>(srcType))
        {
            // TODO: but in index type it should return "any"
            return mlir::Type();
        }          

        return mlir::Type();
    }

    ExtendsResult extendsTypeFuncTypes(mlir::Location location, mlir::Type srcType, mlir::Type extendType,
        llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> &typeParamsWithArgs, int skipSrcParams = 0)
    {
            auto srcParams = getParamsFromFuncRef(srcType);
            auto extParams = getParamsFromFuncRef(extendType);

            //auto srcIsVarArgs = getVarArgFromFuncRef(srcType);
            auto extIsVarArgs = getVarArgFromFuncRef(extendType);

            auto srcReturnType = getReturnTypeFromFuncRef(srcType);
            auto extReturnType = getReturnTypeFromFuncRef(extendType);

            // when srcType's leading (bound `this`) param is being skipped, the
            // constraint's own leading `this` placeholder (an OpaqueType standing
            // in for "any this type", e.g. a method-shaped generic constraint like
            // `{ next(): ... }`) must be skipped in lockstep - otherwise the two
            // param lists go out of alignment by one and every real param after it
            // is compared against the wrong slot (or a null past the end).
            auto skipExtParams = skipSrcParams > 0 && !extParams.empty() && mlir::isa<mlir_ts::OpaqueType>(extParams.front())
                ? 1 : 0;
            if (skipExtParams)
            {
                extParams = extParams.drop_front(skipExtParams);
            }

            return extendsTypeFuncTypes(location, srcParams, extParams, extIsVarArgs, srcReturnType, extReturnType, typeParamsWithArgs, skipSrcParams);
    }

    ExtendsResult extendsTypeFuncTypes(mlir::Location location, ArrayRef<mlir::Type> srcParams, ArrayRef<mlir::Type> extParams, bool extIsVarArgs, 
        mlir::Type srcReturnType, mlir::Type extReturnType,
        llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> &typeParamsWithArgs, int skipSrcParams = 0)
    {
        // `(...args: infer P) => any` (the library's Parameters<T>): P is the tuple of the parameters from there on, one
        // or none too - `Parameters<(p: P) => R>` is `[P]`. Merged in one by one, a single parameter was P itself (#1883)
        if (extIsVarArgs && !extParams.empty())
        {
            if (auto restInfer = dyn_cast<mlir_ts::InferType>(extParams.back()))
            {
                auto fixed = extParams.size() - 1;
                auto srcCount = srcParams.size() - skipSrcParams;
                auto result = extendsTypeFuncTypes(location, srcParams.take_front(skipSrcParams + std::min(fixed, srcCount)),
                                                   extParams.drop_back(), false, srcReturnType, extReturnType,
                                                   typeParamsWithArgs, skipSrcParams);
                if (result != ExtendsResult::True)
                {
                    return result;
                }

                SmallVector<mlir_ts::FieldInfo> rest;
                for (auto index = skipSrcParams + fixed; index < srcParams.size(); index++)
                {
                    rest.push_back({mlir::Attribute(), srcParams[index], false, mlir_ts::AccessLevel::Public});
                }

                return appendInferTypeToContext(location, getTupleType(rest), restInfer, typeParamsWithArgs);
            }
        }

        auto maxParams = std::max(srcParams.size() - skipSrcParams, extParams.size());
        for (auto index = 0; index < maxParams; index++)
        {
            auto srcParamType = (index < srcParams.size() - skipSrcParams) ? srcParams[index + skipSrcParams] : mlir::Type();
            auto extParamType = (index < extParams.size()) ? extParams[index] : extIsVarArgs ? extParams[extParams.size() - 1] : mlir::Type();
            // (a parameter the other signature does not have, which may be left out: `constructor(name: string = "n")`
            // is a `new () => object`, #2045)
            if (!extParamType && srcParamType && isa<mlir_ts::OptionalType>(srcParamType))
            {
                continue;
            }

            if (!extParamType)
            {
                return ExtendsResult::False;
            }

            auto isIndexAtExtVarArgs = extIsVarArgs && index >= extParams.size() - 1;

            auto useTupleWhenMergeTypes = isIndexAtExtVarArgs;
            if (auto inferType = dyn_cast<mlir_ts::InferType>(extParamType))
            {
                useTupleWhenMergeTypes = true;
                if (isIndexAtExtVarArgs && !srcParamType)
                {
                    // default empty tuple
                    SmallVector<mlir_ts::FieldInfo> fieldInfos;
                    srcParamType = getTupleType(fieldInfos);    
                }
            }

            if (isIndexAtExtVarArgs)
            {
                if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(extParamType))
                {
                    extParamType = arrayType.getElementType();
                }
            }

            // a function that takes a value or `undefined` (`(max = 3) => ...`) is one that is always given a value
            // (`{ c: (max: number) => void }`, #1506)
            if (auto optionalType = dyn_cast_or_null<mlir_ts::OptionalType>(srcParamType);
                optionalType && !isa<mlir_ts::OptionalType, mlir_ts::InferType, mlir_ts::UnionType>(extParamType))
            {
                srcParamType = optionalType.getElementType();
            }

            auto extendsResult = extendsType(location, srcParamType, extParamType, typeParamsWithArgs, useTupleWhenMergeTypes);
            if (extendsResult != ExtendsResult::True)
            {
                return extendsResult;
            }
        }      

        // compare return types; a function with no result is a void one (`setPos(x) { ... }` is a
        // `setPos(x): void`)
        auto isNoResult = [&](mlir::Type type) { return !type || isNoneType(type) || isa<mlir_ts::VoidType>(type); };
        if (isNoResult(srcReturnType) && isNoResult(extReturnType))
        {
            return ExtendsResult::True;
        }

        return extendsType(location, srcReturnType, extReturnType, typeParamsWithArgs);

    }

    // the `value` of what `next` of an iterator gives (an interface, an object or a class with `next`); null when it has none
    mlir::Type iteratorValueType(mlir::Type iteratorType)
    {
        auto nextType = getFieldTypeByFieldName(iteratorType, mlir::StringAttr::get(context, "next"));
        auto nextFuncType = dyn_cast_or_null<mlir_ts::FunctionType>(nextType ? stripOptionalType(nextType) : mlir::Type());
        if (!nextFuncType || nextFuncType.getNumResults() != 1)
        {
            return mlir::Type();
        }

        return getFieldTypeByFieldName(nextFuncType.getResult(0), mlir::StringAttr::get(context, "value"));
    }

    // what a `for...of` over a value of the type gives: an array's elements, a string's characters, the values of a
    // class's iterator (`[Symbol.iterator]()`, a Set's, a Map's); null for any other type
    mlir::Type iteratedElementType(mlir::Type type)
    {
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            return arrayType.getElementType();
        }

        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
        {
            return constArrayType.getElementType();
        }

        if (isa<mlir_ts::StringType>(stripLiteralType(type)))
        {
            return mlir_ts::StringType::get(context);
        }

        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            auto classInfo = getClassInfoByFullName ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
            auto *method = classInfo ? classInfo->findMethod(SYMBOL_ITERATOR) : nullptr;
            if (method && method->funcType && method->funcType.getNumResults() == 1)
            {
                return iteratorValueType(method->funcType.getResult(0));
            }
        }

        return mlir::Type();
    }

    // the pairs extendsInterfaceByMembers is comparing: an interface may name itself (`interface N { next?: N }`)
    SmallVector<std::pair<mlir::Type, mlir::Type>> comparedWithInterfaces;

    // An object (`{ n: 2.5 }`), or one of a class that does not name the interface, extends it when it has its members,
    // as it does a type literal of them (`M extends H` of `interface H { n: number }`, #1513)
    ExtendsResult extendsInterfaceByMembers(mlir::Location location, mlir::Type srcType, mlir_ts::InterfaceType interfaceType,
        llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> &typeParamsWithArgs)
    {
        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
        llvm::SmallVector<mlir_ts::FieldInfo> members;
        if (!interfaceInfo || interfaceInfo->hasNew || !interfaceInfo->accessors.empty() || !interfaceInfo->indexes.empty()
            || mlir::failed(interfaceInfo->getTupleTypeFields(members, context)))
        {
            return ExtendsResult::False;
        }

        std::pair<mlir::Type, mlir::Type> compared{srcType, interfaceType};
        if (llvm::is_contained(comparedWithInterfaces, compared))
        {
            return ExtendsResult::True;
        }

        comparedWithInterfaces.push_back(compared);
        auto result = ExtendsResult::True;
        for (auto &member : members)
        {
            auto fieldType = getFieldTypeByFieldName(srcType, member.id);
            if (!fieldType && member.isConditional)
            {
                continue;
            }

            auto memberType = member.isConditional ? stripOptionalType(member.type) : member.type;

            // a function of an interface takes the object as its `this` first, where an arrow in a field has none
            auto memberFuncType = dyn_cast_or_null<mlir_ts::FunctionType>(memberType);
            auto fieldFuncType = fieldType ? stripOptionalType(fieldType) : mlir::Type();
            if (memberFuncType && memberFuncType.getNumInputs() > 0 && isa<mlir_ts::OpaqueType>(memberFuncType.getInput(0))
                && fieldFuncType && isAnyFunctionType(fieldFuncType))
            {
                auto thisType = getFirstParamFromFuncRef(fieldFuncType);
                if (!thisType || !isa<mlir_ts::OpaqueType, mlir_ts::ObjectType, mlir_ts::ObjectStorageType,
                                      mlir_ts::ClassType, mlir_ts::ClassStorageType>(thisType))
                {
                    memberType = mlir_ts::FunctionType::get(context, memberFuncType.getInputs().drop_front(),
                                                            memberFuncType.getResults(), memberFuncType.isVarArg());
                }
            }

            result = fieldType && memberType ? extendsType(location, fieldType, memberType, typeParamsWithArgs) : ExtendsResult::False;
            if (!isTrue(result))
            {
                break;
            }
        }

        comparedWithInterfaces.pop_back();
        return isTrue(result) ? ExtendsResult::True : result;
    }

    // false of a union with a member that does not extend the type: an element's union is not distributed. True of any other
    // type, and where the type has an `infer`: extendsType answers
    bool allOfUnionExtends(mlir::Location location, mlir::Type srcType, mlir::Type extendType, llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> &typeParamsWithArgs)
    {
        auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(srcType);
        if (!unionType || srcType == extendType)
        {
            return true;
        }

        SmallVector<mlir_ts::InferType> inferTypes;
        getAllInferTypes(extendType, inferTypes);
        return !inferTypes.empty() || llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
            return isTrue(extendsType(location, member, extendType, typeParamsWithArgs)); });
    }

    // how many unions extendsType is asking member by member
    unsigned unionMembersInTest = 0;

    ExtendsResult extendsType(mlir::Location location, mlir::Type srcType, mlir::Type extendType, llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> &typeParamsWithArgs, bool useTupleWhenMergeTypes = false)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! is extending type: [ " << srcType << " ] extend type: [ " << extendType
                                << " ]\n";);        

        if (!extendType)
        {
            return ExtendsResult::False;
        }

        if (srcType == extendType)
        {
            return ExtendsResult::True;
        }

        // to support infer types
        if (auto inferType = dyn_cast<mlir_ts::InferType>(extendType))
        {
            return appendInferTypeToContext(location, srcType, inferType, typeParamsWithArgs, useTupleWhenMergeTypes);
        }

        // a @value interface is structural: it extends what a type literal of its fields does
        if (isa_and_nonnull<mlir_ts::ValueType>(srcType) || isa<mlir_ts::ValueType>(extendType))
        {
            return extendsType(location, stripValueType(srcType), stripValueType(extendType), typeParamsWithArgs,
                               useTupleWhenMergeTypes);
        }

        if (auto anyType = dyn_cast_or_null<mlir_ts::AnyType>(srcType))
        {
            SmallVector<mlir_ts::InferType> inferTypes;
            getAllInferTypes(extendType, inferTypes);
            for (auto inferType : inferTypes)
            {
                appendInferTypeToContext(location, mlir_ts::UnknownType::get(context), inferType, typeParamsWithArgs, useTupleWhenMergeTypes);
            }

            // TODO: add all infer types in extends to "unknown"
            return ExtendsResult::Any;
        }        

        if (auto neverType = dyn_cast_or_null<mlir_ts::NeverType>(srcType))
        {
            SmallVector<mlir_ts::InferType> inferTypes;
            getAllInferTypes(extendType, inferTypes);
            for (auto inferType : inferTypes)
            {
                appendInferTypeToContext(location, mlir_ts::NeverType::get(context), inferType, typeParamsWithArgs, useTupleWhenMergeTypes);
            }

            // TODO: add all infer types in extends to "never"
            return ExtendsResult::Never;
        }        

        if (auto neverType = dyn_cast<mlir_ts::NeverType>(extendType))
        {
            return ExtendsResult::False;
        }        

        // `{}`: any value but null and undefined
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(extendType);
            tupleType && tupleType.getFields().empty()
            && isa_and_nonnull<mlir_ts::UndefinedType, mlir_ts::NullType, mlir_ts::OptionalType>(srcType))
        {
            return ExtendsResult::False;
        }

        if (auto unknownType = dyn_cast<mlir_ts::UnknownType>(extendType))
        {
            return ExtendsResult::True;
        }

        if (auto anyType = dyn_cast<mlir_ts::AnyType>(extendType))
        {
            return ExtendsResult::True;
        }

        // `undefined extends V` of a V that may be undefined (`number | undefined`, held as an optional type): true; another
        // type extends it if it extends its element, an optional one if its element does (#1989: it was false)
        if (auto optionalExtendType = dyn_cast<mlir_ts::OptionalType>(extendType))
        {
            if (isa_and_nonnull<mlir_ts::UndefinedType>(srcType))
            {
                return ExtendsResult::True;
            }

            auto srcOptionalType = dyn_cast_or_null<mlir_ts::OptionalType>(srcType);
            return extendsType(location, srcOptionalType ? srcOptionalType.getElementType() : srcType,
                               optionalExtendType.getElementType(), typeParamsWithArgs, useTupleWhenMergeTypes);
        }

        auto isOptional = false;
        if (auto optType = dyn_cast_or_null<mlir_ts::OptionalType>(srcType)) {
            isOptional = true;
            srcType = optType.getElementType();
        }

        if (!srcType)
        {
            return ExtendsResult::False;
        }        

        // a union extends what each of its members does (`1 | 2` of a `K extends string | number`, #3032). Not where types are
        // inferred from it: each member would be asked in turn
        // (types that name themselves, `V = number | ((...a: V[]) => V)`, ask for themselves again: no deeper than a few)
        if (auto srcUnionType = dyn_cast<mlir_ts::UnionType>(srcType); srcUnionType && unionMembersInTest < 4)
        {
            SmallVector<mlir_ts::InferType> inferTypes;
            getAllInferTypes(extendType, inferTypes);
            if (inferTypes.empty())
            {
                unionMembersInTest++;
                auto allExtend = llvm::all_of(srcUnionType.getTypes(), [&](mlir::Type member) {
                    return extendsType(location, member, extendType, typeParamsWithArgs) == ExtendsResult::True; });
                unionMembersInTest--;
                if (allExtend)
                {
                    return ExtendsResult::True;
                }
            }
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(extendType))
        {
            auto falseResult = ExtendsResult::False;
            auto pred = [&](auto &item) { 
                auto unionExtResult = extendsType(location, srcType, item, typeParamsWithArgs);
                if (unionExtResult == ExtendsResult::Never)
                {
                    falseResult = unionExtResult;
                }                

                return isTrue(unionExtResult); 
            };
            auto types = unionType.getTypes();
            return std::find_if(types.begin(), types.end(), pred) != types.end() ? ExtendsResult::True : falseResult;
        }

        // an object type (object-literal references, `T extends { next(): ... }`): its fields, as a tuple's are matched
        if (auto objectExtendType = dyn_cast<mlir_ts::ObjectType>(extendType))
        {
            if (auto storageTuple = dyn_cast<mlir_ts::TupleType>(objectExtendType.getStorageType()))
            {
                if (srcType == extendType)
                {
                    return ExtendsResult::True;
                }

                return extendsType(location, srcType, storageTuple, typeParamsWithArgs);
            }
        }

        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(extendType))
        {
            auto falseResult = ExtendsResult::False;
            llvm::SmallVector<mlir_ts::FieldInfo> srcFields;
            auto hasSrcFields = mlir::succeeded(getFields(srcType, srcFields, true));
            auto index = -1;
            auto pred = [&](auto &item) {
                index++;
                // unnamed (positional) tuple element - e.g. `T extends [number, string]` -
                // match srcType's field at the same position rather than by name.
                auto fieldType = item.id
                    ? getFieldTypeByFieldName(srcType, item.id)
                    : (hasSrcFields && (size_t)index < srcFields.size() ? srcFields[index].type : mlir::Type());
                // a field the type has not got (`number extends { v: infer U }`) is not matched by an `infer`: it took
                // nothing for its type and said true (`{ v: any }` still is: an alias may name itself through it)
                if (!fieldType && isa<mlir_ts::InferType>(item.type))
                {
                    return false;
                }

                // (a union in a tuple is not distributed: all of it extends the element's type, `[string | string[]] extends
                // [string[]]` is false - one member of it was enough, #2123. Nor one in a named field, `{ r: "a" | "b" } extends { r: T[] }`, #3050)
                if (!allOfUnionExtends(location, fieldType, item.type, typeParamsWithArgs))
                {
                    return false;
                }

                auto fieldExtResult = extendsType(location, fieldType, item.type, typeParamsWithArgs);
                if (fieldExtResult == ExtendsResult::Never)
                {
                    falseResult = fieldExtResult;
                }

                return isTrue(fieldExtResult);
            };
            return std::all_of(tupleType.getFields().begin(), tupleType.getFields().end(), pred) ? ExtendsResult::True : falseResult;
        }

        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(extendType))
        {
            auto falseResult = ExtendsResult::False;
            llvm::SmallVector<mlir_ts::FieldInfo> srcFields;
            auto hasSrcFields = mlir::succeeded(getFields(srcType, srcFields, true));
            auto index = -1;
            auto pred = [&](auto &item) {
                index++;
                // unnamed (positional) tuple element - same as the TupleType case above.
                auto fieldType = item.id
                    ? getFieldTypeByFieldName(srcType, item.id)
                    : (hasSrcFields && (size_t)index < srcFields.size() ? srcFields[index].type : mlir::Type());
                // a field the type has not got (`number extends { v: infer U }`) is not matched by an `infer`: it took
                // nothing for its type and said true (`{ v: any }` still is: an alias may name itself through it)
                if (!fieldType && isa<mlir_ts::InferType>(item.type))
                {
                    return false;
                }

                // (a union in a tuple is not distributed: all of it extends the element's type, `[string | string[]] extends
                // [string[]]` is false - one member of it was enough, #2123. Nor one in a named field, `{ r: "a" | "b" } extends { r: T[] }`, #3050)
                if (!allOfUnionExtends(location, fieldType, item.type, typeParamsWithArgs))
                {
                    return false;
                }

                auto fieldExtResult = extendsType(location, fieldType, item.type, typeParamsWithArgs);
                if (fieldExtResult == ExtendsResult::Never)
                {
                    falseResult = fieldExtResult;
                }

                return isTrue(fieldExtResult);
            };
            return std::all_of(constTupleType.getFields().begin(), constTupleType.getFields().end(), pred) ? ExtendsResult::True : falseResult;
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(srcType))
        {
            if (auto litExt = dyn_cast<mlir_ts::LiteralType>(extendType))
            {
                return ExtendsResult::False;
            }

            // (`1` is held as an integer: a number all the same, #3032)
            if (isa<mlir_ts::NumberType>(extendType) && isa<mlir::IntegerType, mlir::FloatType>(literalType.getElementType())
                && !literalType.getElementType().isInteger(1))
            {
                return ExtendsResult::True;
            }

            return extendsType(location, literalType.getElementType(), extendType, typeParamsWithArgs);
        }

        if (auto srcArray = dyn_cast<mlir_ts::ArrayType>(srcType))
        {
            if (auto extArray = dyn_cast<mlir_ts::ArrayType>(extendType))
            {
                // (a tuple of one element is held as an array: `[T] extends [string]`)
                if (!allOfUnionExtends(location, srcArray.getElementType(), extArray.getElementType(), typeParamsWithArgs))
                {
                    return ExtendsResult::False;
                }

                return extendsType(location, srcArray.getElementType(), extArray.getElementType(), typeParamsWithArgs);
            }
        }

        if (auto srcArray = dyn_cast<mlir_ts::ConstArrayType>(srcType))
        {
            if (auto extArray = dyn_cast<mlir_ts::ArrayType>(extendType))
            {
                // (a tuple of one element is held as an array: `[T] extends [string]`)
                if (!allOfUnionExtends(location, srcArray.getElementType(), extArray.getElementType(), typeParamsWithArgs))
                {
                    return ExtendsResult::False;
                }

                return extendsType(location, srcArray.getElementType(), extArray.getElementType(), typeParamsWithArgs);
            }
        }

        // a tuple (`[number, string]`, its elements unnamed - not an object's fields) extends an array whose element
        // each of its elements extends (`A extends unknown[]` inferred as a tuple, TSLANG 184)
        if (auto srcTuple = dyn_cast<mlir_ts::TupleType>(srcType))
        {
            auto extArray = dyn_cast<mlir_ts::ArrayType>(extendType);
            if (extArray && srcTuple.size() > 0
                && llvm::all_of(srcTuple.getFields(), [](mlir_ts::FieldInfo field) { return !field.id; }))
            {
                for (auto field : srcTuple.getFields())
                {
                    auto result = extendsType(location, field.type, extArray.getElementType(), typeParamsWithArgs);
                    if (result != ExtendsResult::True)
                    {
                        return result;
                    }
                }

                return ExtendsResult::True;
            }
        }

        // Special case when we have string type (widen from Literal Type)
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(extendType))
        {
            return extendsType(location, srcType, literalType.getElementType(), typeParamsWithArgs);
        }        

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(srcType))
        {
            auto falseResult = ExtendsResult::False;
            auto pred = [&](auto &item) { 
                auto unionExtResult = extendsType(location, item, extendType, typeParamsWithArgs);
                if (unionExtResult == ExtendsResult::Never)
                {
                    falseResult = unionExtResult;
                }                

                return isTrue(unionExtResult); 
            };
            auto types = unionType.getTypes();
            auto foundResult = std::find_if(types.begin(), types.end(), pred) != types.end() ? ExtendsResult::True : falseResult;
            if (isOptional && foundResult == falseResult)
            {
                auto undefType = mlir_ts::UndefinedType::get(srcType.getContext());
                foundResult = pred(undefType) ? ExtendsResult::True : falseResult;
            }

            return foundResult;
        }

        // seems it is generic interface
        if (auto srcInterfaceType = dyn_cast<mlir_ts::InterfaceType>(srcType))
        {
            if (auto extInterfaceType = dyn_cast<mlir_ts::InterfaceType>(extendType))
            {
                if (auto srcInterfaceInfo = getInterfaceInfoByFullName(srcInterfaceType.getName().getValue()))
                {
                    if (auto extInterfaceInfo = getInterfaceInfoByFullName(extInterfaceType.getName().getValue()))
                    {
                        if (srcInterfaceInfo->originInterfaceType 
                            && extInterfaceInfo->originInterfaceType 
                            && srcInterfaceInfo->originInterfaceType == extInterfaceInfo->originInterfaceType)
                        {
                            LLVM_DEBUG(llvm::dbgs() << "\n!! origin type for interfaces '" << srcInterfaceInfo->originInterfaceType << "' & '" << extInterfaceInfo->originInterfaceType << "'\n";);

                            if (auto genericInterface = getGenericInterfaceInfoByFullName(srcInterfaceInfo->originInterfaceType.getName().getValue()))
                            {
                                for (auto &typeParam : genericInterface->typeParams)
                                {
                                    auto name = typeParam->getName();
                                    auto srcFound = srcInterfaceInfo->typeParamsWithArgs.find(name);
                                    auto extFound = extInterfaceInfo->typeParamsWithArgs.find(name);
                                    if (srcFound != srcInterfaceInfo->typeParamsWithArgs.end() && 
                                        extFound != extInterfaceInfo->typeParamsWithArgs.end())
                                    {
                                        auto srcType = srcFound->getValue().second;
                                        auto extType = extFound->getValue().second;

                                        return extendsType(location, srcType, extType, typeParamsWithArgs);
                                    }
                                    else
                                    {
                                        return ExtendsResult::False;
                                    }
                                }
                            }

                            // default behavior - false, because something is different
                            return ExtendsResult::False;
                        }
                    }
                }
            }
        }

        // (before the class's own: a Set names no Iterable)
        // an array, a string or a class with an iterator (a Set, a Map) extends an iterator interface (the default
        // library's `Iterable<T>`, an object with `next`) by its element, as it is given to one (castIterableToIterator):
        // `C extends Iterable<infer E> ? E : never` of a `number[]` or a `Set<string>` was never (#1910)
        if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(extendType))
        {
            if (auto wantedElement = iteratorValueType(ifaceType))
            {
                if (auto givenElement = iteratedElementType(srcType))
                {
                    return extendsType(location, givenElement, wantedElement, typeParamsWithArgs, useTupleWhenMergeTypes);
                }
            }
        }

        if (auto srcClassType = dyn_cast<mlir_ts::ClassType>(srcType))
        {
            if (auto extClassType = dyn_cast<mlir_ts::ClassType>(extendType))
            {
                if (auto srcClassInfo = getClassInfoByFullName(srcClassType.getName().getValue()))
                {
                    if (auto extClassInfo = getClassInfoByFullName(extClassType.getName().getValue()))
                    {
                        if (srcClassInfo->originClassType 
                            && extClassInfo->originClassType
                            && srcClassInfo->originClassType == extClassInfo->originClassType)
                        {
                            LLVM_DEBUG(llvm::dbgs() << "\n!! origin type for class '" << srcClassInfo->originClassType << "' & '" << extClassInfo->originClassType << "'\n";);

                            if (auto genericClass = getGenericClassInfoByFullName(srcClassInfo->originClassType.getName().getValue()))
                            {
                                // every type argument has to extend, not only the first:
                                // Pair<number, number> is not a Pair<number, string>
                                auto result = ExtendsResult::True;
                                for (auto &typeParam : genericClass->typeParams)
                                {
                                    auto name = typeParam->getName();
                                    auto srcFound = srcClassInfo->typeParamsWithArgs.find(name);
                                    auto extFound = extClassInfo->typeParamsWithArgs.find(name);
                                    if (srcFound == srcClassInfo->typeParamsWithArgs.end() ||
                                        extFound == extClassInfo->typeParamsWithArgs.end())
                                    {
                                        return ExtendsResult::False;
                                    }

                                    auto srcType = srcFound->getValue().second;
                                    auto extType = extFound->getValue().second;

                                    auto argResult = extendsType(location, srcType, extType, typeParamsWithArgs);
                                    if (!isTrue(argResult))
                                    {
                                        return argResult;
                                    }

                                    if (argResult == ExtendsResult::Any)
                                    {
                                        result = argResult;
                                    }
                                }

                                return result;
                            }

                            // default behavior - false, because something is different
                            return ExtendsResult::False;
                        }
                    }
                }
            }
        }

        if (isAnyFunctionType(srcType) && isAnyFunctionType(extendType))
        {
            auto thisType = getFirstParamFromFuncRef(srcType);
            auto skipFirst = thisType && (mlir::isa<mlir_ts::OpaqueType>(thisType) 
                || mlir::isa<mlir_ts::ClassType>(thisType) 
                || mlir::isa<mlir_ts::ClassStorageType>(thisType) 
                || mlir::isa<mlir_ts::ObjectType>(thisType) 
                || mlir::isa<mlir_ts::ObjectStorageType>(thisType));

            return extendsTypeFuncTypes(location, srcType, extendType, typeParamsWithArgs, skipFirst ? 1 : 0);
        }

        // a class value (`typeof C`, and `new (...) => C` with `C` a class, MLIRGenImpl::getConstructorType) makes
        // the class it is of: against a constructor type it is matched as the class is (`T extends Constructor<V,
        // infer P>`), and against another class value by the classes (`T extends Constructor<Point>` given `Point`)
        if (auto srcClassValueType = dyn_cast<mlir_ts::ClassValueType>(srcType);
            srcClassValueType && isa<mlir_ts::ConstructFunctionType, mlir_ts::ClassValueType>(extendType))
        {
            return extendsType(location, srcClassValueType.getClassType(), extendType, typeParamsWithArgs,
                               useTupleWhenMergeTypes);
        }

        if (auto extendClassValueType = dyn_cast<mlir_ts::ClassValueType>(extendType);
            extendClassValueType && isa<mlir_ts::ClassType>(srcType))
        {
            return extendsType(location, srcType, extendClassValueType.getClassType(), typeParamsWithArgs,
                               useTupleWhenMergeTypes);
        }

        if (auto constructType = dyn_cast<mlir_ts::ConstructFunctionType>(extendType))
        {
            if (auto srcClassType = dyn_cast<mlir_ts::ClassType>(srcType))
            {
                if (auto srcClassInfo = getClassInfoByFullName(srcClassType.getName().getValue()))
                {
                    // find constructor type
                    auto constrMethod = srcClassInfo->findMethod(CONSTRUCTOR_NAME);
                    if (!constrMethod)
                    {
                        // a class without a constructor of its own is made by `new A()`
                        auto defaultConstrType = mlir_ts::FunctionType::get(
                            srcClassType.getContext(), {srcClassInfo->classType}, {srcClassInfo->classType}, false);
                        return extendsTypeFuncTypes(location, defaultConstrType, extendType, typeParamsWithArgs, 1/*because of this param*/);
                    }

                    auto constrWithRetType = mlir_ts::FunctionType::get(
                        constrMethod->funcType.getContext(), 
                        constrMethod->funcType.getInputs(), 
                        {srcClassInfo->classType}, 
                        constrMethod->funcType.isVarArg());
                    return extendsTypeFuncTypes(location, constrWithRetType, extendType, typeParamsWithArgs, 1/*because of this param*/);
                }
            }

            return ExtendsResult::False;
        }

        if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(srcType))
        {
            auto interfaceInfo = getInterfaceInfoByFullName(ifaceType.getName().getValue());
            // an interface not declared yet (a constraint reading one being declared, `circularDeclaredPropertyAccess`):
            // nothing is known to extend through it
            if (!interfaceInfo)
            {
                return ExtendsResult::False;
            }

            auto falseResult = ExtendsResult::False;
            for (auto extend : interfaceInfo->extends)
            {
                auto extResult = extendsType(location, extend.second->interfaceType, extendType, typeParamsWithArgs);
                if (isTrue(extResult))
                {
                    return extResult;
                }

                if (extResult == ExtendsResult::Never)
                {
                    falseResult = ExtendsResult::Never;
                }                
            }

            return falseResult;
        }

        // `object`, TypeScript's anything but a primitive: a class object, an interface, an array too (a mixin's `<T extends
        // new (...a: any[]) => object>` given a class was "not all generic types can be identified", #2045)
        if (auto objType = dyn_cast<mlir_ts::ObjectType>(extendType);
            objType && isa<mlir_ts::AnyType>(objType.getStorageType())
            && isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ArrayType, mlir_ts::ConstArrayType>(srcType))
        {
            return ExtendsResult::True;
        }

        if (auto classType = dyn_cast<mlir_ts::ClassType>(srcType))
        {
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            // a class still being declared has no info yet
            if (!classInfo)
            {
                return ExtendsResult::False;
            }

            auto falseResult = ExtendsResult::False;
            for (auto extend : classInfo->baseClasses)
            {
                auto extResult = extendsType(location, extend->classType, extendType, typeParamsWithArgs);
                if (extResult == ExtendsResult::True)
                {
                    return ExtendsResult::True;
                }

                if (extResult == ExtendsResult::Never)
                {
                    falseResult = ExtendsResult::Never;
                }                  
            }

            if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(extendType))
            {
                for (auto extend : classInfo->implements)
                {
                    auto extResult = extendsType(location, extend.interface->interfaceType, extendType, typeParamsWithArgs);
                    if (isTrue(extResult))
                    {
                        return extResult;
                    }

                    if (extResult == ExtendsResult::Never)
                    {
                        falseResult = ExtendsResult::Never;
                    }                
                }                

                // ...or it has the members without saying `implements`
                if (isTrue(extendsInterfaceByMembers(location, srcType, ifaceType, typeParamsWithArgs)))
                {
                    return ExtendsResult::True;
                }
            }

            return falseResult;
        }

        if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(extendType))
        {
            auto srcObjectType = dyn_cast<mlir_ts::ObjectType>(srcType);
            if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(srcType)
                || (srcObjectType && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(srcObjectType.getStorageType())))
            {
                return extendsInterfaceByMembers(location, srcType, ifaceType, typeParamsWithArgs);
            }
        }

        if (auto objType = dyn_cast<mlir_ts::ObjectType>(extendType))
        {
            if (isa<mlir_ts::AnyType>(objType.getStorageType()))
            {
                return (isa<mlir_ts::TupleType>(srcType) || isa<mlir_ts::ConstTupleType>(srcType) || isa<mlir_ts::ObjectType>(srcType)) 
                    ? ExtendsResult::True : ExtendsResult::False;
            }
        }        

        // TODO: do we need to check types inside?
        if ((isa<mlir_ts::TypePredicateType>(srcType) || isa<mlir_ts::BooleanType>(srcType))
            && (isa<mlir_ts::TypePredicateType>(extendType) || isa<mlir_ts::BooleanType>(extendType)))
        {
            return ExtendsResult::True;
        }        

        // TODO: finish Function Types, etc
        LLVM_DEBUG(llvm::dbgs() << "\n!! extendsType [FALSE]\n";);
        return ExtendsResult::False;
    }

    mlir::Type getFirstNonNullUnionType(mlir_ts::UnionType unionType)
    {
        for (auto itemType : unionType.getTypes())
        {
            if (isa<mlir_ts::NullType>(itemType))
            {
                continue;
            }

            return itemType;
        }

        return mlir::Type();
    }

    // Union Type logic to merge types
    struct UnionTypeProcessContext
    {
        UnionTypeProcessContext() = default;

        bool isUndefined;
        bool isNullable;
        bool isAny;
        mlir::SmallPtrSet<mlir::Type, 2> types;
        mlir::SmallPtrSet<mlir::Type, 2> literalTypes;
    };

    mlir::LogicalResult processUnionTypeItem(mlir::Type type, UnionTypeProcessContext &unionContext)
    {
        if (isa<mlir_ts::UndefinedType>(type))
        {
            unionContext.isUndefined = true;
            return mlir::success();
        }

        if (isa<mlir_ts::NullType>(type))
        {
            unionContext.isNullable = true;
            return mlir::success();
        }            

        if (isa<mlir_ts::AnyType>(type))
        {
            unionContext.isAny = true;
            return mlir::success();
        }

        if (isa<mlir_ts::NeverType>(type))
        {
            return mlir::success();
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            unionContext.literalTypes.insert(literalType);
            return mlir::success();
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            if (unionContext.isUndefined)
            {
                // its element as a member like any other: a union in it (`Hit | null`, the optional a
                // @value type's `T | null` is) gives its members, not itself as one - `h ?? find(3)`
                // was typed `Hit | (Hit | null)`, and failed
                return processUnionTypeItem(optionalType.getElementType(), unionContext);
            }
            else
            {
                unionContext.types.insert(optionalType);
            }

            return mlir::success();
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            if (mlir::succeeded(processUnionType(unionType, unionContext)))
            {
                return mlir::success();
            }
        }

        unionContext.types.insert(type);
        return mlir::success();
    }

    mlir::LogicalResult processUnionType(mlir_ts::UnionType unionType, UnionTypeProcessContext &unionContext)
    {
        for (auto type : unionType.getTypes())
        {
            processUnionTypeItem(type, unionContext);
        }

        return mlir::success();
    }

    // whether the two are records whose fields have other names (`{ type: string }` and `{ href: string }`)
    static bool areOfOtherFields(mlir::Type type1, mlir::Type type2)
    {
        auto fieldsOf = [](mlir::Type type) {
            auto tupleType = dyn_cast<mlir_ts::TupleType>(type);
            auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type);
            return tupleType ? tupleType.getFields() : constTupleType ? constTupleType.getFields() : mlir::ArrayRef<mlir_ts::FieldInfo>();
        };

        return llvm::any_of(llvm::zip(fieldsOf(type1), fieldsOf(type2)), [](auto pair) {
            auto left = dyn_cast_or_null<mlir::StringAttr>(std::get<0>(pair).id);
            auto right = dyn_cast_or_null<mlir::StringAttr>(std::get<1>(pair).id);
            return left && right && left != right;
        });
    }

    mlir::Type getUnionType(mlir::Location location, mlir::Type type1, mlir::Type type2, bool mergeLiterals = true, bool mergeTypes = true)
    {
        // (one record can be cast to another of as many fields alike, whatever their names are: both are kept)
        auto keepsBoth = areOfOtherFields(type1, type2);
        if (!keepsBoth && canCastFromTo(location, type1, type2))
        {
            return type2;
        }

        if (!keepsBoth && canCastFromTo(location, type2, type1))
        {
            return type1;
        }

        mlir::SmallVector<mlir::Type> types;
        types.push_back(type1);
        types.push_back(type2);
        return getUnionTypeWithMerge(location, types, mergeLiterals, mergeTypes);
    }

    // A type whose value is one pointer that is null when it holds null: it absorbs `| null`.
    static bool isNullAbsorbingType(mlir::Type type)
    {
        return isa<mlir_ts::ClassType, mlir_ts::StringType, mlir_ts::ArrayType, mlir_ts::ObjectType, mlir_ts::OpaqueType,
                   mlir_ts::GpuArrayType, mlir_ts::NpuArrayType>(type);
    }

    // A union whose members, null aside, all absorb null (`A | B | null`, `string | A | null`): stored
    // without a null member, its value is null exactly when its value's pointer is null, whichever
    // member's tag it carries.
    bool isNullAbsorbingUnion(mlir_ts::UnionType unionType)
    {
        return llvm::all_of(unionType.getTypes(), [](mlir::Type type) {
            return isa<mlir_ts::NullType>(type) || isNullAbsorbingType(type);
        });
    }

    // A nullable type (string, a class) holds null in its own pointer, so null goes away beside it:
    // `Class | null` is stored as the class. So does a union of several such types - null is a null
    // pointer in whichever member. Only a member that cannot hold null (a number: 0 is not null)
    // makes null a member of its own. The type still says `| null` under strict null checks, which
    // is what allows or refuses assigning null; this is about how the value is stored.
    bool needsNullMember(mlir::ArrayRef<mlir::Type> types)
    {
        auto nonNull = llvm::count_if(types, [](mlir::Type type) { return !isa<mlir_ts::NullType>(type); });
        return nonNull > 1 && !llvm::all_of(types, [](mlir::Type type) {
            return isa<mlir_ts::NullType>(type) || isNullAbsorbingType(type);
        });
    }

    // TODO: review all union merge logic
    mlir::Type getUnionTypeMergeTypes(mlir::Location location, UnionTypeProcessContext &unionContext, bool mergeLiterals = true, bool mergeTypes = true, bool disableStrickNullCheck = false)
    {
        // `T | undefined` of a T that is optional already (`number | undefined` given for T): that optional, not an
        // optional of it - the library's ObjectDictionary<number | undefined> read each value as undefined, and a
        // `Box<number | undefined>` ran out of memory (#1865)
        auto optionalOf = [](mlir::Type type) -> mlir::Type {
            return isa<mlir_ts::OptionalType>(type) ? type : mlir::Type(mlir_ts::OptionalType::get(type));
        };

        // merge types with literal types
        for (auto literalType : unionContext.literalTypes)
        {
            if (mergeLiterals)
            {
                auto baseType = mlir::cast<mlir_ts::LiteralType>(literalType).getElementType();
                if (unionContext.types.count(baseType))
                {
                    continue;
                }

                unionContext.types.insert(baseType);
            }
            else
            {
                if (unionContext.types.count(literalType))
                {
                    continue;
                }

                unionContext.types.insert(literalType);
            }
        }

        auto isAllValueTypes = true;
        auto isAllLiteralTypes = true;

        mlir::SmallVector<mlir::Type> typesAll;
        for (auto type : unionContext.types)
        {
            typesAll.push_back(type);
            // a @value type with null is not a union with a null member: how it is stored is its own
            // (`T | null`, docs/superpowers/specs/2026-10-24-value-types-design.md "Missing values").
            // A class value (`typeof A | null`) is four pointers with no null of its own, as a number has
            // none: dropped, null was stored as a class value, an invalid cast from a pointer
            isAllValueTypes &= (isValueType(type) && !isa<mlir_ts::ValueType>(type)) || isa<mlir_ts::ClassValueType>(type);
            isAllLiteralTypes &= isa<mlir_ts::LiteralType>(type);
        }

        if ((isAllValueTypes || isAllLiteralTypes) && unionContext.isNullable)
        {
            // return null type back
            typesAll.push_back(getNullType());
        }

        if (typesAll.size() == 1)
        {
            auto resType = typesAll.front();

            // a @value type that may be missing, under strict null checks or not
            // (docs/superpowers/specs/2026-10-24-value-types-design.md "Missing values")
            if (auto valueType = dyn_cast<mlir_ts::ValueType>(resType); valueType && (unionContext.isNullable || unionContext.isUndefined))
            {
                return getMissingValueType(valueType);
            }

            // the null the checker needs goes in before undefined wraps the type: undefined makes it
            // optional, it must not take the null away - `string | null | undefined` accepts null as
            // `string | null` does
            if (compileOptions.strictNullChecks && !disableStrickNullCheck && unionContext.isNullable
                && !isa<mlir_ts::NullType>(resType))
            {
                // (flattened: the type may be a union already, `[null, undefined, "abc", 1.5]`'s elements, and a
                // union in a union is one nothing can be stored in, #1809)
                // (only then: normalizing puts null first, and `string | null` is written so in the messages)
                if (isa<mlir_ts::UnionType, mlir_ts::OptionalType>(resType))
                {
                    mlir::SmallVector<mlir::Type> withNull{resType, getNullType()};
                    resType = normalizeUnionType(withNull);
                }
                else
                {
                    resType = mlir_ts::UnionType::get(context, {resType, getNullType()});
                }
            }

            if (unionContext.isUndefined)
            {
                return optionalOf(resType);
            }

            return resType;
        }

        // merge types
        auto doNotMergeLiterals = !mergeLiterals && isAllLiteralTypes;
        if (mergeTypes && !doNotMergeLiterals)
        {
            mlir::SmallVector<mlir::Type> mergedTypesAll;
            this->mergeTypes(location, typesAll, mergedTypesAll);

            if (unionContext.isNullable
                && ((compileOptions.strictNullChecks && !disableStrickNullCheck) || needsNullMember(mergedTypesAll)))
            {
                mergedTypesAll.push_back(getNullType());
            }

            mlir::Type retType = mergedTypesAll.size() == 1 ? mergedTypesAll.front() : getUnionType(mergedTypesAll);
            if (unionContext.isUndefined)
            {
                return optionalOf(retType);
            }

            return retType;
        }

        if (unionContext.isNullable
            && ((compileOptions.strictNullChecks && !disableStrickNullCheck) || needsNullMember(typesAll)))
        {
            typesAll.push_back(getNullType());
        }

        mlir::Type retType = typesAll.size() == 1 ? typesAll.front() : getUnionType(typesAll);
        if (unionContext.isUndefined)
        {
            return optionalOf(retType);
        }

        return retType;
    }

    void detectTypeForGroupOfTypes(mlir::ArrayRef<mlir::Type> types, UnionTypeProcessContext &unionContext)
    {
        // check if type is nullable or undefinable
        for (auto type : types)
        {
            if (isa<mlir_ts::UndefinedType>(type) || isa<mlir_ts::OptionalType>(type))
            {
                unionContext.isUndefined = true;
                continue;
            }

            if (isa<mlir_ts::NullType>(type))
            {
                unionContext.isNullable = true;
                continue;
            }            

            if (isa<mlir_ts::AnyType>(type))
            {
                unionContext.isAny = true;
                continue;
            }

            if (isa<mlir_ts::NeverType>(type))
            {
                continue;
            }

            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                detectTypeForGroupOfTypes(unionType.getTypes(), unionContext);
            }
        }
    }

    mlir::Type getUnionTypeWithMerge(mlir::Location location, mlir::ArrayRef<mlir::Type> types, bool mergeLiterals = true, bool mergeTypes = true, bool disableStrickNullCheck = false)
    {
        UnionTypeProcessContext unionContext = {};

        detectTypeForGroupOfTypes(types, unionContext);

        // default wide types
        if (unionContext.isAny)
        {
            return mlir_ts::AnyType::get(context);
        }

        for (auto type : types)
        {
            if (!type)
            {
                llvm_unreachable("wrong type");
            }

            processUnionTypeItem(type, unionContext);
        }

        return getUnionTypeMergeTypes(location, unionContext, mergeLiterals, mergeTypes, disableStrickNullCheck);
    }

    mlir::Type getUnionType(mlir::SmallVector<mlir::Type> &types)
    {
        if (types.size() == 0)
        {
            // TODO:? should it be empty tuple or never type?
            //return mlir_ts::NeverType::get(context);
            return mlir_ts::TupleType::get(context, {});
        }

        if (types.size() == 1)
        {
            return types.front();
        }

        return normalizeUnionType(types);
    }

    mlir::Type normalizeUnionType(mlir::SmallVector<mlir::Type> &types)
    {
        // a member that could not be made (its error is reported where it was made)
        if (llvm::any_of(types, [](mlir::Type type) { return !type; }))
        {
            return mlir::Type();
        }

        // a union in a union is its members (a function's return type merged from `{ valid }` and a `U`: `{ valid } | (A |
        // B)` was a union nothing could be stored in)
        mlir::SmallVector<mlir::Type> flattened;
        std::function<void(mlir::Type)> flatten = [&](mlir::Type type) {
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                for (auto member : unionType.getTypes())
                {
                    flatten(member);
                }

                return;
            }

            // an optional of a union is its members and undefined (`[null, undefined, "abc", 1.5, false]`'s elements
            // merged one by one: `boolean | (number | null | string)?`, a union in a union, which nothing - null not
            // either - could be stored in, #1809)
            if (auto optType = dyn_cast<mlir_ts::OptionalType>(type); optType && isa<mlir_ts::UnionType>(optType.getElementType()))
            {
                flattened.push_back(mlir_ts::UndefinedType::get(context));
                flatten(optType.getElementType());
                return;
            }

            flattened.push_back(type);
        };

        // `unknown | T` is `unknown` (`u ?? "none"`, #2275: a union of the two, which nothing tells apart); beside undefined or
        // null alone it stays what it was
        auto isUnknown = [](mlir::Type type) { return isa<mlir_ts::UnknownType>(type); };
        auto isMissing = [](mlir::Type type) { return isa<mlir_ts::UndefinedType, mlir_ts::NullType>(type); };
        if (llvm::any_of(types, isUnknown)
            && llvm::any_of(types, [&](mlir::Type type) { return !isUnknown(type) && !isMissing(type); }))
        {
            return mlir_ts::UnknownType::get(context);
        }

        for (auto type : types)
        {
            flatten(type);
        }

        // `any | T` is `any`, as getUnionTypeWithMerge has it: `["a"].reduce((acc: any, k) => acc?.[k], o)`'s result,
        // the union of the callback's any and the seed's object, crashed the boxing of it into an any (#1858)
        if (llvm::any_of(flattened, [](mlir::Type type) { return isa<mlir_ts::AnyType>(type); }))
        {
            return mlir_ts::AnyType::get(context);
        }

        mlir::SmallPtrSet<mlir::Type, 2> normalizedTypes;
        auto isUndefined = false;
        for (auto type : flattened)
        {
            if (isa<mlir_ts::UndefinedType>(type))
            {
                isUndefined = true; 
                continue;
            }

            if (auto optType = dyn_cast<mlir_ts::OptionalType>(type))
            {
                isUndefined = true; 
                normalizedTypes.insert(optType.getElementType());
                continue;
            }

            normalizedTypes.insert(type);
        }

        // a literal beside its own base type is that type: `0 | 1 | s32` is `s32` (a function returning
        // `c ? 1 : 0` on one path and an `s32` on another was refused as a `=> s32`)
        for (auto type : llvm::to_vector(normalizedTypes))
        {
            if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type);
                literalType && normalizedTypes.count(literalType.getElementType()))
            {
                normalizedTypes.erase(type);
            }
        }

        if (normalizedTypes.size() == 0)
        {
            return isUndefined ? mlir::Type(mlir_ts::UndefinedType::get(context)) : mlir::Type(mlir_ts::NeverType::get(context));
        }

        if (normalizedTypes.size() == 1)
        {
            auto single = *normalizedTypes.begin();
            if (auto valueType = dyn_cast<mlir_ts::ValueType>(single); valueType && isUndefined)
            {
                return getMissingValueType(valueType);
            }

            return isUndefined ? mlir_ts::OptionalType::get(single) : single;
        }

        mlir::SmallVector<mlir::Type> newTypes;
        for (auto type : normalizedTypes)
        {
            newTypes.push_back(type);
        }

        sortUnionMembers(newTypes);

        return isUndefined 
            ? mlir::Type(mlir_ts::OptionalType::get(mlir_ts::UnionType::get(context, newTypes))) 
            : mlir::Type(mlir_ts::UnionType::get(context, newTypes));
    }

    mlir::Type getIntersectionType(mlir::Type type1, mlir::Type type2)
    {
        mlir::SmallVector<mlir::Type> types;
        types.push_back(type1);
        types.push_back(type2);
        return getIntersectionType(types);
    }

    mlir::Type getIntersectionType(mlir::SmallVector<mlir::Type> &types)
    {
        if (types.size() == 0)
        {
            return mlir_ts::NeverType::get(context);
        }

        if (types.size() == 1)
        {
            return types.front();
        }

        return mlir_ts::IntersectionType::get(context, types);
    }

    bool isGenericType(mlir::Type type)
    {
        MLIRTypeIteratorLogic iter(
            getClassInfoByFullName, getGenericClassInfoByFullName, 
            getInterfaceInfoByFullName, getGenericInterfaceInfoByFullName
        );
        return iter.some(type, [](mlir::Type type) { return type && isa<mlir_ts::NamedGenericType>(type); });
    }

    bool hasInferType(mlir::Type type)
    {
        MLIRTypeIteratorLogic iter(
            getClassInfoByFullName, getGenericClassInfoByFullName, 
            getInterfaceInfoByFullName, getGenericInterfaceInfoByFullName
        );
        return iter.some(type, [](mlir::Type type) { return type && isa<mlir_ts::InferType>(type); });
    }    

    void forEachTypes(mlir::Type type, std::function<bool(mlir::Type)> f)
    {
        MLIRTypeIteratorLogic iter(
            getClassInfoByFullName, getGenericClassInfoByFullName, 
            getInterfaceInfoByFullName, getGenericInterfaceInfoByFullName
        );
        iter.forEach(type, f);
    }  

    // see MLIRTypeIteratorLogic::forEachAll
    void forEachTypesAll(mlir::Type type, std::function<bool(mlir::Type)> f)
    {
        MLIRTypeIteratorLogic iter(
            getClassInfoByFullName, getGenericClassInfoByFullName, 
            getInterfaceInfoByFullName, getGenericInterfaceInfoByFullName
        );
        iter.forEachAll(type, f);
    }

    bool getAllInferTypes(mlir::Type type, SmallVector<mlir_ts::InferType> &inferTypes)
    {
        MLIRTypeIteratorLogic iter(
            getClassInfoByFullName, getGenericClassInfoByFullName, 
            getInterfaceInfoByFullName, getGenericInterfaceInfoByFullName
        );
        return iter.every(type, [&](mlir::Type type) {
            // a member that did not resolve (a null type) ends the walk: dyn_cast of it crashed first
            if (!type)
            {
                return false;
            }

            if (auto inferType = dyn_cast<mlir_ts::InferType>(type))
            {
                inferTypes.push_back(inferType);
            }

            return true;
        });
    }        
    
    void mergeTypes(mlir::Location location, mlir::ArrayRef<mlir::Type> types, mlir::SmallVector<mlir::Type> &mergedTypes)
    {
        for (auto typeItem : types)
        {
            if (mergedTypes.size() == 0)
            {
                mergedTypes.push_back(typeItem);
                continue;
            }

            auto found = false;
            for (auto [index, mergedType] : enumerate(mergedTypes))
            {
                auto merged = false;
                auto resultType = mergeType(location, mergedType, typeItem, merged);
                if (merged)
                {
                    mergedTypes[index] = resultType;
                    found = true;
                    break;
                }
            }

            if (!found)
            {
                mergedTypes.push_back(typeItem);
            }
        }
    }

    mlir::Type arrayMergeType(mlir::Location location, mlir::Type existType, mlir::Type currentType, bool& merged)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! merging existing type: " << existType << " with " << currentType << "\n";);

        if (existType == currentType)
        {
            merged = true;
            return existType;
        }

        // in case of array
        auto currentTypeArray = dyn_cast_or_null<mlir_ts::ArrayType>(currentType);
        auto existTypeArray = dyn_cast_or_null<mlir_ts::ArrayType>(existType);
        if (currentTypeArray && existTypeArray)
        {
            auto arrayElementMerged = mergeType(location, existTypeArray.getElementType(), currentTypeArray.getElementType(), merged);   
            return mlir_ts::ArrayType::get(arrayElementMerged);
        }

        return mergeType(location, existType, currentType, merged);
    }

    mlir::Type tupleMergeType(mlir::Location location, mlir_ts::TupleType existType, mlir_ts::TupleType currentType, bool& merged)
    {
        merged = false;
        LLVM_DEBUG(llvm::dbgs() << "\n!! merging existing type: " << existType << " with " << currentType << "\n";);

        if (existType == currentType)
        {
            merged = true;
            return existType;
        }

        auto existingFields = existType.getFields();
        auto currentFields = currentType.getFields();

        if (existingFields.size() != currentFields.size() || otherLiterals(existingFields, currentFields))
        {
            return mlir::Type();
        }

        llvm::SmallVector<mlir_ts::FieldInfo> resultFields;
        auto existingIt = existingFields.begin();
        auto currentIt = currentFields.begin();
        for (; existingIt != existingFields.end() && currentIt != currentFields.end(); ++existingIt, ++currentIt)
        {
            if (existingIt->id != currentIt->id)
            {
                return mlir::Type();
            }

            // try to merge types of tuple
            auto merged = false;
            auto mergedType = mergeType(location, existingIt->type, currentIt->type, merged);
            if (mergedType)
            {
                resultFields.push_back({ existingIt->id, mergedType, false, mlir_ts::AccessLevel::Public });
            }
        }

        merged = true;
        return mlir_ts::TupleType::get(context, resultFields);
    }

    // The object type of two literals of the same fields, the integers of one numbers in the other (`{ c: s.c + n }` and
    // `{ c: 0 }`): `{ c: number }`, as TypeScript has them. None where any other field differs
    mlir::Type mergeObjectNumbers(mlir::Type left, mlir::Type right)
    {
        auto fieldsOf = [](mlir::Type type) {
            auto objectType = dyn_cast_or_null<mlir_ts::ObjectType>(type);
            return objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
        };

        auto leftTuple = fieldsOf(left);
        auto rightTuple = fieldsOf(right);
        if (!leftTuple || !rightTuple || leftTuple.size() != rightTuple.size())
        {
            return mlir::Type();
        }

        llvm::SmallVector<mlir_ts::FieldInfo> fields;
        for (auto [leftField, rightField] : llvm::zip(leftTuple.getFields(), rightTuple.getFields()))
        {
            auto isNumeric = [](mlir::Type type) { return isa<mlir::IntegerType, mlir_ts::NumberType>(type); };
            auto same = leftField.type == rightField.type;
            if (leftField.id != rightField.id || !same && !(isNumeric(leftField.type) && isNumeric(rightField.type)))
            {
                return mlir::Type();
            }

            auto field = leftField;
            field.type = same ? leftField.type : mlir::Type(mlir_ts::NumberType::get(context));
            fields.push_back(field);
        }

        return mlir_ts::ObjectType::get(mlir_ts::TupleType::get(context, fields));
    }

    // A function's inferred return type is the union of what it returns: `return "a"` with `return undefined` is
    // string | undefined, as in TypeScript. mergeType absorbs undefined and null into the other type, as an
    // initializer would; here they are kept, and so per field of a returned tuple ({value, done} of a generator).
    // two types, one a union, whose members are numbers - `number`, an integer, a literal of one - or not: the numbers as one
    // type, an int where each is, beside the others (null, undefined, a string). None where either has no number, or where
    // mergeType does as well
    mlir::Type mergeNumbers(mlir::Location location, mlir::Type left, mlir::Type right)
    {
        if (left == right || (!isa<mlir_ts::UnionType>(left) && !isa<mlir_ts::UnionType>(right)))
        {
            return mlir::Type();
        }

        auto intType = mlir::IntegerType::get(context, 32, mlir::IntegerType::Signed);
        auto allInts = true;
        SmallVector<mlir::Type> others;
        SmallPtrSet<mlir::Type, 4> numbers;
        auto addOf = [&](mlir::Type type) {
            auto hasNumber = false;
            auto add = [&](mlir::Type member) {
                auto number = stripLiteralType(member);
                // (a boolean is not one; a byte or an f32 that is written keeps its type)
                auto wideInteger = dyn_cast<mlir::IntegerType>(number);
                if (isa<mlir_ts::NumberType>(number) || number == intType || (wideInteger && wideInteger.getWidth() >= 32))
                {
                    hasNumber = true;
                    allInts &= number == intType;
                    numbers.insert(member);
                }
                else if (!llvm::is_contained(others, member))
                {
                    others.push_back(member);
                }
            };
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                llvm::for_each(unionType.getTypes(), add);
            }
            else
            {
                add(type);
            }

            return hasNumber;
        };
        auto leftHas = addOf(left);
        auto rightHas = addOf(right);
        if (!leftHas || !rightHas || numbers.size() < 2)
        {
            return mlir::Type();
        }

        others.insert(others.begin(), allInts ? mlir::Type(intType) : mlir::Type(mlir_ts::NumberType::get(context)));
        return others.size() == 1 ? others.front() : getUnionType(others);
    }

    mlir::Type mergeReturnType(mlir::Location location, mlir::Type existType, mlir::Type currentType, bool& merged)
    {
        merged = false;
        if (existType == currentType)
        {
            merged = true;
            return existType;
        }

        auto isUndefinedOrNull = [](mlir::Type type) {
            return isa<mlir_ts::UndefinedType>(type) || isa<mlir_ts::NullType>(type);
        };

        if (isUndefinedOrNull(existType) != isUndefinedOrNull(currentType))
        {
            merged = true;
            return getUnionType(location, existType, currentType);
        }

        // a union returned and then another value (`return utilValidate(); ... return { valid: true };`): the union, when
        // the value is (or casts to) one of its members, else the union with it as a member more. It failed with
        // "failed statement" alone.
        // (an object literal is such a member also when the member only has more fields it may leave out:
        // `{ valid: true }` is the `{ valid: boolean; msg?: undefined }` of the union)
        auto fitsWithAbsentFields = [&](mlir::Type src, mlir::Type dest) {
            auto srcTuple = dyn_cast<mlir_ts::TupleType>(removeConstType(src));
            // (a member of an object type by its tuple: object-literal references)
            auto destObject = dyn_cast<mlir_ts::ObjectType>(dest);
            auto destTuple = dyn_cast<mlir_ts::TupleType>(destObject ? destObject.getStorageType() : dest);
            if (!srcTuple || !destTuple)
            {
                return false;
            }

            for (auto &field : srcTuple.getFields())
            {
                auto index = destTuple.getIndex(field.id);
                if (index < 0 || !(wideStorageType(field.type) == destTuple.getType(index)
                                   || canCastFromTo(location, field.type, destTuple.getType(index))))
                {
                    return false;
                }
            }

            return llvm::all_of(destTuple.getFields(), [&](auto &field) {
                return srcTuple.getIndex(field.id) >= 0 || isa<mlir_ts::OptionalType, mlir_ts::UndefinedType>(field.type);
            });
        };

        for (auto [unionSide, otherSide] : {std::make_pair(existType, currentType), std::make_pair(currentType, existType)})
        {
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(unionSide))
            {
                merged = true;
                if (llvm::any_of(unionType.getTypes(), [&](mlir::Type member) {
                        return member == otherSide || canCastFromTo(location, otherSide, member)
                               || fitsWithAbsentFields(otherSide, member);
                    }))
                {
                    return unionSide;
                }

                // the members kept as they are: merged, `{ valid; msg?: undefined }` went into `{ valid; msg: string }`, and
                // the union returned was cast to one without its member (silently: "failed statement")
                // (a literal's tuple of named fields beside object types is an object type too: object-literal
                // references; a tuple among objects was stored as neither)
                auto other = otherSide;
                if (auto otherTuple = dyn_cast<mlir_ts::TupleType>(wideStorageType(otherSide));
                    otherTuple && !otherTuple.getFields().empty()
                    && llvm::all_of(otherTuple.getFields(), [](auto &field) { return isa_and_nonnull<mlir::StringAttr>(field.id); })
                    && llvm::any_of(unionType.getTypes(), [](mlir::Type member) {
                           auto objectType = dyn_cast<mlir_ts::ObjectType>(member);
                           return objectType && isa<mlir_ts::TupleType>(objectType.getStorageType());
                       }))
                {
                    other = mlir_ts::ObjectType::get(otherTuple);
                }

                mlir::SmallVector<mlir::Type> members{unionSide, other};
                return getUnionType(members);
            }
        }

        auto existTuple = dyn_cast<mlir_ts::TupleType>(existType);
        auto currentTuple = dyn_cast<mlir_ts::TupleType>(currentType);
        if (existTuple && currentTuple && existTuple.size() == currentTuple.size()
            && !otherLiterals(existTuple.getFields(), currentTuple.getFields()))
        {
            llvm::SmallVector<mlir_ts::FieldInfo> resultFields;
            for (auto [existField, currentField] : llvm::zip(existTuple.getFields(), currentTuple.getFields()))
            {
                if (existField.id != currentField.id)
                {
                    return mergeType(location, existType, currentType, merged);
                }

                auto fieldMerged = false;
                auto fieldType = mergeReturnType(location, existField.type, currentField.type, fieldMerged);
                if (!fieldType)
                {
                    return mergeType(location, existType, currentType, merged);
                }

                resultFields.push_back({existField.id, fieldType, existField.isConditional, existField.accessLevel, existField.isRest});
            }

            merged = true;
            return mlir_ts::TupleType::get(context, resultFields);
        }

        return mergeType(location, existType, currentType, merged);
    }

    // whether `literalType` is a number literal whose value `type`, a number type, holds as it is
    bool numberLiteralFits(mlir::Type literalType, mlir::Type type)
    {
        auto literal = dyn_cast<mlir_ts::LiteralType>(literalType);
        if (!literal || isa<mlir_ts::LiteralType>(type))
        {
            return false;
        }

        auto value = literal.getValue();
        if (auto intType = dyn_cast<mlir::IntegerType>(type))
        {
            llvm::APSInt intValue;
            if (auto intAttr = dyn_cast<mlir::IntegerAttr>(value); intAttr && !isa<mlir::BoolAttr>(value))
            {
                auto literalInt = dyn_cast<mlir::IntegerType>(intAttr.getType());
                intValue = llvm::APSInt(intAttr.getValue(), literalInt && literalInt.isUnsigned());
            }
            else if (auto floatAttr = dyn_cast<mlir::FloatAttr>(value))
            {
                auto isExact = false;
                intValue = llvm::APSInt(128, false);
                if (floatAttr.getValue().convertToInteger(intValue, llvm::APFloat::rmTowardZero, &isExact) != llvm::APFloat::opOK ||
                    !isExact)
                {
                    return false;
                }
            }
            else
            {
                return false;
            }

            auto width = intType.getWidth();
            if (!intValue.isRepresentableByInt64() || width > 64)
            {
                return false;
            }

            auto number = intValue.getExtValue();
            auto fitsUnsigned = number >= 0 && (width == 64 || static_cast<uint64_t>(number) < (uint64_t(1) << width));
            auto fitsSigned = width == 64 || (number >= -(int64_t(1) << (width - 1)) && number < (int64_t(1) << (width - 1)));
            return intType.isUnsigned() ? fitsUnsigned : intType.isSigned() ? fitsSigned : fitsSigned || fitsUnsigned;
        }

        if (isa<mlir_ts::NumberType>(type) || type.isF64())
        {
            return isa<mlir::IntegerAttr, mlir::FloatAttr>(value) && !isa<mlir::BoolAttr>(value);
        }

        return false;
    }

    // `valueType` when `literalType` is an object literal (a tuple) with its fields, by name and in
    // order, each converting without loss (`{ at: 6 }`'s s32 to Num's number). Kept apart in a union,
    // the two have one tag ("object") but not one layout, and a field read from the union takes
    // the first member's: right or wrong by the members' order.
    mlir_ts::ValueType literalConvertsToValueType(mlir::Type literalType, mlir::Type valueTypeIn)
    {
        auto valueType = dyn_cast_or_null<mlir_ts::ValueType>(valueTypeIn);
        if (!valueType)
        {
            return mlir_ts::ValueType();
        }

        auto storage = dyn_cast<mlir_ts::TupleType>(stripValueType(valueType));
        // (a literal boxed as an object, object-literal references: its fields)
        if (auto objectType = dyn_cast_or_null<mlir_ts::ObjectType>(literalType))
        {
            literalType = objectType.getStorageType();
        }

        auto literal = dyn_cast_or_null<mlir_ts::TupleType>(convertConstTupleTypeToTupleType(literalType));
        if (!storage || !literal || storage.getFields().size() != literal.getFields().size())
        {
            return mlir_ts::ValueType();
        }

        for (auto [from, to] : llvm::zip(literal.getFields(), storage.getFields()))
        {
            auto fromType = stripLiteralType(from.type);
            if (from.id != to.id || !(fromType == to.type || canWideTypeWithoutDataLoss(fromType, to.type)))
            {
                return mlir_ts::ValueType();
            }
        }

        return valueType;
    }

    mlir::Type mergeType(mlir::Location location, mlir::Type existType, mlir::Type currentType, bool& merged)
    {
        merged = false;
        LLVM_DEBUG(llvm::dbgs() << "\n!! merging existing \n\ttype: \t" << existType << "\n\twith \t" << currentType << "\n";);

        if (existType == currentType)
        {
            merged = true;
            return existType;
        }

        // never has no values: merged with a type, it is that type (`never[] | string[]` was a `never[]`, whose `map`
        // took `item: never` - "'Never' can't be used as parameter type")
        if (isa<mlir_ts::NeverType>(existType) || isa<mlir_ts::NeverType>(currentType))
        {
            merged = true;
            return isa<mlir_ts::NeverType>(existType) ? currentType : existType;
        }

        // and an array of nothing (`[]` typed `never[]`) is one of any element type
        auto isNeverArray = [](mlir::Type type) {
            auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
            return arrayType && isa<mlir_ts::NeverType>(arrayType.getElementType());
        };
        if ((isNeverArray(existType) && isa<mlir_ts::ArrayType>(currentType))
            || (isNeverArray(currentType) && isa<mlir_ts::ArrayType>(existType)))
        {
            merged = true;
            return isNeverArray(existType) ? currentType : existType;
        }

        // any takes in everything, as in a union (getUnionTypeWithMerge): `[].concat([1])` infers T from
        // `any[]` and `s32[][]`, and `any | s32` - a union TypeScript has no such thing as - was boxed and
        // read back as if it were one of its members, crashing the compiler
        if (isa<mlir_ts::AnyType>(existType) || isa<mlir_ts::AnyType>(currentType))
        {
            merged = true;
            return mlir_ts::AnyType::get(context);
        }

        // index (a length, a count) passes for signless in canCastFromTo but holds an unsigned value,
        // so picking it for `index | si32` wraps a negative value: `return s.length` + `return -1` gave 4294967295
        auto mergedIndex = false;
        auto resIndexType = mergeIndexWithSignedInt(existType, currentType, mergedIndex);
        if (mergedIndex)
        {
            merged = true;
            return resIndexType;
        }

        // (one record can be cast to another of as many fields alike, whatever their names are: both are kept)
        auto keepsBoth = areOfOtherFields(existType, currentType);
        if (!keepsBoth && canCastFromTo(location, currentType, existType))
        {
            merged = true;
            return existType;
        }

        if (!keepsBoth && canCastFromTo(location, existType, currentType))
        {
            merged = true;
            return currentType;
        }

        // an object literal of a @value type's fields is that type: `n ?? { at: 6 }` is `Num`
        if (auto valueType = literalConvertsToValueType(currentType, existType))
        {
            merged = true;
            return valueType;
        }

        if (auto valueType = literalConvertsToValueType(existType, currentType))
        {
            merged = true;
            return valueType;
        }

        // in case of merging integer types with sign/no sign
        auto mergedInts = false;
        auto resNewIntType = mergeIntTypes(existType, currentType, mergedInts);
        if (mergedInts)
        {
            merged = true;
            return resNewIntType;
        }

        // in case of merging function types
        auto mergedFuncs = false;
        auto resNewFuncType = mergeFuncTypes(existType, currentType, mergedFuncs);
        if (mergedFuncs)
        {
            merged = true;
            return resNewFuncType;
        }

        // (with other results or fewer parameters, `[() => "s", () => 1]`: a union of them could not be called, #2686)
        if (auto mergedFunctionType = getMergedFunctionType({existType, currentType}))
        {
            merged = true;
            return mergedFunctionType;
        }
        
        // wide type - remove const & literal
        auto resType = wideStorageType(currentType);

        // an object type and a tuple of its fields (a literal's, object-literal references): merged as their tuples are,
        // an object type of the result (`{ valid: true }` with `{ valid: boolean; msg?: undefined }` - a union of both
        // was a member each, a tuple among objects); two object types are two members, as two classes are)
        {
            auto asObjectTuple = [](mlir::Type type) {
                auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
                return objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
            };
            auto existObjectTuple = asObjectTuple(existType);
            auto currentObjectTuple = asObjectTuple(currentType);
            auto existTuple = existObjectTuple ? existObjectTuple : dyn_cast<mlir_ts::TupleType>(existType);
            auto currentTuple = currentObjectTuple ? currentObjectTuple : dyn_cast<mlir_ts::TupleType>(wideStorageType(currentType));
            if (((existObjectTuple != nullptr) != (currentObjectTuple != nullptr)) && existTuple && currentTuple)
            {
                auto tupleMerged = false;
                auto mergedTupleType = tupleMergeType(location, existTuple, currentTuple, tupleMerged);
                if (tupleMerged)
                {
                    merged = true;
                    return mlir_ts::ObjectType::get(mlir::cast<mlir_ts::TupleType>(mergedTupleType));
                }
            }
        }

        // check if can merge tuple types
        if (auto existingTupleType = dyn_cast<mlir_ts::TupleType>(existType))
        {
            if (auto currentTupleType = dyn_cast<mlir_ts::TupleType>(currentType))
            {
                auto tupleMerged = false;
                auto mergedTupleType = tupleMergeType(location, existingTupleType, currentTupleType, tupleMerged);
                if (tupleMerged)
                {
                    merged = true;
                    return mergedTupleType;
                }
            }
        }
        
        auto found = false;
        resType = findBaseType(existType, resType, found);
        if (!found)
        {
            mlir::Type defaultUnionType;
            mlir::SmallVector<mlir::Type> types;
            types.push_back(existType);
            types.push_back(currentType);

            if (isa<mlir_ts::UnionType>(existType))
            {
                defaultUnionType = getUnionTypeWithMerge(location, types);
            }
            else
            {
                defaultUnionType = getUnionType(types);
                LLVM_DEBUG(llvm::dbgs() << "\n!! default type: " << defaultUnionType
                                    << "\n";);
            }

            return defaultUnionType;
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! result type: " << resType << "\n";);

        merged = true;
        return resType;
    }

protected:
    bool ownsHeapMemory(mlir::Location location, mlir::Type type, llvm::SmallPtrSetImpl<mlir::Type> &visiting)
    {
        if (!visiting.insert(type).second)
        {
            return false;
        }

        // A @cpp class's reference is a C++ pointer: no count sits in front of the object, and
        // the object is C++'s to free (or, made by `new` here, never freed). Untracked, as a raw
        // pointer is.
        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            if (auto storageType = dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType());
                storageType && storageType.isCpp())
            {
                return false;
            }
        }

        // owns its own block. A Shared<T> handle (own spec 23) does too, and its block's payload
        // is released by the handle's routine, so it is not a record here
        if (isa<mlir_ts::StringType>(type) || isa<mlir_ts::ArrayType>(type) || isa<mlir_ts::ClassType>(type) ||
            isa<mlir_ts::SharedType>(type) || isa<mlir_ts::ObjectType>(type) || isa<mlir_ts::AnyType>(type))
        {
            return true;
        }

        // a GpuArray's handle: a counted block of the GPU runtime's under -mm=rc (its release gives the GPU memory
        // back, OwnershipRoutineLogic); gpuArray is refused under -mm=own
        if (isa<mlir_ts::GpuArrayType, mlir_ts::NpuArrayType>(type))
        {
            return true;
        }

        // `unknown` is the box `any` is (MLIRGenImpl::cast boxes into it), and owns it the same way: a value stored
        // into one after its declaration was not kept (TSLANG 168)
        if (isa<mlir_ts::UnknownType>(type))
        {
            return true;
        }

        // A WeakRef (own spec 84) owns one weak count of its target, which its release gives back
        if (isa<mlir_ts::WeakRefType>(type))
        {
            return true;
        }

        // An interface is a reference to whatever it was made from, and holds it alive the
        // same way a class reference does. The concrete layout is not recoverable from the
        // type - which is why this used to answer no - but it does not have to be: the value's
        // vtable carries the runtime type tag of its `this` (INTERFACE_VTABLE_TYPE_SLOT), and
        // release and retain go through that, exactly as they do for an `any` box.
        if (isa<mlir_ts::InterfaceType>(type))
        {
            return true;
        }

        // A closure owns its capture box, and the box is not mentioned anywhere in the function
        // type - so, like an interface, the value carries a tag beside the pointer and releases
        // through it (CLOSURE_TYPE_INDEX). The type cannot say which function values are
        // closures, so all of them answer yes and the ones that are not - a plain function
        // pointer, a bound method - carry a null tag and cost a call that does nothing.
        if (isa<mlir_ts::BoundFunctionType>(type) || isa<mlir_ts::HybridFunctionType>(type))
        {
            return true;
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            // `T | null` of a @value type holds T or nothing: it owns what T owns
            if (isMissingValueUnion(unionType))
            {
                return llvm::any_of(unionType.getTypes(), [&](mlir::Type member) { return ownsHeapMemory(location, member, visiting); });
            }

            mlir::Type baseType;
            if (isUnionTypeNeedsTag(location, unionType, baseType))
            {
                // which member it holds is only known at run time, so the tag's descriptor
                // decides - assume it may own something. Unless every member is known to be plain
                // data (`number | boolean`, `typeof A | typeof B`): that owns nothing whichever it holds
                std::function<bool(mlir::Type)> isPlainData = [&](mlir::Type member) {
                    if (auto literalType = dyn_cast<mlir_ts::LiteralType>(member))
                    {
                        return isPlainData(literalType.getElementType());
                    }

                    // ...or an object shape of plain data (`number | { a: number }`, the element of `[3, { a: 4 }]`): the
                    // union holds it inline, as it is
                    if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(member))
                    {
                        return !ownsHeapMemory(location, member, visiting);
                    }

                    return isa<mlir::IntegerType, mlir::FloatType, mlir::IndexType, mlir_ts::NumberType,
                               mlir_ts::BooleanType, mlir_ts::CharType, mlir_ts::NullType, mlir_ts::UndefinedType,
                               mlir_ts::ClassValueType>(member);
                };
                return !llvm::all_of(unionType.getTypes(), isPlainData);
            }

            return ownsHeapMemory(location, baseType, visiting);
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            return ownsHeapMemory(location, optionalType.getElementType(), visiting);
        }

        // a class whose members read its function's locals holds a box of them (#2364): the part of a class that extends
        // it may own nothing else
        if (auto classStorageType = dyn_cast<mlir_ts::ClassStorageType>(type);
            classStorageType && llvm::any_of(classStorageType.getFields(), [](auto &field) {
                auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                return name && name.getValue() == CAPTURED_NAME && isa<mlir_ts::RefType>(field.type);
            }))
        {
            return true;
        }

        for (auto fieldType : getOwnershipFieldTypes(type))
        {
            if (ownsHeapMemory(location, fieldType, visiting))
            {
                return true;
            }
        }

        // Deliberately not owning, each for its own reason:
        //  - a plain FunctionType is a code pointer and carries nothing; only the bound and
        //    hybrid forms have a `this` that can be a capture box, and those are above.
        //  - RefType/ValueRefType point at storage this value does not own.
        //  - ConstArrayType and ConstTupleType are static data.
        return false;
    }

    std::function<ClassInfo::TypePtr(StringRef)> getClassInfoByFullName;

    std::function<GenericClassInfo::TypePtr(StringRef)> getGenericClassInfoByFullName;

    std::function<InterfaceInfo::TypePtr(StringRef)> getInterfaceInfoByFullName;

    std::function<GenericInterfaceInfo::TypePtr(StringRef)> getGenericInterfaceInfoByFullName;
};

} // namespace typescript

#undef DEBUG_TYPE

#endif // MLIR_TYPESCRIPT_COMMONGENLOGIC_MLIRTYPEHELPER_H_
