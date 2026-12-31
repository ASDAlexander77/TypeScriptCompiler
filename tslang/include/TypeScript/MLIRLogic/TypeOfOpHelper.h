#ifndef MLIR_TYPESCRIPT_TYPEOFHELPER_H_
#define MLIR_TYPESCRIPT_TYPEOFHELPER_H_

#include "TypeScript/Config.h"
#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/xxhash.h"

#define DEBUG_TYPE "mlir"

using namespace ::typescript;
using namespace ts;
namespace mlir_ts = mlir::typescript;

namespace typescript
{

class TypeOfOpHelper
{
    mlir::OpBuilder &rewriter;

  public:
    TypeOfOpHelper(mlir::OpBuilder &rewriter) : rewriter(rewriter)
    {
    }

    // The runtime type tag: the same string `typeOfAsString` reports, but pointing into the
    // static descriptor for `type` rather than at a bare literal, so the descriptor is
    // recoverable from any tag. Every producer of an "any" box tag or a union tag goes
    // through here - see TypeScript_TypeDescriptorOp and TYPE_DESCR_* in Defines.h.
    mlir::Value typeDescriptorValue(mlir::Location loc, mlir::Type type)
    {
        if (typeOfAsString(type).empty()) return mlir::Value();

        auto strType = mlir_ts::StringType::get(rewriter.getContext());
        return rewriter.create<mlir_ts::TypeDescriptorOp>(loc, strType, mlir::TypeAttr::get(typeOfBaseType(type)));
    }

    // The type a descriptor is actually keyed by: the wrappers `typeOfAsString` sees through
    // are stripped here too, so every string literal type shares one "string" descriptor
    // instead of minting its own. Each distinct class or object still gets its own, which is
    // the distinction the descriptor exists to preserve.
    static mlir::Type typeOfBaseType(mlir::Type type)
    {
        if (auto subType = dyn_cast<mlir_ts::RefType>(type))
        {
            return typeOfBaseType(subType.getElementType());
        }

        if (auto subType = dyn_cast<mlir_ts::ValueRefType>(type))
        {
            return typeOfBaseType(subType.getElementType());
        }

        if (auto subType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            return typeOfBaseType(subType.getElementType());
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            return typeOfBaseType(literalType.getElementType());
        }

        return type;
    }

    // Coarse category for a name produced by `typeOfAsString`. Deriving the kind from the
    // name (rather than re-switching over the type) is what keeps the two from drifting
    // apart as `typeOfAsString` grows cases.
    static int typeKindFromName(llvm::StringRef name)
    {
        // "s32", "u64", "f64", "i1", ... - a numeric-width tag, as opposed to a name that
        // merely starts with one of those letters ("interface", "symbol", "function").
        if (name.size() > 1 && (name[0] == 'i' || name[0] == 's' || name[0] == 'u' || name[0] == 'f') &&
            llvm::all_of(name.drop_front(), [](char c) { return c >= '0' && c <= '9'; }))
        {
            return TYPE_KIND_NUMBER;
        }

        return llvm::StringSwitch<int>(name)
            .Case("number", TYPE_KIND_NUMBER)
            .Case("index", TYPE_KIND_NUMBER)
            .Case("string", TYPE_KIND_STRING)
            .Case("boolean", TYPE_KIND_BOOLEAN)
            .Case("char", TYPE_KIND_CHAR)
            .Case("array", TYPE_KIND_ARRAY)
            .Case("tuple", TYPE_KIND_TUPLE)
            .Case("object", TYPE_KIND_OBJECT)
            .Case("class", TYPE_KIND_CLASS)
            .Case("interface", TYPE_KIND_INTERFACE)
            .Case("function", TYPE_KIND_FUNCTION)
            .Case("symbol", TYPE_KIND_SYMBOL)
            .Case(UNDEFINED_NAME, TYPE_KIND_UNDEFINED)
            .Case("null", TYPE_KIND_NULL)
            .Case("bigint", TYPE_KIND_BIGINT)
            .Default(TYPE_KIND_UNKNOWN);
    }

    // A tuple's layout as text: its fields' names and types, with a literal field as its type
    // (`{ n: 5 }` holds an s32) and a const tuple as the tuple it is, so a literal and the object
    // type that names the same fields read alike.
    static void layoutText(mlir::Type type, llvm::raw_ostream &os)
    {
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            layoutText(literalType.getElementType(), os);
            return;
        }

        llvm::ArrayRef<mlir_ts::FieldInfo> fields;
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            fields = tupleType.getFields();
        }
        else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            fields = constTupleType.getFields();
        }
        else
        {
            type.print(os);
            return;
        }

        os << "{";
        for (auto &field : fields)
        {
            if (field.id)
            {
                field.id.print(os);
            }

            os << ":";
            layoutText(field.type, os);
            os << ",";
        }

        os << "}";
    }

    static bool functionText(mlir::Type type, llvm::raw_ostream &os)
    {
        auto print = [&](mlir::ArrayRef<mlir::Type> inputs, mlir::ArrayRef<mlir::Type> results, bool isVarArg) {
            os << "function (";
            for (auto input : inputs)
            {
                input.print(os);
                os << ",";
            }

            os << (isVarArg ? "...)" : ")");
            for (auto result : results)
            {
                if (!isa<mlir_ts::VoidType>(result))
                {
                    typeOfLiterals(result).print(os);
                }
            }

            return true;
        };
        auto withoutBound = [](mlir::ArrayRef<mlir::Type> inputs) {
            return !inputs.empty() && isa<mlir_ts::OpaqueType>(inputs.front()) ? inputs.drop_front() : inputs;
        };
        if (auto functionType = dyn_cast<mlir_ts::FunctionType>(type))
        {
            return print(withoutBound(functionType.getInputs()), functionType.getResults(), functionType.isVarArg());
        }

        if (auto hybridType = dyn_cast<mlir_ts::HybridFunctionType>(type))
        {
            return print(withoutBound(hybridType.getInputs()), hybridType.getResults(), hybridType.isVarArg());
        }

        if (auto boundType = dyn_cast<mlir_ts::BoundFunctionType>(type))
        {
            return print(boundType.getInputs().empty() ? boundType.getInputs() : boundType.getInputs().drop_front(),
                         boundType.getResults(), boundType.isVarArg());
        }

        return false;
    }

    // `() => b ? 1.5 : 2.5` returns a `1.5 | 2.5`, which is a number and is returned as one
    static mlir::Type typeOfLiterals(mlir::Type type)
    {
        auto baseOf = [](mlir::Type part) {
            auto literalType = dyn_cast<mlir_ts::LiteralType>(part);
            return literalType ? literalType.getElementType() : mlir::Type();
        };
        auto unionType = dyn_cast<mlir_ts::UnionType>(type);
        auto base = unionType ? baseOf(unionType.getTypes().front()) : baseOf(type);
        return base && (!unionType || llvm::all_of(unionType.getTypes(), [&](mlir::Type member) { return baseOf(member) == base; }))
            ? base : type;
    }

    // TYPE_DESCR_LAYOUT of a type's descriptor: an id of a tuple's layout text, or of an interface's
    // name (never 0), and 0 for anything else. A hash of the text, not of the type: the type's own
    // hash differs between modules, which a tuple boxed in one and cast in another must not, nor an
    // interface a union holds.
    static uint32_t layoutIdOf(mlir::Type type)
    {
        // an object literal's fields have names, a tuple's (`[1, "a"]`) have none: LAYOUT_HAS_NAMES says which, and so
        // whether two boxes are compared as references or by their values (AnyCompareOp)
        auto hasNames = [](auto tupleType) { return !tupleType.getFields().empty() && tupleType.getFields().front().id; };
        auto tupleIsOfNames = false;
        auto isTuple = false;
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            isTuple = true;
            tupleIsOfNames = hasNames(tupleType);
        }
        else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            isTuple = true;
            tupleIsOfNames = hasNames(constTupleType);
        }

        std::string text;
        llvm::raw_string_ostream os(text);
        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type))
        {
            os << "interface " << interfaceType.getName().getValue();
        }
        else if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type))
        {
            layoutText(type, os);
        }
        // an object of a known shape (object-literal references) by its fields, apart from a tuple of them: the members
        // of a union of object types read from `any` are told apart by it, whether the box holds the object or a tuple
        else if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
                 objectType && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(objectType.getStorageType()))
        {
            os << "object ";
            layoutText(objectType.getStorageType(), os);
        }
        // an array by its element type: the members of a union of arrays (`(string[] | s32[])[]`'s element) are told
        // apart by it (IsTypeTagOfOp); all were 0, and `d[0][1]` read an s32[] as a string[]
        else if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            os << "array ";
            arrayType.getElementType().print(os);
        }
        // a primitive by its type: a union of primitives and object shapes (`number | { a: number }`, the element of
        // `[3, { a: 4 }]`) is told apart member by member by its tag (IsTypeTagOfOp), the shapes by their layout
        else if (isa<mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType, mlir::IndexType, mlir_ts::StringType,
                     mlir_ts::CharType, mlir_ts::BooleanType, mlir_ts::BigIntType, mlir_ts::SymbolType, mlir_ts::NullType,
                     mlir_ts::UndefinedType>(type))
        {
            os << "primitive ";
            type.print(os);
        }
        // a class as a value, whichever class: its box's tag reads "function", as a function's does, and its four
        // pointers are told from a function by this (`v instanceof c` for a `c: any`, #1894)
        else if (isa<mlir_ts::ClassValueType>(type))
        {
            os << "class value";
        }
        // a function by its parameters and its result, whether it is one of the module, a closure or a bound one (what is
        // bound is no parameter): a cast of an `any` to a function type tells a function of the type from another (#2101)
        else if (functionText(type, os))
        {
        }
        else
        {
            return 0;
        }

        auto id = (uint32_t)llvm::xxh3_64bits(os.str());
        if (isTuple)
        {
            id = tupleIsOfNames ? (id | LAYOUT_HAS_NAMES) : (id & ~(uint32_t)LAYOUT_HAS_NAMES);
        }

        return id ? id : 2;
    }

    std::string typeOfAsString(mlir::Type type)
    {
        // a value of an enum is the number or the string it is stored as (`typeof e` was an empty string)
        if (auto enumType = dyn_cast<mlir_ts::EnumType>(type))
        {
            return typeOfAsString(enumType.getElementType());
        }

        if (type.isIntOrIndex() && !type.isIndex())
        {
            std::stringstream val;
            val << (type.isSignlessInteger() ? "i" : type.isSignedInteger() ? "s" : "u") << type.getIntOrFloatBitWidth();
            return val.str();
        }

        if (type.isIntOrFloat() && !type.isIntOrIndex())
        {
            std::stringstream val;
            val << "f" << type.getIntOrFloatBitWidth();
            return val.str();
        }

        if (type.isIndex())
        {
            return "index";
        }

        if (isa<mlir_ts::BooleanType>(type))
        {
            return "boolean";
        }

        // without it a bigint had no descriptor, and boxing one into an `any` handed a null
        // tag to BoxOp - a silent compiler crash (and ___unbox already tests for "bigint")
        if (isa<mlir_ts::BigIntType>(type))
        {
            return "bigint";
        }

        // special case
        if (isa<mlir_ts::TypePredicateType>(type))
        {
            return "boolean";
        }        

        if (isa<mlir_ts::NumberType>(type))
        {
            return "number";
        }

        if (isa<mlir_ts::StringType>(type))
        {
            return "string";
        }

        if (isa<mlir_ts::ArrayType>(type))
        {
            return "array";
        }

        if (isa<mlir_ts::FunctionType, mlir_ts::ConstructFunctionType>(type))
        {
            return "function";
        }

        if (isa<mlir_ts::HybridFunctionType>(type))
        {
            return "function";
        }

        if (isa<mlir_ts::BoundFunctionType>(type))
        {
            return "function";
        }

        if (isa<mlir_ts::ClassType>(type))
        {
            return "class";
        }

        // a class as a value is its constructor, as in JavaScript
        if (isa<mlir_ts::ClassValueType>(type))
        {
            return "function";
        }

        if (isa<mlir_ts::ClassStorageType>(type))
        {
            return "class";
        }

        if (isa<mlir_ts::ObjectType>(type))
        {
            return "object";
        }

        if (isa<mlir_ts::InterfaceType>(type))
        {
            return "interface";
        }

        if (isa<mlir_ts::OpaqueType>(type))
        {
            return "object";
        }

        // A Shared<T> handle (own spec 23.2) is what JavaScript's `typeof` calls a wrapper object.
        // Its descriptor is keyed by the type, so Shared<A> and Shared<B> still get distinct ones.
        if (isa<mlir_ts::SharedType, mlir_ts::WeakRefType, mlir_ts::GpuArrayType, mlir_ts::NpuArrayType>(type))
        {
            return "object";
        }

        if (isa<mlir_ts::SymbolType>(type))
        {
            return "symbol";
        }

        if (isa<mlir_ts::UndefinedType>(type))
        {
            return UNDEFINED_NAME;
        }

        if (isa<mlir_ts::UnknownType>(type))
        {
            return "unknown";
        }

        // a @value class or interface is an object to the program, as in TypeScript
        if (isa<mlir_ts::ValueType>(type))
        {
            return "object";
        }

        if (isa<mlir_ts::ConstTupleType>(type))
        {
            return "tuple";
        }

        if (isa<mlir_ts::TupleType>(type))
        {
            return "tuple";
        }

        if (isa<mlir_ts::ArrayType>(type))
        {
            return "array";
        }

        if (isa<mlir_ts::ConstArrayType>(type))
        {
            return "array";
        }

        if (auto subType = dyn_cast<mlir_ts::RefType>(type))
        {
            return typeOfAsString(subType.getElementType());
        }

        if (auto subType = dyn_cast<mlir_ts::ValueRefType>(type))
        {
            return typeOfAsString(subType.getElementType());
        }

        if (auto subType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            return typeOfAsString(subType.getElementType());
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            return typeOfAsString(literalType.getElementType());
        }

        if (isa<mlir_ts::NullType>(type))
        {
            return "null";
        }        

        if (isa<mlir_ts::CharType>(type))
        {
            return "char";
        }

        LLVM_DEBUG(llvm::dbgs() << "TypeOf: " << type << "\n");

        return "";
    }    

    mlir::Value typeOfLogic(mlir::Location loc, mlir::Type type)
    {
        return typeDescriptorValue(loc, type);
    }

    // `asksNull`: the program's `typeof s` of a `string | null` or a function that may be null, one pointer with no tag, asks
    // whether it is null (#1673)
    mlir::Value typeOfLogic(mlir::Location loc, mlir::Value value, mlir::Type origType, CompileOptions& compileOptions,
                            bool asksNull = false)
    {
        // `unknown` holds the box `any` does
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(origType))
        {
            // AnyLogic al(op, rewriter, tch, loc);
            // return al.getTypeOfAny(value);
            return rewriter.create<mlir_ts::TypeOfAnyOp>(loc, mlir_ts::StringType::get(rewriter.getContext()), value);
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(origType))
        {
            MLIRTypeHelper mth(rewriter.getContext(), compileOptions);

            mlir::Type baseType;
            bool needTag = mth.isUnionTypeNeedsTag(loc, unionType, baseType);
            if (needTag)
            {
                return rewriter.create<mlir_ts::GetTypeInfoFromUnionOp>(loc, mlir_ts::StringType::get(rewriter.getContext()), value);
            }

            // `T | null` of a @value type that holds null in a pointer of its own (MLIRTypeHelper::
            // getValueNullNiche) is T with no tag: null is that pointer null, so asked here
            auto isNullablePointer = asksNull && (isa<mlir_ts::StringType>(baseType) || mth.isAnyFunctionType(baseType))
                && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::NullType>(member); });
            if (isa<mlir_ts::ValueType>(baseType) || isNullablePointer)
            {
                auto stringType = mlir_ts::StringType::get(rewriter.getContext());
                auto nullValue = rewriter.create<mlir_ts::NullOp>(loc, mlir_ts::NullType::get(rewriter.getContext()));
                auto isNull = rewriter.create<mlir_ts::LogicalBinaryOp>(
                    loc, mlir_ts::BooleanType::get(rewriter.getContext()),
                    rewriter.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsEqualsToken), value, nullValue);
                auto ifOp = rewriter.create<mlir_ts::IfOp>(loc, stringType, isNull, true);

                rewriter.setInsertionPointToStart(&ifOp.getThenRegion().back());
                rewriter.create<mlir_ts::ResultOp>(loc, typeDescriptorValue(loc, mlir_ts::NullType::get(rewriter.getContext())));

                rewriter.setInsertionPointToStart(&ifOp.getElseRegion().back());
                rewriter.create<mlir_ts::ResultOp>(loc, typeOfLogic(loc, baseType));

                rewriter.setInsertionPointAfter(ifOp);
                return ifOp.getResult(0);
            }

            origType = baseType;
        }

        if (auto subType = dyn_cast<mlir_ts::OptionalType>(origType))
        {
            auto dataTypeIn = subType.getElementType();
            auto resultType = mlir_ts::StringType::get(value.getContext());

            // ts.if
            auto hasValue = rewriter.create<mlir_ts::HasValueOp>(loc, mlir_ts::BooleanType::get(value.getContext()), value);
            auto ifOp = rewriter.create<mlir_ts::IfOp>(loc, resultType, hasValue, true);

            // then block
            auto &thenRegion = ifOp.getThenRegion();

            rewriter.setInsertionPointToStart(&thenRegion.back());

            mlir::Value valueOfOpt = rewriter.create<mlir_ts::ValueOp>(loc, subType.getElementType(), value);
            auto typeOfValue = typeOfLogic(loc, valueOfOpt, valueOfOpt.getType(), compileOptions, asksNull);
            rewriter.create<mlir_ts::ResultOp>(loc, typeOfValue);

            // else block
            auto &elseRegion = ifOp.getElseRegion();

            rewriter.setInsertionPointToStart(&elseRegion.back());

            // goes through a descriptor like every other tag, so an "any" holding an empty
            // optional carries a recoverable descriptor rather than a bare literal
            auto undefStrValue = typeDescriptorValue(loc, mlir_ts::UndefinedType::get(rewriter.getContext()));
            rewriter.create<mlir_ts::ResultOp>(loc, undefStrValue);

            rewriter.setInsertionPointAfter(ifOp);

            return ifOp.getResult(0);
        }

        return typeOfLogic(loc, origType);
    }
};
} // namespace typescript

#endif // MLIR_TYPESCRIPT_TYPEOFHELPER_H_
