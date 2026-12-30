#ifndef MLIR_TYPESCRIPT_COMMONGENLOGIC_MLIRPRINTER_H_
#define MLIR_TYPESCRIPT_COMMONGENLOGIC_MLIRPRINTER_H_

#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/DOM.h"
#include "TypeScript/MLIRLogic/MLIRGenStore.h"
#include "TypeScript/MLIRLogic/MLIRTypeIterator.h"
#include "TypeScript/MLIRLogic/MLIRHelper.h"

#include "llvm/Support/Debug.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/StringExtras.h"

#include <functional>

#define DEBUG_TYPE "mlir"

namespace mlir_ts = mlir::typescript;

namespace typescript
{

class MLIRPrinter
{
  public:

    // print an object held by reference (ObjectType over a tuple, e.g. a generator's object)
    // as `BoxedObject<{...}>` rather than as its bare shape `{...}`, which reads back as a
    // value tuple. Declaration text (__decls) needs it: an importer that took the object for a
    // value would disagree with the library on its layout. Off for diagnostics.
    bool printBoxedObjectTypes = false;

    // object-literal references (TEMPORARY switch while it is developed): `{...}` reads back as an object type, so an
    // object type over a tuple prints as `{...}` and a value tuple of named fields as `[x: number, ...]` - but an
    // iterator's result and a construct signature's tuple, which `{...}` still reads back as tuples
    bool objectTypesAreReferences = false;

    // print a field name that is not an identifier (an internal one such as a generator's
    // `.step`) quoted, `".step": s32`: unquoted it is a syntax error, and the importer dropped
    // the whole declaration. Off for diagnostics.
    bool quoteNonIdentifierFieldNames = false;

    // a specialization of a generic class printed the way it is written, `Box<Tree>`, rather
    // than by its internal name `Box<!ts.class<Tree, ...>>`, which does not parse back. Gives
    // the generic's name and the type arguments in order; the printer has no class registry, so
    // declaration text (__decls) supplies it. Unset for diagnostics.
    std::function<bool(mlir_ts::ClassType, std::string &, SmallVectorImpl<mlir::Type> &)> getClassSpecialization;

    // the name of a type alias that holds itself (`type J = number | Record<string, J>`), for the type it is and for what
    // stands for it inside it; empty for any other type. Its name is all there is to write: spelled out it has no end (#2430).
    // Unset for diagnostics.
    std::function<std::string(mlir::Type)> getRecursiveAliasName;

    // a union's members in the order they were written in (MLIRGenImpl::membersAsWritten): a mapped type over the union has
    // its fields so, and an importer that reads the union sorted would lay them out in another order. Unset for diagnostics.
    std::function<SmallVector<mlir::Type>(mlir_ts::UnionType)> getMembersAsWritten;

    template <typename T>
    void printFieldName(T &out, mlir::Attribute id)
    {
        if (quoteNonIdentifierFieldNames)
        {
            if (auto strAttr = dyn_cast<mlir::StringAttr>(id))
            {
                auto name = strAttr.getValue();
                auto isIdentifierChar = [](char c) { return llvm::isAlnum(c) || c == '_' || c == '$'; };
                if (name.empty() || llvm::isDigit(name.front()) || !llvm::all_of(name, isIdentifierChar))
                {
                    out << "\"";
                    out.write_escaped(name);
                    out << "\"";
                    return;
                }
            }
        }

        printAttribute(out, id, true);
    }

    // a C variadic function type (`@varargs`) reads back as `CVarArgs<(...) => ...>`; an arrow
    // type alone would read back as a TypeScript function, called another way
    template <typename T, typename F>
    void printCVarArgsOrFuncType(T &out, F t)
    {
        if (t.isCVarArg())
        {
            out << "CVarArgs<";
            printFuncType(out, t);
            out << ">";
            return;
        }

        printFuncType(out, t);
    }

    template <typename T, typename F>
    void printFuncType(T &out, F t)
    {
        out << "(";
        auto first = true;
        auto index = 0;
        auto size = t.getInputs().size();
        auto isVar = t.getIsVarArg();
        for (auto subType : t.getInputs())
        {
            // an opaque/object-typed first input is an implicit `this` param
            // (method-member convention, see isBoundReference) - it is not
            // declarable in source syntax ("Opaque" doesn't parse back), so
            // omit it like DeclarationPrinter::printParams omits `this`.
            if (index == 0 &&
                (isa<mlir_ts::OpaqueType>(subType) || (isa<mlir_ts::ObjectType>(subType) && !isa<mlir_ts::TupleType>(cast<mlir_ts::ObjectType>(subType).getStorageType()))))
            {
                index++;
                size--;
                continue;
            }

            if (!first)
            {
                out << ", ";
            }

            if (isVar && size == 1)
            {
                out << "...";
            }

            out << "p" << index << ": ";

            printType(out, subType);
            first = false;
            index ++;
            size --;
        }
        out << ") => ";

        if (t.getNumResults() == 0)
        {
            out << "void";
        }
        else if (t.getNumResults() == 1)
        {
            printType(out, t.getResults().front());
        }
        else
        {
            out << "[";
            auto first = true;
            for (auto subType : t.getResults())
            {
                if (!first)
                {
                    out << ", ";
                }

                printType(out, subType);
                first = false;
            }

            out << "]";
        }
    }

    // method-signature form ("(...params): result") of printFuncType's output,
    // for an object/interface field whose type is a `this`-taking FunctionType
    // (a method) - see printFields' FunctionType case for why this must be
    // textually distinct from a property with an arrow-type annotation.
    template <typename T, typename F>
    void printFuncTypeAsMethodSignature(T &out, F t)
    {
        out << "(";
        auto first = true;
        auto index = 0;
        auto size = t.getInputs().size();
        auto isVar = t.getIsVarArg();
        for (auto subType : t.getInputs())
        {
            if (index == 0 &&
                (isa<mlir_ts::OpaqueType>(subType) || (isa<mlir_ts::ObjectType>(subType) && !isa<mlir_ts::TupleType>(cast<mlir_ts::ObjectType>(subType).getStorageType()))))
            {
                index++;
                size--;
                continue;
            }

            if (!first)
            {
                out << ", ";
            }

            if (isVar && size == 1)
            {
                out << "...";
            }

            out << "p" << index << ": ";

            printType(out, subType);
            first = false;
            index++;
            size--;
        }
        out << "): ";

        if (t.getNumResults() == 0)
        {
            out << "void";
        }
        else if (t.getNumResults() == 1)
        {
            printType(out, t.getResults().front());
        }
        else
        {
            out << "[";
            auto first = true;
            for (auto subType : t.getResults())
            {
                if (!first)
                {
                    out << ", ";
                }

                printType(out, subType);
                first = false;
            }

            out << "]";
        }
    }

    // allowMethodSignature: method-signature syntax ("name(...): result") is only
    // valid TS grammar inside object-type-literal braces "{...}" - a tuple "[...]"
    // element can't use it, so printTupleType must pass false here.
    template <typename T, typename TPL>
    void printFields(T &out, TPL t, bool allowMethodSignature)
    {
        auto first = true;
        for (auto field : t.getFields())
        {
            if (!first)
            {
                out << ", ";
            }

            // a FunctionType field (a method, taking an explicit `this` first
            // param - see printFuncType's `this`-omission comment) must print as
            // method-signature syntax ("name(...): result"), which the parser
            // resolves back through getMethodSignature to plain FunctionType.
            // Printing it as a property with an arrow-type annotation
            // ("name: (...) => result") is textually identical to what a
            // genuinely bound/hybrid closure field would print, so on reimport
            // it would parse back as HybridFunctionType instead - a different,
            // wider (two-pointer-struct vs single-pointer) storage layout that
            // silently misaligns every subsequent read through the field.
            // A C variadic function field is a value, not a method: it prints as `CVarArgs<...>`,
            // which reads back as the same one-pointer type.
            // (a field whose type could not be made has none: printType prints it as <unresolved>)
            if (allowMethodSignature && field.id && isa_and_nonnull<mlir_ts::FunctionType>(field.type)
                && !mlir::cast<mlir_ts::FunctionType>(field.type).isCVarArg())
            {
                printFieldName(out, field.id);
                printFuncTypeAsMethodSignature(out, mlir::cast<mlir_ts::FunctionType>(field.type));
                first = false;
                continue;
            }

            if (field.id)
            {
                printFieldName(out, field.id);
                out << ":";
            }

            printType(out, field.type);
            first = false;
        }
    }

    template <typename T, typename TPL>
    void printTupleType(T &out, TPL t)
    {
        out << "[";
        printFields(out, t, false);
        out << "]";
    }

    template <typename T, typename TPL>
    void printObjectType(T &out, TPL t)
    {
        // an object type reached again inside itself (a method of it taking or returning it) printed its
        // fields again without end - the stack overflowed. Inside itself it is `object`.
        auto key = t.getAsOpaquePointer();
        if (llvm::is_contained(objectTypesInProgress, key))
        {
            out << "object";
            return;
        }

        objectTypesInProgress.push_back(key);
        out << "{";
        printFields(out, t, true);
        out << "}";
        objectTypesInProgress.pop_back();
    }

    // the object types printObjectType is printing, outermost first
    llvm::SmallVector<const void *, 4> objectTypesInProgress;

    // a tuple whose fields are all named (real `id`, as opposed to a
    // positional element with no id) is structurally an object, not a
    // positional tuple - print it with printObjectType so method-shaped
    // FunctionType fields round-trip via method-signature syntax instead of
    // silently downgrading to arrow-type syntax (HybridFunctionType on
    // reimport - see printFields' allowMethodSignature comment for the full
    // mechanism and why this matters for cross-module @dllimport decls).
    template <typename TPL>
    bool isObjectShapedTuple(TPL t)
    {
        auto fields = t.getFields();
        // a numeric id (IntegerAttr/FloatAttr) marks a positional element of an
        // array-mode const tuple (e.g. the literal-type tuple `[1, 2, 3]`, see
        // getTupleFieldInfo's arrayMode path) - only a string/symbol id denotes
        // a genuine named field, so only those make the tuple object-shaped.
        return !fields.empty() && llvm::all_of(fields, [](auto &field) {
            return field.id && (isa<mlir::StringAttr>(field.id) || isa<mlir::FlatSymbolRefAttr>(field.id));
        });
    }

    // the tuples `{...}` still reads back as, under object-literal references: an iterator's result (`{ value, done }`)
    // and a type literal with a construct signature (its `.new_ctor`)
    template <typename TPL>
    bool readsBackAsTuple(TPL t)
    {
        auto fields = t.getFields();
        auto name = [](auto &field) {
            auto id = dyn_cast_or_null<mlir::StringAttr>(field.id);
            return id ? id.getValue() : llvm::StringRef();
        };
        if (llvm::any_of(fields, [&](auto &field) { return name(field) == ".new_ctor"; }))
        {
            return true;
        }

        return fields.size() <= 2 && llvm::all_of(fields, [&](auto &field) { return name(field) == "value" || name(field) == "done"; })
            && llvm::any_of(fields, [&](auto &field) { return name(field) == "done"; });
    }

    template <typename T, typename TPL>
    void printTupleOrObjectType(T &out, TPL t)
    {
        // a value tuple of named fields: tuple syntax, as `{...}` is an object type now
        if (objectTypesAreReferences && isObjectShapedTuple(t) && !readsBackAsTuple(t))
        {
            // (a name that is no identifier, `.this` of a closure's captured box, is no tuple label: the fields in braces,
            // in `ValueTuple<...>`, which reads them back as the tuple)
            auto identifierNames = llvm::all_of(t.getFields(), [](auto &field) {
                auto id = dyn_cast_or_null<mlir::StringAttr>(field.id);
                if (!id || id.getValue().empty() || !(isalpha((unsigned char)id.getValue().front()) || id.getValue().front() == '_' || id.getValue().front() == '$'))
                {
                    return false;
                }

                return llvm::all_of(id.getValue(), [](char c) { return isalnum((unsigned char)c) || c == '_' || c == '$'; });
            });
            if (!identifierNames)
            {
                out << "ValueTuple<";
                printObjectType(out, t);
                out << ">";
                return;
            }

            printTupleType(out, t);
            return;
        }

        if (isObjectShapedTuple(t))
        {
            printObjectType(out, t);
        }
        else
        {
            printTupleType(out, t);
        }
    }

    template <typename T, typename U>
    void printUnionType(T &out, U t, const char *S)
    {
        auto first = true;
        SmallVector<mlir::Type> members(t.getTypes());
        if constexpr (std::is_same_v<U, mlir_ts::UnionType>)
        {
            if (getMembersAsWritten)
            {
                members = getMembersAsWritten(t);
            }
        }

        for (auto subType : members)
        {
            if (!first)
            {
                out << S;
            }

            printType(out, subType);
            first = false;
        }        
    }
    
    template <typename T>
    void printAttribute(T &out, mlir::Attribute attr, bool stringAsFieldName =  false)
    {
        llvm::TypeSwitch<mlir::Attribute>(attr)
            .template Case<mlir::StringAttr>([&](auto a) {
                if (stringAsFieldName)
                {
                    out << a.getValue().str().c_str();
                }
                else
                {
                    out << "\"";
                    out.write_escaped(a.str().c_str());
                    out << "\"";
                }
            })
            .template Case<mlir::FlatSymbolRefAttr>([&](auto a) {
                out << a.getValue().str().c_str();
            })            
            .template Case<mlir::IntegerAttr>([&](auto a) {
                SmallVector<char> Str;
                // signed unless its type says otherwise: `-1` was printed 4294967295 (#1972)
                auto intType = dyn_cast<mlir::IntegerType>(a.getType());
                // a boolean: `true` was printed -1, which an importer read as a number (#2486)
                if (intType && intType.getWidth() == 1)
                {
                    out << (a.getValue().isZero() ? "false" : "true");
                    return;
                }

                if (intType && intType.isUnsigned())
                    a.getValue().toStringUnsigned(Str);
                else
                    a.getValue().toStringSigned(Str);
                StringRef strRef(Str.data(), Str.size());
                out << strRef.str().c_str();
            })
            .template Case<mlir::FloatAttr>([&](auto a) {
                SmallVector<char> Str;
                a.getValue().toString(Str);
                StringRef strRef(Str.data(), Str.size());
                out << strRef.str().c_str();
            })            
            .Default([&](mlir::Attribute a) {
                // e.g. mlir::BoolAttr (a distinct attribute kind from IntegerAttr in this
                // codebase, per MLIRCodeLogic.h's own separate BoolAttr/IntegerAttr cases) isn't
                // handled above; fall back to the attribute's own default printer instead of
                // crashing, matching this class's sibling printType's Default a few lines below.
                LLVM_DEBUG(llvm::dbgs() << "\n!! Type print is not implemented for : " << a << "\n";);
                out << a;
            });
    }

    template <typename T>
    void printType(T &out, mlir::Type type)
    {
        // a type that could not be made (`() => Generator<T>` with no Generator type): printed in the diagnostic
        // that reports it, where it crashed
        if (!type)
        {
            out << "<unresolved>";
            return;
        }

        if (getRecursiveAliasName)
        {
            if (auto aliasName = getRecursiveAliasName(type); !aliasName.empty())
            {
                out << aliasName.c_str();
                return;
            }
        }

        printTypeBody(out, type);
    }

    // what the type is, a type alias that holds itself too: the text of its own declaration
    template <typename T>
    void printTypeBody(T &out, mlir::Type type)
    {

        // the element of an array type: a union, an intersection or a function type in parentheses, or
        // `(A | null)[]` came out as `A | null[]`, a union of A and an array of null
        auto printElementType = [&](mlir::Type elementType) {
            auto parenthesized = isa<mlir_ts::UnionType, mlir_ts::IntersectionType, mlir_ts::FunctionType,
                                     mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType>(elementType);
            if (parenthesized)
            {
                out << "(";
            }

            printType(out, elementType);
            if (parenthesized)
            {
                out << ")";
            }

            out << "[]";
        };

        llvm::TypeSwitch<mlir::Type>(type)
            .template Case<mlir_ts::ArrayType>([&](auto t) {
                // (the element of `type Nested = (number | Nested)[]` has no name to be written by)
                auto alias = dyn_cast<mlir_ts::RecursiveAliasType>(t.getStoredElement());
                printElementType(getRecursiveAliasName && alias && alias.getName().getValue().ends_with(RECURSIVE_ALIAS_ELEMENT_SUFFIX)
                    ? t.getElementType() : t.getStoredElement());
            })
            .template Case<mlir_ts::RecursiveAliasType>([&](auto t) {
                out << t.getName().getValue().str().c_str();
            })
            .template Case<mlir_ts::BoundFunctionType>([&](auto t) {
                printFuncType(out, t);
            })
            .template Case<mlir_ts::BoundRefType>([&](auto t) {
                printType(out, t.getElementType());
            })
            .template Case<mlir_ts::ClassType>([&](auto t) {
                std::string genericName;
                SmallVector<mlir::Type> typeArgs;
                if (getClassSpecialization && getClassSpecialization(t, genericName, typeArgs))
                {
                    // the dictionary of an alias inside it is known by what it is written as (recursiveAliasDictionary)
                    if (genericName == OBJECT_DICTIONARY_CLASS_NAME && typeArgs.size() == 1 && getRecursiveAliasName
                        && !getRecursiveAliasName(typeArgs.front()).empty())
                    {
                        out << "{ [k: string]: ";
                        printType(out, typeArgs.front());
                        out << " }";
                        return;
                    }

                    out << genericName.c_str() << "<";
                    auto first = true;
                    for (auto typeArg : typeArgs)
                    {
                        if (!first)
                        {
                            out << ", ";
                        }

                        first = false;
                        printType(out, typeArg);
                    }

                    out << ">";
                    return;
                }

                out << t.getName().getValue().str().c_str();
            })
            .template Case<mlir_ts::ClassValueType>([&](auto t) {
                out << "typeof ";
                printType(out, t.getClassType());
            })
            .template Case<mlir_ts::ClassStorageType>([&](auto t) {
                printTupleType(out, t);                                
            })
            .template Case<mlir_ts::InterfaceType>([&](auto t) {
                out << t.getName().getValue().str().c_str();
            })
            // a @value class or interface is named as it was declared
            .template Case<mlir_ts::ValueType>([&](auto t) {
                out << t.getName().getValue().str().c_str();
            })
            .template Case<mlir_ts::ConstArrayType>([&](auto t) {
                printElementType(t.getElementType());
            })
            .template Case<mlir_ts::ConstArrayValueType>([&](auto t) {
                printElementType(t.getElementType());
            })
            .template Case<mlir_ts::ConstTupleType>([&](auto t) {
                printTupleOrObjectType(out, t);
            })
            .template Case<mlir_ts::EnumType>([&](auto t) {
                //printType(out, t.getElementType());
                out << t.getName().getValue().str().c_str();
            })
            .template Case<mlir_ts::FunctionType>([&](auto t) {
                printCVarArgsOrFuncType(out, t);
            })
            .template Case<mlir_ts::HybridFunctionType>([&](auto t) {
                printCVarArgsOrFuncType(out, t);
            })
            .template Case<mlir_ts::ConstructFunctionType>([&](auto t) {
                out << "new ";
                printFuncType(out, t);
            })
            .template Case<mlir_ts::ExtensionFunctionType>([&](auto t) {
                printFuncType(out, t);
            })            
            .template Case<mlir_ts::InferType>([&](auto t) {
                out << "infer ";
                printType(out, t.getElementType());
            })
            .template Case<mlir_ts::LiteralType>([&](auto t) {
                // a symbol's literal is its name, not text the program has (MLIRGenImpl::mlirGenSymbolCall)
                if (isa<mlir_ts::SymbolType>(t.getElementType()))
                {
                    out << "symbol";
                    return;
                }

                printAttribute(out, t.getValue());
                // printType(out, t.getElementType());
            })
            .template Case<mlir_ts::OptionalType>([&](auto t) {
                printType(out, t.getElementType());
                out << " | undefined";
            })
            .template Case<mlir_ts::RefType>([&](auto t) {
                out << "Reference<";
                printType(out, t.getElementType());
                out << ">";
            })
            .template Case<mlir_ts::WeakRefType>([&](auto t) {
                out << "WeakRef<";
                printType(out, t.getElementType());
                out << ">";
            })
            .template Case<mlir_ts::NpuArrayType>([&](auto t) {
                out << "NpuArray";
            })
            .template Case<mlir_ts::GpuArrayType>([&](auto t) {
                out << "GpuArray<";
                printType(out, t.getElementType());
                out << ">";
            })
            .template Case<mlir_ts::SharedType>([&](auto t) {
                out << "Shared<";
                printType(out, t.getElementType());
                out << ">";
            })
            .template Case<mlir_ts::TupleType>([&](auto t) {
                printTupleOrObjectType(out, t);
            })
            .template Case<mlir_ts::UnionType>([&](auto t) {
                printUnionType(out, t, " | ");
            })
            .template Case<mlir_ts::IntersectionType>([&](auto t) {
                printUnionType(out, t, " & ");
            })
            .template Case<mlir_ts::ValueRefType>([&](auto t) {
                printType(out, t.getElementType());
            })
            .template Case<mlir_ts::ConditionalType>([&](auto t) {
                printType(out, t.getCheckType());
                out << "extends";
                printType(out, t.getCheckType());
                out << " ? ";
                printType(out, t.getTrueType());
                out << " : ";
                printType(out, t.getFalseType());
            })
            .template Case<mlir_ts::IndexAccessType>([&](auto t) {
                printType(out, t.getType());
                out << "[";
                printType(out, t.getIndexType());
                out << "]";
            })
            .template Case<mlir_ts::KeyOfType>([&](auto t) {
                out << "keyof ";
                printType(out, t.getElementType());
            })
            .template Case<mlir_ts::MappedType>([&](auto t) {
                out << "[";
                printType(out, t.getElementType());
                out << " of ";
                printType(out, t.getNameType());
                out << " extends ";
                printType(out, t.getConstrainType());
                out << "]";
            })
            .template Case<mlir_ts::TypeReferenceType>([&](auto t) {
                printAttribute(out, t.getName());
                if (t.getTypes().size() > 0)
                {
                    out << "<";
                    auto first = true;
                    for (auto subType : t.getTypes())
                    {
                        if (!first)
                        {
                            out << ", ";
                        }

                        printType(out, subType);
                        first = false;
                    }
                    out << ">";
                }
            })
            .template Case<mlir_ts::TypePredicateType>([&](auto t) {
                printType(out, t.getElementType());
            })
            .template Case<mlir_ts::NamedGenericType>([&](auto t) {
                out << t.getName().getValue().str().c_str();
            })
            .template Case<mlir_ts::ObjectType>([&](auto t) {
                // print the structural shape (field/method names+types), not just
                // "object", so a cross-module @dllimport declaration for an
                // inferred (unannotated) object-literal export round-trips back
                // into a real structural type on reimport instead of degrading to
                // bare `object` (which has no fields/methods to cast against).
                auto storageType = t.getStorageType();
                auto isBoxedShape = isa<mlir_ts::TupleType>(storageType) || isa<mlir_ts::ConstTupleType>(storageType)
                    || isa<mlir_ts::ObjectStorageType>(storageType);
                // (an object type is what `{...}` reads back as, under object-literal references)
                if (objectTypesAreReferences)
                {
                    isBoxedShape = false;
                }

                if (isBoxedShape && printBoxedObjectTypes)
                {
                    out << "BoxedObject<";
                }

                if (auto tupleType = dyn_cast<mlir_ts::TupleType>(storageType))
                {
                    printObjectType(out, tupleType);
                }
                else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(storageType))
                {
                    printObjectType(out, constTupleType);
                }
                else if (auto objectStorageType = dyn_cast<mlir_ts::ObjectStorageType>(storageType))
                {
                    printObjectType(out, objectStorageType);
                }
                else
                {
                    out << "object";
                }

                if (isBoxedShape && printBoxedObjectTypes)
                {
                    out << ">";
                }
            })
            .template Case<mlir_ts::ObjectStorageType>([&](auto t) {
                printObjectType(out, t);
            })
            .template Case<mlir_ts::NeverType>([&](auto) { 
                out << "never";
            })
            .template Case<mlir_ts::UnknownType>([&](auto) {
                out << "unknown";
            })
            .template Case<mlir_ts::AnyType>([&](auto) {
                out << "any";
            })
            .template Case<mlir_ts::NumberType>([&](auto) {
                out << "number";
            })
            .template Case<mlir_ts::StringType>([&](auto) {
                out << "string";
            })
            .template Case<mlir_ts::BooleanType>([&](auto) {
                out << "boolean";
            })
            .template Case<mlir_ts::UndefinedType>([&](auto t) {
                out << "undefined";
            })
            .template Case<mlir_ts::VoidType>([&](auto) {
                out << "void";
            })
            .template Case<mlir_ts::ByteType>([&](auto) {
                out << "byte";
            })
            .template Case<mlir_ts::CharType>([&](auto) {
                out << "char";
            })
            .template Case<mlir_ts::OpaqueType>([&](auto) {
                out << "Opaque";
            })
            .template Case<mlir_ts::ConstType>([&](auto) {
                out << "const";
            })
            .template Case<mlir_ts::SymbolType>([&](auto) {
                out << "symbol";
            })             
            .template Case<mlir_ts::NullType>([&](auto) {
                out << "null";
            })
            .template Case<mlir_ts::BigIntType>([&](auto) {
                out << "bigint";
            })
            .template Case<mlir_ts::NamespaceType>([&](auto t) {
                out << t.getName().getValue().str().c_str();
            })
            .template Case<mlir::NoneType>([&](auto) {
                out << "void";
            })
            .template Case<mlir::IntegerType>([&](auto t) {
                if (t.isSigned())
                    out << "s";
                else if (t.isSignless())
                    out << "i";
                else
                    out << "u";
                out << t.getIntOrFloatBitWidth();
            })
            .template Case<mlir::FloatType>([&](auto t) {
                out << "f" << t.getIntOrFloatBitWidth();
            })
            .template Case<mlir::IndexType>([&](auto) {
                out << "index";
            })
            .Default([&](mlir::Type t) { 
                LLVM_DEBUG(llvm::dbgs() << "\n!! Type print is not implemented for : " << t << "\n";);
                out << t;
            });
    }
};

} // namespace typescript

#undef DEBUG_TYPE

#endif // MLIR_TYPESCRIPT_COMMONGENLOGIC_MLIRPRINTER_H_
