// Type-resolution methods of MLIRGenImpl (see MLIRGenImpl.h).

#include "MLIRGenImpl.h"

#include "llvm/ADT/ScopeExit.h"

namespace typescript
{
namespace mlirgen
{

    mlir::Type MLIRGenImpl::getType(Node typeReferenceAST, const GenContext &genContext)
    {
        auto kind = (SyntaxKind)typeReferenceAST;
        if (kind == SyntaxKind::BooleanKeyword)
        {
            return getBooleanType();
        }
        else if (kind == SyntaxKind::NumberKeyword)
        {
            return getNumberType();
        }
        else if (kind == SyntaxKind::BigIntKeyword)
        {
            return getBigIntType();
        }
        else if (kind == SyntaxKind::StringKeyword)
        {
            return getStringType();
        }
        else if (kind == SyntaxKind::VoidKeyword)
        {
            return getVoidType();
        }
        else if (kind == SyntaxKind::FunctionType)
        {
            return getFunctionType(typeReferenceAST.as<FunctionTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::ConstructorType)
        {
            // TODO: do I need to add flag to FunctionType to show that this is ConstructorType?
            return getConstructorType(typeReferenceAST.as<ConstructorTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::CallSignature)
        {
            return getCallSignature(typeReferenceAST.as<CallSignatureDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::MethodSignature)
        {
            return getMethodSignature(typeReferenceAST.as<MethodSignature>(), genContext);
        }
        else if (kind == SyntaxKind::ConstructSignature)
        {
            return getConstructSignature(typeReferenceAST.as<ConstructSignatureDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::IndexSignature)
        {
            return getIndexSignature(typeReferenceAST.as<IndexSignatureDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::TupleType)
        {
            return getTupleType(typeReferenceAST.as<TupleTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::TypeLiteral)
        {
            // an object type is a reference to an object, as in JavaScript: `!ts.object<!ts.tuple<...>>`
            // (docs/superpowers/specs/2026-12-11-object-literal-references-design.md); a tuple type
            // (`[x: number]`) stays a value. The other forms a type literal resolves to (a dictionary, a
            // function type, an array) are what they are.
            auto type = getTupleType(typeReferenceAST.as<TypeLiteralNode>(), genContext);
            // (`{}` takes any value but null and undefined, and keeps what it is: as an `unknown`. It was an object without
            // fields, which a text or a number given lost everything in)
            if (type && isa<mlir_ts::TupleType>(type) && mlir::cast<mlir_ts::TupleType>(type).getFields().empty() && objectTypesAreReferences
                && !(typeReferenceAST->internalFlags & InternalFlags::NotAValuesType))
            {
                return getUnknownType();
            }

            // ...except an iterator's result, `{ value: T, done: boolean }`: a value on purpose, made on every step
            // of a for-of, a spread or a generator (USER RULING 2026-12-11)
            if (type && isa<mlir_ts::TupleType>(type) && objectTypesAreReferences
                && !isIteratorResultShape(mlir::cast<mlir_ts::TupleType>(type).getFields())
                && !hasConstructSignature(mlir::cast<mlir_ts::TupleType>(type).getFields())
                // `{}`: any value but null and undefined (`T extends {}`), not an object's type
                && !mlir::cast<mlir_ts::TupleType>(type).getFields().empty())
            {
                return getObjectType(type);
            }

            return type;
        }
        else if (kind == SyntaxKind::ArrayType)
        {
            return getArrayType(typeReferenceAST.as<ArrayTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::UnionType)
        {
            return getUnionType(typeReferenceAST.as<UnionTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::IntersectionType)
        {
            return getIntersectionType(typeReferenceAST.as<IntersectionTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::ParenthesizedType)
        {
            return getParenthesizedType(typeReferenceAST.as<ParenthesizedTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::LiteralType)
        {
            return getLiteralType(typeReferenceAST.as<LiteralTypeNode>());
        }
        else if (kind == SyntaxKind::TypeReference)
        {
            return getTypeByTypeReference(typeReferenceAST.as<TypeReferenceNode>(), genContext);
        }
        else if (kind == SyntaxKind::TypeQuery)
        {
            return getTypeByTypeQuery(typeReferenceAST.as<TypeQueryNode>(), genContext);
        }
        else if (kind == SyntaxKind::ObjectKeyword)
        {
            return getObjectType(getAnyType());
        }
        else if (kind == SyntaxKind::AnyKeyword)
        {
            return getAnyType();
        }
        else if (kind == SyntaxKind::UnknownKeyword)
        {
            // TODO: do I need to have special type?
            return getUnknownType();
        }
        else if (kind == SyntaxKind::SymbolKeyword)
        {
            return getSymbolType();
        }
        else if (kind == SyntaxKind::UndefinedKeyword)
        {
            return getUndefinedType();
        }
        else if (kind == SyntaxKind::NullKeyword)
        {
            return getNullType();
        }
        else if (kind == SyntaxKind::TypePredicate)
        {
            // in runtime it is boolean (it is needed to track types)
            return getTypePredicateType(typeReferenceAST.as<TypePredicateNode>(), genContext);
        }
        else if (kind == SyntaxKind::ThisType)
        {
            if (genContext.thisType)
            {
                return genContext.thisType;
            }
            
            NodeFactory nf(NodeFactoryFlags::None);
            auto thisType = evaluate(nf.createToken(SyntaxKind::ThisKeyword), genContext);
            LLVM_DEBUG(llvm::dbgs() << "\n!! this type from variable: [" << thisType << "]\n";);
            return thisType;
        }
        else if (kind == SyntaxKind::Unknown)
        {
            return getUnknownType();
        }
        else if (kind == SyntaxKind::ConditionalType)
        {
            return getConditionalType(typeReferenceAST.as<ConditionalTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::TypeOperator)
        {
            return getTypeOperator(typeReferenceAST.as<TypeOperatorNode>(), genContext);
        }
        else if (kind == SyntaxKind::IndexedAccessType)
        {
            return getIndexedAccessType(typeReferenceAST.as<IndexedAccessTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::MappedType)
        {
            return mappedTypeAsObject(getMappedType(typeReferenceAST.as<MappedTypeNode>(), genContext));
        }
        else if (kind == SyntaxKind::TemplateLiteralType)
        {
            return getTemplateLiteralType(typeReferenceAST.as<TemplateLiteralTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::TypeParameter)
        {
            return getResolveTypeParameter(typeReferenceAST.as<TypeParameterDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::InferType)
        {
            return getInferType(loc(typeReferenceAST), typeReferenceAST.as<InferTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::OptionalType)
        {
            return getOptionalType(typeReferenceAST.as<OptionalTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::RestType)
        {
            return getRestType(typeReferenceAST.as<RestTypeNode>(), genContext);
        }
        else if (kind == SyntaxKind::NeverKeyword)
        {
            return getNeverType();
        }

        // not every TypeNode kind TS's grammar allows is handled above: say which is not
        if (kind == SyntaxKind::ImportType)
        {
            emitError(loc(typeReferenceAST)) << TSLANG_CODE(20715) << "'import(\"...\")' types are not supported: import the type with an import declaration";
        }
        else if (kind >= SyntaxKind::FirstJSDocNode && kind <= SyntaxKind::LastJSDocNode)
        {
            emitError(loc(typeReferenceAST)) << TSLANG_CODE(20716) << "JSDoc type syntax ('?T', 'T!', '*', ...) is not supported: write the TypeScript type";
        }
        else
        {
            emitError(loc(typeReferenceAST)) << TSLANG_CODE(20717) << "this kind of type is not supported";
        }

        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::getInferType(mlir::Location location, InferTypeNode inferTypeNodeAST, const GenContext &genContext)
    {
        auto type = getType(inferTypeNodeAST->typeParameter, genContext);
        if (!mlir::isa<mlir_ts::NamedGenericType>(type))
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! resolved infer type [" << type << "]\n";);
            // seems type has been resolved already in context
            return type;
        }

        auto inferType = getInferType(type);

        LLVM_DEBUG(llvm::dbgs() << "\n!! infer type [" << inferType << "]\n";);

        // TODO: review function 'extends' in MLIRTypeHelper with the same logic adding infer types to context

        if (genContext.inferTypes == nullptr)
        {
            emitError(location) << TSLANG_CODE(20718) << "infer can be used in Conditional Type only";
            return mlir::Type();
        }

        auto &typeParamsWithArgs = *genContext.inferTypes;
        mth.appendInferTypeToContext(location, type, inferType, typeParamsWithArgs);

        return inferType;
    }

    mlir::Type MLIRGenImpl::getResolveTypeParameter(StringRef typeParamName, bool defaultType, const GenContext &genContext)
    {
        // to build generic type with generic names
        auto foundAlias = genContext.typeAliasMap.find(typeParamName);
        if (foundAlias != genContext.typeAliasMap.end())
        {
            auto type = (*foundAlias).getValue();
            // LLVM_DEBUG(llvm::dbgs() << "\n!! type gen. param as alias [" << typeParamName << "] -> [" << type
            //                         << "]\n";);
            return type;
        }

        auto found = genContext.typeParamsWithArgs.find(typeParamName);
        if (found != genContext.typeParamsWithArgs.end())
        {
            auto type = (*found).getValue().second;
            //LLVM_DEBUG(llvm::dbgs() << "\n!! type gen. param [" << typeParamName << "] -> [" << type << "]\n";);
            return type;
        }

        if (defaultType)
        {
            // unresolved generic
            return getNamedGenericType(typeParamName);
        }

        // name is not found
        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::getResolveTypeParameter(TypeParameterDeclaration typeParameterDeclaration, const GenContext &genContext)
    {
        auto name = MLIRHelper::getName(typeParameterDeclaration->name);
        if (name.empty())
        {
            // grammar requires an Identifier for a type parameter's name, so this should be
            // unreachable; fail cleanly instead of crashing if that ever stops being true.
            emitError(loc(typeParameterDeclaration)) << TSLANG_CODE(20629) << "type parameter name cannot be empty";
            return mlir::Type();
        }

        return getResolveTypeParameter(name, true, genContext);
    }

    // the namespace `a.b` names, found by its names alone; none where one of them is something else
    NamespaceInfo::TypePtr MLIRGenImpl::namespaceOfEntityName(Node node, const GenContext &genContext)
    {
        if (node == SyntaxKind::QualifiedName)
        {
            auto outer = namespaceOfEntityName(node.as<QualifiedName>()->left, genContext);
            if (!outer)
            {
                return NamespaceInfo::TypePtr();
            }

            return namespaceNamed(outer, MLIRHelper::getName(node.as<QualifiedName>()->right));
        }

        if (node != SyntaxKind::Identifier)
        {
            return NamespaceInfo::TypePtr();
        }

        auto name = MLIRHelper::getName(node);
        for (auto info = currentNamespace; info; info = info->parentNamespace)
        {
            if (auto found = namespaceNamed(info, name))
            {
                return found;
            }

            // another declaration of the name is nearer
            if (info->classesMap.count(name) || info->enumsMap.count(name) || info->typeAliasMap.count(name)
                || info->interfacesMap.count(name))
            {
                break;
            }
        }

        return NamespaceInfo::TypePtr();
    }

    NamespaceInfo::TypePtr MLIRGenImpl::namespaceNamed(NamespaceInfo::TypePtr in, StringRef name)
    {
        auto leaf = [&](StringRef member) -> NamespaceInfo::TypePtr {
            if (auto found = currentNamespace->namespacesMap.find(member);
                found != currentNamespace->namespacesMap.end() && !found->second->isFunctionNamespace && !found->second->isModuleImport)
            {
                return found->second;
            }

            if (auto fullName = currentNamespace->importEqualsMap.find(member); fullName != currentNamespace->importEqualsMap.end())
            {
                return getNamespaceByFullName(fullName->second);
            }

            return NamespaceInfo::TypePtr();
        };

        MLIRNamespaceGuard ng(currentNamespace);
        currentNamespace = in;
        if (auto found = leaf(name))
        {
            return found;
        }

        return searchModules(name, leaf);
    }

    mlir::Type MLIRGenImpl::getTypeByTypeName(Node node, const GenContext &genContext)
    {
        if (node == SyntaxKind::Identifier)
        {
            auto name = MLIRHelper::getName(node);
            return resolveTypeByName(loc(node), name, genContext);
        }        
        else if (node == SyntaxKind::QualifiedName)
        {
            // a name of a namespace is the type it would be in the namespace: a @value class the value of its fields, an
            // interface of one call signature the function. Read as an expression, below, the class was the reference to
            // it, and a function of a module returning one crashed its importer.
            auto qualifiedName = node.as<QualifiedName>();
            if (auto namespaceInfo = namespaceOfEntityName(qualifiedName->left, genContext))
            {
                MLIRNamespaceGuard ng(currentNamespace);
                currentNamespace = namespaceInfo;
                if (auto type = resolveTypeByNameInNamespace(loc(node), MLIRHelper::getName(qualifiedName->right, stringAllocator), genContext))
                {
                    return type;
                }
            }

            auto result = mlirGen(node.as<QualifiedName>(), genContext);
            if (result.failed_or_no_value())
            {
                return mlir::Type();
            }

            auto val = V(result);
            return val.getType();
        }

        // TS's EntityName grammar is Identifier | QualifiedName, both handled above; fail
        // cleanly instead of crashing if this is ever reached some other way.
        emitError(loc(node)) << TSLANG_CODE(20719) << "unsupported type name";
        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::getFirstTypeFromTypeArguments(NodeArray<TypeNode> &typeArguments, const GenContext &genContext)
    {
        return getType(typeArguments->front(), genContext);
    }

    mlir::Type MLIRGenImpl::getSecondTypeFromTypeArguments(NodeArray<TypeNode> &typeArguments, const GenContext &genContext)
    {
        return getType(typeArguments[1], genContext);
    }

    // The element type X of the library's `class Array<T>` instantiated as `Array<X>` (its `data: T[]`), null for any
    // other type
    mlir::Type MLIRGenImpl::libraryArrayElementType(mlir::Type type)
    {
        auto classType = dyn_cast<mlir_ts::ClassType>(type);
        if (!classType || !classType.getName().getValue().starts_with("Array<"))
        {
            return mlir::Type();
        }

        auto storageType = dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType());
        if (!storageType)
        {
            return mlir::Type();
        }

        for (auto field : storageType.getFields())
        {
            if (auto id = dyn_cast_or_null<mlir::StringAttr>(field.id); id && id.getValue() == "data")
            {
                if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(field.type))
                {
                    return arrayType.getElementType();
                }
            }
        }

        return mlir::Type();
    }

    Reason MLIRGenImpl::testConstraint(mlir::Location location, llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> &pairs,
        const ts::TypeParameterDOM::TypePtr &typeParam, mlir::Type type, const GenContext &genContext,
        bool reportFailure) {
        // an F-bounded constraint (`interface Entity<T extends Entity<T>>`, `Customer extends Person<Customer>`)
        // instantiates itself again to be tested: past the limits it is not met, which does not fail the module
        MLIRValueGuard<int> nonFatalGuard(nonFatalInstantiations, nonFatalInstantiations + 1);

        // (the same parameter's constraint again, inside its own test: met - constraintsInTest)
        if (!constraintsInTest.insert(typeParam.get()).second)
        {
            return Reason::None;
        }

        auto constraintInTest = llvm::make_scope_exit([&]() { constraintsInTest.erase(typeParam.get()); });

        // we need to add current type into context to be able to use it in resolving "extends" constraints
        GenContext constraintGenContext(genContext);
        for (auto &typeParamWithArg : pairs)
        {
            // (in place of the caller's type parameter of that name, #1645)
            constraintGenContext.typeParamsWithArgs.insert_or_assign(typeParamWithArg.getKey(), typeParamWithArg.getValue());
        }

        constraintGenContext.typeParamsWithArgs.insert_or_assign(typeParam->getName(), std::make_pair(typeParam, type));

        auto constraintType = getType(typeParam->getConstraint(), constraintGenContext);
        if (!constraintType)
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! skip. failed. should be resolved later\n";);
            return Reason::Failure;
        }

        auto extendsResult = mth.extendsType(location, type, constraintType, pairs);
        // `T extends Record<string, X>` (a dictionary, TSLANG 215): an object of any fields can be given to one, as
        // to `{}`, which it was before - not only another dictionary
        if (extendsResult != ExtendsResult::True && dictionaryClassInfoOf(constraintType, genContext)
            && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::InterfaceType, mlir_ts::ClassType, mlir_ts::ObjectType>(type))
        {
            // (a type test, `v is V`, which reports nothing, asks whether it is one: `{ r: "a" | "b" }` is no Record<string, T[]>,
            // and the library's reduce, which asks so, made its accumulator of an element, #3050)
            auto isOne = true;
            llvm::SmallVector<mlir_ts::FieldInfo> fields;
            auto valueType = !reportFailure ? dictionaryValueTypeOf(constraintType, genContext) : mlir::Type();
            if (valueType && !isa<mlir_ts::ClassType, mlir_ts::InterfaceType>(type) && mlir::succeeded(mth.getFields(type, fields, true)))
            {
                isOne = llvm::all_of(fields, [&](auto &field) {
                    llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr, mlir::Type>> ofField;
                    auto result = mth.extendsType(location, field.type, valueType, ofField);
                    return (result == ExtendsResult::True || result == ExtendsResult::Any)
                           && mth.allOfUnionExtends(location, field.type, valueType, ofField);
                });
            }

            if (isOne)
            {
                extendsResult = ExtendsResult::True;
            }
        }

        // `K extends object`, an object of any shape: a class's instance, an interface, an object, an array and a tuple
        // are one, as in TypeScript (#1210). Only for a type parameter's constraint: in a conditional type
        // (`T extends object ? DeepReadonlyObject<T> : T`) an interface taken as one recurses into mapped types the
        // compiler refuses as circular (conditionalTypes1.ts)
        if (extendsResult != ExtendsResult::True)
        {
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(constraintType);
                objectType && isa<mlir_ts::AnyType>(objectType.getStorageType())
                && isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::TupleType, mlir_ts::ConstTupleType,
                       mlir_ts::ObjectType, mlir_ts::ArrayType, mlir_ts::ConstArrayType>(type))
            {
                extendsResult = ExtendsResult::True;
            }
        }

        // `A extends Array<any>` (the library's class Array<T>, a type `Array<X>` names): an array or a tuple is one,
        // as in TypeScript, where its elements extend X - `(...args: Args) => unknown` of `Args extends Array<any>`
        // given `(a: string) => ...` (GitHub #1198) was "Type [string] does not satisfy the constraint Array<any>"
        if (extendsResult != ExtendsResult::True)
        {
            if (auto arrayElement = libraryArrayElementType(constraintType))
            {
                auto extendsElement = [&](mlir::Type element) {
                    return isa<mlir_ts::AnyType, mlir_ts::UnknownType>(arrayElement)
                           || mth.extendsType(location, element, arrayElement, pairs) == ExtendsResult::True;
                };

                auto satisfied = false;
                if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
                {
                    satisfied = extendsElement(arrayType.getElementType());
                }
                else if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
                {
                    satisfied = extendsElement(constArrayType.getElementType());
                }
                else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
                {
                    satisfied = llvm::all_of(tupleType.getFields(), [&](auto field) { return extendsElement(field.type); });
                }
                else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
                {
                    satisfied = llvm::all_of(constTupleType.getFields(), [&](auto field) { return extendsElement(field.type); });
                }

                if (satisfied)
                {
                    extendsResult = ExtendsResult::True;
                }
            }
        }

        // `T extends { length: number }` (an interface or a type literal of that field alone) of a string or an array:
        // they have a length, as in TypeScript (#1789)
        if (extendsResult != ExtendsResult::True
            && (isa<mlir_ts::StringType, mlir_ts::ArrayType, mlir_ts::ConstArrayType>(type)
                || (isa<mlir_ts::LiteralType>(type) && isa<mlir_ts::StringType>(mlir::cast<mlir_ts::LiteralType>(type).getElementType())))
            && isa<mlir_ts::InterfaceType, mlir_ts::TupleType, mlir_ts::ObjectType>(constraintType))
        {
            llvm::SmallVector<mlir_ts::FieldInfo> fields;
            if (mlir::succeeded(mth.getFields(constraintType, fields)) && !fields.empty()
                && llvm::all_of(fields, [&](auto &field) {
                       auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                       return name && name.getValue() == LENGTH_FIELD_NAME && mth.isNumericType(mth.stripOptionalType(field.type));
                   }))
            {
                extendsResult = ExtendsResult::True;
            }
        }

        if (extendsResult != ExtendsResult::True)
        {
            // special case when we work with generic type(which are not specialized yet)
            if (mth.isGenericType(type))
            {
                pairs.insert({typeParam->getName(), std::make_pair(typeParam, type)});
                LLVM_DEBUG(llvm::dbgs() << "Extends result: " << type << " (because of generic).";);
                return Reason::None;                    
            }

            if (extendsResult == ExtendsResult::Any)
            {
                pairs.insert({typeParam->getName(), std::make_pair(typeParam, getAnyType())});
                LLVM_DEBUG(llvm::dbgs() << "Extends result: any.";);
                return Reason::None;                    
            }                

            if (extendsResult == ExtendsResult::Never)
            {
                pairs.insert({typeParam->getName(), std::make_pair(typeParam, getNeverType())});
                LLVM_DEBUG(llvm::dbgs() << "Extends result: never.";);
                return Reason::None;                    
            }

            LLVM_DEBUG(llvm::dbgs() << "Type " << type << " does extend "
                                    << constraintType << ".";);

            if (reportFailure)
            {
                emitWarning(location) << TSLANG_CODE(20720) << "" << "Type " << to_print(type) << " does not satisfy the constraint "
                                        << to_print(constraintType) << ".";
            }

            return Reason::FailedConstraint;
        }

        return Reason::NoConstraint;
    }

    std::tuple<mlir::LogicalResult, IsGeneric> MLIRGenImpl::zipTypeParameterWithArgument(
        mlir::Location location, llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> &pairs,
        const ts::TypeParameterDOM::TypePtr &typeParam, mlir::Type type, bool noExtendTest,
        const GenContext &genContext, bool mergeTypes, bool arrayMerge)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! assigning generic type: " << typeParam->getName() << " type: " << type
                                << "\n";);

        if (mth.isNoneType(type))
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! skip. failed.\n";);
            return {mlir::failure(), IsGeneric::False};
        }

        if (isa<mlir_ts::NamedGenericType>(type))
        {
            pairs.insert({typeParam->getName(), std::make_pair(typeParam, type)});
            return {mlir::success(), IsGeneric::True};
        }

        auto name = typeParam->getName();
        auto existType = pairs.lookup(name);
        if (existType.second)
        {
            if (existType.second != type)
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! replacing existing type for: " << name
                                        << " exist type: " << existType.second << " new type: " << type << "\n";);

                // a key already among the keys T is (`read({ a: 1, b: 2 }, "b")` for `{ [P in K]: V }` and `k: K`)
                auto isLiteralAmong = [](mlir::Type literal, mlir::Type keys) {
                    auto unionType = dyn_cast<mlir_ts::UnionType>(keys);
                    return unionType && isa<mlir_ts::LiteralType>(literal) && llvm::is_contained(unionType.getTypes(), literal);
                };
                if (mergeTypes && isLiteralAmong(type, existType.second))
                {
                    type = existType.second;
                }
                else if (mergeTypes && isLiteralAmong(existType.second, type))
                {
                    // ...in either order
                }
                else if (!isa<mlir_ts::NamedGenericType>(existType.second) && mergeTypes && !arrayMerge &&
                    (mth.numberLiteralFits(type, existType.second) || literalObjectFits(type, existType.second)))
                {
                    // a number literal argument yields to the type T already has from another one, when
                    // it holds the literal's value: `add<T>(ta: TA<T>, i: int, v: T)` called as
                    // `add(new TA<u16>(...), 0, 2)` is T = u16, the literal cast to it. Merged, T was the
                    // literal's s32, and TA<u16> did not pass for TA<s32>.
                    type = existType.second;
                }
                else if (!isa<mlir_ts::NamedGenericType>(existType.second) && mergeTypes && !arrayMerge &&
                         (mth.numberLiteralFits(existType.second, type) || literalObjectFits(existType.second, type)))
                {
                    // ...in either order: `add2<T>(v: T, ta: TA<T>)`
                }
                // `apply([[1, 2], [3]], (x: number[]) => x.length)`: the literal's integers are numbers (#2090)
                else if (mergeTypes && !arrayMerge && mth.arrayIntegersWiden(type, existType.second))
                {
                    type = existType.second;
                }
                else if (mergeTypes && !arrayMerge && mth.arrayIntegersWiden(existType.second, type))
                {
                }
                // `handlers.indexOf(f)` of a function that can be given as one of the array's: T was a union of both types, and
                // the array was read as one of such unions, where `f` was not found (#2744)
                else if (auto functionType = mergeTypes && !arrayMerge ? mth.functionTypeOfBoth(existType.second, type) : mlir::Type())
                {
                    type = functionType;
                }
                else if (!isa<mlir_ts::NamedGenericType>(existType.second) && mergeTypes)
                {
                    auto merged = false;
                    if (arrayMerge)
                    {
                        type = mth.arrayMergeType(location, existType.second, type, merged);
                    }
                    else
                    {
                        type = mth.mergeType(location, existType.second, type, merged);
                    }

                    LLVM_DEBUG(llvm::dbgs() << "\n!! result (after merge) type: " << type << "\n";);
                }

                // TODO: Do I need to join types?
                pairs[name] = std::make_pair(typeParam, type);
            }
        }
        else
        {
            pairs.insert({name, std::make_pair(typeParam, type)});
        }

        // we need to test constaint to infer some types
        auto constraint = typeParam->getConstraint();
        if (constraint)
        {
            // we ignore the test result but we need infered types, constraint will be checked later. Its errors are
            // ignored too: a constraint may name a type parameter after this one, not zipped yet (`__is<V extends T,
            // T>` of the default library, called `__is<A, B>(x)`), and "can't find type by name: T" stayed postponed,
            // printed first whenever the program failed for any other reason (#1470)
            mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
            testConstraint(location, pairs, typeParam, type, genContext, /*reportFailure*/ false);
        }

        return {mlir::success(), IsGeneric::False};
    }

    mlir::Type MLIRGenImpl::getTypeParameterDefault(TypeParameterDOM::TypePtr typeParam,
                                                    const llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> &pairs,
                                                    const GenContext &genContext)
    {
        auto typeNode = typeParam->hasDefault() ? typeParam->getDefault()
                        : typeParam->hasConstraint() ? typeParam->getConstraint() : TypeNode();
        if (!typeNode)
        {
            return mlir::Type();
        }

        // a default may name the type parameters before it (`<T = number, R = Resp<T>>`): those zipped so far are
        // known while it is read. It was read in the caller's context alone: "can't find type by name: T"
        GenContext defaultGenContext(genContext);
        for (auto &pair : pairs)
        {
            defaultGenContext.typeParamsWithArgs.insert_or_assign(pair.getKey(), pair.getValue());
        }

        return getType(typeNode, defaultGenContext);
    }

    std::pair<mlir::LogicalResult, IsGeneric> MLIRGenImpl::zipTypeParametersWithArguments(
        mlir::Location location, llvm::ArrayRef<TypeParameterDOM::TypePtr> typeParams, llvm::ArrayRef<mlir::Type> typeArgs,
        llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> &pairs, const GenContext &genContext)
    {
        auto anyNamedGenericType = IsGeneric::False;
        auto argsCount = typeArgs.size();
        for (auto [index, typeParam] : enumerate(typeParams))
        {
            auto isDefault = false;
            auto type = index < argsCount
                            ? typeArgs[index]
                            : (isDefault = true, getTypeParameterDefault(typeParam, pairs, genContext));
            if (!type)
            {
                if (isDefault && argsCount > 0)
                {
                    emitTooFewTypeArguments(location, typeParams, argsCount);
                }

                return {mlir::failure(), anyNamedGenericType};
            }

            auto [result, hasNamedGenericType] =
                zipTypeParameterWithArgument(location, pairs, typeParam, type, isDefault, genContext);
            if (mlir::failed(result))
            {
                return {mlir::failure(), anyNamedGenericType};
            }

            if (hasNamedGenericType == IsGeneric::True)
            {
                anyNamedGenericType = hasNamedGenericType;
            }
        }

        return {mlir::success(), anyNamedGenericType};
    }

    void MLIRGenImpl::emitTooFewTypeArguments(mlir::Location location, llvm::ArrayRef<TypeParameterDOM::TypePtr> typeParams,
                                              size_t argsCount)
    {
        auto required = llvm::count_if(typeParams, [](auto typeParam) { return !typeParam->hasDefault(); });
        auto diagnostic = emitError(location) << TSLANG_CODE(20721);
        diagnostic << "expected ";
        if (static_cast<size_t>(required) != typeParams.size())
        {
            diagnostic << required << "-" << typeParams.size();
        }
        else
        {
            diagnostic << typeParams.size();
        }

        diagnostic << " type arguments, but got " << argsCount;
    }

    // Does a function type in this type (its own, or one it is made of) have a result that could not be made
    // (getSignature under partial resolve: a class not declared yet)?
    static bool hasUnresolvedFunctionResult(mlir::Type type, int depth = 0)
    {
        if (!type)
        {
            return true;
        }

        if (depth > 8)
        {
            return false;
        }

        auto anyUnresolved = [&](mlir::ArrayRef<mlir::Type> types) {
            return llvm::any_of(types, [&](mlir::Type item) { return hasUnresolvedFunctionResult(item, depth + 1); });
        };

        return llvm::TypeSwitch<mlir::Type, bool>(type)
            .Case<mlir_ts::FunctionType>([&](auto funcType) {
                return anyUnresolved(funcType.getResults()) || anyUnresolved(funcType.getInputs());
            })
            .Case<mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>([&](auto funcType) {
                return anyUnresolved(funcType.getResults()) || anyUnresolved(funcType.getInputs());
            })
            .Case<mlir_ts::ArrayType, mlir_ts::OptionalType>([&](auto wrapped) {
                return hasUnresolvedFunctionResult(wrapped.getElementType(), depth + 1);
            })
            .Case<mlir_ts::UnionType>([&](auto unionType) { return anyUnresolved(unionType.getTypes()); })
            // (not an object type's fields: `Box<{ make: (a: number) => Base }>` before Base, made once Base is, took
            // an arrow given for `make` as a method of the object, and called it without one; it stays refused)
            .Default([](mlir::Type) { return false; });
    }

    std::tuple<mlir::LogicalResult, IsGeneric> MLIRGenImpl::zipTypeParametersWithArguments(
        mlir::Location location, llvm::ArrayRef<TypeParameterDOM::TypePtr> typeParams, NodeArray<TypeNode> typeArgs,
        llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> &pairs, const GenContext &genContext,
        const ReferenceScope &referredIn)
    {
        auto anyNamedGenericType = IsGeneric::False;
        auto argsCount = typeArgs.size();
        for (auto [index, typeParam] : enumerate(typeParams))
        {
            auto isDefault = false;
            mlir::Type type;
            if (index < argsCount)
            {
                type = getTypeArgument(typeArgs[index], referredIn, genContext);
                // `Map<string, (a: number) => Base>` before `class Base` is declared: under partial resolve the
                // function type is made with no result, and an instance made of it would be kept so (GitHub #1144
                // item 6). Not resolved yet: the declaration is tried again once Base is.
                if (type && hasUnresolvedFunctionResult(type))
                {
                    type = mlir::Type();
                }
            }
            else
            {
                isDefault = true;
                type = getTypeParameterDefault(typeParam, pairs, genContext);
            }

            if (!type)
            {
                if (isDefault && !typeParam->hasDefault() && argsCount == 0)
                {
                    // seems creating instance without TypeParams, can be used instance with the same name
                    // such as Point and Point<T>
                    return {mlir::failure(), IsGeneric::NoDefaults};
                }

                // some type arguments given, and not one for this parameter, which has no default (`new D<number>()`
                // of a `D<T, U>` failed without an error)
                if (isDefault && argsCount > 0)
                {
                    emitTooFewTypeArguments(location, typeParams, argsCount);
                }

                return {mlir::failure(), anyNamedGenericType};
            }

            auto [result, hasNamedGenericType] =
                zipTypeParameterWithArgument(location, pairs, typeParam, type, isDefault, genContext);
            if (mlir::failed(result))
            {
                return {mlir::failure(), anyNamedGenericType};
            }

            if (hasNamedGenericType == IsGeneric::True)
            {
                anyNamedGenericType = hasNamedGenericType;
            }
        }

        return {mlir::success(), anyNamedGenericType};
    }

    std::pair<mlir::LogicalResult, IsGeneric> MLIRGenImpl::zipTypeParametersWithArgumentsNoDefaults(
        mlir::Location location, llvm::ArrayRef<TypeParameterDOM::TypePtr> typeParams, NodeArray<TypeNode> typeArgs,
        llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> &pairs, const GenContext &genContext,
        const ReferenceScope &referredIn)
    {
        auto anyNamedGenericType = IsGeneric::False;
        auto argsCount = typeArgs.size();

        // each argument is read where it is written, where a `T` is the caller's; then the parameters are these ones: `V extends
        // T` was tested with a T of the caller's (`__is<V, number>(x)` in a function of its own T), and the argument given
        // for T merged with it (#1645)
        llvm::SmallVector<mlir::Type> givenTypes;
        GenContext givenGenContext(genContext);
        for (auto [index, typeParam] : enumerate(typeParams))
        {
            if (index >= argsCount)
            {
                break;
            }

            givenTypes.push_back(getTypeArgument(typeArgs[index], referredIn, genContext));
            if (!givenTypes.back())
            {
                break;
            }

            givenGenContext.typeParamsWithArgs.insert_or_assign(typeParam->getName(), std::make_pair(typeParam, givenTypes.back()));
        }

        for (auto [given, typeParam] : llvm::zip(givenTypes, typeParams))
        {
            if (given)
            {
                pairs.erase(typeParam->getName());
            }
        }

        for (auto [index, typeParam] : enumerate(typeParams))
        {
            auto isDefault = false;
            auto type = index < argsCount
                            ? givenTypes[index]
                            : (isDefault = true, getTypeParameterDefault(typeParam, pairs, genContext));
            if (!type)
            {
                return {mlir::success(), anyNamedGenericType};
            }

            if (isDefault)
            {
                return {mlir::success(), anyNamedGenericType};
            }

            auto [result, hasNamedGenericType] =
                zipTypeParameterWithArgument(location, pairs, typeParam, type, isDefault, givenGenContext);
            if (mlir::failed(result))
            {
                return {mlir::failure(), anyNamedGenericType};
            }

            if (hasNamedGenericType == IsGeneric::True)
            {
                anyNamedGenericType = hasNamedGenericType;
            }
        }

        return {mlir::success(), anyNamedGenericType};
    }

    std::pair<mlir::LogicalResult, IsGeneric> MLIRGenImpl::zipTypeParametersWithDefaultArguments(
        mlir::Location location, llvm::ArrayRef<TypeParameterDOM::TypePtr> typeParams, NodeArray<TypeNode> typeArgs,
        llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> &pairs, const GenContext &genContext,
        const ReferenceScope &referredIn)
    {
        auto anyNamedGenericType = IsGeneric::False;
        auto argsCount = typeArgs ? typeArgs.size() : 0;
        for (auto [index, typeParam] : enumerate(typeParams))
        {
            auto isDefault = false;
            if (index < argsCount)
            {
                // an argument given is zipped by the caller, except where nothing was there to infer from (`get<number>()`
                // of `get<T = number, R = Resp<T>>()`): a default after it names it
                if (!pairs.lookup(typeParam->getName()).second)
                {
                    auto given = getTypeArgument(typeArgs[index], referredIn, genContext);
                    if (!given)
                    {
                        return {mlir::failure(), anyNamedGenericType};
                    }

                    auto [result, hasNamedGenericType] =
                        zipTypeParameterWithArgument(location, pairs, typeParam, given, false, genContext);
                    if (mlir::failed(result))
                    {
                        return {mlir::failure(), anyNamedGenericType};
                    }

                    if (hasNamedGenericType == IsGeneric::True)
                    {
                        anyNamedGenericType = hasNamedGenericType;
                    }
                }

                continue;
            }
            auto type = getTypeParameterDefault(typeParam, pairs, genContext);
            if (!type)
            {
                continue;
            }

            auto name = typeParam->getName();
            auto existType = pairs.lookup(name);
            if (existType.second)
            {
                // type is resolved
                continue;
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! adding default type: " << typeParam->getName() << " type: " << type
                                << "\n";);

            auto [result, hasNamedGenericType] =
                zipTypeParameterWithArgument(location, pairs, typeParam, type, isDefault, genContext);
            if (mlir::failed(result))
            {
                return {mlir::failure(), anyNamedGenericType};
            }

            if (hasNamedGenericType == IsGeneric::True)
            {
                anyNamedGenericType = hasNamedGenericType;
            }
        }

        return {mlir::success(), anyNamedGenericType};
    }

    mlir::Type MLIRGenImpl::createTypeReferenceType(TypeReferenceNode typeReferenceAST, const GenContext &genContext,
                                                    const ReferenceScope &referredIn)
    {
        mlir::SmallVector<mlir::Type> typeArgs;
        for (auto typeArgNode : typeReferenceAST->typeArguments)
        {
            auto typeArg = getTypeArgument(typeArgNode, referredIn, genContext);
            if (!typeArg)
            {
                return mlir::Type();
            }

            typeArgs.push_back(typeArg);
        }

        auto nameRef = MLIRHelper::getName(typeReferenceAST->typeName, stringAllocator);
        auto typeRefType = getTypeReferenceType(nameRef, typeArgs);

        LLVM_DEBUG(llvm::dbgs() << "\n!! generic TypeReferenceType: " << typeRefType;);

        return typeRefType;
    };

    mlir::Type MLIRGenImpl::getTypeByTypeReference(mlir::Location location, mlir_ts::TypeReferenceType typeReferenceType, const GenContext &genContext)
    {
        // check utility types
        auto name = typeReferenceType.getName().getValue();

        // try to resolve from type alias first
        NamespaceInfo::TypePtr declaredIn;
        auto genericTypeAliasInfo = findGenericTypeAlias(name, declaredIn);
        if (!is_default(genericTypeAliasInfo))
        {
            // (its arguments are types already: all that is read here is the alias's)
            MLIRNamespaceGuard aliasNamespace(currentNamespace);
            currentNamespace = declaredIn;
            GenContext genericTypeGenContext(genContext);

            auto typeParams = std::get<0>(genericTypeAliasInfo);
            auto typeNode = std::get<1>(genericTypeAliasInfo);

            // (the alias's own parameters, not the function's of the same names: `Result<U>` of a `type Result<T>` in a
            // `bind<T, U>` had the T inferred for bind already, and U was never inferred, #2347)
            shadowTypeParameters(typeParams, genericTypeGenContext);
            auto [result, hasAnyNamedGenericType] =
                zipTypeParametersWithArguments(location, typeParams, typeReferenceType.getTypes(),
                                               genericTypeGenContext.typeParamsWithArgs, genericTypeGenContext);
            shadowTypeParameterAliases(typeParams, genericTypeGenContext);

            if (mlir::failed(result))
            {
                return mlir::Type();
            }

            return expandGenericTypeAlias(location, name, typeNode, hasAnyNamedGenericType != IsGeneric::True,
                                          genericTypeGenContext);
        }  

        return mlir::Type();      
    }

    mlir::Type MLIRGenImpl::resolveGenericTypeInNamespace(mlir::Location location, StringRef name, TypeReferenceNode typeReferenceAST, const GenContext &genContext,
                                                          const ReferenceScope &referredIn)
    {
        // try to resolve from type alias first
        NamespaceInfo::TypePtr declaredIn;
        auto genericTypeAliasInfo = findGenericTypeAlias(name, declaredIn);
        if (!is_default(genericTypeAliasInfo))
        {
            GenContext genericTypeGenContext(genContext);

            auto typeParams = std::get<0>(genericTypeAliasInfo);
            auto typeNode = std::get<1>(genericTypeAliasInfo);

            // the arguments are the reference's, read where it is (`Pair<T>` in `f<T>` is f's T) - before the
            // alias's own parameters shadow the names; a default, after, reads them
            SmallVector<mlir::Type> typeArgs;
            for (auto typeArgument : typeReferenceAST->typeArguments)
            {
                auto typeArg = getTypeArgument(typeArgument, referredIn, genContext);
                if (!typeArg)
                {
                    return mlir::Type();
                }

                typeArgs.push_back(typeArg);
            }

            // ...and the alias's own type and defaults where it is declared
            MLIRNamespaceGuard aliasNamespace(currentNamespace);
            currentNamespace = declaredIn;
            shadowTypeParameters(typeParams, genericTypeGenContext);

            auto [result, hasAnyNamedGenericType] =
                zipTypeParametersWithArguments(location, typeParams, typeArgs,
                                            genericTypeGenContext.typeParamsWithArgs, genericTypeGenContext);
            shadowTypeParameterAliases(typeParams, genericTypeGenContext);

            if (mlir::failed(result))
            {
                return mlir::Type();
            }

            if (hasAnyNamedGenericType == IsGeneric::True)
            {
                // (which reads the reference's arguments again)
                return createTypeReferenceType(typeReferenceAST, genericTypeGenContext, referredIn);
            }

            // (see getConditionalType)
            llvm::StringSet<> notPromises;
            for (auto [typeParam, typeArgument] : llvm::zip(typeParams, typeReferenceAST->typeArguments))
            {
                auto kind = (SyntaxKind)typeArgument;
                if ((kind >= SyntaxKind::FirstKeyword && kind <= SyntaxKind::LastKeyword && kind != SyntaxKind::AnyKeyword)
                    || kind == SyntaxKind::ArrayType || kind == SyntaxKind::TupleType || kind == SyntaxKind::TypeLiteral
                    || kind == SyntaxKind::FunctionType || kind == SyntaxKind::LiteralType)
                {
                    notPromises.insert(typeParam->getName());
                }
            }

            std::swap(writtenNotPromises, notPromises);
            auto restorePromises = llvm::make_scope_exit([&]() { std::swap(writtenNotPromises, notPromises); });

            return expandGenericTypeAlias(location, name, typeNode, hasAnyNamedGenericType != IsGeneric::True,
                                          genericTypeGenContext);
        }

        // A field of a @value type naming a generic whose instantiation fails - a type argument that is a
        // @value type not laid out yet (`box: Box<L>`, `box: Box<K>` with K declared later), or not
        // declared yet, or not at all (`Box<Nope>`): the generic type itself, unspecialized, would
        // become the field's type - for good, as the value's layout. The field fails instead and is
        // typed again in the next pass (noteValueLayoutWait); one that never resolves is reported. The
        // generic's own declaration, specialized, is not the field (suspendValueLayoutFrames).
        auto inValueLayout = !valueLayoutFrames.empty();
        auto valueLayoutArgs = valueLayoutGenericArgs(typeReferenceAST);

        if (auto genericClassTypeInfo = lookupGenericClassesMap(name))
        {
            auto classType = genericClassTypeInfo->classType;
            auto [result, specType] = instantiateSpecializedClassType(location, classType,
                                                                    typeReferenceAST->typeArguments, genContext, true, referredIn);
            if (mlir::succeeded(result))
            {
                return specType;
            }

            // (one that is not finished yet is known by its name: the generic's was the field's or the parameter's for good, #2837)
            return inValueLayout ? mlir::Type() : specType ? specType : classType;
        }

        if (auto genericInterfaceTypeInfo = lookupGenericInterfacesMap(name))
        {
            auto interfaceType = genericInterfaceTypeInfo->interfaceType;
            // (read before the type arguments are, an interface among them clearing it: getTypeByName)
            auto keepInterface = keepCallableInterface;
            keepCallableInterface = false;
            auto [result, specType] = instantiateSpecializedInterfaceType(location, interfaceType,
                                                                        typeReferenceAST->typeArguments, genContext, true, referredIn);
            if (mlir::succeeded(result))
            {
                // `Conv<A, B>` of `interface Conv<A, B> { (a: A): B }`: one call signature and nothing else is the function
                // type, as the interface that is no generic is (getTypeByName). As an interface, an arrow given for it
                // had no type for its parameter, and `xs.map(f)` of it crashed (#2016). (Not a part of an intersection:
                // keepCallableInterface)
                // (asked only of an interface declared with a call signature: looking an instance up made a deferred one, nested in
                // itself, in full, #1462's TS2589)
                auto declaredCallable = genericInterfaceTypeInfo->interfaceDeclaration &&
                                        llvm::any_of(genericInterfaceTypeInfo->interfaceDeclaration->members, [](TypeElement member) {
                                            return member == SyntaxKind::CallSignature;
                                        });
                if (auto specInterfaceType = dyn_cast_or_null<mlir_ts::InterfaceType>(specType);
                    specInterfaceType && !keepInterface && declaredCallable)
                {
                    if (auto specInterfaceInfo = getInterfaceInfoByFullName(specInterfaceType.getName().getValue()))
                    {
                        if (auto callType = callSignatureOnlyType(specInterfaceInfo, true))
                        {
                            return callType;
                        }
                    }
                }

                return specType;
            }

            return inValueLayout ? mlir::Type() : interfaceType;
        }

        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::resolveGenericType(mlir::Location location, StringRef name, TypeReferenceNode typeReferenceAST, const GenContext &genContext,
                                                          const ReferenceScope &referredIn) 
    {
        MLIRNamespaceGuard ng(currentNamespace);

        // search in outer namespaces: every one around this one, the file's module among them (#1577)
        while (currentNamespace->parentNamespace)
        {
            currentNamespace = currentNamespace->parentNamespace;
            if (auto type = resolveGenericTypeInNamespace(location, name, typeReferenceAST, genContext, referredIn))
            {
                return type;
            }
        }

        // search in root namespace
        currentNamespace = rootNamespace;
        if (auto type = resolveGenericTypeInNamespace(location, name, typeReferenceAST, genContext, referredIn))
        {
            return type;
        }

        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::getTypeByTypeReference(TypeReferenceNode typeReferenceAST, const GenContext &genContext)
    {
        auto location = loc(typeReferenceAST);

        // check utility types
        auto name = MLIRHelper::getName(typeReferenceAST->typeName);

        // the alias in the element of the array it is (getArrayOfRecursiveElement)
        if (!arrayAliasElements.empty() && typeReferenceAST->typeName == SyntaxKind::Identifier && typeReferenceAST->typeArguments.empty()
            && !genContext.typeParamsWithArgs.count(name))
        {
            if (auto entry = arrayAliasElements.find(getFullNamespaceName(name)); entry != arrayAliasElements.end())
            {
                return getArrayType(entry->second);
            }
        }

        // `Array<J>` and `Record<string, J>` inside J, as `J[]` and `{ [k: string]: J }`
        if (!typeAliasStack.empty() && typeReferenceAST->typeName == SyntaxKind::Identifier)
        {
            auto &typeArguments = typeReferenceAST->typeArguments;
            mlir::Type recursive;
            if ((name == "Array" || name == "ReadonlyArray") && typeArguments.size() == 1)
            {
                recursive = recursiveAliasArrayElement(typeArguments.front(), genContext);
                recursive = recursive ? getArrayType(recursive) : recursive;
            }
            else if (name == "Record" && typeArguments.size() == 2 && typeArguments.front() == SyntaxKind::StringKeyword)
            {
                recursive = recursiveAliasDictionary(typeArguments.back(), genContext);
            }

            if (recursive)
            {
                return recursive;
            }
        }

        // `Array<X>` is `X[]`, as in TypeScript. It was the default library's class of that name, another type: `xs ?? []`
        // of an `Array<X> | undefined` was a union of the two (#2102), a `X[]` given one was a second array beside it
        // (`===` was false), and JSON.stringify wrote the class's own field, `{"data":[1]}`. A program's own class
        // Array is that class.
        if (name == "Array" && typeReferenceAST->typeName == SyntaxKind::Identifier && typeReferenceAST->typeArguments.size() == 1)
        {
            auto genericClassInfo = lookupGenericClassesMap(name);
            if (genericClassInfo && !genericClassInfo->fileName.empty()
                && isLocationInDefaultLib(mlir::FileLineColLoc::get(builder.getContext(), genericClassInfo->fileName, 1, 1)))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto arrayTypeNode = nf.createArrayTypeNode(typeReferenceAST->typeArguments.front());
                arrayTypeNode->pos = typeReferenceAST->pos;
                arrayTypeNode->_end = typeReferenceAST->_end;
                return getType(arrayTypeNode, genContext);
            }
        }

        // (before the namespace a qualified name names, `N.Box<L>`, and those searched for the generic)
        auto referredIn = currentReferenceScope();

        {
            MLIRNamespaceGuard ng(currentNamespace);
            if (typeReferenceAST->typeName == SyntaxKind::QualifiedName)
            {
                auto qualifiedName = typeReferenceAST->typeName.as<QualifiedName>();
                auto location = loc(qualifiedName);

                auto expression = qualifiedName->left;
                auto result = mlirGenModuleReference(expression, genContext);
                if (result.failed_or_no_value())
                {
                    return mlir::Type();
                }

                auto expressionValue = V(result);

                if (auto namespaceOp = expressionValue.getDefiningOp<mlir_ts::NamespaceRefOp>())
                {
                    auto namespaceType = mlir::cast<mlir_ts::NamespaceType>(namespaceOp.getType());
                    
                    auto namespaceInfo = getNamespaceByFullName(namespaceType.getName().getValue());
                    assert(namespaceInfo);

                    currentNamespace = namespaceInfo;
                }
                // a class of the namespace's name (merged with it, or a class expression named as it is: `C.type`) -
                // the name is the class as a value, and the namespace in a type
                else if (auto classRefOp = expressionValue.getDefiningOp<mlir_ts::ClassRefOp>();
                         classRefOp
                         && (getNamespaceByFullName(mlir::cast<mlir_ts::ClassType>(classRefOp.getType()).getName().getValue())
                             || (expression == SyntaxKind::Identifier
                                 && getNamespaceMap().count(MLIRHelper::getName(expression.as<Identifier>())))))
                {
                    auto namespaceInfo = getNamespaceByFullName(mlir::cast<mlir_ts::ClassType>(classRefOp.getType()).getName().getValue());
                    if (!namespaceInfo)
                    {
                        namespaceInfo = getNamespaceMap().lookup(MLIRHelper::getName(expression.as<Identifier>()));
                    }

                    currentNamespace = namespaceInfo;
                }
                else
                {
                    emitError(location) << TSLANG_CODE(20722) << "QualifiedName " << print(qualifiedName) << " is not namespace";
                    return mlir::Type();
                }

                name = MLIRHelper::getName(qualifiedName->right);
            }

            if (typeReferenceAST->typeArguments.size())
            {
                // WeakRef<T> is the compiler's own whatever a library declares (own spec 84): the
                // default library's gc-only class of that name is replaced by it
                if (name == "WeakRef")
                {
                    if (auto embedType = findEmbeddedType(location, name, typeReferenceAST->typeArguments, genContext))
                    {
                        return embedType;
                    }
                }

                if (auto type = resolveGenericTypeInNamespace(location, name, typeReferenceAST, genContext, referredIn))
                {
                    return type;
                }

                if (auto type = resolveGenericType(location, name, typeReferenceAST, genContext, referredIn))
                {
                    return type;
                }

                if (auto embedType = findEmbeddedType(location, name, typeReferenceAST->typeArguments, genContext))
                {
                    return embedType;
                }

                // `Reference<Node>` with `Node` already reported circular, or `List<T>` itself:
                // not a missing generic
                auto argumentIsCircular = circularTypeAliases.contains(name) || llvm::any_of(typeReferenceAST->typeArguments, [&](TypeNode typeArg) {
                    if (typeArg != SyntaxKind::TypeReference)
                    {
                        return false;
                    }

                    auto argName = MLIRHelper::getName(typeArg.as<TypeReferenceNode>()->typeName);
                    return circularTypeAliases.contains(argName) || valueTypesHoldingThemselves.contains(argName);
                });
                if (!argumentIsCircular)
                {
                    emitError(location) << TSLANG_CODE(20723) << "generic type " << name << " can't be found";
                }

                return mlir::Type();
            }

            // `m: Map` of `class Map<K = any, V = any>`: the generic with its defaults, as `new Map()` takes them
            // (#1211); it was the generic class itself, unspecialized, which has no members to find
            auto onlyDefaults = [](const auto &info) {
                return info && !info->typeParams.empty()
                       && llvm::all_of(info->typeParams, [](auto &typeParam) { return typeParam->hasDefault(); });
            };
            auto namesGenericWithDefaults = [&]() {
                if (onlyDefaults(lookupGenericClassesMap(name)) || onlyDefaults(lookupGenericInterfacesMap(name)))
                {
                    return true;
                }

                // ...and so is `b: Box` of `type Box<T = number> = ...`, `Ctor` of `type Ctor<T = {}> = new (...) => T` (#1779)
                NamespaceInfo::TypePtr aliasDeclaredIn;
                auto aliasInfo = findGenericTypeAlias(name, aliasDeclaredIn);
                if (!is_default(aliasInfo))
                {
                    auto &aliasTypeParams = std::get<0>(aliasInfo);
                    return !aliasTypeParams.empty()
                           && llvm::all_of(aliasTypeParams, [](auto &typeParam) { return typeParam->hasDefault(); });
                }

                MLIRNamespaceGuard outerGuard(currentNamespace);
                while (currentNamespace->parentNamespace)
                {
                    currentNamespace = currentNamespace->parentNamespace;
                    if (onlyDefaults(lookupGenericClassesMap(name)) || onlyDefaults(lookupGenericInterfacesMap(name)))
                    {
                        return true;
                    }
                }

                return false;
            };
            if (namesGenericWithDefaults())
            {
                if (auto type = resolveGenericTypeInNamespace(location, name, typeReferenceAST, genContext, referredIn))
                {
                    return type;
                }

                if (auto type = resolveGenericType(location, name, typeReferenceAST, genContext, referredIn))
                {
                    return type;
                }
            }
        }

        if (auto type = getTypeByTypeName(typeReferenceAST->typeName, genContext))
        {
            return type;
        }

        if (auto embedType = findEmbeddedType(location, name, typeReferenceAST->typeArguments, genContext))
        {
            return embedType;
        }

        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::findEmbeddedType(mlir::Location location, std::string name, NodeArray<TypeNode> &typeArguments, const GenContext &genContext)
    {
        auto typeArgumentsSize = typeArguments->size();
        if (typeArgumentsSize == 0)
        {
            if (auto type = getEmbeddedType(name))
            {
                return type;
            }
        }

        if (typeArgumentsSize == 1)
        {
            if (auto type = getEmbeddedTypeWithParam(name, typeArguments, genContext))
            {
                return type;
            }
        }

        if (typeArgumentsSize > 1)
        {
            if (auto type = getEmbeddedTypeWithManyParams(location, name, typeArguments, genContext))
            {
                return type;
            }
        }

        return mlir::Type();
    }

    bool MLIRGenImpl::isEmbededType(mlir::StringRef name)
    {
        return compileOptions.enableBuiltins ? isEmbededTypeWithBuiltins(name) : isEmbededTypeWithNoBuiltins(name);
    }

    bool MLIRGenImpl::isEmbededTypeWithBuiltins(mlir::StringRef name)
    {
        static llvm::StringMap<bool> embeddedTypes {
            {"TemplateStringsArray", true },
            {"const", true },
#ifdef ENABLE_JS_BUILTIN_TYPES
            {"Number", true },
            {"Object", true },
            {"String", true },
            {"Boolean", true },
            {"Function", true },
#endif
#ifdef ENABLE_NATIVE_TYPES
            {"byte", true },
            {"short", true },
            {"ushort", true },
            {"int", true },
            {"uint", true },
            {"index", true },
            {"long", true },
            {"ulong", true },
            {"char", true },
            {"i8", true },
            {"i16", true },
            {"i32", true },
            {"i64", true },
            {"u8", true},
            {"u16", true},
            {"u32", true},
            {"u64", true},
            {"s8", true},
            {"s16", true},
            {"s32", true},
            {"s64", true},
            {"f16", true},
            {"f32", true},
            {"f64", true},
            {"f128", true},
            {"half", true},
            {"float", true},
            {"double", true},
#endif
#ifdef ENABLE_JS_TYPEDARRAYS
            {"Int8Array", true },
            {"Uint8Array", true },
            {"Int16Array", true },
            {"Uint16Array", true },
            {"Int32Array", true },
            {"Uint32Array", true },
            {"BigInt64Array", true },
            {"BigUint64Array", true },
            {"Float16Array", true },
            {"Float32Array", true },
            {"Float64Array", true },
            {"Float128Array", true},
#endif

            {"TypeOf", true },
            {"Opaque", true }, // to support void*
            {"NpuArray", true }, // an array the NPU reads and writes itself, docs/npu.md
            {"Reference", true }, // to support dll import
            {"Ref", true }, // alias of Reference
            {"BoxedObject", true }, // an object held by reference, see MLIRPrinter::printBoxedObjectTypes
            {"ValueTuple", true }, // a tuple of named fields held as a value, see MLIRPrinter::objectTypesAreReferences
            {"Shared", true }, // a counted handle, own spec 23
            {"WeakRef", true }, // a reference that does not own, own spec 84
            {"GpuArray", true }, // an array on the GPU, docs/gpu.md
            {"CVarArgs", true }, // a C variadic function type, see getCVarArgsType
            {"Readonly", true },
            {"Partial", true },
            {"Required", true },
            {"ThisType", true },
            {"Promise", true }, // an async function returns its value, see getEmbeddedTypeWithParam
            {"PromiseLike", true },
            {"Awaited", true },
            {"NonNullable", true },
            //{"Array", true },
            //{"ReadonlyArray", true },
            {"ReturnType", true },
            {"Parameters", true },
            {"ConstructorParameters", true },
            {"ThisParameterType", true },
            {"OmitThisParameter", true },
            {"Uppercase", true },
            {"Lowercase", true },
            {"Capitalize", true },
            {"Uncapitalize", true },
            {"Exclude",  true },
            {"Extract", true },
            {"Pick", true },
            {"Omit",  true },
            {"Record", true },
        };

        return embeddedTypes.lookup(name);
    }

    bool MLIRGenImpl::isEmbededTypeWithNoBuiltins(mlir::StringRef name)
    {
        static llvm::StringMap<bool> embeddedTypes {
            {"TemplateStringsArray", true },
            {"const", true },
#ifdef ENABLE_JS_BUILTIN_TYPES
            {"Number", true },
            {"Object", true },
            {"String", true },
            {"Boolean", true },
            {"Function", true },
#endif
#ifdef ENABLE_NATIVE_TYPES
            {"byte", true },
            {"short", true },
            {"ushort", true },
            {"int", true },
            {"uint", true },
            {"index", true },
            {"long", true },
            {"ulong", true },
            {"char", true },
            {"i8", true },
            {"i16", true },
            {"i32", true },
            {"i64", true },
            {"u8", true},
            {"u16", true},
            {"u32", true},
            {"u64", true},
            {"s8", true},
            {"s16", true},
            {"s32", true},
            {"s64", true},
            {"f16", true},
            {"f32", true},
            {"f64", true},
            {"f128", true},
            {"half", true},
            {"float", true},
            {"double", true},
#endif
#ifdef ENABLE_JS_TYPEDARRAYS_NOBUILTINS
            {"Int8Array", true },
            {"Uint8Array", true },
            {"Int16Array", true },
            {"Uint16Array", true },
            {"Int32Array", true },
            {"Uint32Array", true },
            {"BigInt64Array", true },
            {"BigUint64Array", true },
            {"Float16Array", true },
            {"Float32Array", true },
            {"Float64Array", true },
            {"Float128Array", true},
#endif

            {"TypeOf", true },
            {"Opaque", true }, // to support void*
            {"NpuArray", true }, // an array the NPU reads and writes itself, docs/npu.md
            {"Reference", true }, // to support dll import
            {"Ref", true }, // alias of Reference
            {"BoxedObject", true }, // an object held by reference, see MLIRPrinter::printBoxedObjectTypes
            {"ValueTuple", true }, // a tuple of named fields held as a value, see MLIRPrinter::objectTypesAreReferences
            {"Shared", true }, // a counted handle, own spec 23
            {"WeakRef", true }, // a reference that does not own, own spec 84
            {"GpuArray", true }, // an array on the GPU, docs/gpu.md
            {"CVarArgs", true }, // a C variadic function type, see getCVarArgsType
            {"ThisType", true },
            {"Promise", true }, // an async function returns its value, see getEmbeddedTypeWithParam
            {"PromiseLike", true },
            {"Awaited", true },
            //{"Array", true }
        };

        return embeddedTypes.lookup(name);
    }

    mlir::Type MLIRGenImpl::getEmbeddedType(mlir::StringRef name)
    {
        return compileOptions.enableBuiltins ? getEmbeddedTypeBuiltins(name) : getEmbeddedTypeNoBuiltins(name);
    }

    mlir::Type MLIRGenImpl::getEmbeddedTypeBuiltins(mlir::StringRef name)
    {
        if (embeddedTypeMap.empty()) embeddedTypeMap = {
            {"TemplateStringsArray", getArrayType(getStringType()) },
            {"const",getConstType() },
#ifdef ENABLE_JS_BUILTIN_TYPES
            {"Number", getNumberType() },
            {"Object", getObjectType(getAnyType()) },
            {"String", getStringType()},
            {"Boolean", getBooleanType()},
            // (a function and what it runs with, as `(...a: any[]) => any` is: a closure lost its captures in one, #2339)
            {"Function", mlir_ts::HybridFunctionType::get(builder.getContext(), getFunctionType({getArrayType(getAnyType())}, {getAnyType()}, true))},
#endif
#ifdef ENABLE_NATIVE_TYPES
            {"byte", builder.getIntegerType(8) },
            {"short", builder.getIntegerType(16, true) },
            {"ushort", builder.getIntegerType(16, false) },
            {"int", builder.getIntegerType(32, true) },
            {"uint", builder.getIntegerType(32, false) },
            {"index", builder.getIndexType() },
            {"long", builder.getIntegerType(64, true) },
            {"ulong", builder.getIntegerType(64, false) },
            {"char", getCharType() },
            {"i8", builder.getIntegerType(8) },
            {"i16", builder.getIntegerType(16) },
            {"i32", builder.getIntegerType(32) },
            {"i64", builder.getIntegerType(64) },
            {"u8", builder.getIntegerType(8, false)},
            {"u16", builder.getIntegerType(16, false)},
            {"u32", builder.getIntegerType(32, false)},
            {"u64", builder.getIntegerType(64, false)},
            {"s8", builder.getIntegerType(8, true) },
            {"s16", builder.getIntegerType(16, true) },
            {"s32", builder.getIntegerType(32, true) },
            {"s64", builder.getIntegerType(64, true) },
            {"f16", builder.getF16Type()},
            {"f32", builder.getF32Type()},
            {"f64", builder.getF64Type()},
            {"f128", builder.getF128Type()},
            {"half", builder.getF16Type()},
            {"float", builder.getF32Type()},
            {"double", builder.getF64Type()},
#endif
#ifdef ENABLE_JS_TYPEDARRAYS
            {"Int8Array", getArrayType(builder.getIntegerType(8, true)) },
            {"Uint8Array", getArrayType(builder.getIntegerType(8, false))},
            {"Int16Array", getArrayType(builder.getIntegerType(16, true)) },
            {"Uint16Array", getArrayType(builder.getIntegerType(16, false))},
            {"Int32Array", getArrayType(builder.getIntegerType(32, true)) },
            {"Uint32Array", getArrayType(builder.getIntegerType(32, false))},
            {"BigInt64Array", getArrayType(builder.getIntegerType(64, true)) },
            {"BigUint64Array", getArrayType(builder.getIntegerType(64, false))},
            {"Float16Array", getArrayType(builder.getF16Type())},
            {"Float32Array", getArrayType(builder.getF32Type())},
            {"Float64Array", getArrayType(builder.getF64Type())},
            {"Float128Array", getArrayType(builder.getF128Type())},
#endif
            {"Opaque", getOpaqueType()},
            {"NpuArray", mlir_ts::NpuArrayType::get(builder.getContext())},
        };

        return embeddedTypeMap.lookup(name);
    }

    mlir::Type MLIRGenImpl::getEmbeddedTypeNoBuiltins(mlir::StringRef name)
    {
        if (embeddedTypeMap.empty()) embeddedTypeMap = {
            {"TemplateStringsArray", getArrayType(getStringType()) },
            {"const",getConstType() },
#ifdef ENABLE_JS_BUILTIN_TYPES
            {"Number", getNumberType() },
            {"Object", getObjectType(getAnyType()) },
            {"String", getStringType()},
            {"Boolean", getBooleanType()},
            // (a function and what it runs with, as `(...a: any[]) => any` is: a closure lost its captures in one, #2339)
            {"Function", mlir_ts::HybridFunctionType::get(builder.getContext(), getFunctionType({getArrayType(getAnyType())}, {getAnyType()}, true))},
#endif
#ifdef ENABLE_NATIVE_TYPES
            {"byte", builder.getIntegerType(8) },
            {"short", builder.getIntegerType(16, true) },
            {"ushort", builder.getIntegerType(16, false) },
            {"int", builder.getIntegerType(32, true) },
            {"uint", builder.getIntegerType(32, false) },
            {"index", builder.getIndexType() },
            {"long", builder.getIntegerType(64, true) },
            {"ulong", builder.getIntegerType(64, false) },
            {"char", getCharType() },
            {"i8", builder.getIntegerType(8) },
            {"i16", builder.getIntegerType(16) },
            {"i32", builder.getIntegerType(32) },
            {"i64", builder.getIntegerType(64) },
            {"u8", builder.getIntegerType(8, false)},
            {"u16", builder.getIntegerType(16, false)},
            {"u32", builder.getIntegerType(32, false)},
            {"u64", builder.getIntegerType(64, false)},
            {"s8", builder.getIntegerType(8, true) },
            {"s16", builder.getIntegerType(16, true) },
            {"s32", builder.getIntegerType(32, true) },
            {"s64", builder.getIntegerType(64, true) },
            {"f16", builder.getF16Type()},
            {"f32", builder.getF32Type()},
            {"f64", builder.getF64Type()},
            {"f128", builder.getF128Type()},
            {"half", builder.getF16Type()},
            {"float", builder.getF32Type()},
            {"double", builder.getF64Type()},
#endif
#ifdef ENABLE_JS_TYPEDARRAYS_NOBUILTINS
            {"Int8Array", getArrayType(builder.getIntegerType(8, true)) },
            {"Uint8Array", getArrayType(builder.getIntegerType(8, false))},
            {"Int16Array", getArrayType(builder.getIntegerType(16, true)) },
            {"Uint16Array", getArrayType(builder.getIntegerType(16, false))},
            {"Int32Array", getArrayType(builder.getIntegerType(32, true)) },
            {"Uint32Array", getArrayType(builder.getIntegerType(32, false))},
            {"BigInt64Array", getArrayType(builder.getIntegerType(64, true)) },
            {"BigUint64Array", getArrayType(builder.getIntegerType(64, false))},
            {"Float16Array", getArrayType(builder.getF16Type())},
            {"Float32Array", getArrayType(builder.getF32Type())},
            {"Float64Array", getArrayType(builder.getF64Type())},
            {"Float128Array", getArrayType(builder.getF128Type())},
#endif

            {"Opaque", getOpaqueType()},
            {"NpuArray", mlir_ts::NpuArrayType::get(builder.getContext())},
        };

        return embeddedTypeMap.lookup(name);
    }    

    mlir::Type MLIRGenImpl::getEmbeddedTypeWithParam(mlir::StringRef name, NodeArray<TypeNode> &typeArguments,
                                        const GenContext &genContext)
    {
        return compileOptions.enableBuiltins 
            ? getEmbeddedTypeWithParamBuiltins(name, typeArguments, genContext) 
            : getEmbeddedTypeWithParamNoBuiltins(name, typeArguments, genContext);
    }

    mlir::Type MLIRGenImpl::getEmbeddedTypeWithParamBuiltins(mlir::StringRef name, NodeArray<TypeNode> &typeArguments,
                                        const GenContext &genContext)
    {
        enum class EmbeddedType
        {
            None, TypeOf, Reference, BoxedObject, ValueTuple, Shared, WeakRef, GpuArray, CVarArgs, FirstTypeArgument, NonNullable, Array, ReadonlyArray, ReturnType,
            Parameters, ThisParameterType, OmitThisParameter, Uppercase, Lowercase, Capitalize, Uncapitalize
        };

        auto kind = llvm::StringSwitch<EmbeddedType>(name)
            .Case("TypeOf", EmbeddedType::TypeOf)
            .Cases({"Reference", "Ref"}, EmbeddedType::Reference)
            .Case("BoxedObject", EmbeddedType::BoxedObject)
            .Case("ValueTuple", EmbeddedType::ValueTuple)
            .Case("Shared", EmbeddedType::Shared)
            .Case("WeakRef", EmbeddedType::WeakRef)
            .Case("GpuArray", EmbeddedType::GpuArray)
            .Case("CVarArgs", EmbeddedType::CVarArgs)
            .Cases({"Readonly", "Partial", "Required", "ThisType"}, EmbeddedType::FirstTypeArgument)
            // an async function runs to completion and returns its value (an `await` waits for
            // the expression it awaits), so a promise of T is T
            .Cases({"Promise", "PromiseLike", "Awaited"}, EmbeddedType::FirstTypeArgument)
            .Case("NonNullable", EmbeddedType::NonNullable)
#ifdef ARRAY_TYPE_AS_ARRAY_CLASS
            .Case("Array", EmbeddedType::Array)
#endif
            .Case("ReadonlyArray", EmbeddedType::ReadonlyArray)
            .Case("ReturnType", EmbeddedType::ReturnType)
            .Cases({"Parameters", "ConstructorParameters"}, EmbeddedType::Parameters)
            .Case("ThisParameterType", EmbeddedType::ThisParameterType)
            .Case("OmitThisParameter", EmbeddedType::OmitThisParameter)
            .Case("Uppercase", EmbeddedType::Uppercase)
            .Case("Lowercase", EmbeddedType::Lowercase)
            .Case("Capitalize", EmbeddedType::Capitalize)
            .Case("Uncapitalize", EmbeddedType::Uncapitalize)
            .Default(EmbeddedType::None);

        if (kind == EmbeddedType::None)
        {
            return mlir::Type();
        }

        auto type = getFirstTypeFromTypeArguments(typeArguments, genContext);
        if (!type)
        {
            return mlir::Type();
        }

        switch (kind)
        {
            case EmbeddedType::TypeOf:
                return mth.wideStorageType(type);
            case EmbeddedType::Reference:
                return mlir_ts::RefType::get(type);
            case EmbeddedType::BoxedObject:
                // (`{...}` is an object type already under object-literal references: not wrapped twice)
                return type && isa<mlir_ts::ObjectType>(type) ? type : getObjectType(type);
            case EmbeddedType::ValueTuple:
                // `{...}` read as the tuple of its fields, a value (an object type's storage)
                return type ? objectTypesAsTuples(type) : mlir::Type();
            case EmbeddedType::Shared:
                return mlir_ts::SharedType::get(type);
            case EmbeddedType::WeakRef:
                return mlir_ts::WeakRefType::get(type);
            case EmbeddedType::GpuArray:
                return mlir_ts::GpuArrayType::get(type);
            case EmbeddedType::CVarArgs:
                return getCVarArgsType(type);
            case EmbeddedType::FirstTypeArgument:
                return type;
            case EmbeddedType::NonNullable:
                return NonNullableTypes(type);
#ifdef ARRAY_TYPE_AS_ARRAY_CLASS
            case EmbeddedType::Array:
                return getArrayType(type);
#endif
            case EmbeddedType::ReadonlyArray:
                return getArrayType(type);
            case EmbeddedType::ReturnType:
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! ReturnType Of: " << type;);
                auto retType = mth.getReturnTypeFromFuncRef(type);
                LLVM_DEBUG(llvm::dbgs() << " is " << retType << "\n";);
                return retType;
            }
            case EmbeddedType::Parameters:
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! ElementType Of: " << type;);
                // `Parameters<E[K]>` where K is not known yet: neither are they (#2673). Taken for `never`
                if (isa<mlir_ts::IndexAccessType>(type) && mth.isGenericType(type))
                {
                    return type;
                }

                auto retType = mth.getParamsTupleTypeFromFuncRef(type);
                LLVM_DEBUG(llvm::dbgs() << " is " << retType << "\n";);
                return retType;
            }
            case EmbeddedType::ThisParameterType:
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! ElementType Of: " << type;);
                auto retType = mth.getFirstParamFromFuncRef(type);
                LLVM_DEBUG(llvm::dbgs() << " is " << retType << "\n";);
                return retType;
            }
            case EmbeddedType::OmitThisParameter:
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! ElementType Of: " << type;);
                auto retType = mth.getOmitThisFunctionTypeFromFuncRef(type);
                LLVM_DEBUG(llvm::dbgs() << " is " << retType << "\n";);
                return retType;
            }
            case EmbeddedType::Uppercase:
                return UppercaseType(type);
            case EmbeddedType::Lowercase:
                return LowercaseType(type);
            case EmbeddedType::Capitalize:
                return CapitalizeType(type);
            case EmbeddedType::Uncapitalize:
                return UncapitalizeType(type);
            default:
                return mlir::Type();
        }
    }

    mlir::Type MLIRGenImpl::getEmbeddedTypeWithParamNoBuiltins(mlir::StringRef name, NodeArray<TypeNode> &typeArguments,
                                        const GenContext &genContext)
    {
        enum class EmbeddedType
        {
            None, TypeOf, Reference, BoxedObject, ValueTuple, Shared, WeakRef, GpuArray, CVarArgs, ThisType, Array
        };

        auto kind = llvm::StringSwitch<EmbeddedType>(name)
            .Case("TypeOf", EmbeddedType::TypeOf)
            .Cases({"Reference", "Ref"}, EmbeddedType::Reference)
            .Case("BoxedObject", EmbeddedType::BoxedObject)
            .Case("ValueTuple", EmbeddedType::ValueTuple)
            .Case("Shared", EmbeddedType::Shared)
            .Case("WeakRef", EmbeddedType::WeakRef)
            .Case("GpuArray", EmbeddedType::GpuArray)
            .Case("CVarArgs", EmbeddedType::CVarArgs)
            .Case("ThisType", EmbeddedType::ThisType)
            // a promise of T is T, see getEmbeddedTypeWithParamBuiltins
            .Cases({"Promise", "PromiseLike", "Awaited"}, EmbeddedType::ThisType)
#ifdef ARRAY_TYPE_AS_ARRAY_CLASS
            .Case("Array", EmbeddedType::Array)
#endif
            .Default(EmbeddedType::None);

        if (kind == EmbeddedType::None)
        {
            return mlir::Type();
        }

        auto type = getFirstTypeFromTypeArguments(typeArguments, genContext);
        switch (kind)
        {
            case EmbeddedType::TypeOf:
                return mth.wideStorageType(type);
            case EmbeddedType::Reference:
                return mlir_ts::RefType::get(type);
            case EmbeddedType::BoxedObject:
                // (`{...}` is an object type already under object-literal references: not wrapped twice)
                return type && isa<mlir_ts::ObjectType>(type) ? type : getObjectType(type);
            case EmbeddedType::ValueTuple:
                // `{...}` read as the tuple of its fields, a value (an object type's storage)
                return type ? objectTypesAsTuples(type) : mlir::Type();
            case EmbeddedType::Shared:
                // the type argument is not checked above in this variant
                return type ? mlir_ts::SharedType::get(type) : mlir::Type();
            case EmbeddedType::WeakRef:
                return type ? mlir_ts::WeakRefType::get(type) : mlir::Type();
            case EmbeddedType::GpuArray:
                return type ? mlir_ts::GpuArrayType::get(type) : mlir::Type();
            case EmbeddedType::CVarArgs:
                return type ? getCVarArgsType(type) : mlir::Type();
            case EmbeddedType::ThisType:
                return type;
#ifdef ARRAY_TYPE_AS_ARRAY_CLASS
            case EmbeddedType::Array:
                return getArrayType(type);
#endif
            default:
                return mlir::Type();
        }
    }

    mlir::Type MLIRGenImpl::getEmbeddedTypeWithManyParams(mlir::Location location, mlir::StringRef name, NodeArray<TypeNode> &typeArguments,
                                             const GenContext &genContext)
    {
        return compileOptions.enableBuiltins 
            ? getEmbeddedTypeWithManyParamsBuiltins(location, name, typeArguments, genContext) 
            : mlir::Type();
    }

    mlir::Type MLIRGenImpl::getEmbeddedTypeWithManyParamsBuiltins(mlir::Location location, mlir::StringRef name, NodeArray<TypeNode> &typeArguments,
                                             const GenContext &genContext)
    {
        enum class EmbeddedType
        {
            None, Exclude, Extract, Pick, Omit, Record
        };

        auto kind = llvm::StringSwitch<EmbeddedType>(name)
            .Case("Exclude", EmbeddedType::Exclude)
            .Case("Extract", EmbeddedType::Extract)
            .Case("Pick", EmbeddedType::Pick)
            .Case("Omit", EmbeddedType::Omit)
            .Case("Record", EmbeddedType::Record)
            .Default(EmbeddedType::None);

        if (kind == EmbeddedType::None)
        {
            return mlir::Type();
        }

        auto firstType = getFirstTypeFromTypeArguments(typeArguments, genContext);
        auto secondType = getSecondTypeFromTypeArguments(typeArguments, genContext);

        switch (kind)
        {
            case EmbeddedType::Exclude:
                return ExcludeTypes(location, firstType, secondType);
            case EmbeddedType::Extract:
                return ExtractTypes(location, firstType, secondType);
            case EmbeddedType::Pick:
                return mappedTypeAsObject(PickTypes(firstType, secondType));
            case EmbeddedType::Omit:
                return mappedTypeAsObject(OmitTypes(firstType, secondType));
            case EmbeddedType::Record:
                return mappedTypeAsObject(RecordType(location, firstType, secondType, genContext));
            default:
                return mlir::Type();
        }
    }

    mlir::Type MLIRGenImpl::StringLiteralTypeFunc(mlir::Type type, std::function<std::string(StringRef)> f)
    {
        // of a union, each member's (`Capitalize<"click" | "hover">` is `"Click" | "Hover"`, #1889: "generic type
        // Capitalize can't be found"); of `string`, `string`, as in TypeScript
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            SmallVector<mlir::Type> members;
            for (auto member : unionType.getTypes())
            {
                auto mapped = StringLiteralTypeFunc(member, f);
                if (!mapped)
                {
                    return mlir::Type();
                }

                members.push_back(mapped);
            }

            return getUnionType(members);
        }

        if (isa<mlir_ts::StringType>(type))
        {
            return type;
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            if (isa<mlir_ts::StringType>(literalType.getElementType()))
            {
                auto newStr = f(mlir::cast<mlir::StringAttr>(literalType.getValue()).getValue());
                auto copyVal = StringRef(newStr).copy(stringAllocator);
                return mlir_ts::LiteralType::get(builder.getStringAttr(copyVal), getStringType());
            }
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! can't apply string literal type for:" << type << "\n";);

        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::UppercaseType(mlir::Type type)
    {
        return StringLiteralTypeFunc(type, [](auto val) { return val.upper(); });
    }

    mlir::Type MLIRGenImpl::LowercaseType(mlir::Type type)
    {
        return StringLiteralTypeFunc(type, [](auto val) { return val.lower(); });
    }

    mlir::Type MLIRGenImpl::CapitalizeType(mlir::Type type)
    {
        return StringLiteralTypeFunc(type,
                                     [](auto val) { return val.slice(0, 1).upper().append(val.slice(1, val.size())); });
    }

    mlir::Type MLIRGenImpl::UncapitalizeType(mlir::Type type)
    {
        return StringLiteralTypeFunc(type,
                                     [](auto val) { return val.slice(0, 1).lower().append(val.slice(1, val.size())); });
    }

    mlir::Type MLIRGenImpl::NonNullableTypes(mlir::Type type)
    {
        if (mth.isGenericType(type))
        {
            return type;
        }

        SmallPtrSet<mlir::Type, 2> types;

        MLIRHelper::flatUnionTypes(types, type);

        SmallVector<mlir::Type> resTypes;
        for (auto item : types)
        {
            if (isa<mlir_ts::NullType>(item) || item == getUndefinedType())
            {
                continue;
            }

            resTypes.push_back(item);
        }

        return getUnionType(resTypes);
    }

    mlir::Type MLIRGenImpl::ExcludeTypes(mlir::Location location, mlir::Type type, mlir::Type exclude)
    {
        if (mth.isGenericType(type) || mth.isGenericType(exclude))
        {
            return getAnyType();
        }

        SmallPtrSet<mlir::Type, 2> types;
        SmallPtrSet<mlir::Type, 2> excludeTypes;

        MLIRHelper::flatUnionTypes(types, type);
        MLIRHelper::flatUnionTypes(excludeTypes, exclude);

        SmallVector<mlir::Type> resTypes;
        for (auto item : types)
        {
            // TODO: should I use TypeParamsWithArgs from genContext?
            llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> emptyTypeParamsWithArgs;
            if (llvm::any_of(excludeTypes, [&](mlir::Type type) { 
                return isTrue(mth.extendsType(location, item, type, emptyTypeParamsWithArgs)); 
            }))
            {
                continue;
            }

            resTypes.push_back(item);
        }

        return getUnionType(resTypes);
    }

    mlir::Type MLIRGenImpl::ExtractTypes(mlir::Location location, mlir::Type type, mlir::Type extract)
    {
        if (mth.isGenericType(type) || mth.isGenericType(extract))
        {
            return getAnyType();
        }

        SmallPtrSet<mlir::Type, 2> types;
        SmallPtrSet<mlir::Type, 2> extractTypes;

        MLIRHelper::flatUnionTypes(types, type);
        MLIRHelper::flatUnionTypes(extractTypes, extract);

        SmallVector<mlir::Type> resTypes;
        for (auto item : types)
        {
            // TODO: should I use TypeParamsWithArgs from genContext?
            llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> emptyTypeParamsWithArgs;
            if (llvm::any_of(extractTypes, [&](mlir::Type type) { 
                return isTrue(mth.extendsType(location, item, type, emptyTypeParamsWithArgs)); 
            }))
            {
                resTypes.push_back(item);
            }
        }

        auto resultType = getUnionType(resTypes);
        LLVM_DEBUG(llvm::dbgs() << "\n!! Extract: " << resultType << "\n";);
        return resultType;
    }

    mlir::Type MLIRGenImpl::mappedTypeAsObject(mlir::Type type)
    {
        auto tupleType = dyn_cast_or_null<mlir_ts::TupleType>(type);
        if (tupleType && objectTypesAreReferences && !tupleType.getFields().empty()
            && !isIteratorResultShape(tupleType.getFields()) && !hasConstructSignature(tupleType.getFields())
            && llvm::all_of(tupleType.getFields(), [](auto &field) { return isa_and_nonnull<mlir::StringAttr>(field.id); }))
        {
            return getObjectType(type);
        }

        return type;
    }

    mlir::Type MLIRGenImpl::RecordType(mlir::Location location, mlir::Type keys, mlir::Type valueType,
                                       const GenContext &genContext)
    {
        // keys or values that could not be made (their error is reported where they were made)
        if (!keys || !valueType)
        {
            return mlir::Type();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! Record: " << valueType << ", keys: " << keys << "\n";);

        // `Record<string, T>` is `{ [key: string]: T }`: a dictionary of T (see getTupleType of a type literal)
        if (isa<mlir_ts::StringType, mlir_ts::NumberType>(keys))
        {
            if (auto dictionaryType = getObjectDictionaryType(location, valueType, genContext))
            {
                return dictionaryType;
            }
        }

        SmallVector<mlir_ts::FieldInfo> fields;

        auto addTypeProcessKey = [&](mlir::Type keyType)
        {
            // get string
            if (auto litType = dyn_cast<mlir_ts::LiteralType>(keyType))
            {
                fields.push_back({ litType.getValue(), valueType, false, mlir_ts::AccessLevel::Public });
            }
        };

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(keys))
        {
            for (auto keyType : membersAsWritten(unionType))
            {
                addTypeProcessKey(keyType);
            }
        }
        else if (auto litType = dyn_cast<mlir_ts::LiteralType>(keys))
        {
            addTypeProcessKey(litType);
        }
        else if (auto enumType = dyn_cast<mlir_ts::EnumType>(keys))
        {
            for (auto value : enumValuesInOrder(enumType))
            {
                fields.push_back({ value, valueType, false, mlir_ts::AccessLevel::Public });
            }
        }
        // else: keys isn't a literal or a union of literals (`number`, or `string` without the default library's
        // dictionary class) - this builtin can't enumerate an unbounded key set into fields. With the default
        // library, Record<K, T> is the mapped type of lib.generics.ts, made by getMappedType, not here.

        return getTupleType(fields);
    }

    // a member taken out of a type (`Pick`, `Omit`): an interface's `a?: T` is T or undefined, as `Q["a"]` is (#2890)
    mlir::Type MLIRGenImpl::typeOfPickedMember(mlir::Type type, const mlir_ts::FieldInfo &field)
    {
        auto memberType = functionTypeWithoutThis(field.type);
        return isa<mlir_ts::InterfaceType>(type) && field.isConditional
                && !isa<mlir_ts::OptionalType, mlir_ts::NeverType, mlir_ts::AnyType, mlir_ts::UnknownType>(memberType)
            ? getUnionType(mlir::UnknownLoc::get(builder.getContext()), memberType, getUndefinedType())
            : memberType;
    }

    mlir::Type MLIRGenImpl::PickTypes(mlir::Type type, mlir::Type keys)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! Pick: " << type << ", keys: " << keys << "\n";);

        if (!keys)
        {
            return mlir::Type();
        }

        if (mth.isGenericType(type))
        {
            return getAnyType();
        }        

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            SmallVector<mlir::Type> pickedTypes;
            for (auto subType : unionType)
            {
                pickedTypes.push_back(mappedTypeAsObject(PickTypes(subType, keys)));
            }

            return getUnionType(pickedTypes);
        }

        SmallVector<mlir_ts::FieldInfo> pickedFields;
        SmallVector<mlir_ts::FieldInfo> fields;
        if (mlir::succeeded(mth.getFields(type, fields)))
        {
            auto pickTypesProcessKey = [&](mlir::Type keyType)
            {
                // get string
                if (auto litType = dyn_cast<mlir_ts::LiteralType>(keyType))
                {
                    // find field
                    auto found = std::find_if(fields.begin(), fields.end(), [&] (auto& item) { return item.id == litType.getValue(); });
                    if (found != fields.end())
                    {
                        pickedFields.push_back(*found);
                        pickedFields.back().type = typeOfPickedMember(type, pickedFields.back());
                    }
                }
            };

            if (auto unionType = dyn_cast<mlir_ts::UnionType>(keys))
            {
                for (auto keyType : membersAsWritten(unionType))
                {
                    pickTypesProcessKey(keyType);
                }
            }
            else if (auto litType = dyn_cast<mlir_ts::LiteralType>(keys))
            {
                pickTypesProcessKey(litType);
            }
        }

        return getTupleType(pickedFields);
    }

    mlir::Type MLIRGenImpl::OmitTypes(mlir::Type type, mlir::Type keys)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! Omit: " << type << ", keys: " << keys << "\n";);

        SmallVector<mlir_ts::FieldInfo> pickedFields;

        SmallVector<mlir_ts::FieldInfo> fields;

        std::function<boolean(mlir_ts::FieldInfo& fieldInfo, mlir::Type keys)> existKey;
        existKey = [&](mlir_ts::FieldInfo& fieldInfo, mlir::Type keys)
        {
            // get string
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(keys))
            {
                for (auto keyType : unionType.getTypes())
                {
                    if (existKey(fieldInfo, keyType))
                    {
                        return true;
                    }
                }
            }
            else if (auto litType = dyn_cast<mlir_ts::LiteralType>(keys))
            {
                return fieldInfo.id == litType.getValue();
            }
            // else: keys isn't a literal or a union of literals - same dead-in-practice shape as
            // RecordType's addTypeProcessKey above (Omit<T,K> is itself a mapped-type alias in
            // lib.generics.ts, resolved before this fallback is reached); no-op like its sibling.

            return false;
        };

        if (mlir::succeeded(mth.getFields(type, fields)))
        {
            for (auto& field : fields)
            {
                if (!existKey(field, keys))
                {
                    pickedFields.push_back(field);
                    pickedFields.back().type = typeOfPickedMember(type, field);
                }
            }
        }

        return getTupleType(pickedFields);
    }        

    mlir::Type MLIRGenImpl::getTypeByTypeQuery(TypeQueryNode typeQueryAST, const GenContext &genContext)
    {
        auto exprName = typeQueryAST->exprName;

        // `typeof this.foo` as a field's type, while the class is being declared: its fields are not members yet
        // ("Class member 'foo' can't be found"). The member's own type, as its declaration gives it.
        if (exprName == SyntaxKind::QualifiedName && genContext.thisType && isa<mlir_ts::ClassType>(genContext.thisType))
        {
            auto qualifiedName = exprName.as<QualifiedName>();
            auto left = qualifiedName->left;
            auto isThis = left == SyntaxKind::ThisKeyword
                || (left == SyntaxKind::Identifier && MLIRHelper::getName(left.as<Identifier>()) == THIS_NAME);
            auto classInfo = isThis
                ? getClassInfoByFullName(mlir::cast<mlir_ts::ClassType>(genContext.thisType).getName().getValue())
                : ClassInfo::TypePtr();
            if (classInfo && classInfo->processingDeclaration)
            {
                auto memberName = MLIRHelper::getName(qualifiedName->right);
                for (auto member : classInfo->processingDeclaration->members)
                {
                    if (member != SyntaxKind::PropertyDeclaration
                        || MLIRHelper::getName(member.as<PropertyDeclaration>()->name) != memberName)
                    {
                        continue;
                    }

                    auto propertyDeclaration = member.as<PropertyDeclaration>();
                    if (propertyDeclaration->type)
                    {
                        return getType(propertyDeclaration->type, genContext);
                    }

                    if (propertyDeclaration->initializer)
                    {
                        auto type = evaluate(propertyDeclaration->initializer, genContext);
                        return type ? mth.wideStorageType(type) : type;
                    }
                }
            }
        }

        if (exprName == SyntaxKind::QualifiedName)
        {
            // TODO: it seems namespace access, can u optimize it somehow?
            // evaluated where `evaluate` does: `typeof this.x` in a method's signature left its class
            // reference in the module's body ("failed to legalize operation 'ts.ClassRef'")
            TempModuleScope tempModuleScope(*this);
            SymbolTableScopeT varScope(symbolTable);
            GenContext evalGenContext(genContext);
            evalGenContext.allowPartialResolve = true;
            evalGenContext.funcOp = tempFuncOp;
            auto result = mlirGen(exprName.as<QualifiedName>(), evalGenContext);
            if (result.failed_or_no_value())
            {
                return mlir::Type();
            }

            auto val = V(result);
            return typeOfQueried(val);
        }

        mlir::Type type;
        evaluate(exprName.as<Expression>(), [&](mlir::Value val) { type = typeOfQueried(val); }, genContext);
        if (type && exprName == SyntaxKind::Identifier && !typeQueriedPlaces.count(type))
        {
            if (auto places = integerPlacesOfValue(exprName, std::string()); !places.empty())
            {
                typeQueriedPlaces[type] = places;
            }
        }

        return type;
    }

    mlir::Type MLIRGenImpl::typeOfQueried(mlir::Value value)
    {
        // `typeof A` of a class is the class as a value, not an instance of it
        if (auto classRefOp = value.getDefiningOp<mlir_ts::ClassRefOp>())
        {
            return mlir_ts::ClassValueType::get(classRefOp.getType());
        }

        // `typeof f` of a function is the type of any function called so, a closure too (`let g: typeof f = (a) => a * k`, which
        // had no room for `k`, #2945)
        if (auto funcType = dyn_cast<mlir_ts::FunctionType>(value.getType()); funcType && !funcType.isCVarArg()
            && mth.isObjectFieldFunctionWithoutThis(funcType) && !mth.isGenericType(funcType) && !isGenericFunctionReference(value)
            && inferredPlacesHoldClosures())
        {
            return mlir_ts::HybridFunctionType::get(builder.getContext(), funcType);
        }

        return value.getType();
    }

    mlir::Type MLIRGenImpl::getTypePredicateType(TypePredicateNode typePredicateNode, const GenContext &genContext)
    {
        MLIRValueGuard<bool> predicateGuard(inTypePredicate, true);
        auto type = getType(typePredicateNode->type, genContext);
        if (!type)
        {
            return mlir::Type();
        }

        auto namePtr = 
            typePredicateNode->parameterName == SyntaxKind::ThisType
            ? THIS_NAME
            : MLIRHelper::getName(typePredicateNode->parameterName, stringAllocator);

        // find index of parameter
        auto hasThis = false;
        auto foundParamIndex = -1;
        if (genContext.funcProto)
        {
            for (auto [index, param] : enumerate(genContext.funcProto->getParams()))
            {
                if (foundParamIndex == -1 && param->getName() == namePtr)
                {
                    foundParamIndex = index;
                }

                hasThis |= param->getName() == THIS_NAME;
            }
        }

        auto parametereNameSymbol = mlir::FlatSymbolRefAttr::get(builder.getContext(), namePtr);
        return mlir_ts::TypePredicateType::get(parametereNameSymbol, type, !!typePredicateNode->assertsModifier, foundParamIndex - (hasThis ? 1 : 0));
    }

    mlir::Type MLIRGenImpl::processConditionalForType(ConditionalTypeNode conditionalTypeNode, mlir::Type checkType, mlir::Type extendsType, mlir::Type inferType, GenContext &genContext)
    {
        auto &typeParamsWithArgs = genContext.typeParamsWithArgs;

        auto location = loc(conditionalTypeNode);

        mlir::Type resType;
        auto extendsResult = mth.extendsType(location, checkType, extendsType, typeParamsWithArgs);
        if (extendsResult == ExtendsResult::Never)
        {
            return getNeverType();
        }

        if (isTrue(extendsResult))
        {
            if (inferType)
            {
                if (auto namedGenType = mlir::dyn_cast<mlir_ts::NamedGenericType>(inferType))
                {
                    auto typeParam = std::make_shared<TypeParameterDOM>(namedGenType.getName().getValue().str());
                    zipTypeParameterWithArgument(location, typeParamsWithArgs, typeParam, checkType, false, genContext, false);
                }
            }

            resType = getType(conditionalTypeNode->trueType, genContext);

            LLVM_DEBUG(llvm::dbgs() << "\n!! condition type [TRUE] = " << resType << "\n";);

            if (extendsResult != ExtendsResult::Any)
            {
                // in case of any we need "union" of true & false
                return resType;
            }
        }

        // false case
        // (as in the true case: the inferred type is a type parameter's only when it is one - `merge<any, any>`
        // of `keyof base & keyof props extends never ? ...` read another as one, a crash)
        if (auto namedGenType = mlir::dyn_cast_or_null<mlir_ts::NamedGenericType>(inferType))
        {
            auto typeParam = std::make_shared<TypeParameterDOM>(namedGenType.getName().getValue().str());
            zipTypeParameterWithArgument(location, typeParamsWithArgs, typeParam, checkType, false, genContext, false);
        }

        auto falseType = getType(conditionalTypeNode->falseType, genContext);

        if (extendsResult != ExtendsResult::Any || !resType)
        {
            resType = falseType;
            LLVM_DEBUG(llvm::dbgs() << "\n!! condition type [FALSE] = " << resType << "\n";);
        }
        else
        {
            resType = getUnionType(location, resType, falseType);
            LLVM_DEBUG(llvm::dbgs() << "\n!! condition type [TRUE | FALSE] = " << resType << "\n";);
        }

        return resType;
    }

    // A conditional type whose text - a string literal type, or each of a union of them - is matched against a template:
    // `${infer H}` takes the shortest text the template's next text follows, one character where another part follows it at
    // once, and the last one the rest, as TypeScript takes it. None where the check type is no such text, or the template
    // has a part that is neither an `infer`, a text, `string` nor `number`
    mlir::Type MLIRGenImpl::getConditionalTypeOfTemplate(ConditionalTypeNode conditionalTypeNode, mlir::Type checkType, const GenContext &genContext)
    {
        SmallVector<mlir::Type> checked;
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(checkType))
        {
            checked.append(unionType.getTypes().begin(), unionType.getTypes().end());
        }
        else
        {
            checked.push_back(checkType);
        }

        auto textOf = [](mlir::Type type) -> std::optional<std::string> {
            auto literalType = dyn_cast<mlir_ts::LiteralType>(type);
            auto textAttr = literalType && isa<mlir_ts::StringType>(literalType.getElementType())
                                ? dyn_cast_or_null<mlir::StringAttr>(literalType.getValue()) : mlir::StringAttr();
            return textAttr ? std::optional<std::string>(textAttr.getValue().str()) : std::nullopt;
        };
        if (llvm::any_of(checked, [&](mlir::Type type) { return !textOf(type); }))
        {
            return mlir::Type();
        }

        // a part of the template and the text after it
        struct Part
        {
            std::string inferName;
            bool isNumber;
            std::string text;
        };
        auto templateType = conditionalTypeNode->extendsType.as<TemplateLiteralTypeNode>();
        auto head = convertWideToUTF8(templateType->head->text);
        SmallVector<Part> parts;
        for (auto span : templateType->templateSpans)
        {
            auto text = convertWideToUTF8(span->literal->text);
            if (span->type == SyntaxKind::InferType)
            {
                auto typeParameter = span->type.as<InferTypeNode>()->typeParameter;
                if (typeParameter->constraint)
                {
                    return mlir::Type();
                }

                parts.push_back({MLIRHelper::getName(typeParameter->name), false, text});
                continue;
            }

            auto type = getType(span->type, genContext);
            if (!type)
            {
                return mlir::Type();
            }

            if (auto literalText = textOf(type))
            {
                (parts.empty() ? head : parts.back().text) += *literalText + text;
            }
            else if (isa<mlir_ts::StringType, mlir_ts::NumberType>(type))
            {
                parts.push_back({"", isa<mlir_ts::NumberType>(type), text});
            }
            else
            {
                return mlir::Type();
            }
        }

        auto match = [&](StringRef text, SmallVector<std::pair<std::string, std::string>> &inferred) {
            if (!text.consume_front(head))
            {
                return false;
            }

            for (auto [index, part] : llvm::enumerate(parts))
            {
                auto isLast = index + 1 == parts.size();
                size_t length;
                if (isLast)
                {
                    if (!text.ends_with(part.text))
                    {
                        return false;
                    }

                    length = text.size() - part.text.size();
                }
                else if (part.text.empty())
                {
                    if (text.empty())
                    {
                        return false;
                    }

                    // (a character is its UTF-8 bytes)
                    length = 1;
                    while (length < text.size() && (static_cast<unsigned char>(text[length]) & 0xC0) == 0x80)
                    {
                        length++;
                    }
                }
                else
                {
                    length = text.find(part.text);
                    if (length == StringRef::npos)
                    {
                        return false;
                    }
                }

                auto taken = text.take_front(length);
                double number;
                if (part.isNumber && (taken.empty() || taken.getAsDouble(number)))
                {
                    return false;
                }

                if (!part.inferName.empty())
                {
                    inferred.push_back({part.inferName, taken.str()});
                }

                text = text.drop_front(length + part.text.size());
            }

            return text.empty();
        };

        // the type parameter tested is each of its texts in the branches (`P extends ... ? H : P`)
        auto checkName = conditionalTypeNode->checkType == SyntaxKind::TypeReference
                             ? MLIRHelper::getName(conditionalTypeNode->checkType.as<TypeReferenceNode>()->typeName) : std::string();
        SmallVector<mlir::Type> results;
        for (auto type : checked)
        {
            GenContext branchGenContext(genContext);
            branchGenContext.inferTypes = &branchGenContext.typeParamsWithArgs;
            auto checkParameter = branchGenContext.typeParamsWithArgs.find(checkName);
            if (!checkName.empty() && checkParameter != branchGenContext.typeParamsWithArgs.end())
            {
                checkParameter->getValue().second = type;
            }

            SmallVector<std::pair<std::string, std::string>> inferred;
            auto isMatch = match(*textOf(type), inferred);
            if (isMatch)
            {
                for (auto &[name, text] : inferred)
                {
                    branchGenContext.typeParamsWithArgs[name] =
                        std::make_pair(std::make_shared<TypeParameterDOM>(name), mlir::Type(mlir_ts::LiteralType::get(getStringAttr(text), getStringType())));
                }
            }

            auto result = getType(isMatch ? conditionalTypeNode->trueType : conditionalTypeNode->falseType, branchGenContext);
            if (!result)
            {
                return mlir::Type();
            }

            if (result != getNeverType())
            {
                results.push_back(result);
            }
        }

        return results.empty() ? mlir::Type(getNeverType()) : results.size() == 1 ? results.front() : getUnionType(results);
    }

    mlir::Type MLIRGenImpl::getConditionalType(ConditionalTypeNode conditionalTypeNode, const GenContext &genContext)
    {
        // a conditional type alias that recurses (`_Flatten<T> = T extends (infer U)[] ? _Flatten<U> : T` given
        // `InfiniteArray<T> = InfiniteArray<T>[]`) overflowed the stack
        if (instantiationTooDeep(loc(conditionalTypeNode)))
        {
            return mlir::Type();
        }

        MLIRValueGuard<int> instantiationDepthGuard(instantiationDepth, instantiationDepth + 1);

        GenContext condTypeGenContext(genContext);
        condTypeGenContext.inferTypes = &condTypeGenContext.typeParamsWithArgs;

        // `T extends Promise<infer U> ? U : T extends (infer V)[] ? V : T` given `number[]`: a Promise<T> is T here, so that any
        // type is one of it, and U was number[] - unless what is written for T is no promise (#2344)
        auto referenceName = [](TypeNode type) {
            return type == SyntaxKind::TypeReference && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                ? MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName.as<Identifier>()) : std::string();
        };
        if (auto extendsName = referenceName(conditionalTypeNode->extendsType);
            (extendsName == "Promise" || extendsName == "PromiseLike") && writtenNotPromises.contains(referenceName(conditionalTypeNode->checkType)))
        {
            return getType(conditionalTypeNode->falseType, condTypeGenContext);
        }

        auto checkType = getType(conditionalTypeNode->checkType, condTypeGenContext);

        // an `infer U` declares a U of this conditional's own: one reached again through an alias that recurses
        // (`Flat<T> = T extends (infer U)[] ? Flat<U> : T`) found the outer level's U bound (number[] of
        // number[][]) and tested `number[] extends number[][]`, so Flat<number[][]> was number[]
        // It is made unbound again, not left out: a type literal holding it (`{ v: infer U }`) is made once, and the
        // test fills U in
        FilterVisitorAST<Node> inferVisitor(SyntaxKind::InferType, [&](auto node) {
            auto inferTypeNode = node.template as<InferTypeNode>();
            auto inferName = MLIRHelper::getName(inferTypeNode->typeParameter->name);
            auto found = condTypeGenContext.typeParamsWithArgs.find(inferName);
            if (found != condTypeGenContext.typeParamsWithArgs.end())
            {
                found->getValue().second = getNamedGenericType(inferName);
            }
        });
        inferVisitor.visit(conditionalTypeNode->extendsType);

        noteNotAValuesType(conditionalTypeNode->extendsType);
        auto extendsType = getType(conditionalTypeNode->extendsType, condTypeGenContext);
        if (!checkType || !extendsType)
        {
            return mlir::Type();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! condition type check: " << checkType << ", extends: " << extendsType << "\n";);

        // (`E[K]` of a K not known yet is generic too: it matched no pattern and was the false type, #2673)
        if (isa<mlir_ts::NamedGenericType>(checkType) || isa<mlir_ts::NamedGenericType>(extendsType)
            || (isa<mlir_ts::IndexAccessType>(checkType) && mth.isGenericType(checkType)))
        {
            // we do not need to resolve it, it is generic
            auto trueType = getType(conditionalTypeNode->trueType, condTypeGenContext);
            auto falseType = getType(conditionalTypeNode->falseType, condTypeGenContext);

            LLVM_DEBUG(llvm::dbgs() << "\n!! condition type, check: " << checkType << " extends: " << extendsType << " true: " << trueType << " false: " << falseType << " \n";);

            return getConditionalType(checkType, extendsType, trueType, falseType);
        }

        // (`string | D | undefined` is held as an optional of the union: each of its members and undefined, #2118)
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(checkType))
        {
            if (auto valueUnion = dyn_cast<mlir_ts::UnionType>(optionalType.getElementType());
                valueUnion && conditionalTypeNode->checkType == SyntaxKind::TypeReference)
            {
                SmallVector<mlir::Type> members(valueUnion.getTypes().begin(), valueUnion.getTypes().end());
                members.push_back(getUndefinedType());
                checkType = mlir_ts::UnionType::get(builder.getContext(), members);
            }
        }

        // `P extends `${infer H}.${infer R}` ? ...`: the text taken apart (#2262)
        if (conditionalTypeNode->extendsType == SyntaxKind::TemplateLiteralType)
        {
            if (auto matched = getConditionalTypeOfTemplate(conditionalTypeNode, checkType, condTypeGenContext))
            {
                return matched;
            }
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(checkType))
        {
            // we need to have original type to infer types from union
            GenContext noTypeArgsContext(condTypeGenContext);
            llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> typeParamsOnly;
            for (auto &pair : noTypeArgsContext.typeParamsWithArgs)
            {
                typeParamsOnly[pair.getKey()] = std::make_pair(std::get<0>(pair.getValue()), getNamedGenericType(pair.getKey()));
            }

            noTypeArgsContext.typeParamsWithArgs = typeParamsOnly;

            auto originalCheckType = getType(conditionalTypeNode->checkType, noTypeArgsContext);

            LLVM_DEBUG(llvm::dbgs() << "\n!! check type: " << checkType << " original: " << originalCheckType << " \n";);

            SmallVector<mlir::Type> results;
            for (auto subType : membersAsWritten(unionType))
            {
                auto resSubType = processConditionalForType(conditionalTypeNode, subType, extendsType, originalCheckType, condTypeGenContext);
                if (!resSubType)
                {
                    return mlir::Type();
                }

                if (resSubType != getNeverType())
                {
                    results.push_back(resSubType);
                }
            }            

            // (a union of none is never: it was the empty tuple, `[]`)
            return results.empty() ? mlir::Type(getNeverType()) : rememberKeysAsWritten(getUnionType(results), results);
        }

        return processConditionalForType(conditionalTypeNode, checkType, extendsType, mlir::Type(), condTypeGenContext);
    }

    mlir::Type MLIRGenImpl::getKeyOf(TypeOperatorNode typeOperatorNode, const GenContext &genContext)
    {
        auto location = loc(typeOperatorNode);

        auto type = getType(typeOperatorNode->type, genContext);
        if (!type)
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! can't take 'keyof'\n";);
            emitError(location) << TSLANG_CODE(20724) << "can't take keyof";
            return mlir::Type();
        }

        // its keys in the order T has its members
        auto keys = getKeyOf(location, type, genContext);
        SmallVector<mlir_ts::FieldInfo> members;
        if (isa_and_nonnull<mlir_ts::UnionType>(keys) && mlir::succeeded(mth.getFields(type, members, true)))
        {
            SmallVector<mlir::Type> written;
            for (auto &member : members)
            {
                if (auto name = dyn_cast_or_null<mlir::StringAttr>(member.id))
                {
                    written.push_back(mlir_ts::LiteralType::get(name, getStringType()));
                }
            }

            return rememberKeysAsWritten(keys, written);
        }

        return keys;
    }

    mlir::Type MLIRGenImpl::getKeyOf(mlir::Location location, mlir::Type type, const GenContext &genContext)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! 'keyof' from: " << type << "\n";);

        // `keyof typeof flags` of `const flags = { A: 1 } as const`
        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            type = mth.convertConstTupleTypeToTupleType(constTupleType);
        }

        if (isa<mlir_ts::AnyType>(type))
        {
            // TODO: and all methods etc
            return getUnionType(location, getStringType(), getNumberType());
        }

        if (isa<mlir_ts::UnknownType>(type))
        {
            // TODO: should be the same as Any?
            return getNeverType();
        }

        if (isa<mlir_ts::ArrayType>(type))
        {
            return mth.getFieldNames(type);
        }

        if (isa<mlir_ts::StringType>(type))
        {
            return mth.getFieldNames(type);
        }

        // a dictionary (`{ [key: string]: T }`, `Record<string, T>`, TSLANG 215): its keys are strings, not the members
        // of the class that holds them (`[K in keyof B]` of `B extends Record<string, unknown>` read `close` and the like)
        if (dictionaryClassInfoOf(type, genContext))
        {
            return getStringType();
        }

        if (auto objType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            // TODO: I think this is mistake
            type = objType.getStorageType();
        }

        // `keyof typeof C`: the class as a value has its public statics (fields, accessors, methods), a base's too
        if (auto classValueType = dyn_cast<mlir_ts::ClassValueType>(type))
        {
            auto classType = mlir::cast<mlir_ts::ClassType>(classValueType.getClassType());
            if (auto classInfo = getClassInfoByFullName(classType.getName().getValue()))
            {
                llvm::StringSet<> seen;
                SmallVector<mlir::Type> literalTypes;
                auto add = [&](StringRef name, mlir_ts::AccessLevel access) {
                    if (access == mlir_ts::AccessLevel::Public && !name.empty() && !name.starts_with(".") &&
                        !name.starts_with("#") && seen.insert(name).second)
                    {
                        literalTypes.push_back(mlir_ts::LiteralType::get(getStringAttr(name), getStringType()));
                    }
                };

                std::function<void(ClassInfo::TypePtr)> walk = [&](ClassInfo::TypePtr info) {
                    for (auto &field : info->staticFields)
                    {
                        if (auto name = dyn_cast_or_null<mlir::StringAttr>(field.id))
                        {
                            add(name.getValue(), field.accessLevel);
                        }
                    }

                    for (auto &accessor : info->accessors)
                    {
                        if (accessor.isStatic && accessor.get)
                        {
                            add(accessor.name, accessor.getAccessLevel);
                        }
                    }

                    for (auto &method : info->methods)
                    {
                        if (method.isStatic)
                        {
                            add(method.name, method.accessLevel);
                        }
                    }

                    for (auto &base : info->baseClasses)
                    {
                        walk(base);
                    }
                };

                walk(classInfo);
                return literalTypes.empty() ? getNeverType() : getUnionType(literalTypes);
            }
        }

        // a class's keys are its public members, as tsc has them: fields, accessors and methods, a base's too
        // (not the compiler's own fields, `.vtbl` and a base's storage)
        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            SmallVector<std::string> values;
            SmallVector<std::string> methods;
            if (anyKeysOfType(classType, values, methods))
            {
                SmallVector<mlir::Type> literalTypes;
                for (auto &name : llvm::concat<std::string>(values, methods))
                {
                    literalTypes.push_back(mlir_ts::LiteralType::get(getStringAttr(name), getStringType()));
                }

                return literalTypes.empty() ? getNeverType() : getUnionType(literalTypes);
            }

            return mth.getFieldNames(type);
        }

        // a @value value's keys are its fields'
        if (isa<mlir_ts::TupleType, mlir_ts::ValueType>(type))
        {
            return mth.getFieldNames(type);
        }

        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type))
        {
            return mth.getFieldNames(type);
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            SmallVector<mlir::Type> literalTypes;
            for (auto subType : unionType.getTypes())
            {
                auto keyType = getKeyOf(location, subType, genContext);
                literalTypes.push_back(keyType);
            }

            return getUnionType(literalTypes);
        }

        if (auto enumType = dyn_cast<mlir_ts::EnumType>(type))
        {
            SmallVector<mlir::Type> literalTypes;
            for (auto dictValuePair : enumType.getValues())
            {
                auto litType = mlir_ts::LiteralType::get(builder.getStringAttr(dictValuePair.getName().str()), getStringType());
                literalTypes.push_back(litType);
            }

            return getUnionType(literalTypes);
        }

        if (auto namedGenericType = dyn_cast<mlir_ts::NamedGenericType>(type))
        {
            return getKeyOfType(namedGenericType);
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! can't take 'keyof' from: " << type << "\n";);

        emitError(location) << TSLANG_CODE(20725) << "can't take keyof: " << to_print(type);

        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::getTypeOperator(TypeOperatorNode typeOperatorNode, const GenContext &genContext)
    {
        if (typeOperatorNode->_operator == SyntaxKind::UniqueKeyword)
        {
            // TODO: finish it
            return getType(typeOperatorNode->type, genContext);
        }
        else if (typeOperatorNode->_operator == SyntaxKind::KeyOfKeyword)
        {
            return getKeyOf(typeOperatorNode, genContext);
        }
        else if (typeOperatorNode->_operator == SyntaxKind::ReadonlyKeyword)
        {
            // TODO: finish it
            return getType(typeOperatorNode->type, genContext);
        }

        // unique/keyof/readonly are the only TypeOperator keywords TS's grammar allows, so this
        // should be unreachable; fail cleanly instead of crashing if that ever stops being true.
        emitError(loc(typeOperatorNode)) << TSLANG_CODE(20726) << "unsupported type operator";
        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::getIndexedAccessTypeForArrayElement(mlir_ts::ArrayType type)
    {
        return type.getElementType();
    }

    mlir::Type MLIRGenImpl::getIndexedAccessTypeForArrayElement(mlir_ts::ConstArrayType type)
    {
        return type.getElementType();
    }

    mlir::Type MLIRGenImpl::getIndexedAccessTypeForArrayElement(mlir_ts::StringType type)
    {
        return getCharType();
    }

    // What a key of no member of its own is in a type with a string index signature: a dictionary, or without the default
    // library's class the record of `get` and `set`. No type where there is no such signature, or the key has a member.
    mlir::Type MLIRGenImpl::indexSignatureValueType(mlir::Type type, mlir::Type indexType, const GenContext &genContext)
    {
        auto keyType = indexType;
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(indexType))
        {
            keyType = literalType.getElementType();
        }

        if (!isa<mlir_ts::StringType, mlir_ts::NumberType, mlir::IntegerType>(keyType))
        {
            return mlir::Type();
        }

        if (auto classInfo = dictionaryClassInfoOf(type, genContext))
        {
            auto genericClassInfo = getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME);
            if (!genericClassInfo || genericClassInfo->typeParams.size() != 1)
            {
                return mlir::Type();
            }

            auto found = classInfo->typeParamsWithArgs.find(genericClassInfo->typeParams.front()->getName());
            return found != classInfo->typeParamsWithArgs.end() ? std::get<1>(found->getValue()) : mlir::Type();
        }

        auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
        auto tupleType = dyn_cast<mlir_ts::TupleType>(objectType ? objectType.getStorageType() : type);
        if (!tupleType || tupleType.size() != 2
            || tupleType.getFieldInfo(0).id != MLIRHelper::TupleFieldName(INDEX_ACCESS_GET_FIELD_NAME, builder.getContext())
            || tupleType.getFieldInfo(1).id != MLIRHelper::TupleFieldName(INDEX_ACCESS_SET_FIELD_NAME, builder.getContext()))
        {
            return mlir::Type();
        }

        auto getterType = dyn_cast<mlir_ts::FunctionType>(tupleType.getFieldInfo(0).type);
        return getterType && getterType.getNumInputs() == 2 && getterType.getNumResults() == 1
                       && isa<mlir_ts::StringType>(getterType.getInput(1))
                   ? getterType.getResult(0)
                   : mlir::Type();
    }

    // The type of a method read from an object type, an interface or a class as a type of its own (`P["m"]`, `{ [K in keyof P]:
    // P[K] }`, `Pick<P, "m">`): a function, with no `this`. The method's type has the object first, and a function given for
    // it was called with the object for its first argument (#1586)
    mlir::Type MLIRGenImpl::functionTypeWithoutThis(mlir::Type type)
    {
        if (auto optionalType = dyn_cast_or_null<mlir_ts::OptionalType>(type))
        {
            return getOptionalType(functionTypeWithoutThis(optionalType.getElementType()));
        }

        auto funcType = dyn_cast_or_null<mlir_ts::FunctionType>(type);
        // (not a method of an object literal: its type says that the literal, made again for what is inferred from it, makes
        // the member a method again - markClosureMembers)
        if (!funcType || funcType.getNumInputs() == 0 || !isa<mlir_ts::OpaqueType, mlir_ts::ClassType>(funcType.getInput(0)))
        {
            return type;
        }

        return mlir_ts::HybridFunctionType::get(builder.getContext(), funcType.getInputs().drop_front(), funcType.getResults(),
                                                funcType.isVarArg());
    }

    mlir::Type MLIRGenImpl::getIndexedAccessType(mlir::Location location, mlir::Type type, mlir::Type indexType, const GenContext &genContext)
    {
        // in case of Generic Methods but not specialized yet
        // (`Routes[K]["result"]`: of a K not known yet, #3015)
        if (isa<mlir_ts::NamedGenericType>(type) || (isa<mlir_ts::IndexAccessType>(type) && mth.isGenericType(type)))
        {
            return getIndexAccessType(type, indexType);
        }

        if (auto namedGenericType = dyn_cast<mlir_ts::NamedGenericType>(indexType))
        {
            return getIndexAccessType(type, indexType);
        }

        // of `{ [s: string]: T }`, any key is T
        if (auto valueType = indexSignatureValueType(type, indexType, genContext))
        {
            return valueType;
        }

        if (isa<mlir_ts::StringType>(indexType))
        {
            // e.g. `type X = SomeObj[string]` - indexing by the general `string` type rather
            // than a specific literal key. Real TS only allows this when the indexed type has
            // a string index signature; this compiler's indexed-access resolution only handles
            // literal keys. Fail cleanly instead of crashing.
            LLVM_DEBUG(llvm::dbgs() << "\n!! IndexedAccessType for : " << type << " index " << indexType << " is not implemented, index type should not be 'string' it should be literal type \n";);
            emitError(location) << TSLANG_CODE(20727) << "indexing a type by 'string' is not supported; use a literal key";
            return mlir::Type();
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            return getIndexedAccessType(location, literalType.getElementType(), indexType, genContext);
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            SmallVector<mlir::Type> types;
            for (auto subType : unionType)
            {
                auto typeByKey = getIndexedAccessType(location, subType, indexType, genContext);
                if (!typeByKey)
                {
                    return mlir::Type();
                }

                types.push_back(typeByKey);
            }

            return getUnionType(types);
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(indexType))
        {
            SmallVector<mlir::Type> resolvedTypes;
            for (auto itemType : unionType.getTypes())
            {
                auto resType = getIndexedAccessType(location, type, itemType, genContext);
                if (!resType)
                {
                    return mlir::Type();
                }

                resolvedTypes.push_back(resType);
            }

            return getUnionType(resolvedTypes);
        }

        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            // TODO: rewrite using mth.getFieldTypeByIndex(type, indexType);
            return getIndexedAccessTypeForArray(arrayType, indexType, genContext);
        }

        if (auto arrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
        {
            return getIndexedAccessTypeForArray(arrayType, indexType, genContext);
        }

        if (auto stringType = dyn_cast<mlir_ts::StringType>(type))
        {
            return getIndexedAccessTypeForArray(stringType, indexType, genContext);
        }

        if (auto objType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            return functionTypeWithoutThis(mth.getFieldTypeByIndexType(type, indexType));
        }

        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            // (its methods are no fields of its storage: `C["m"]` was `never`)
            if (auto literalType = dyn_cast<mlir_ts::LiteralType>(indexType))
            {
                auto fieldType = mth.getFieldTypeByFieldName(type, literalType.getValue());
                return fieldType ? functionTypeWithoutThis(fieldType) : getNeverType();
            }

            return functionTypeWithoutThis(mth.getFieldTypeByIndexType(type, indexType));
        }

        // `(typeof t)[number]` of a tuple: any of its elements' types (#2274; it was never)
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type); tupleType && isa<mlir_ts::NumberType>(indexType)
            && tupleType.size() > 0 && llvm::all_of(tupleType.getFields(), [](auto &field) { return !field.id; }))
        {
            SmallVector<mlir::Type> elementTypes;
            for (auto &field : tupleType.getFields())
            {
                auto restType = field.isRest ? dyn_cast<mlir_ts::ArrayType>(field.type) : mlir_ts::ArrayType();
                auto elementType = restType ? restType.getElementType() : field.type;
                if (!llvm::is_contained(elementTypes, elementType))
                {
                    elementTypes.push_back(elementType);
                }
            }

            return getUnionType(elementTypes);
        }

        // TODO: sync it with mth.getFields
        if (isa<mlir_ts::TupleType, mlir_ts::ValueType>(type))
        {
            return functionTypeWithoutThis(mth.getFieldTypeByIndexType(type, indexType));
        }

        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type))
        {
            auto fieldType = functionTypeWithoutThis(mth.getFieldTypeByIndexType(type, indexType));
            // `a?: T`: T or undefined, as a type literal's says it (its interface says it apart from the type). `Pick<Q, "a">`
            // of an interface Q had an `a` that must be given (#2890)
            auto literalType = dyn_cast<mlir_ts::LiteralType>(indexType);
            auto interfaceInfo = literalType && fieldType ? getInterfaceInfoByFullName(interfaceType.getName().getValue()) : InterfaceInfo::TypePtr();
            auto *field = interfaceInfo ? interfaceInfo->findField(literalType.getValue()) : nullptr;
            return field ? typeOfPickedMember(type, {field->id, fieldType, field->isConditional, mlir_ts::AccessLevel::Public}) : fieldType;
        }

        if (auto anyType = dyn_cast<mlir_ts::AnyType>(type))
        {
            return anyType;
        }

        if (isa<mlir_ts::NeverType>(type))
        {
            return type;
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! IndexedAccessType for : \n\t" << type << " \n\tindex " << indexType << " is not implemented \n";);

        emitError(location) << TSLANG_CODE(20728) << "indexed access is not supported on type: " << to_print(type);
        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::getIndexedAccessType(IndexedAccessTypeNode indexedAccessTypeNode, const GenContext &genContext)
    {
        auto type = getType(indexedAccessTypeNode->objectType, genContext);
        if (!type)
        {
            return type;
        }

        auto indexType = getType(indexedAccessTypeNode->indexType, genContext);
        if (!indexType)
        {
            return indexType;
        }

        // (`(typeof flags)[keyof typeof flags]` of `const flags = { A: 1 } as const`)
        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            type = mth.convertConstTupleTypeToTupleType(constTupleType);
        }

        return getIndexedAccessType(loc(indexedAccessTypeNode), type, indexType, genContext);
    }

    mlir::Type MLIRGenImpl::getTemplateLiteralType(TemplateLiteralTypeNode templateLiteralTypeNode, const GenContext &genContext)
    {
        auto location = loc(templateLiteralTypeNode);

        // first string
        auto text = convertWideToUTF8(templateLiteralTypeNode->head->text);

        SmallVector<mlir::Type> types;
        getTemplateLiteralSpan(types, text, templateLiteralTypeNode->templateSpans, 0, genContext);

        // a span whose type could not be made leaves a null type: the template's type can't be made either, so
        // that error is reported (dropping the span compiled `a${Missing}` with no error)
        if (types.empty() || llvm::any_of(types, [](mlir::Type type) { return !type; }))
        {
            return mlir::Type();
        }

        if (types.size() == 1)
        {
            return types.front();
        }

        return rememberKeysAsWritten(getUnionType(types), types);
    }

    void MLIRGenImpl::getTemplateLiteralSpan(SmallVector<mlir::Type> &types, const std::string &head,
                                NodeArray<TemplateLiteralTypeSpan> &spans, int spanIndex, const GenContext &genContext)
    {
        if (spanIndex >= spans.size())
        {
            auto newLiteralType = mlir_ts::LiteralType::get(builder.getStringAttr(head), getStringType());
            types.push_back(newLiteralType);
            return;
        }

        auto span = spans[spanIndex];
        auto type = getType(span->type, genContext);
        // a span whose type could not be made (its error is reported where it was made): a null type marks it
        if (!type)
        {
            types.push_back(mlir::Type());
            return;
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            getTemplateLiteralUnionType(types, unionType, head, spans, spanIndex, genContext);
        }
        else if (auto litType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            getTemplateLiteralTypeItem(types, litType, head, spans, spanIndex, genContext);
        }
        else
        {
            // it is just type as example: type HexColor<T extends Color> = `#${string}`;
            // as 'string' is not union literal type then we have just type in result
            types.push_back(type);
        }
    }

    void MLIRGenImpl::getTemplateLiteralTypeItem(SmallVector<mlir::Type> &types, mlir_ts::LiteralType literalType, const std::string &head,
                                    NodeArray<TemplateLiteralTypeSpan> &spans, int spanIndex,
                                    const GenContext &genContext)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! TemplateLiteralType, processing type: " << literalType << ", span: " << spanIndex
                                << "\n";);

        auto span = spans[spanIndex];

        std::stringstream ss;
        ss << head;

        auto typeText = mlir::cast<mlir::StringAttr>(literalType.getValue()).getValue();
        ss << typeText.str();

        auto spanText = convertWideToUTF8(span->literal->text);
        ss << spanText;

        getTemplateLiteralSpan(types, ss.str(), spans, spanIndex + 1, genContext);
    }

    void MLIRGenImpl::getTemplateLiteralUnionType(SmallVector<mlir::Type> &types, mlir::Type unionType, const std::string &head,
                                     NodeArray<TemplateLiteralTypeSpan> &spans, int spanIndex,
                                     const GenContext &genContext)
    {
        for (auto unionTypeItem : membersAsWritten(mlir::cast<mlir_ts::UnionType>(unionType)))
        {
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(unionTypeItem))
            {
                getTemplateLiteralUnionType(types, unionType, head, spans, spanIndex, genContext);
            }
            else if (auto litType = dyn_cast<mlir_ts::LiteralType>(unionTypeItem))
            {
                getTemplateLiteralTypeItem(types, litType, head, spans, spanIndex, genContext);
            }            
            else 
            {
                // it is just type as example: type HexColor<T extends Color> = `#${string}`;
                // as 'string' is not union literal type then we have just type in result
                types.push_back(unionTypeItem);
            }
        }
    }

    static bool isPrimitiveOrUnionOfThem(mlir::Type type);

    mlir::Type MLIRGenImpl::getMappedType(MappedTypeNode mappedTypeNode, const GenContext &genContext)
    {
        // PTR(Node) /**ReadonlyToken | PlusToken | MinusToken*/ readonlyToken;
        // PTR(TypeParameterDeclaration) typeParameter;
        // PTR(TypeNode) nameType;
        // PTR(Node) /**QuestionToken | PlusToken | MinusToken*/ questionToken;
        // PTR(TypeNode) type;

        auto typeParam = processTypeParameter(mappedTypeNode->typeParameter, genContext);
        auto hasNameType = !!mappedTypeNode->nameType;

        auto constraintNode = mappedTypeNode->typeParameter->constraint;
        // `{ [K in ...]?: T }`: each field may be missing, `-?`: none may
        auto questionToken = mappedTypeNode->questionToken;
        auto withQuestion = [&](mlir::Type type) -> mlir::Type {
            if (!type || !questionToken || isa<mlir_ts::NeverType, mlir_ts::AnyType, mlir_ts::UnknownType>(type))
            {
                return type;
            }

            if (questionToken == SyntaxKind::MinusToken)
            {
                return mth.stripOptionalType(type);
            }

            return isa<mlir_ts::OptionalType>(type) ? type : mlir::Type(getOptionalType(type));
        };

        // `{ [K in keyof T]: ... }` of a T that is an array is an array, of what the template is for an element. Made of the
        // array's own members, it was an object with no elements
        // (`as K` too: the keys as they are)
        if (constraintNode == SyntaxKind::TypeOperator)
        {
            auto keysOf = constraintNode.as<TypeOperatorNode>();
            auto isKeyItself = [&](TypeNode node) {
                if (node != SyntaxKind::TypeReference)
                {
                    return false;
                }

                auto name = node.as<TypeReferenceNode>()->typeName;
                return name == SyntaxKind::Identifier
                       && MLIRHelper::getName(name.as<Identifier>(), stringAllocator) == typeParam->getName();
            };
            if (keysOf->_operator == SyntaxKind::KeyOfKeyword && keysOf->type == SyntaxKind::TypeReference
                && (!hasNameType || isKeyItself(mappedTypeNode->nameType)))
            {
                // of a type parameter given a primitive or a function, that type itself (`Deep<string>` of `type Deep<T> = { [K
                // in keyof T]: Deep<T[K]> }`, #1600), and given a union, the union of what each member is
                auto typeName = keysOf->type.as<TypeReferenceNode>()->typeName;
                auto paramName = typeName == SyntaxKind::Identifier ? MLIRHelper::getName(typeName.as<Identifier>(), stringAllocator) : StringRef();
                if (auto given = genContext.typeParamsWithArgs.find(paramName); given != genContext.typeParamsWithArgs.end())
                {
                    auto givenParam = std::get<0>(given->getValue());
                    auto givenType = std::get<1>(given->getValue());
                    if (isPrimitiveOrUnionOfThem(givenType) || mth.isAnyFunctionType(givenType))
                    {
                        return givenType;
                    }

                    auto mappedOf = [&](mlir::Type member) {
                        GenContext memberGenContext(genContext);
                        memberGenContext.typeParamsWithArgs.insert_or_assign(paramName, std::make_pair(givenParam, member));
                        return getMappedType(mappedTypeNode, memberGenContext);
                    };
                    // `Readonly<T>`, `{ readonly [K in keyof T]: T[K] }`: every member as T has it, so T itself - the same
                    // object, class or interface. Made of its members, it was a type of another layout, and what was given
                    // for it a copy: a field written in the object later was not seen in it (#2197)
                    auto isMemberItself = [&](TypeNode node) {
                        if (node != SyntaxKind::IndexedAccessType)
                        {
                            return false;
                        }

                        auto access = node.as<IndexedAccessTypeNode>();
                        if (access->objectType != SyntaxKind::TypeReference)
                        {
                            return false;
                        }

                        auto objectName = access->objectType.as<TypeReferenceNode>()->typeName;
                        return objectName == SyntaxKind::Identifier
                               && MLIRHelper::getName(objectName.as<Identifier>(), stringAllocator) == paramName
                               && isKeyItself(access->indexType);
                    };
                    if (!questionToken && !hasNameType && compileOptions.memoryModel != MemoryModelOwn
                        && isa_and_nonnull<mlir_ts::ObjectType, mlir_ts::InterfaceType, mlir_ts::ClassType>(givenType)
                        && isMemberItself(mappedTypeNode->type))
                    {
                        return givenType;
                    }

                    if (auto optionalType = dyn_cast_or_null<mlir_ts::OptionalType>(givenType))
                    {
                        auto type = mappedOf(optionalType.getElementType());
                        return type ? getOptionalType(type) : type;
                    }

                    if (auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(givenType))
                    {
                        SmallVector<mlir::Type> members;
                        for (auto member : unionType.getTypes())
                        {
                            auto type = mappedOf(member);
                            if (!type)
                            {
                                return mlir::Type();
                            }

                            members.push_back(type);
                        }

                        return getUnionType(members);
                    }
                }

                if (isa_and_nonnull<mlir_ts::ArrayType>(getType(keysOf->type, genContext)))
                {
                    GenContext elementGenContext(genContext);
                    elementGenContext.typeParamsWithArgs.insert_or_assign(
                        typeParam->getName(), std::make_pair(typeParam, mlir::Type(getNumberType())));
                    auto elementType = withQuestion(getType(mappedTypeNode->type, elementGenContext));
                    return elementType ? mlir::Type(getArrayType(elementType)) : mlir::Type();
                }
            }
        }

        auto constrainType = getType(typeParam->getConstraint(), genContext);
        if (!constrainType)
        {
            return mlir::Type();
        }

        // `{ [K in string]: T }` (`Record<string, T>`) is `{ [key: string]: T }`: a dictionary of T, its keys known
        // at run time (see getTupleType of a type literal). Without the default library's dictionary class, no
        // fields, as before.
        // (`{ [K in number]: T }` too, but not `keyof` of a type of number keys: its members, an array's elements)
        auto isNumberKeys = isa<mlir_ts::NumberType>(constrainType) && constraintNode != SyntaxKind::TypeOperator;
        if ((isa<mlir_ts::StringType>(constrainType) || isNumberKeys) && !hasNameType)
        {
            GenContext stringKeyGenContext(genContext);
            stringKeyGenContext.typeParamsWithArgs.insert_or_assign(typeParam->getName(), std::make_pair(typeParam, constrainType));
            if (auto valueType = getType(mappedTypeNode->type, stringKeyGenContext))
            {
                if (auto dictionaryType = getObjectDictionaryType(loc(mappedTypeNode), valueType, genContext))
                {
                    return dictionaryType;
                }
            }
        }

        // `{ [P in K]: T }` of a K not known yet: as of `keyof T`, below. K is inferred from the fields of what is given
        // (tryInferMapped, #1562)
        if (isa<mlir_ts::KeyOfType, mlir_ts::NamedGenericType>(constrainType))
        {
            // `{ [K in keyof T]: T[K] }` of a T not known yet: K stands for its constraint (`keyof T`) while the
            // template and the `as` clause are read, and is the key when there is no `as` clause
            GenContext keyOfGenContext(genContext);
            keyOfGenContext.typeParamsWithArgs.insert_or_assign(typeParam->getName(), std::make_pair(typeParam, constrainType));

            auto type = withQuestion(getType(mappedTypeNode->type, keyOfGenContext));
            auto nameType = hasNameType ? getType(mappedTypeNode->nameType, keyOfGenContext) : constrainType;
            if (!type || !nameType)
            {
                return mlir::Type();
            }

            return getMappedType(type, nameType, constrainType);
        }

        // the key type param is visible only while resolving this mapped type; use a local
        // context copy so the caller's typeParamsWithArgs (incl. a pre-existing entry with
        // the same name) is never touched
        // (put in place of one of that name: `Readonly<P>` of an interface's own P, whose key is a P too, read every
        // member by the interface's)
        SmallVector<mlir::Attribute> optionalMembers;
        if (constraintNode == SyntaxKind::TypeOperator
            && constraintNode.as<TypeOperatorNode>()->_operator == SyntaxKind::KeyOfKeyword)
        {
            SmallVector<mlir_ts::FieldInfo> members;
            auto membersOf = getType(constraintNode.as<TypeOperatorNode>()->type, genContext);
            if (membersOf && mlir::succeeded(mth.getFields(membersOf, members, true)))
            {
                for (auto &member : members)
                {
                    if (member.id && (member.isConditional || isa<mlir_ts::OptionalType>(member.type)))
                    {
                        optionalMembers.push_back(member.id);
                    }
                }
            }
        }

        GenContext mappedTypeGenContext(genContext);
        auto processKeyItem = [&] (mlir::SmallVector<mlir_ts::FieldInfo> &fields, mlir::Type typeParamItem) {
            mappedTypeGenContext.typeParamsWithArgs.insert_or_assign(typeParam->getName(), std::make_pair(typeParam, typeParamItem));

            // (the key is this member's alone: left there by one that has no field, the next was read as it)
            auto forgetKey = llvm::make_scope_exit([&]() { mappedTypeGenContext.typeParamsWithArgs.erase(typeParam->getName()); });

            auto type = withQuestion(getType(mappedTypeNode->type, mappedTypeGenContext));
            if (!type)
            {
                // TODO: do we need to return error?
                // finish it
                return;
            }

            // an optional member of T stays one (`{ [K in keyof T]: ... }`), whatever the template makes of its type: a conditional
            // type gave its branch, and an interface's member says it apart from its type
            if (questionToken != SyntaxKind::MinusToken && isa<mlir_ts::LiteralType>(typeParamItem)
                && llvm::is_contained(optionalMembers, mlir::cast<mlir_ts::LiteralType>(typeParamItem).getValue())
                && !isa<mlir_ts::OptionalType, mlir_ts::NeverType, mlir_ts::AnyType, mlir_ts::UnknownType>(type))
            {
                type = getOptionalType(type);
            }

            // `?: never`: a member that may only be absent is none. A `never` one is a member, whose type an indexed access
            // and an intersection read (`({ a: "a" } & { [P in "a"]: never })["a"]` is `never`, #1582)
            if (isa<mlir_ts::NeverType>(type) && questionToken && questionToken != SyntaxKind::MinusToken)
            {
                return;
            }

            mlir::Type nameType = typeParamItem;
            if (hasNameType)
            {
                nameType = getType(mappedTypeNode->nameType, mappedTypeGenContext);
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! mapped type... \n\t type param: [" << typeParam->getName()
                                    << " \n\t\tconstraint item: " << typeParamItem << ", \n\t\tname: " << nameType
                                    << "] \n\ttype: " << type << "\n";);

            if (mth.isNoneType(nameType) || isa<mlir_ts::NeverType>(nameType) || mth.isEmptyTuple(nameType))
            {
                // filterting out
                LLVM_DEBUG(llvm::dbgs() << "\n!! mapped type... filtered.\n";);
                return;
            }

            if (auto literalType = dyn_cast<mlir_ts::LiteralType>(nameType))
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! mapped type... name: " << literalType << " type: " << type << "\n";);
                // (a member of T that may be missing may be in the mapped one too, of whatever type: #2886)
                if (questionToken ? questionToken != SyntaxKind::MinusToken
                                  : isa<mlir_ts::LiteralType>(typeParamItem)
                                      && llvm::is_contained(optionalMembers, mlir::cast<mlir_ts::LiteralType>(typeParamItem).getValue()))
                {
                    declareOptionalField(literalType.getValue(), type);
                }

                fields.push_back({literalType.getValue(), type, false, mlir_ts::AccessLevel::Public});
            }
            else
            {
                auto nameSubType = dyn_cast<mlir_ts::UnionType>(nameType);
                auto subType = dyn_cast<mlir_ts::UnionType>(type);
                if (nameSubType && subType)
                {
                    for (auto pair : llvm::zip(nameSubType, subType))
                    {
                        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(std::get<0>(pair)))
                        {
                            auto mappedType = std::get<1>(pair);

                            LLVM_DEBUG(llvm::dbgs() << "\n!! mapped type... name: " << literalType << " type: " << mappedType << "\n";);
                            fields.push_back({literalType.getValue(), mappedType, false, mlir_ts::AccessLevel::Public});
                        }
                        else
                        {
                            // remapped key (`as` clause) for this member of the union isn't a
                            // literal - can't turn it into a field name; skip this member rather
                            // than crash, same as the "filtering out" cases above.
                            emitError(loc(mappedTypeNode)) << TSLANG_CODE(20729) << "mapped type key remapping produced a non-literal name";
                        }
                    }
                }
                else
                {
                    // nameType/type shape mismatch (one is a union, the other isn't) for a
                    // remapped (`as`) mapped type key - not supported, skip rather than crash.
                    emitError(loc(mappedTypeNode)) << TSLANG_CODE(20730)
                        << "a mapped type's 'as' clause is not supported here: its keys and their remapped names are not "
                           "both a union, or both a single name";
                }
            }
        };

        SmallVector<mlir_ts::FieldInfo> fields;
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(constrainType))
        {
            // `{[K in manyprops]: {[K2 in manyprops]: ...}}` of 676 keys each: 457k fields, 4.4 s to build in a
            // Release compiler and past the test's 300 s in a Debug one, to reach TS2589 when the type was named
            // (typeArgumentsTooLong). Past MaxMappedTypeMembers, counting the fields of the object types it holds,
            // it is TS2589 here.
            size_t members = 0;
            for (auto typeParamItem : membersAsWritten(unionType))
            {
                auto before = fields.size();
                processKeyItem(fields, typeParamItem);
                for (auto index = before; index < fields.size(); index++)
                {
                    members += 1 + countObjectMembers(fields[index].type, MaxMappedTypeMembers);
                }

                if (members > MaxMappedTypeMembers)
                {
                    reportExcessiveInstantiation(loc(mappedTypeNode));
                    return mlir::Type();
                }
            }
        }
        else if (auto litType = dyn_cast<mlir_ts::LiteralType>(constrainType))
        {
            processKeyItem(fields, litType);
        }
        else if (auto enumType = dyn_cast<mlir_ts::EnumType>(constrainType))
        {
            // `Record<E, T>`, `{ [K in E]: T }`: a field for each value of the enum (it had none, and what was read of it
            // was nothing)
            for (auto value : enumValuesInOrder(enumType))
            {
                if (auto typedValue = dyn_cast<mlir::TypedAttr>(value))
                {
                    auto valueType = isa<mlir::StringAttr>(value) ? mlir::Type(getStringType()) : typedValue.getType();
                    processKeyItem(fields, mlir_ts::LiteralType::get(value, valueType));
                }
            }
        }

        if (fields.size() == 0)
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! mapped type is empty for constrain: " << constrainType << ".\n";);
            emitWarning(loc(mappedTypeNode)) << TSLANG_CODE(20731) << "mapped type is empty for constrain: "  << constrainType;
        }

        return getTupleType(fields);            
    }

    mlir_ts::VoidType MLIRGenImpl::getVoidType()
    {
        return mlir_ts::VoidType::get(builder.getContext());
    }

    mlir_ts::ByteType MLIRGenImpl::getByteType()
    {
        return mlir_ts::ByteType::get(builder.getContext());
    }

    mlir_ts::BooleanType MLIRGenImpl::getBooleanType()
    {
        return mlir_ts::BooleanType::get(builder.getContext());
    }

    mlir_ts::NumberType MLIRGenImpl::getNumberType()
    {
        return mlir_ts::NumberType::get(builder.getContext());
    }

    mlir_ts::BigIntType MLIRGenImpl::getBigIntType()
    {
        return mlir_ts::BigIntType::get(builder.getContext());
    }

    mlir::IndexType MLIRGenImpl::getIndexType()
    {
        return mlir::IndexType::get(builder.getContext());
    }

    mlir_ts::StringType MLIRGenImpl::getStringType()
    {
        return mlir_ts::StringType::get(builder.getContext());
    }

    mlir_ts::CharType MLIRGenImpl::getCharType()
    {
        return mlir_ts::CharType::get(builder.getContext());
    }

    mlir_ts::EnumType MLIRGenImpl::getEnumType()
    {
        return mlir_ts::EnumType::get(
            mlir::FlatSymbolRefAttr::get(builder.getContext(), StringRef{}), 
            builder.getI32Type(), 
            {});
    }

    mlir_ts::EnumType MLIRGenImpl::getEnumType(mlir::FlatSymbolRefAttr name, mlir::Type elementType, mlir::DictionaryAttr values)
    {
        return mlir_ts::EnumType::get(name, elementType ? elementType : builder.getI32Type(), values);
    }

    mlir_ts::ObjectStorageType MLIRGenImpl::getObjectStorageType(mlir::FlatSymbolRefAttr name)
    {
        return mlir_ts::ObjectStorageType::get(builder.getContext(), name);
    }

    mlir_ts::ClassStorageType MLIRGenImpl::getClassStorageType(mlir::FlatSymbolRefAttr name)
    {
        return mlir_ts::ClassStorageType::get(builder.getContext(), name);
    }

    mlir_ts::ClassType MLIRGenImpl::getClassType(mlir::FlatSymbolRefAttr name, mlir::Type storageType)
    {
        return mlir_ts::ClassType::get(name, storageType);
    }

    mlir_ts::NamespaceType MLIRGenImpl::getNamespaceType(mlir::StringRef name)
    {
        auto nsNameAttr = mlir::FlatSymbolRefAttr::get(builder.getContext(), name);
        return mlir_ts::NamespaceType::get(nsNameAttr);
    }

    mlir_ts::InterfaceType MLIRGenImpl::getInterfaceType(StringRef fullName)
    {
        auto interfaceFullNameSymbol = mlir::FlatSymbolRefAttr::get(builder.getContext(), fullName);
        return getInterfaceType(interfaceFullNameSymbol);
    }

    mlir_ts::InterfaceType MLIRGenImpl::getInterfaceType(mlir::FlatSymbolRefAttr name)
    {
        return mlir_ts::InterfaceType::get(name);
    }

    mlir::Type MLIRGenImpl::getConstArrayType(ArrayTypeNode arrayTypeAST, unsigned size, const GenContext &genContext)
    {
        auto type = getType(arrayTypeAST->elementType, genContext);
        return getConstArrayType(type, size);
    }

    mlir::Type MLIRGenImpl::getConstArrayType(mlir::Type elementType, unsigned size)
    {
        if (!elementType)
        {
            return mlir::Type();
        }

        return mlir_ts::ConstArrayType::get(elementType, size);
    }

    mlir::Type MLIRGenImpl::getArrayType(ArrayTypeNode arrayTypeAST, const GenContext &genContext)
    {
        if (auto alias = recursiveAliasArrayElement(arrayTypeAST->elementType, genContext))
        {
            return getArrayType(alias);
        }

        if (auto type = getArrayOfRecursiveElement(arrayTypeAST, genContext))
        {
            return *type;
        }

        auto type = getType(arrayTypeAST->elementType, genContext);
        return getArrayType(type);
    }

    // `type Nested = (number | Nested)[]` (#2154): an alias that is an array whose element names it. Its element E is what holds
    // itself, `number | E[]`, as `type J = number | J[]` does: made with the alias read as an array of E by its name. None for
    // any other array.
    std::optional<mlir::Type> MLIRGenImpl::getArrayOfRecursiveElement(ArrayTypeNode arrayTypeAST, const GenContext &genContext)
    {
        auto body = typeAliasStack.empty() ? TypeNode(undefined) : typeAliasStack.back().second;
        while (body && body == SyntaxKind::ParenthesizedType)
        {
            body = body.as<ParenthesizedTypeNode>()->type;
        }

        auto element = arrayTypeAST->elementType;
        while (element == SyntaxKind::ParenthesizedType)
        {
            element = element.as<ParenthesizedTypeNode>()->type;
        }

        if (!body || body != SyntaxKind::ArrayType || body.as<ArrayTypeNode>().operator->() != arrayTypeAST.operator->()
            || element != SyntaxKind::UnionType)
        {
            return std::nullopt;
        }

        auto aliasName = typeAliasStack.back().first;
        auto named = false;
        for (auto member : element.as<UnionTypeNode>()->types)
        {
            named = named || (member == SyntaxKind::TypeReference && member.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                              && getFullNamespaceName(MLIRHelper::getName(member.as<TypeReferenceNode>()->typeName.as<ts::Identifier>())).str() == aliasName);
        }

        if (!named)
        {
            return std::nullopt;
        }

        auto elementAlias = mlir_ts::RecursiveAliasType::get(builder.getContext(), builder.getStringAttr(aliasName + RECURSIVE_ALIAS_ELEMENT_SUFFIX));
        auto [entry, inserted] = arrayAliasElements.try_emplace(aliasName, elementAlias);
        auto elementType = getType(element, genContext);
        if (inserted)
        {
            arrayAliasElements.erase(aliasName);
        }

        if (!elementType)
        {
            return mlir::Type();
        }

        if (mlir::failed(elementAlias.setBody(elementType)))
        {
            return std::nullopt;
        }

        recursiveAliasOfBody[elementType] = elementAlias;
        recursiveAliasNamespaces[aliasName] = currentNamespace;
        return mlir::Type(getArrayType(elementAlias));
    }

    // `J[]` inside `type J = string | number | J[]` (USER RULING 2026-12-16, #1616): an array is a pointer to its
    // elements, so it can hold the alias by its name. None for anything else: the alias in a tuple, a union or another
    // alias's array has no end, or no one type, and stays the error expandTypeAlias gives.
    mlir::Type MLIRGenImpl::recursiveAliasArrayElement(TypeNode elementType, const GenContext &genContext)
    {
        while (elementType == SyntaxKind::ParenthesizedType)
        {
            elementType = elementType.as<ParenthesizedTypeNode>()->type;
        }

        if (typeAliasStack.empty() || elementType != SyntaxKind::TypeReference)
        {
            return mlir::Type();
        }

        auto reference = elementType.as<TypeReferenceNode>();
        if (reference->typeName != SyntaxKind::Identifier || !reference->typeArguments.empty())
        {
            return mlir::Type();
        }

        auto name = MLIRHelper::getName(reference->typeName.as<ts::Identifier>());
        auto fullName = getFullNamespaceName(name).str();
        if (fullName != typeAliasStack.back().first || genContext.typeParamsWithArgs.count(name))
        {
            return mlir::Type();
        }

        // written in the alias itself. Not in a class or an interface the alias names, resolved while it is expanded
        // (`type Cleaner = <W>(runner: Runner<W>) => void`, whose Runner has a field `cleaners: Cleaner[]`): that is the
        // alias as any other type there
        auto written = false;
        FilterVisitorAST<Node> writtenVisitor(SyntaxKind::TypeReference, [&](auto node) {
            written = written || node.template as<TypeReferenceNode>().operator->() == reference.operator->();
        });
        writtenVisitor.visit(typeAliasStack.back().second);
        if (!written)
        {
            return mlir::Type();
        }

        recursiveTypeAliases.insert(fullName);
        return mlir_ts::RecursiveAliasType::get(builder.getContext(), builder.getStringAttr(fullName));
    }

    // `Ast` in the tuple of `type Ast = number | [string, Ast, Ast]` (#2223): a tuple holds its elements in place, and can't
    // hold itself, so the element is a box - an array of one Ast, by its name - that a cast to it makes (cast) and a read of
    // it opens (openAliasBox). `onlyOne`: `[Ast]` is an array of it already
    mlir::Type MLIRGenImpl::recursiveAliasTupleElement(TypeNode elementType, bool onlyOne, const GenContext &genContext)
    {
        auto alias = recursiveAliasArrayElement(elementType, genContext);
        if (!alias || onlyOne)
        {
            return alias;
        }

        auto fullName = typeAliasStack.back().first;
        recursiveBoxAliases.insert(fullName);
        return mlir_ts::ArrayType::get(mlir_ts::RecursiveAliasType::get(
            builder.getContext(), builder.getStringAttr(fullName + RECURSIVE_ALIAS_BOX_SUFFIX)));
    }

    // `{ [k: string]: J }` inside `type J = string | { [k: string]: J }`: the dictionary of J, by its name. It is made when J
    // is known (expandTypeAlias). None without the library's dictionary.
    mlir::Type MLIRGenImpl::recursiveAliasDictionary(TypeNode valueType, const GenContext &genContext)
    {
        auto genericClassInfo = getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME);
        auto alias = genericClassInfo ? recursiveAliasArrayElement(valueType, genContext) : mlir::Type();
        if (!alias)
        {
            return mlir::Type();
        }

        recursiveDictionaryAliases.insert(typeAliasStack.back().first);
        auto name = genericClassInfo->fullName.str() + "<";
        appendTypeToSymbolName(name, alias);
        name += ">";
        auto symbol = mlir::FlatSymbolRefAttr::get(builder.getContext(), name);
        return getClassType(symbol, getClassStorageType(symbol));
    }

    mlir::Type MLIRGenImpl::getArrayType(mlir::Type elementType)
    {
        if (!elementType)
        {
            return mlir::Type();
        }

        // an array of nothing (`Promise<void>[]`, `[1, 2].map(f)` of an f that returns nothing) holds undefined: `void` has no
        // size, and storing or reading one crashed the compiler (#2317)
        if (isa<mlir_ts::VoidType>(elementType))
        {
            elementType = getUndefinedType();
        }

        return mlir_ts::ArrayType::get(elementType);
    }

    mlir::Type MLIRGenImpl::getValueRefType(mlir::Type elementType)
    {
        if (!elementType)
        {
            return mlir::Type();
        }

        return mlir_ts::ValueRefType::get(elementType);
    }

    mlir_ts::NamedGenericType MLIRGenImpl::getNamedGenericType(StringRef name)
    {
        return mlir_ts::NamedGenericType::get(builder.getContext(),
                                              mlir::FlatSymbolRefAttr::get(builder.getContext(), name));
    }

    mlir_ts::InferType MLIRGenImpl::getInferType(mlir::Type paramType)
    {
        assert(paramType);
        return mlir_ts::InferType::get(paramType);
    }

    mlir::Type MLIRGenImpl::getConditionalType(mlir::Type checkType, mlir::Type extendsType, mlir::Type trueType, mlir::Type falseType)
    {
        assert(checkType);
        assert(extendsType);
        assert(trueType);
        assert(falseType);

        if (!checkType || !extendsType || !trueType || !falseType)
        {
            return mlir::Type();
        }

        return mlir_ts::ConditionalType::get(checkType, extendsType, trueType, falseType);
    }

    mlir::Type MLIRGenImpl::getIndexAccessType(mlir::Type index, mlir::Type indexAccess)
    {
        assert(index);
        assert(indexAccess);

        if (!index || !indexAccess)
        {
            return mlir::Type();
        }

        return mlir_ts::IndexAccessType::get(index, indexAccess);
    }    

    mlir::Type MLIRGenImpl::getKeyOfType(mlir::Type type)
    {
        assert(type);

        if (!type)
        {
            return mlir::Type();
        }

        return mlir_ts::KeyOfType::get(type);
    }      

    mlir::Type MLIRGenImpl::getMappedType(mlir::Type elementType, mlir::Type nameType, mlir::Type constrainType)
    {
        assert(elementType);
        assert(nameType);
        assert(constrainType);

        if (!elementType || !nameType || !constrainType)
        {
            return mlir::Type();
        }

        return mlir_ts::MappedType::get(elementType, nameType, constrainType);
    }    

    mlir_ts::TypeReferenceType MLIRGenImpl::getTypeReferenceType(mlir::StringRef nameRef, mlir::SmallVector<mlir::Type> &types)
    {
        return mlir_ts::TypeReferenceType::get(builder.getContext(), mlir::FlatSymbolRefAttr::get(builder.getContext(), nameRef), types);
    }    

    mlir::Value MLIRGenImpl::getUndefined(mlir::Location location)
    {
        return builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
    }

    mlir::Value MLIRGenImpl::getInfinity(mlir::Location location)
    {
#ifdef NUMBER_F64
        union { double dbl; int64_t int64; } val{};
        val.int64 = 0x7FF0000000000000;
        return builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(val.dbl));
#else
        union { float flt; int32_t int32; } val;
        val.int32 = 0x7FF00000;
        return builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF32FloatAttr(val.int32));
#endif
    }

    mlir::Value MLIRGenImpl::getNaN(mlir::Location location)
    {
#ifdef NUMBER_F64
        union { double dbl; int64_t int64; } val{};
        val.int64 = 0x7FF0000000000001;
        return builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(val.dbl));
#else
        union { float flt; int32_t int32; } val;
        val.int32 = 0x7FF00001;
        return builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF32FloatAttr(val.int32));
#endif
    }

    std::pair<mlir::Attribute, mlir::LogicalResult> MLIRGenImpl::getNameFromComputedPropertyName(Node name, const GenContext &genContext)
    {
        if (name == SyntaxKind::ComputedPropertyName)
        {
            // what a `Symbol` declared in the program or a library can't change (TSLANG_ISSUES 38)
            if (auto wellKnown = wellKnownSymbolName(name.as<ComputedPropertyName>()->expression); !wellKnown.empty())
            {
                return {builder.getStringAttr(wellKnown), mlir::success()};
            }

            if (auto known = computedNameConstants.lookup(name.as<ComputedPropertyName>().operator->()))
            {
                return {known, mlir::success()};
            }

            MLIRCodeLogic mcl(builder, compileOptions);
            auto result = mlirGen(name.as<ComputedPropertyName>(), genContext);
            if (result.failed_or_no_value())
            {
                return {mlir::Attribute(), mlir::failure()};
            }

            auto value = V(result);
            LLVM_DEBUG(llvm::dbgs() << "!! ComputedPropertyName: " << value << "\n";);
            auto attr = mcl.ExtractAttr(value);
            // `const k = "x"` at the module level is read from its global, whose type still says what it holds
            if (!attr)
            {
                if (auto literalType = dyn_cast<mlir_ts::LiteralType>(value.getType()))
                {
                    attr = literalType.getValue();
                }
                // (`["w" + 1]` of a class, as an object literal takes it, #2162)
                else if (auto folded = foldableConstant(value))
                {
                    attr = folded.getValue();
                }
            }

            if (!attr)
            {
                emitError(loc(name)) << TSLANG_CODE(20732) << "a computed property name must be a constant (a literal, or a `const` "
                                     "holding one), or a well-known symbol";
            }

            return {attr, attr ? mlir::success() : mlir::failure()};
        }

        return {mlir::Attribute(), mlir::success()};
    }

    StringRef MLIRGenImpl::wellKnownSymbolName(Node expression)
    {
        if (expression != SyntaxKind::PropertyAccessExpression)
        {
            return StringRef();
        }

        auto access = expression.as<PropertyAccessExpression>();
        if (access->expression != SyntaxKind::Identifier ||
            MLIRHelper::getName(access->expression.as<Identifier>()) != "Symbol")
        {
            return StringRef();
        }

        auto name = MLIRHelper::getName(access->name, stringAllocator);
        auto isWellKnown = llvm::is_contained(
            std::initializer_list<StringRef>{SYMBOL_ITERATOR, SYMBOL_ASYNC_ITERATOR, SYMBOL_HAS_INSTANCE, SYMBOL_TO_PRIMITIVE,
                                             SYMBOL_TO_STRING_TAG, SYMBOL_DISPOSE, "asyncDispose", "isConcatSpreadable", "match",
                                             "matchAll", "replace", "search", "species", "split", "unscopables"},
            name);
        return isWellKnown ? name : StringRef();
    }

    mlir::Attribute MLIRGenImpl::TupleFieldName(Node name, const GenContext &genContext)
    {
        auto namePtr = MLIRHelper::getName(name, stringAllocator);
        if (namePtr.empty())
        {
            auto [attrComputed, attrResult] = getNameFromComputedPropertyName(name, genContext);
            if (attrComputed || mlir::failed(attrResult))
            {
                return attrComputed;
            }

            if (name == SyntaxKind::ObjectBindingPattern || name == SyntaxKind::ArrayBindingPattern)
            {
                // e.g. a parameter property combined with a destructuring pattern
                // (`constructor(public {x, y}: T) {}`) - real TS rejects this combination
                // (TS2369) but this compiler doesn't enforce that check earlier, so a
                // BindingPattern (not a ComputedPropertyName, and MLIRHelper::getName correctly
                // returns empty for it since it has no simple name) reaches here. `name.as
                // <Expression>()` below is only valid for actual Expression-kind names - a
                // BindingPattern isn't one, and forcing the cast crashes (confirmed via repro:
                // "dyn_cast on a non-existent value"). Fail cleanly instead.
                emitError(loc(name)) << TSLANG_CODE(20733) << "a binding pattern cannot be used as a field name";
                return mlir::Attribute();
            }

            MLIRCodeLogic mcl(builder, compileOptions);
            auto result = mlirGen(name.as<Expression>(), genContext);
            auto value = V(result);
            auto attr = mcl.ExtractAttr(value);
            if (!attr)
            {
                emitError(loc(name)) << TSLANG_CODE(20734) << "not supported name";
            }

            return attr;
        }

        return MLIRHelper::TupleFieldName(namePtr, builder.getContext());
    }

    std::pair<bool, mlir::LogicalResult> MLIRGenImpl::getTupleFieldInfo(TupleTypeNode tupleType, mlir::SmallVector<mlir_ts::FieldInfo> &types,
                           const GenContext &genContext)
    {
        MLIRCodeLogic mcl(builder, compileOptions);
        auto arrayMode = true;
        for (auto typeItem : tupleType->elements)
        {
            if (typeItem == SyntaxKind::NamedTupleMember)
            {
                auto namedTupleMember = typeItem.as<NamedTupleMember>();

                auto type = !!namedTupleMember->questionToken || !!namedTupleMember->dotDotDotToken
                    ? mlir::Type() : recursiveAliasTupleElement(namedTupleMember->type, false, genContext);
                if (!type)
                {
                    type = getType(namedTupleMember->type, genContext);
                }

                if (!type)
                {
                    return {arrayMode, mlir::failure()};
                }

                // `note?: string`, as `string?` is: optional (#1881: `["a", 1]` of `[name: string, score: number, note?:
                // string]` was "value is not provided for non-optional type")
                if (namedTupleMember->questionToken)
                {
                    type = getOptionalType(type);
                }

                // `...nums: number[]`, the rest element: the array of the values after the others (#2018)
                auto isRest = !!namedTupleMember->dotDotDotToken && isa<mlir_ts::ArrayType>(type);
                types.push_back({TupleFieldName(namedTupleMember->name, genContext), type, false, mlir_ts::AccessLevel::Public, isRest});
                arrayMode = false;
            }
            else if (typeItem == SyntaxKind::LiteralType && typeItem.as<LiteralTypeNode>()->literal == SyntaxKind::NullKeyword)
            {
                // (`[null, string]`: no constant, as `null` alone is not, #2974)
                types.push_back({mlir::Attribute(), getNullType(), false, mlir_ts::AccessLevel::Public});
            }
            else if (typeItem == SyntaxKind::LiteralType)
            {
                auto literalTypeNode = typeItem.as<LiteralTypeNode>();
                auto result = mlirGen(literalTypeNode->literal.as<Expression>(), genContext);
                if (result.failed_or_no_value())
                {
                    return {arrayMode, mlir::failure()};
                }

                auto literalValue = V(result);
                auto constantOp = literalValue.getDefiningOp<mlir_ts::ConstantOp>();
                // a literal type that is not a constant (`[-x]`)
                if (!constantOp)
                {
                    emitError(loc(literalTypeNode)) << TSLANG_CODE(20735) << "a literal type must be a constant";
                    return {arrayMode, mlir::failure()};
                }

                // (an element as any other: `["ok", string]` had named the next one `ok`)
                types.push_back({mlir::Attribute(), constantOp.getType(), false, mlir_ts::AccessLevel::Public});
            }
            else if (typeItem == SyntaxKind::RestType && [&]() {
                         auto spreadType = getType(typeItem.as<RestTypeNode>()->type, genContext);
                         return isa_and_nonnull<mlir_ts::TupleType, mlir_ts::ConstTupleType>(spreadType);
                     }())
            {
                // `[...A, ...A]` of a tuple `A`: its elements, in place (a spread of an array stays a rest element)
                auto spreadType = mth.convertConstTupleTypeToTupleType(getType(typeItem.as<RestTypeNode>()->type, genContext));
                for (auto &field : mlir::cast<mlir_ts::TupleType>(spreadType).getFields())
                {
                    types.push_back({mlir::Attribute(), field.type, false, mlir_ts::AccessLevel::Public, field.isRest});
                }
            }
            else if (typeItem == SyntaxKind::RestType && [&]() {
                         return isa_and_nonnull<mlir_ts::ArrayType>(getType(typeItem.as<RestTypeNode>()->type, genContext));
                     }())
            {
                // `...number[]`, the rest element: the array of the values after the others (#2018)
                types.push_back({mlir::Attribute(), getType(typeItem.as<RestTypeNode>()->type, genContext), false,
                                 mlir_ts::AccessLevel::Public, true});
            }
            else
            {
                auto type = recursiveAliasTupleElement(typeItem.as<TypeNode>(), tupleType->elements.size() == 1, genContext);
                if (!type)
                {
                    type = getType(typeItem, genContext);
                }

                if (!type)
                {
                    return {arrayMode, mlir::failure()};
                }

                types.push_back({mlir::Attribute(), type, false, mlir_ts::AccessLevel::Public});
            }
        }

        return {arrayMode, mlir::success()};
    }

    mlir::LogicalResult MLIRGenImpl::getTupleFieldInfo(TypeLiteralNode typeLiteral, mlir::SmallVector<mlir_ts::FieldInfo> &types,
                           const GenContext &genContext)
    {
        MLIRCodeLogic mcl(builder, compileOptions);
        for (auto typeItem : typeLiteral->members)
        {
            SyntaxKind kind = typeItem;
            if (kind == SyntaxKind::PropertySignature)
            {
                auto propertySignature = typeItem.as<PropertySignature>();

                auto originalType = getType(propertySignature->type, genContext);
                if (!originalType)
                {
                    return mlir::failure();
                }

                auto type = mcl.getEffectiveFunctionTypeForTupleField(originalType);

                assert(type);

                // `v?: T` is `v: T | undefined`: an absent field reads as undefined, not as T's zero
                if (propertySignature->questionToken)
                {
                    type = getUnionType(loc(propertySignature), type, getUndefinedType());
                }

                auto fieldName = TupleFieldName(propertySignature->name, genContext);
                if (propertySignature->questionToken)
                {
                    declareOptionalField(fieldName, type);
                }

                types.push_back({fieldName, type, false, mlir_ts::AccessLevel::Public});
            }
            else if (kind == SyntaxKind::MethodSignature)
            {
                auto methodSignature = typeItem.as<MethodSignature>();

                // `done?(): void`: a function or undefined, as an interface's is - an object without one was refused (#2209)
                if (methodSignature->questionToken && methodSignature->typeParameters.size() == 0)
                {
                    auto functionType = getFunctionType(methodSignature.as<SignatureDeclarationBase>(), genContext);
                    if (!functionType)
                    {
                        return mlir::failure();
                    }

                    auto optionalType = getUnionType(loc(methodSignature), functionType, getUndefinedType());
                    auto fieldName = TupleFieldName(methodSignature->name, genContext);
                    declareOptionalField(fieldName, optionalType);
                    types.push_back({fieldName, optionalType, false, mlir_ts::AccessLevel::Public});
                    continue;
                }

                auto type = getType(typeItem, genContext);
                if (!type)
                {
                    // nothing was said: a variable of such a type failed as a "failed statement"
                    if (methodSignature->typeParameters.size() > 0)
                    {
                        emitError(loc(methodSignature)) << TSLANG_CODE(20736) << "generic method '" << MLIRHelper::getName(methodSignature->name)
                                                        << "' in a type literal is not supported yet: declare it in an interface";
                    }

                    return mlir::failure();
                }

                // a method member is called through the object, so its field type
                // must declare an implicit `this` first param (opaque, same
                // convention as interface method funcTypes): that is what makes
                // property access create a bound reference (isBoundReference)
                // binding the receiver. A bare this-less FunctionType here made
                // the annotation cast drop `this` ("losing this reference") and
                // later calls pass a garbage receiver.
                if (auto funcType = dyn_cast<mlir_ts::FunctionType>(type))
                {
                    if (funcType.getNumInputs() == 0 ||
                        !mth.isThisParamType(funcType.getInput(0)))
                    {
                        SmallVector<mlir::Type> inputs;
                        inputs.push_back(mlir_ts::OpaqueType::get(builder.getContext()));
                        inputs.append(funcType.getInputs().begin(), funcType.getInputs().end());
                        type = mlir_ts::FunctionType::get(builder.getContext(), inputs, funcType.getResults(),
                                                          funcType.isVarArg());
                    }
                }

                types.push_back({TupleFieldName(methodSignature->name, genContext), type, false, mlir_ts::AccessLevel::Public});
            }
            else if (kind == SyntaxKind::ConstructSignature)
            {
                auto type = getType(typeItem, genContext);
                if (!type)
                {
                    // nothing was said: a variable of such a type failed as a "failed statement"
                    if (typeItem.as<SignatureDeclarationBase>()->typeParameters.size() > 0)
                    {
                        emitError(loc(typeItem)) << TSLANG_CODE(20737) << "a generic construct signature in a type literal is not supported yet: "
                                                 << "declare it in an interface";
                    }

                    return mlir::failure();
                }

                types.push_back({MLIRHelper::TupleFieldName(NEW_CTOR_METHOD_NAME, builder.getContext()), type, false, mlir_ts::AccessLevel::Public});
            }            
            else if (kind == SyntaxKind::IndexSignature)
            {
                auto type = getType(typeItem, genContext);
                if (!type)
                {
                    return mlir::failure();
                }

                types.push_back({MLIRHelper::TupleFieldName(INDEX_ACCESS_GET_FIELD_NAME, builder.getContext()), mth.getIndexGetFunctionType(type), false, mlir_ts::AccessLevel::Public});
                types.push_back({MLIRHelper::TupleFieldName(INDEX_ACCESS_SET_FIELD_NAME, builder.getContext()), mth.getIndexSetFunctionType(type), false, mlir_ts::AccessLevel::Public});
            }
            else if (kind == SyntaxKind::CallSignature)
            {
                auto type = getType(typeItem, genContext);
                if (!type)
                {
                    // nothing was said: a variable of such a type failed as a "failed statement"
                    if (typeItem.as<SignatureDeclarationBase>()->typeParameters.size() > 0)
                    {
                        emitError(loc(typeItem)) << TSLANG_CODE(20738) << "a generic call signature in a type literal is not supported yet: "
                                                 << "declare it in an interface";
                    }

                    return mlir::failure();
                }

                types.push_back({MLIRHelper::TupleFieldName(CALL_FIELD_NAME, builder.getContext()), type, false, mlir_ts::AccessLevel::Public});
            }
            else if (kind == SyntaxKind::GetAccessor || kind == SyntaxKind::SetAccessor)
            {
                // A type literal is a tuple of fields: `get foo(): T` / `set foo(v: T)` declare the field
                // `foo`, of the get accessor's type (what reading it gives), or of the set accessor's
                // parameter type when there is no get accessor. A write is checked as a write to the field.
                auto accessor = typeItem.as<SignatureDeclarationBase>();
                auto nameAttr = TupleFieldName(accessor->name, genContext);
                mlir::Type type;
                if (kind == SyntaxKind::GetAccessor)
                {
                    if (!accessor->type)
                    {
                        emitError(loc(typeItem)) << TSLANG_CODE(20739) << "a get accessor in a type literal needs a return type";
                        return mlir::failure();
                    }

                    type = getType(accessor->type, genContext);
                }
                else
                {
                    auto parameters = accessor->parameters;
                    if (parameters.size() != 1 || !parameters.front()->type)
                    {
                        emitError(loc(typeItem)) << TSLANG_CODE(20740) << "a set accessor in a type literal needs one parameter with a type";
                        return mlir::failure();
                    }

                    type = getType(parameters.front()->type, genContext);
                }

                if (!type)
                {
                    return mlir::failure();
                }

                auto existing = llvm::find_if(types, [&](auto &field) { return field.id == nameAttr; });
                if (existing != types.end())
                {
                    // the pair of a get and a set accessor: the get accessor's type stays
                    if (kind == SyntaxKind::GetAccessor)
                    {
                        existing->type = type;
                    }

                    continue;
                }

                types.push_back({nameAttr, type, false, mlir_ts::AccessLevel::Public});
            }
            else
            {
                emitError(loc(typeItem)) << TSLANG_CODE(20741) << "this kind of member is not supported in a type literal";
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    mlir::Type MLIRGenImpl::getConstTupleType(TupleTypeNode tupleType, const GenContext &genContext)
    {
        mlir::SmallVector<mlir_ts::FieldInfo> types;
        auto [arrayMode, result] = getTupleFieldInfo(tupleType, types, genContext);
        if (mlir::failed(result))
        {
            return mlir::Type();
        }

        if (!arrayMode)
        {
            namedTupleTypes.insert(getTupleType(types));
        }

        return getConstTupleType(types);
    }

    mlir_ts::ConstTupleType MLIRGenImpl::getConstTupleType(mlir::SmallVector<mlir_ts::FieldInfo> &fieldInfos)
    {
        return mlir_ts::ConstTupleType::get(builder.getContext(), fieldInfos);
    }

    mlir::Type MLIRGenImpl::getTupleType(TupleTypeNode tupleType, const GenContext &genContext)
    {
        mlir::SmallVector<mlir_ts::FieldInfo> types;
        auto [arrayMode, result] = getTupleFieldInfo(tupleType, types, genContext);
        if (mlir::failed(result))
        {
            return mlir::Type();
        }

        if (arrayMode && types.size() == 1)
        {
            return getArrayType(types.front().type);
        }

        auto type = getTupleType(types);
        if (!arrayMode)
        {
            namedTupleTypes.insert(type);
        }

        return type;
    }

    mlir::Type MLIRGenImpl::getTupleType(TypeLiteralNode typeLiteral, const GenContext &genContext)
    {
        if (typeLiteral->members.size() == 1 && typeLiteral->members.front() == SyntaxKind::IndexSignature)
        {
            auto indexSignature = ts::Node(typeLiteral->members.front()).as<IndexSignatureDeclaration>();
            auto keyed = indexSignature->parameters.size() == 1 && indexSignature->type && indexSignature->parameters.front()->type
                && (indexSignature->parameters.front()->type == SyntaxKind::StringKeyword
                    || indexSignature->parameters.front()->type == SyntaxKind::NumberKeyword);
            if (auto dictionaryType = keyed ? recursiveAliasDictionary(indexSignature->type, genContext) : mlir::Type())
            {
                return dictionaryType;
            }
        }

        // `{ n: number; [k: string]: T }`: a dictionary of T too, `n` one of its keys, whose type TypeScript makes sure is a T
        // (#2280: it was the get/set record, which no literal can be given for)
        if (typeLiteral->members.size() > 1)
        {
            IndexSignatureDeclaration indexSignature;
            auto onlyFields = true;
            for (auto member : typeLiteral->members)
            {
                if (member == SyntaxKind::IndexSignature && !indexSignature)
                {
                    indexSignature = ts::Node(member).as<IndexSignatureDeclaration>();
                }
                else
                {
                    onlyFields = onlyFields && member == SyntaxKind::PropertySignature;
                }
            }

            if (indexSignature && onlyFields && indexSignature->type && indexSignature->parameters.size() == 1
                && indexSignature->parameters.front()->type && indexSignature->parameters.front()->type == SyntaxKind::StringKeyword)
            {
                auto valueType = getType(indexSignature->type, genContext);
                // (`{ id: number; [k: string]: unknown }`: `x.id` is a number, read from an `any` at run time, #2359)
                if (valueType && isa<mlir_ts::UnknownType>(valueType))
                {
                    valueType = getAnyType();
                }

                if (auto dictionaryType = valueType ? getObjectDictionaryType(loc(typeLiteral), valueType, genContext) : mlir::Type())
                {
                    return dictionaryType;
                }
            }
        }

        mlir::SmallVector<mlir_ts::FieldInfo> types;
        auto result = getTupleFieldInfo(typeLiteral, types, genContext);
        if (mlir::failed(result))
        {
            return mlir::Type();
        }

        // `{ [key: string]: T }`, a string index signature and nothing else: a dictionary of T, its entries
        // known at run time (ObjectDictionary in the default library). Without the library, the old
        // get/set record.
        if (typeLiteral->members.size() == 1 && typeLiteral->members.front() == SyntaxKind::IndexSignature &&
            types.size() == 2)
        {
            // the get function, (this, key) => value; `{ []; }` and `{ [k: any]; }` have no key or no value type
            auto getType = dyn_cast_or_null<mlir_ts::FunctionType>(types.front().type);
            auto keyType = getType && getType.getNumInputs() == 2 ? getType.getInput(1) : mlir::Type();
            auto valueType = getType && getType.getNumResults() == 1 ? getType.getResult(0) : mlir::Type();
            // `{ [key: number]: T }` too: a number key is its text, as in JavaScript (#1551)
            if (keyType && isa<mlir_ts::StringType, mlir_ts::NumberType>(keyType) && valueType)
            {
                if (auto dictionaryType = getObjectDictionaryType(loc(typeLiteral), valueType, genContext))
                {
                    return dictionaryType;
                }
            }
        }

        // `{ (n: number): string }`, one call signature and nothing else, is the function type
        // `(n: number) => string`, as in TypeScript: a value of it is called as that function
        if (types.size() == 1 && types.front().id == MLIRHelper::TupleFieldName(CALL_FIELD_NAME, builder.getContext()))
        {
            return types.front().type;
        }

        // TODO: remove the following hack
        // TODO: this is hack, add type IndexSignatureFunctionType to see if it is index declaration
        if (types.size() == 1)
        {
            auto indexAccessName = MLIRHelper::TupleFieldName(INDEX_ACCESS_FIELD_NAME, builder.getContext());
            if (types.front().id == indexAccessName)
            {
                auto [arg, res] = mth.getIndexSignatureArgumentAndResultTypes(types.front().type);
                if (auto elementTypeOfIndexSignature = arg)
                {
                    auto arrayType = getArrayType(elementTypeOfIndexSignature);
                    LLVM_DEBUG(llvm::dbgs() << "\n!! this is array type: " << arrayType << "\n";);
                    return arrayType;
                }
            }
        }

        // == TODO: remove the following hack
        // TODO: this is hack, add type IndexSignatureFunctionType to see if it is index declaration
        if (types.size() == 2)
        {
            mlir::Type indexSignatureType;
            auto lengthName = MLIRHelper::TupleFieldName(LENGTH_FIELD_NAME, builder.getContext());
            auto indexAccessName = MLIRHelper::TupleFieldName(INDEX_ACCESS_FIELD_NAME, builder.getContext());
            if (types.front().id == lengthName && types.back().id == indexAccessName)
            {
                indexSignatureType = types.back().type;
            }
            
            if (types.back().id == lengthName && types.front().id == indexAccessName)
            {
                indexSignatureType = types.front().type;
            }

            if (indexSignatureType)
            {
                // TODO: this is hack, add type IndexSignatureFunctionType to see if it is index declaration
                auto [arg, res] = mth.getIndexSignatureArgumentAndResultTypes(indexSignatureType);
                if (auto elementTypeOfIndexSignature = arg)
                {
                    auto arrayType = getArrayType(elementTypeOfIndexSignature);
                    LLVM_DEBUG(llvm::dbgs() << "\n!! this is array type: " << arrayType << "\n";);
                    return arrayType;
                }
            }
        }        

        return getTupleType(types);
    }

    mlir::Type MLIRGenImpl::getTupleType(mlir::SmallVector<mlir_ts::FieldInfo> &fieldInfos)
    {
        return mlir_ts::TupleType::get(builder.getContext(), fieldInfos);
    }

    mlir_ts::ObjectType MLIRGenImpl::getObjectType(mlir::Type type)
    {
        return mlir_ts::ObjectType::get(type);
    }

    mlir_ts::OpaqueType MLIRGenImpl::getOpaqueType()
    {
        return mlir_ts::OpaqueType::get(builder.getContext());
    }    

    mlir_ts::BoundFunctionType MLIRGenImpl::getBoundFunctionType(mlir_ts::FunctionType funcType)
    {
        return mlir_ts::BoundFunctionType::get(builder.getContext(), funcType);
    }

    mlir_ts::BoundFunctionType MLIRGenImpl::getBoundFunctionType(ArrayRef<mlir::Type> inputs, ArrayRef<mlir::Type> results,
                                                    bool isVarArg)
    {
        return mlir_ts::BoundFunctionType::get(builder.getContext(), inputs, results, isVarArg);
    }

    mlir_ts::FunctionType MLIRGenImpl::getFunctionType(ArrayRef<mlir::Type> inputs, ArrayRef<mlir::Type> results,
                                          bool isVarArg)
    {
        return mlir_ts::FunctionType::get(builder.getContext(), inputs, results, isVarArg);
    }

    // `CVarArgs<(format: string) => s32>`: the type of a C variadic function, as
    // `@varargs declare function printf(format: string): s32` has it - how a declaration names
    // one (__decls prints it so, see MLIRPrinter). It is a plain function (one pointer, as in C)
    // even where the arrow type alone would be a hybrid one: C code has no `this` to pass, and an
    // importer must store it the way its library does. Not a function type: no type.
    mlir::Type MLIRGenImpl::getCVarArgsType(mlir::Type type)
    {
        if (auto funcType = dyn_cast<mlir_ts::FunctionType>(type))
        {
            return mlir_ts::FunctionType::get(builder.getContext(), funcType.getInputs(), funcType.getResults(),
                                              funcType.isVarArg(), /*isCVarArg=*/true);
        }

        if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(type))
        {
            return mlir_ts::FunctionType::get(builder.getContext(), hybridFuncType.getInputs(),
                                              hybridFuncType.getResults(), hybridFuncType.isVarArg(),
                                              /*isCVarArg=*/true);
        }

        return mlir::Type();
    }

    mlir_ts::ExtensionFunctionType MLIRGenImpl::getExtensionFunctionType(mlir_ts::FunctionType funcType)
    {
        return mlir_ts::ExtensionFunctionType::get(builder.getContext(), funcType);
    }

    mlir::Type MLIRGenImpl::getSignature(SignatureDeclarationBase signature, const GenContext &genContext,
                                         bool eraseTypeParameters)
    {
        GenContext genericTypeGenContext(genContext);
        llvm::SmallVector<TypeParameterDOM::TypePtr> typeParameters;

        // preparing generic context to resolve types
        if (signature->typeParameters.size())
        {
            if (mlir::failed(
                    processTypeParameters(signature->typeParameters, typeParameters, genericTypeGenContext)))
            {
                return mlir::Type();
            }

            // A value of a generic function type (`declare const p: <T>(fn: () => T) => T`, `let b: { <T>(x: T): T }`)
            // holds one function: its type parameters are erased, each its constraint, else `any` (as an erased
            // instantiation's are). Kept generic, the variable was refused with nothing said ("failed statement").
            if (eraseTypeParameters && signature->typeArguments.size() == 0)
            {
                for (auto &typeParam : typeParameters)
                {
                    mlir::Type erasedType;
                    if (typeParam->hasConstraint())
                    {
                        auto savedErrorMessagesCount = genericTypeGenContext.postponedMessages ? genericTypeGenContext.postponedMessages->size() : 0;
                        erasedType = getType(typeParam->getConstraint(), genericTypeGenContext);
                        if (genericTypeGenContext.postponedMessages)
                        {
                            rollbackPostponedErrorMessages(genericTypeGenContext.postponedMessages, savedErrorMessagesCount);
                        }

                        if (erasedType && mth.isGenericType(erasedType))
                        {
                            erasedType = mlir::Type();
                        }
                    }

                    genericTypeGenContext.typeParamsWithArgs[typeParam->getName()] =
                        std::make_pair(typeParam, erasedType ? erasedType : mlir::Type(getAnyType()));
                }
            }
            else
            {
                auto [result, hasAnyNamedGenericType] =
                    zipTypeParametersWithArguments(loc(signature), typeParameters, signature->typeArguments,
                                                   genericTypeGenContext.typeParamsWithArgs, genericTypeGenContext);

                if (mlir::failed(result))
                {
                    return mlir::Type();
                }
            }
        }

        // `(args: Val[], env: Map<string, Val>) => Val` in `type Val = ...`: what is made of an alias that is not known yet is no
        // type of its own, but an `any` too (a `Map<string, any>` is not the Map given, #3012)
        auto typeInAlias = [&](TypeNode typeNode, const GenContext &typesGenContext) -> mlir::Type {
            auto around = aliasNamedInFunction;
            aliasNamedInFunction = NO_ALIAS_NAMED;
            auto type = getType(typeNode, typesGenContext);
            auto keepsIt = !typeNode || typeNode == SyntaxKind::FunctionType || typeNode == SyntaxKind::ArrayType || typeNode == SyntaxKind::TypeLiteral
                           || typeNode == SyntaxKind::ParenthesizedType;
            type = type && aliasNamedInFunction != NO_ALIAS_NAMED && !keepsIt ? mlir::Type(getAnyType()) : type;
            aliasNamedInFunction = std::min(aliasNamedInFunction, around);
            return type;
        };
        auto buildFunctionType = [&](const GenContext &typesGenContext) -> mlir::Type {
            auto resultType = typeInAlias(signature->type, typesGenContext);
            if (!resultType && !genContext.allowPartialResolve)
            {
                return mlir::Type();
            }

            SmallVector<mlir::Type> argTypes;
            auto isVarArg = false;
            for (auto paramItem : signature->parameters)
            {
                restTypeAsArray(paramItem);
                auto type = typeInAlias(paramItem->type, typesGenContext);
                if (!type)
                {
                    return mlir::Type();
                }

                // (`next: (value?: TNext) => ...` of a TNext that is void: given nothing, as a function's own is, #3007)
                if (isa<mlir_ts::VoidType>(type) && paramItem->type != SyntaxKind::VoidKeyword)
                {
                    type = getUndefinedType();
                }

                if (paramItem->questionToken)
                {
                    type = getOptionalType(type);
                }

                argTypes.push_back(type);

                isVarArg |= !!paramItem->dotDotDotToken;
            }

            return mlir_ts::FunctionType::get(builder.getContext(), argTypes, resultType, isVarArg);
        };

        auto funcType = buildFunctionType(genericTypeGenContext);

        // erased only where that leaves no generic: one of an enclosing generic (`<const Id>(id: Id): <Self>() =>
        // TagClass<Self, Id>`) is still unresolved here, and instantiating with it crashed
        if (funcType && eraseTypeParameters && signature->typeParameters.size() && mth.isGenericType(funcType))
        {
            if (signature->typeArguments.size() == 0)
            {
                // its own type parameters stay named generics until the enclosing generic is instantiated (erasing
                // then leaves no generic); zipped with no type arguments, one with no default or constraint failed
                // with nothing said (`function f<Out>(): <R>(cb: (d: Out) => R) => R`)
                for (auto &typeParam : typeParameters)
                {
                    genericTypeGenContext.typeParamsWithArgs[typeParam->getName()] =
                        std::make_pair(typeParam, getNamedGenericType(typeParam->getName()));
                }

                return buildFunctionType(genericTypeGenContext);
            }

            return getSignature(signature, genContext, false);
        }

        return funcType;
    }

    mlir::Type MLIRGenImpl::getFunctionType(SignatureDeclarationBase signature, const GenContext &genContext)
    {
        // (an alias around it may name itself in it, expandTypeAlias)
        auto aliasesAround = typeAliasesAroundFunction;
        typeAliasesAroundFunction = typeAliasStack.size();
        auto restoreAround = llvm::make_scope_exit([&]() { typeAliasesAroundFunction = aliasesAround; });

        auto signatureType = getSignature(signature, genContext, true);
        if (!signatureType)
        {
            return mlir::Type();
        }

        auto funcType = mlir_ts::HybridFunctionType::get(builder.getContext(), mlir::cast<mlir_ts::FunctionType>(signatureType));
        return funcType;
    }

    mlir::Type MLIRGenImpl::getConstructorType(SignatureDeclarationBase signature, const GenContext &genContext)
    {
        auto signatureType = getSignature(signature, genContext, true);
        if (!signatureType)
        {
            return mlir::Type();
        }

        // `new (...) => A` with `A` a class is a class that makes an `A`: the class value `typeof A` is - a class
        // given to it, `A` or a subclass, is the class read at run time, and `new c()` makes one of that class (its
        // constructor as `A`'s takes the arguments). A constructor type of anything else (an interface) stays
        // one, which no value is given to yet.
        auto constructSignature = mlir::cast<mlir_ts::FunctionType>(signatureType);
        if (constructSignature.getNumResults() == 1)
        {
            if (auto classType = dyn_cast_or_null<mlir_ts::ClassType>(constructSignature.getResult(0));
                classType && !mth.isGenericType(classType))
            {
                // (`new (n: number) => Shape` of an abstract class: a function that makes one, as of an interface - the class
                // given takes the arguments the type names, not those of `Shape`'s constructor, #2208)
                auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                if (!classInfo || !classInfo->isAbstract || hasModifier(signature, SyntaxKind::AbstractKeyword))
                {
                    return mlir_ts::ClassValueType::get(classType);
                }
            }
        }

        auto funcType = mlir_ts::ConstructFunctionType::get(
            builder.getContext(), 
            mlir::cast<mlir_ts::FunctionType>(signatureType), 
            hasModifier(signature, SyntaxKind::AbstractKeyword));
        return funcType;
    }

    mlir::Type MLIRGenImpl::getCallSignature(CallSignatureDeclaration signature, const GenContext &genContext)
    {
        auto signatureType = getSignature(signature, genContext, true);
        if (!signatureType)
        {
            return mlir::Type();
        }

        auto funcType = mlir_ts::HybridFunctionType::get(builder.getContext(), mlir::cast<mlir_ts::FunctionType>(signatureType));
        return funcType;
    }

    mlir::Type MLIRGenImpl::getConstructSignature(ConstructSignatureDeclaration constructSignature,
                                                const GenContext &genContext)
    {
        return getSignature(constructSignature, genContext);
    }

    mlir::Type MLIRGenImpl::getMethodSignature(MethodSignature methodSignature, const GenContext &genContext)
    {
        return getSignature(methodSignature, genContext);
    }

    mlir::Type MLIRGenImpl::getIndexSignature(IndexSignatureDeclaration indexSignature, const GenContext &genContext)
    {
        return getSignature(indexSignature, genContext);
    }

    mlir::Type MLIRGenImpl::getUnionType(UnionTypeNode unionTypeNode, const GenContext &genContext)
    {
        MLIRTypeHelper::UnionTypeProcessContext unionContext = {};
        SmallVector<mlir::Type> itemTypes;
        for (auto typeItem : unionTypeNode->types)
        {
            auto type = getType(typeItem, genContext);
            if (!type)
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! wrong type: " << loc(typeItem) << "\n";);

                //llvm_unreachable("wrong type");
                return mlir::Type();
            }

            itemTypes.push_back(type);
        }

        // `void | (() => void)`: what a function that returns nothing gives is undefined. A member of the union of its own,
        // it had no value to hold, and garbage was read as one (#2346)
        if (llvm::any_of(itemTypes, [](mlir::Type type) { return !isa<mlir_ts::VoidType>(type); }))
        {
            for (auto &itemType : itemTypes)
            {
                if (isa<mlir_ts::VoidType>(itemType))
                {
                    itemType = getUndefinedType();
                }
            }
        }

        for (auto itemType : itemTypes)
        {
            mth.processUnionTypeItem(itemType, unionContext);
        }

        // default wide types
        if (unionContext.isAny)
        {
            return getAnyType();
        }

        // `(() => void) | (() => number)`: functions a value may be, as one type it can be called as (each would be
        // tagged "function" in a union, which no call can tell apart): see getMergedFunctionType. Beside `null`,
        // `undefined` or any other type the functions are merged, and the union is the merged one or those (`if (f) f()`).
        SmallVector<mlir::Type> functionTypes;
        SmallVector<mlir::Type> otherTypes;
        for (auto itemType : itemTypes)
        {
            (mth.isAnyFunctionType(itemType) ? functionTypes : otherTypes).push_back(itemType);
        }

        if (auto mergedFunctionType = getMergedFunctionType(functionTypes))
        {
            if (otherTypes.empty())
            {
                return mergedFunctionType;
            }

            MLIRTypeHelper::UnionTypeProcessContext mergedContext = {};
            mth.processUnionTypeItem(mergedFunctionType, mergedContext);
            for (auto otherType : otherTypes)
            {
                mth.processUnionTypeItem(otherType, mergedContext);
            }

            return mth.getUnionTypeMergeTypes(loc(unionTypeNode), mergedContext, false, false);
        }

        return rememberKeysAsWritten(mth.getUnionTypeMergeTypes(loc(unionTypeNode), unionContext, false, false), itemTypes);
    }

    mlir::Type MLIRGenImpl::getUnionType(mlir::Location location, mlir::Type type1, mlir::Type type2)
    {
        if (mth.isNoneType(type1) || mth.isNoneType(type2))
        {
            return mlir::Type();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! join: " << type1 << " | " << type2;);

        auto resType = mth.getUnionType(location, type1, type2, false);

        LLVM_DEBUG(llvm::dbgs() << " = " << resType << "\n";);

        return resType;
    }

    mlir::Type MLIRGenImpl::getUnionType(mlir::SmallVector<mlir::Type> &types)
    {
        // (`never | T` is T: `({ a: never; b: number })["a" | "b"]`)
        auto isNever = [](mlir::Type type) { return isa_and_nonnull<mlir_ts::NeverType>(type); };
        if (llvm::any_of(types, isNever) && !llvm::all_of(types, isNever))
        {
            SmallVector<mlir::Type> others;
            llvm::copy_if(types, std::back_inserter(others), [&](mlir::Type type) { return !isNever(type); });
            return getUnionType(others);
        }

        return mth.getUnionType(types);
    }

    mlir::LogicalResult MLIRGenImpl::processIntersectionType(InterfaceInfo::TypePtr newInterfaceInfo, mlir::Type type, bool conditional)
    {
        if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(type))
        {
            auto srcInterfaceInfo = getInterfaceInfoByFullName(ifaceType.getName().getValue());
            // an interface still being declared has no info yet
            if (!srcInterfaceInfo)
            {
                return mlir::failure();
            }

            newInterfaceInfo->extends.push_back({-1, srcInterfaceInfo});
        }
        else if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            return classInfo ? addClassMembers(newInterfaceInfo, classInfo) : mlir::failure();
        }
        else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            mergeInterfaces(newInterfaceInfo, tupleType, conditional);
        }
        else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            mergeInterfaces(newInterfaceInfo, mlir::cast<mlir_ts::TupleType>(mth.removeConstType(constTupleType)), conditional);
        }
        else if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            // boxed object literal (docs/object-literal-boxing-design.md): a generic type
            // parameter bound to a method-bearing literal (e.g. `M` in `D & M`) now resolves
            // to ObjectType rather than a tuple directly -- look through its storage type,
            // same as MLIRTypeHelper::getFields does for property access.
            return processIntersectionType(newInterfaceInfo, objectType.getStorageType(), conditional);
        }
        else if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            for (auto type : unionType.getTypes())
            {
                if (mlir::failed(processIntersectionType(newInterfaceInfo, type, true)))
                {
                    return mlir::failure();
                }
            }            
        }              
        else
        {
            return mlir::failure();
        }      

        return mlir::success();
    }

    // A member several types of an intersection have is one member, of the intersection of its types (`{ a: "a" } & { a: never }`
    // has an `a` of `never`). Kept once for each type, the first of them was found (#1582).
    void MLIRGenImpl::addIntersectionField(SmallVector<::mlir::typescript::FieldInfo> &fields, ::mlir::typescript::FieldInfo field)
    {
        // (an element of a tuple has no name)
        auto existing = field.id ? llvm::find_if(fields, [&](const auto &other) { return other.id == field.id; }) : fields.end();
        if (existing == fields.end())
        {
            fields.push_back(field);
            return;
        }

        existing->type = intersectFieldTypes(existing->type, field.type);
        existing->isConditional = existing->isConditional && field.isConditional;
    }

    static bool isPrimitiveOrUnionOfThem(mlir::Type type)
    {
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            return llvm::all_of(unionType.getTypes(), isPrimitiveOrUnionOfThem);
        }

        return isa<mlir_ts::LiteralType, mlir_ts::StringType, mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::BigIntType,
                   mlir_ts::NullType, mlir_ts::UndefinedType, mlir::IntegerType, mlir::FloatType>(type);
    }

    mlir::Type MLIRGenImpl::intersectFieldTypes(mlir::Type left, mlir::Type right)
    {
        if (left == right)
        {
            return left;
        }

        // optional where both are
        auto leftOptional = dyn_cast<mlir_ts::OptionalType>(left);
        auto rightOptional = dyn_cast<mlir_ts::OptionalType>(right);
        if (leftOptional || rightOptional)
        {
            auto type = intersectFieldTypes(leftOptional ? leftOptional.getElementType() : left,
                                            rightOptional ? rightOptional.getElementType() : right);
            return leftOptional && rightOptional ? getOptionalType(type) : type;
        }

        if (isa<mlir_ts::NeverType>(left) || isa<mlir_ts::NeverType>(right))
        {
            return getNeverType();
        }

        if (isa<mlir_ts::AnyType>(left) || isa<mlir_ts::UnknownType>(right))
        {
            return left;
        }

        if (isa<mlir_ts::AnyType>(right) || isa<mlir_ts::UnknownType>(left))
        {
            return right;
        }

        auto storage = [](mlir::Type type) {
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
            {
                type = objectType.getStorageType();
            }

            auto tupleType = dyn_cast<mlir_ts::TupleType>(type);
            return tupleType && llvm::all_of(tupleType.getFields(), [](const auto &field) { return !!field.id; })
                       ? tupleType
                       : mlir_ts::TupleType();
        };
        // (`{}` is any value: `{ c: {} } & { c: () => void }` has a function)
        auto isEmptyObject = [&](mlir::Type type) {
            auto tupleType = storage(type);
            return tupleType && tupleType.size() == 0;
        };
        if (isEmptyObject(left) || isEmptyObject(right))
        {
            return isEmptyObject(left) ? right : left;
        }

        if (auto leftTuple = storage(left), rightTuple = storage(right); leftTuple && rightTuple)
        {
            SmallVector<::mlir::typescript::FieldInfo> fields(leftTuple.getFields());
            for (auto &field : rightTuple.getFields())
            {
                addIntersectionField(fields, field);
            }

            auto tupleType = getTupleType(fields);
            return isa<mlir_ts::ObjectType>(left) || isa<mlir_ts::ObjectType>(right) ? mlir::Type(getObjectType(tupleType))
                                                                                    : mlir::Type(tupleType);
        }

        // what no one type here stands for (two functions, two classes): the first, as before
        auto type = AndType(left, right);
        auto isUnresolved = [](mlir::Type type) { return isa<mlir_ts::IntersectionType>(type); };
        auto unionType = dyn_cast<mlir_ts::UnionType>(type);
        if (isUnresolved(type) || (unionType && llvm::any_of(unionType.getTypes(), isUnresolved)))
        {
            return left;
        }

        // (nothing is both of two primitives; of a function or an object that is not known here)
        return isa<mlir_ts::NeverType>(type) && !(isPrimitiveOrUnionOfThem(left) && isPrimitiveOrUnionOfThem(right)) ? left : type;
    }

    bool MLIRGenImpl::haveFieldOfTwoTypes(ArrayRef<mlir::Type> types)
    {
        llvm::SmallDenseMap<mlir::Attribute, mlir::Type> fieldTypes;
        for (auto type : types)
        {
            SmallVector<mlir_ts::FieldInfo> fields;
            if (mlir::failed(mth.getFields(type, fields, true)))
            {
                continue;
            }

            for (auto &field : fields)
            {
                if (!field.id || mth.isAnyFunctionType(mth.stripOptionalType(field.type)))
                {
                    continue;
                }

                auto [found, inserted] = fieldTypes.try_emplace(field.id, field.type);
                if (!inserted && found->second != field.type)
                {
                    return true;
                }
            }
        }

        return false;
    }

    // the members of an interface, and of those it extends, as another one's own
    // `Base & Scalable<Base>`: what the class gives to all - its fields, its accessors as fields, its methods, those of its base
    // classes too (#3082)
    mlir::LogicalResult MLIRGenImpl::addClassMembers(InterfaceInfo::TypePtr dest, ClassInfo::TypePtr src)
    {
        auto isOwn = [&](StringRef name) { return dest->findMethod(name) || dest->findField(MLIRHelper::TupleFieldName(name, builder.getContext())); };
        auto isCompilers = [](StringRef name) { return name.starts_with(".") || name == CONSTRUCTOR_NAME; };
        for (auto &method : src->methods)
        {
            StringRef name = method.name;
            if (method.isStatic || method.accessLevel != mlir_ts::AccessLevel::Public || isCompilers(name) || name.ends_with("..adapt") || isOwn(name)
                || llvm::any_of(src->accessors, [&](auto &accessor) { return accessor.get.name == method.funcName || accessor.set.name == method.funcName; }))
            {
                continue;
            }

            if (!method.funcType || method.funcType.getNumInputs() == 0)
            {
                return mlir::failure();
            }

            SmallVector<mlir::Type> inputs(method.funcType.getInputs());
            inputs.front() = getOpaqueType();
            auto funcType = getFunctionType(inputs, method.funcType.getResults(), method.funcType.isVarArg());
            dest->methods.push_back({name.str(), funcType, false, dest->getNextVTableMemberIndex(), -1, {}});
        }

        for (auto &accessor : src->accessors)
        {
            auto getType = accessor.get.funcType;
            if (accessor.isStatic || accessor.getAccessLevel != mlir_ts::AccessLevel::Public || !getType || getType.getNumResults() == 0
                || isOwn(accessor.name))
            {
                continue;
            }

            dest->fields.push_back({MLIRHelper::TupleFieldName(accessor.name, builder.getContext()), getType.getResult(0), false, 0,
                                    dest->getNextVTableMemberIndex()});
        }

        for (auto &field : mlir::cast<mlir_ts::ClassStorageType>(src->classType.getStorageType()).getFields())
        {
            auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
            if (!name || isCompilers(name.getValue()) || field.accessLevel != mlir_ts::AccessLevel::Public || isOwn(name.getValue())
                || llvm::any_of(src->baseClasses, [&](auto &base) { return base->fullName == name.getValue(); }))
            {
                continue;
            }

            dest->fields.push_back({field.id, field.type, field.isConditional, 0, dest->getNextVTableMemberIndex()});
        }

        for (auto &base : src->baseClasses)
        {
            if (mlir::failed(addClassMembers(dest, base)))
            {
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    void MLIRGenImpl::addInterfaceMembers(InterfaceInfo::TypePtr dest, InterfaceInfo::TypePtr src)
    {
        for (auto &extent : src->extends)
        {
            addInterfaceMembers(dest, std::get<1>(extent));
        }

        for (auto &method : src->methods)
        {
            if (!dest->findMethod(method.name))
            {
                dest->methods.push_back(method);
            }
        }

        SmallVector<mlir_ts::FieldInfo> fields;
        for (auto &field : src->fields)
        {
            fields.push_back({field.id, field.type, field.isConditional, mlir_ts::AccessLevel::Public});
        }

        mergeInterfaces(dest, mlir_ts::TupleType::get(builder.getContext(), fields));
    }

    mlir::Type MLIRGenImpl::getIntersectionType(IntersectionTypeNode intersectionTypeNode, const GenContext &genContext)
    {
        mlir_ts::InterfaceType baseInterfaceType;
        mlir_ts::TupleType baseTupleType;
        mlir::SmallVector<mlir::Type> types;
        mlir::SmallVector<mlir::Type> typesForUnion;
        auto allTupleTypesConst = true;
        auto unionTypes = false;
        auto anyWritten = false;
        // an object type (object-literal references) among them: the fields put together are an object type too
        auto objectMember = false;
        for (auto typeItem : intersectionTypeNode->types)
        {
            // an interface of one call signature is that signature's function type (callSignatureOnlyType), but with
            // more members it is the interface they are added to (`F & { foo: number }`, it was `never`, TSLANG 191)
            auto savedKeepCallableInterface = keepCallableInterface;
            keepCallableInterface = typeItem == SyntaxKind::TypeReference;
            noteNotAValuesType(typeItem);
            auto type = getType(typeItem, genContext);
            keepCallableInterface = savedKeepCallableInterface;
            if (!type)
            {
                return mlir::Type();
            }

            // `{ x } & T` made already (`Props<T> & {}`, Props an intersection with its T): its members, so the fields
            // and T are put together again
            if (auto intersectionType = dyn_cast<mlir_ts::IntersectionType>(type);
                intersectionType && llvm::any_of(intersectionType.getTypes(),
                                                 [](mlir::Type member) { return isa<mlir_ts::NamedGenericType>(member); }))
            {
                for (auto member : intersectionType.getTypes())
                {
                    if (auto tupleType = dyn_cast<mlir_ts::TupleType>(member))
                    {
                        allTupleTypesConst = false;
                        if (!baseTupleType)
                        {
                            baseTupleType = tupleType;
                        }
                    }

                    types.push_back(member);
                }

                continue;
            }

            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                allTupleTypesConst = false;
                if (!baseTupleType)
                {
                    baseTupleType = tupleType;
                }
            }

            if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
            {
                if (!baseTupleType)
                {
                    baseTupleType = mlir_ts::TupleType::get(builder.getContext(), constTupleType.getFields());
                }
            }

            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type); objectType && objectTypesAreReferences)
            {
                if (auto storageTuple = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()))
                {
                    objectMember = true;
                    allTupleTypesConst = false;
                    if (!baseTupleType)
                    {
                        baseTupleType = storageTuple;
                    }
                }
            }

            if (auto ifaceType = dyn_cast<mlir_ts::InterfaceType>(type))
            {
                if (!baseInterfaceType)
                {
                    baseInterfaceType = ifaceType;
                }
            }

            types.push_back(type);
            anyWritten |= typeItem == SyntaxKind::AnyKeyword;
        }

        // `X & any` is `any` (`never & any` stays `never`), and `X & unknown` is X, as in TypeScript: it was `never` ("'Never'
        // can't be used as parameter type", TSLANG 205). Only `any` written here: a type parameter standing for `any` while
        // a call's arguments are inferred (`T & ((arg: string) => any)`) leaves the other members to infer from
        if (llvm::none_of(types, [](mlir::Type type) { return isa<mlir_ts::NeverType>(type); }))
        {
            if (anyWritten)
            {
                return getAnyType();
            }

            if (llvm::any_of(types, [](mlir::Type type) { return !isa<mlir_ts::UnknownType>(type); }))
            {
                llvm::erase_if(types, [](mlir::Type type) { return isa<mlir_ts::UnknownType>(type); });
            }
        }

        if (types.size() == 0)
        {
            // this is never type
            return getNeverType();
        }

        if (types.size() == 1)
        {
            return types.front();
        }

        // A branded primitive (`string & { __brand: "UserId" }`, `number & { readonly _unit: "m" }`): a primitive and
        // object types that only tag it, at compile time. Its values are the primitive's, as TypeScript's are; it
        // was `never` ("'Never' can't be used as parameter type", "can't be converted to 'never'").
        auto isPrimitive = [](mlir::Type type) {
            if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
            {
                type = literalType.getElementType();
            }

            // (and a symbol, `type Token<T> = symbol & { __type?: T }`, #2340)
            return isa<mlir_ts::StringType, mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::BigIntType, mlir_ts::SymbolType,
                       mlir::IntegerType, mlir::FloatType>(type);
        };
        auto isBrand = [](mlir::Type type) {
            return isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::InterfaceType, mlir_ts::ObjectType>(type);
        };
        if (llvm::count_if(types, isPrimitive) == 1
            && llvm::all_of(types, [&](mlir::Type type) { return isPrimitive(type) || isBrand(type); }))
        {
            return *llvm::find_if(types, isPrimitive);
        }

        // `{ a: string } & { [s: string]: string }`: a dictionary, its named fields entries of it, when they are of its values'
        // type (or it holds `any`). It was `never`, which takes no object (#1595)
        if (llvm::count_if(types, [&](mlir::Type type) { return !!dictionaryClassInfoOf(type, genContext); }) == 1)
        {
            auto dictionaryType = *llvm::find_if(types, [&](mlir::Type type) { return !!dictionaryClassInfoOf(type, genContext); });
            auto entriesOf = [&](mlir::Type type) {
                if (type == dictionaryType)
                {
                    return true;
                }

                if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
                {
                    type = objectType.getStorageType();
                }

                auto tupleType = dyn_cast_or_null<mlir_ts::TupleType>(type);
                return tupleType && llvm::all_of(tupleType.getFields(), [&](auto &field) {
                    if (!dyn_cast_or_null<mlir::StringAttr>(field.id))
                    {
                        return false;
                    }

                    auto ofField = getObjectDictionaryType(loc(intersectionTypeNode), mth.stripOptionalType(field.type), genContext);
                    return ofField == dictionaryType
                        || getObjectDictionaryType(loc(intersectionTypeNode), getAnyType(), genContext) == dictionaryType;
                });
            };
            if (llvm::all_of(types, entriesOf))
            {
                return dictionaryType;
            }
        }

        // `Base & Sized` of a class that implements Sized: the class. And one still being made has no members to give yet
        if (baseInterfaceType && llvm::any_of(types, llvm::IsaPred<mlir_ts::ClassType>))
        {
            llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;
            auto location = loc(intersectionTypeNode);
            for (auto type : types)
            {
                if (isa<mlir_ts::ClassType>(type)
                    && llvm::all_of(types, [&](mlir::Type other) {
                           return other == type || isTrue(mth.extendsType(location, type, other, typeParamsWithArgs));
                       }))
                {
                    return type;
                }
            }

            for (auto type : types)
            {
                auto classType = dyn_cast<mlir_ts::ClassType>(type);
                auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
                if (classType && (!classInfo || std::max(classInfo->processing, classInfo->processingAtEvaluation) < ProcessingStages::ProcessedBody))
                {
                    // (a predicate only says what a test tells)
                    if (inTypePredicate)
                    {
                        return getIntersectionType(types);
                    }

                    emitError(location) << TSLANG_CODE(20908) << "'" << to_print(type) << "' is still being declared: "
                                        << "it can't be joined with an interface by '&' here";
                    return mlir::Type();
                }
            }
        }

        // find base type
        if (baseInterfaceType)
        {
            auto declareInterface = false;
            auto newInterfaceInfo = newInterfaceType(intersectionTypeNode, declareInterface, genContext);
            if (declareInterface)
            {
                // A field two of them have, of two types (`P & { a: number }`, P's `a` a `string | number`): an interface that
                // extends P reads P's `a` in the object as P lays it out. So it extends none of them: their members are its
                // own, such a field of both types (#1587)
                if (haveFieldOfTwoTypes(types))
                {
                    for (auto type : types)
                    {
                        auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type);
                        if (auto info = interfaceType ? getInterfaceInfoByFullName(interfaceType.getName().getValue()) : nullptr)
                        {
                            addInterfaceMembers(newInterfaceInfo, info);
                        }
                    }

                    llvm::erase_if(types, [](mlir::Type type) { return isa<mlir_ts::InterfaceType>(type); });
                }

                // merge all interfaces;
                for (auto type : types)
                {
                    if (mlir::failed(processIntersectionType(newInterfaceInfo, type)))
                    {
                        emitWarning(loc(intersectionTypeNode)) << TSLANG_CODE(20742) << "Intersection can't be resolved.";
                        return getIntersectionType(types);
                    }
                }
            }

            newInterfaceInfo->recalcOffsets();

            // canonical (extends, then own methods, then own fields) slot numbering for the
            // synthesized interface's OWN members - see InterfaceInfo::assignCanonicalVirtualIndexes
            // (MLIRGenStore.h) and mlirGen(InterfaceDeclaration)'s equivalent call
            // (MLIRGenInterfaces.cpp), which this construction path (intersection types) bypasses
            // entirely, being a separate programmatic InterfaceInfo builder rather than an AST walk.
            newInterfaceInfo->assignCanonicalVirtualIndexes();

            return newInterfaceInfo->interfaceType;
        }

        if (baseTupleType)
        {
            auto anyTypesInBaseTupleType = baseTupleType.getFields().size() > 0;

            SmallVector<::mlir::typescript::FieldInfo> typesForNewTuple;
            mlir::SmallVector<mlir::Type> genericMembers;
            for (auto type : types)
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! processing ... & {...} :" << type << "\n";);

                // umwrap optional
                if (!anyTypesInBaseTupleType)
                {
                    type = mth.stripOptionalType(type);
                }

                if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
                {
                    allTupleTypesConst = false;
                    for (auto field : tupleType.getFields())
                    {
                        addIntersectionField(typesForNewTuple, field);
                    }
                }
                else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
                {
                    for (auto field : constTupleType.getFields())
                    {
                        addIntersectionField(typesForNewTuple, field);
                    }
                }
                else if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
                {
                    // boxed object literal (docs/object-literal-boxing-design.md): a generic
                    // type parameter bound to a method-bearing literal (e.g. M in D & M) now
                    // resolves to ObjectType rather than a tuple directly -- look through its
                    // storage type, same as MLIRTypeHelper::getFields does for property access.
                    allTupleTypesConst = false;
                    SmallVector<mlir_ts::FieldInfo> objectFields;
                    if (mlir::succeeded(mth.getFields(objectType, objectFields)))
                    {
                        for (auto field : objectFields)
                        {
                            addIntersectionField(typesForNewTuple, field);
                        }
                    }
                }
                else if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
                {
                    if (!anyTypesInBaseTupleType)
                    {
                        unionTypes = true;
                        for (auto subType : unionType.getTypes())
                        {
                            if (subType == getNullType() || subType == getUndefinedType())
                            {
                                continue;
                            }

                            typesForUnion.push_back(subType);
                        }
                    }                    
                }
                else if (isa<mlir_ts::NamedGenericType>(type))
                {
                    // `{ x: string } & T` of a generic function not given its T yet: the fields known so far and T,
                    // which a call infers from its argument (inferType). It was `never` ("'Never' can't be used as
                    // parameter type"); given T, the intersection is made again
                    genericMembers.push_back(type);
                    continue;
                }
                else if (isa<mlir_ts::AnyType>(type) && anyTypesInBaseTupleType)
                {
                    // ...and that T given `any` (a generic arrow made with `any` for its type parameters): no field
                    // more. `X & any` written is `any` (above)
                    continue;
                }
                else
                {
                    if (!anyTypesInBaseTupleType)
                    {
                        unionTypes = true;
                        typesForUnion.push_back(type);
                    }
                    else
                    {
                        // no intersection
                        return getNeverType();
                    }
                }
            }

            if (unionTypes)
            {
                auto resUnion = getUnionType(typesForUnion);
                LLVM_DEBUG(llvm::dbgs() << "\n!! &=: " << resUnion << "\n";);
                return resUnion;                
            }

            auto resultType = allTupleTypesConst
                ? (mlir::Type)getConstTupleType(typesForNewTuple)
                : (mlir::Type)getTupleType(typesForNewTuple);
            if (objectMember && !isIteratorResultShape(typesForNewTuple))
            {
                resultType = getObjectType(resultType);
            }

            if (!genericMembers.empty())
            {
                genericMembers.insert(genericMembers.begin(), resultType);
                return mth.getIntersectionType(genericMembers);
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! &=: " << resultType << "\n";);

            return resultType;
        }

        // calculate of intersection between types and literal types
        mlir::Type resType;
        for (auto typeItem : types)
        {
            if (!resType)
            {
                resType = typeItem;
                continue;
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! &: " << resType << " & " << typeItem;);

            resType = AndType(resType, typeItem);

            LLVM_DEBUG(llvm::dbgs() << " = " << resType << "\n";);

            if (isa<mlir_ts::NeverType>(resType))
            {
                return getNeverType();
            }
        }

        if (resType)
        {
            return resType;
        }

        return getNeverType();
    }

    mlir::Type MLIRGenImpl::getIntersectionType(mlir::Type type1, mlir::Type type2)
    {
        if (!type1 || !type2)
        {
            return mlir::Type();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! intersection: " << type1 << " & " << type2;);

        auto resType = mth.getIntersectionType(type1, type2);

        LLVM_DEBUG(llvm::dbgs() << " = " << resType << "\n";);

        return resType;
    }

    mlir::Type MLIRGenImpl::getIntersectionType(mlir::SmallVector<mlir::Type> &types)
    {
        return mth.getIntersectionType(types);
    }

    mlir::Type MLIRGenImpl::AndType(mlir::Type left, mlir::Type right)
    {
        // TODO: 00types_unknown1.ts contains examples of results with & | for types,  T & {} == T & {}, T | {} == T |
        // {}, (they do not change)
        if (left == right)
        {
            return left;
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(right))
        {
            if (literalType.getElementType() == left)
            {
                if (isa<mlir_ts::LiteralType>(left))
                {
                    return getNeverType();
                }

                return literalType;
            }
        }

        // two primitives, or literals of them: a literal and its own type are the literal in either order (`"a" & string`
        // of `keyof T & string`, `1 & number`), and what no value is both of is `never` (`"a" & number`, `"a" & "b"`), as in
        // TypeScript. It was kept as an intersection, which nothing can store (#1523)
        auto primitiveKind = [](mlir::Type type) {
            if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
            {
                type = literalType.getElementType();
            }

            return isa<mlir_ts::StringType>(type)                                         ? 1
                   : isa<mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType>(type) ? 2
                   : isa<mlir_ts::BooleanType>(type)                                    ? 3
                   : isa<mlir_ts::BigIntType>(type)                                     ? 4
                                                                                        : 0;
        };
        if (primitiveKind(left) && primitiveKind(right))
        {
            auto leftIsLiteral = isa<mlir_ts::LiteralType>(left);
            auto rightIsLiteral = isa<mlir_ts::LiteralType>(right);
            if (primitiveKind(left) != primitiveKind(right) || (leftIsLiteral && rightIsLiteral))
            {
                return getNeverType();
            }

            if (leftIsLiteral || rightIsLiteral)
            {
                return leftIsLiteral ? left : right;
            }
        }

        if (auto leftUnionType = dyn_cast<mlir_ts::UnionType>(left))
        {
            return AndUnionType(leftUnionType, right);
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(right))
        {
            llvm::SmallSetVector<mlir::Type, 2> newUniqueTypes;
            for (auto unionTypeItem : unionType.getTypes())
            {
                auto resType = AndType(left, unionTypeItem);
                if (!isa<mlir_ts::NeverType>(resType))
                {
                    newUniqueTypes.insert(resType);
                }
            }

            if (newUniqueTypes.empty())
            {
                return getNeverType();
            }

            SmallVector<mlir::Type> newTypes;
            for (auto uniqType : newUniqueTypes)
            {
                newTypes.push_back(uniqType);
            }

            return getUnionType(newTypes);
        }

        if (isa<mlir_ts::NullType>(left))
        {

            if (mth.isValueType(right))
            {
                return getNeverType();
            }

            return left;
        }

        if (isa<mlir_ts::NullType>(right))
        {

            if (mth.isValueType(left))
            {
                return getNeverType();
            }

            return right;
        }

        if (isa<mlir_ts::NullType>(left))
        {

            if (mth.isValueType(right))
            {
                return getNeverType();
            }

            return left;
        }

        if (isa<mlir_ts::AnyType>(left) || isa<mlir_ts::UnknownType>(left))
        {
            return right;
        }

        if (isa<mlir_ts::AnyType>(right) || isa<mlir_ts::UnknownType>(right))
        {
            return left;
        }

        // TODO: should I add, interface, tuple types here?
        // PS: string & { __b: number } creating type "string & { __b: number }".

        return getIntersectionType(left, right);
    }

    mlir::Type MLIRGenImpl::AndUnionType(mlir_ts::UnionType leftUnion, mlir::Type right)
    {
        llvm::SmallSetVector<mlir::Type, 2> newUniqueTypes;
        for (auto unionTypeItem : leftUnion.getTypes())
        {
            auto resType = AndType(unionTypeItem, right);
            if (!isa<mlir_ts::NeverType>(resType))
            {
                newUniqueTypes.insert(resType);
            }
        }

        if (newUniqueTypes.empty())
        {
            return getNeverType();
        }

        SmallVector<mlir::Type> newTypes;
        for (auto uniqType : newUniqueTypes)
        {
            newTypes.push_back(uniqType);
        }

        return getUnionType(newTypes);
    }

    InterfaceInfo::TypePtr MLIRGenImpl::newInterfaceType(IntersectionTypeNode intersectionTypeNode, bool &declareInterface,
                                            const GenContext &genContext)
    {
        auto newName = MLIRHelper::getAnonymousName(loc_check(intersectionTypeNode), "ifce", "");

        // clone into new interface
        auto interfaceInfo = mlirGenInterfaceInfo(newName, declareInterface, genContext);

        return interfaceInfo;
    }

    mlir::LogicalResult MLIRGenImpl::mergeInterfaces(InterfaceInfo::TypePtr dest, mlir_ts::TupleType src, bool conditional)
    {
        // TODO: use it to merge with TupleType
        for (auto &item : src.getFields())
        {
            // InterfaceFieldInfo is {id, type, isConditional, interfacePosIndex, virtualIndex} - the
            // getNextVTableMemberIndex() value belongs in virtualIndex, not interfacePosIndex (a
            // separate, unrelated field only meaningful for methods - MLIRGenClasses.cpp). This
            // mismatch previously left virtualIndex zero-initialized for every field merged in from
            // an intersection type's own `{ ... }` member (e.g. `F1 & F2 & { c: number }`'s `c`),
            // masked only because getVirtualTable() used to overwrite virtualIndex as a side effect
            // of every cast - see docs/interface-vtable-simplification-design.md §4.
            // an optional member of a @value type is read as the optional value every missing T is
            // (mlirGenInterfaceAddFieldMember)
            // (so may be one of a type literal, `{ z?: number }`, whose type says so: it had to be in a class given)
            auto optionalType = dyn_cast<mlir_ts::OptionalType>(item.type);
            auto itemType = optionalType && !isa<mlir_ts::ValueType>(optionalType.getElementType())
                                ? optionalType.getElementType() : item.type;
            auto isConditional = item.isConditional || conditional || !!optionalType;
            auto type = isConditional && isa<mlir_ts::ValueType>(itemType) ? getOptionalType(itemType) : itemType;

            // one of an interface before it too (`P & { a: number }`, P has an `a`): the member of both (#1587)
            if (auto name = dyn_cast_or_null<mlir::StringAttr>(item.id))
            {
                // (a method stays what it is)
                if (dest->findMethod(name.getValue()))
                {
                    continue;
                }

                if (auto *field = dest->findField(item.id))
                {
                    // an optional member of an interface it extends made required, of its own type (`User & { email: string }`,
                    // User's `email?: string`, as a type predicate narrows to): the interface's member, read as it is laid
                    // out - one of its own, required, refused every User cast to it (#1833)
                    if (field->isConditional && !isConditional && dest->getFieldIndex(item.id) < 0
                        && mth.stripOptionalType(field->type) == mth.stripOptionalType(type))
                    {
                        continue;
                    }

                    type = intersectFieldTypes(field->type, type);
                    isConditional = isConditional && field->isConditional;
                    if (dest->getFieldIndex(item.id) >= 0)
                    {
                        field->type = type;
                        field->isConditional = isConditional;
                        continue;
                    }
                }
            }

            dest->fields.push_back({item.id, type, isConditional, 0, dest->getNextVTableMemberIndex()});
        }

        return mlir::success();
    }

    mlir::Type MLIRGenImpl::getParenthesizedType(ParenthesizedTypeNode parenthesizedTypeNode, const GenContext &genContext)
    {
        return getType(parenthesizedTypeNode->type, genContext);
    }

    mlir::Type MLIRGenImpl::getLiteralType(LiteralTypeNode literalTypeNode)
    {
        GenContext genContext{};
        genContext.dummyRun = true;
        genContext.allowPartialResolve = true;
        auto result = mlirGen(literalTypeNode->literal.as<Expression>(), genContext);
        auto value = V(result);
        auto type = value.getType();

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            return literalType;
        }

        auto constantOp = value.getDefiningOp<mlir_ts::ConstantOp>();
        if (constantOp)
        {
            auto valueAttr = value.getDefiningOp<mlir_ts::ConstantOp>().getValueAttr();
            auto literalType = mlir_ts::LiteralType::get(valueAttr, type);
            return literalType;
        }

        auto nullOp = value.getDefiningOp<mlir_ts::NullOp>();
        if (nullOp)
        {
            return getNullType();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! value of literal: " << value << "\n";);

        emitError(loc(literalTypeNode)) << TSLANG_CODE(20743) << "unsupported literal type";
        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::getOptionalType(OptionalTypeNode optionalTypeNode, const GenContext &genContext)
    {
        return getOptionalType(getType(optionalTypeNode->type, genContext));
    }

    mlir::Type MLIRGenImpl::getOptionalType(mlir::Type type)
    {
        if (!type)
        {
            return mlir::Type();
        }

        if (isa<mlir_ts::OptionalType>(type))
        {
            return type;
        }        

        // `v?: T` of a @value type is the one optional value every missing T is
        if (auto valueType = dyn_cast<mlir_ts::ValueType>(type))
        {
            return mth.getMissingValueType(valueType);
        }

        return mlir_ts::OptionalType::get(type);
    }

    mlir::Type MLIRGenImpl::getRestType(RestTypeNode restTypeNode, const GenContext &genContext)
    {
        auto arrayType = getType(restTypeNode->type, genContext);
        if (!arrayType)
        {
            return mlir::Type();
        }

        // `[...TArgs, TLast]` of a type parameter: generic until it is instantiated
        if (mth.isGenericType(arrayType))
        {
            return arrayType;
        }

        auto restArrayType = dyn_cast<mlir_ts::ArrayType>(arrayType);
        if (!restArrayType)
        {
            emitError(loc(restTypeNode)) << TSLANG_CODE(20744) << "a rest element must be of an array type, not '" << to_print(arrayType) << "'";
            return mlir::Type();
        }

        return getConstArrayType(restArrayType.getElementType(), 0);
    }

    mlir_ts::AnyType MLIRGenImpl::getAnyType()
    {
        return mlir_ts::AnyType::get(builder.getContext());
    }

    mlir_ts::UnknownType MLIRGenImpl::getUnknownType()
    {
        return mlir_ts::UnknownType::get(builder.getContext());
    }

    mlir_ts::NeverType MLIRGenImpl::getNeverType()
    {
        return mlir_ts::NeverType::get(builder.getContext());
    }

    mlir_ts::ConstType MLIRGenImpl::getConstType()
    {
        return mlir_ts::ConstType::get(builder.getContext());
    }    

    mlir_ts::SymbolType MLIRGenImpl::getSymbolType()
    {
        return mlir_ts::SymbolType::get(builder.getContext());
    }

    mlir_ts::UndefinedType MLIRGenImpl::getUndefinedType()
    {
        return mlir_ts::UndefinedType::get(builder.getContext());
    }

    mlir_ts::NullType MLIRGenImpl::getNullType()
    {
        return mlir_ts::NullType::get(builder.getContext());
    }

} // namespace mlirgen
} // namespace typescript
