// Generic type inference and specialization/instantiation methods of MLIRGenImpl (see MLIRGenImpl.h).

#include "MLIRGenImpl.h"

namespace typescript
{
namespace mlirgen
{

    bool MLIRGenImpl::tryInferNamedGeneric(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                              StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        auto namedGenType = dyn_cast<mlir_ts::NamedGenericType>(templateType);
        if (!namedGenType)
        {
            return false;
        }

        // merge if exists

        auto currentType = concreteType;
        auto name = namedGenType.getName().getValue();
        auto existType = results.lookup(name);
        if (existType && (mth.numberLiteralFits(currentType, existType) || literalObjectFits(currentType, existType)))
        {
            // a number literal yields to the type T already has, when it holds its value: in
            // `add<T>(ta: TA<T>, v: T)`, `add(new TA<u16>(...), 2)` is T = u16 with 2 cast to it, where
            // merging the two made T the literal's s32, and TA<u16> no longer passed for TA<s32>
            LLVM_DEBUG(llvm::dbgs() << "\n!! literal " << currentType << " yields to: " << existType << "\n";);
            currentType = existType;
        }
        else if (existType && (mth.numberLiteralFits(existType, currentType) || literalObjectFits(existType, currentType)))
        {
            // ...in either order: `add2<T>(v: T, ta: TA<T>)`
            LLVM_DEBUG(llvm::dbgs() << "\n!! literal " << existType << " yields to: " << currentType << "\n";);
            results[name] = currentType;
        }
        else if (existType && (mth.arrayIntegersWiden(existType, currentType) || mth.arrayIntegersWiden(currentType, existType)))
        {
            // `apply([[1, 2], [3]], (x: number[]) => x.length)`: the literal's integers are numbers, as TypeScript has
            // them. T was `s32[] | number[]`, which the function given did not take (20368, #2090)
            currentType = mth.arrayIntegersWiden(existType, currentType) ? currentType : existType;
            results[name] = currentType;
        }
        else if (existType && (isEmptyObject(existType) || isEmptyObject(currentType))
                 && (dictionaryClassInfoOf(existType, genContext) || dictionaryClassInfoOf(currentType, genContext)))
        {
            // `reduce((o: Record<string, number>, c) => ..., {})`: an empty literal is an empty dictionary (#2210)
            currentType = isEmptyObject(existType) ? currentType : existType;
            results[name] = currentType;
        }
        else if (auto functionType = existType && existType != currentType ? mth.functionTypeOfBoth(existType, currentType) : mlir::Type())
        {
            // T was a union of the two function types, and the array given was read as one of such unions: `indexOf` did not find
            // the function (#2744)
            currentType = functionType;
            results[name] = currentType;
        }
        else if (auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(existType);
                 unionType && existType != currentType && !isa<mlir_ts::UnionType>(currentType)
                 && !inferringCallbackParameters && !inferredFromCallback.contains(name)
                 && llvm::any_of(unionType.getTypes(), [&](mlir::Type member) {
                        return member == currentType || mth.functionTypeOfBoth(member, currentType) == member;
                    }))
        {
            // `hs.indexOf(f)`, `hs.includes(null)` of a `((() => void) | null)[]`: one of them already (-1 for a function that is
            // there, #3081)
            currentType = existType;
        }
        else if (existType && existType != currentType && inferringCallbackParameters && givenFitsCallbackParameter(existType, currentType))
        {
            // `each([1, 2], (v: number | string) => ...)`, `each(dogs, (a: Animal) => ...)`: a callback may take more than it is
            // given, and T is what it is given, as TypeScript has it. T was the union of both: the array of integers was read as
            // one of that union, and the callback did not take it (#2950, #2956)
            currentType = existType;
        }
        else if (existType && existType != currentType && !inferringCallbackParameters && inferredFromCallback.contains(name)
                 && givenFitsCallbackParameter(currentType, existType))
        {
            // ...in either order: `each((a: Animal) => ..., dogs)`
            inferredFromCallback.erase(name);
            results[name] = currentType;
        }
        else if (existType && existType != currentType && !inferringCallbackParameters && isa<mlir_ts::ClassType>(existType)
                 && isa<mlir_ts::ClassType>(currentType)
                 && (givenFitsCallbackParameter(existType, currentType) || givenFitsCallbackParameter(currentType, existType)))
        {
            // `pair(new Dog(), new Animal())`: the base is both
            currentType = givenFitsCallbackParameter(existType, currentType) ? currentType : existType;
            results[name] = currentType;
        }
        else if (existType)
        {
            auto merged = false;
            currentType = mth.mergeType(location, existType, currentType, merged);

            LLVM_DEBUG(llvm::dbgs() << "\n!! result type: " << currentType << "\n";);
            results[name] = currentType;
        }
        else
        {
            // TODO: when u use literal type to validate extends u need to use original type
            // currentType = mth.wideStorageType(currentType);
            LLVM_DEBUG(llvm::dbgs() << "\n!! type: " << name << " = " << currentType << "\n";);
            results.insert({name, currentType});
            if (inferringCallbackParameters)
            {
                inferredFromCallback.insert(name);
            }
        }

        // (a T that the callback gives too is not one it takes only)
        if (!inferringCallbackParameters)
        {
            inferredFromCallback.erase(name);
        }

        assert(results.lookup(name) == currentType);

        return true;
    }

    // Can a callback whose parameter is a `taken` be given each `given`? Of a union, `object`, a base class or an interface only:
    // integers given for a `number` make numbers of them, as before
    bool MLIRGenImpl::givenFitsCallbackParameter(mlir::Type given, mlir::Type taken)
    {
        // (a literal given where its own type is taken says nothing new: T kept as the literal `0`, the callback was made again
        // for it at each level of `m(0, x => m(1, y => ...))`, twice as often with each)
        return mth.stripLiteralType(given) != mth.stripLiteralType(taken) && givenFits(given, taken);
    }

    bool MLIRGenImpl::givenFits(mlir::Type given, mlir::Type taken)
    {
        given = mth.stripLiteralType(given);
        taken = mth.stripLiteralType(taken);
        if (given == taken)
        {
            return true;
        }

        if (auto givenUnion = dyn_cast<mlir_ts::UnionType>(given))
        {
            return llvm::all_of(givenUnion.getTypes(), [&](mlir::Type type) { return givenFits(type, taken); });
        }

        if (auto takenUnion = dyn_cast<mlir_ts::UnionType>(taken))
        {
            return llvm::any_of(takenUnion.getTypes(), [&](mlir::Type type) {
                return givenFits(given, type)
                    || (isa<mlir_ts::NumberType>(type) && mth.isNumericType(given) && given != getBooleanType());
            });
        }

        // `T | undefined` given what is never undefined
        if (auto takenOptional = dyn_cast<mlir_ts::OptionalType>(taken))
        {
            auto givenOptional = dyn_cast<mlir_ts::OptionalType>(given);
            return givenFits(givenOptional ? givenOptional.getElementType() : given, takenOptional.getElementType());
        }

        if (mth.isAnyFunctionType(given) && mth.isAnyFunctionType(taken))
        {
            return !isa<mlir_ts::BoundFunctionType>(given) && mth.getParamsFromFuncRef(given) == mth.getParamsFromFuncRef(taken)
                && (mth.getReturnsFromFuncRef(given) == mth.getReturnsFromFuncRef(taken) || mth.getReturnsFromFuncRef(taken).empty()
                    || isa<mlir_ts::VoidType>(mth.getReturnsFromFuncRef(taken).front()));
        }

        if (taken == getObjectType(getAnyType()))
        {
            return isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ConstTupleType,
                       mlir_ts::ArrayType, mlir_ts::ConstArrayType>(given);
        }

        if (auto givenClass = dyn_cast<mlir_ts::ClassType>(given))
        {
            if (isa<mlir_ts::ClassType>(taken))
            {
                auto classInfo = getClassInfoByFullName(givenClass.getName().getValue());
                return classInfo && classInfo->hasBase(mlir::cast<mlir_ts::ClassType>(taken));
            }

            return isa<mlir_ts::InterfaceType>(taken);
        }

        return false;
    }

    bool MLIRGenImpl::tryInferClass(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                       StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        auto tempClass = dyn_cast<mlir_ts::ClassType>(templateType);
        auto typeClass = dyn_cast<mlir_ts::ClassType>(concreteType);
        if (!tempClass || !typeClass)
        {
            return false;
        }

        auto typeClassInfo = getClassInfoByFullName(typeClass.getName().getValue());
        // the argument's class not declared (yet): nothing to infer from it (as in tryInferInterface)
        if (!typeClassInfo)
        {
            return false;
        }

        if (auto tempClassInfo = getClassInfoByFullName(tempClass.getName().getValue()))
        {
            for (auto &templateParam : tempClassInfo->typeParamsWithArgs)
            {
                auto name = templateParam.getValue().first->getName();
                auto found = typeClassInfo->typeParamsWithArgs.find(name);
                if (found != typeClassInfo->typeParamsWithArgs.end())
                {
                    // TODO: convert GenericType -> AnyGenericType,  and NamedGenericType -> GenericType, and
                    // add 2 type Parameters to it Constrain, Default
                    inferType(location, templateParam.getValue().second, found->getValue().second, results, genContext);
                }
            }

            return true;
        }
        else if (auto tempGenericClassInfo = getGenericClassInfoByFullName(tempClass.getName().getValue()))
        {
            for (auto &templateParam : tempGenericClassInfo->typeParams)
            {
                auto name = templateParam->getName();
                auto found = typeClassInfo->typeParamsWithArgs.find(name);
                if (found != typeClassInfo->typeParamsWithArgs.end())
                {
                    inferType(location, getNamedGenericType(found->getValue().first->getName()),
                              found->getValue().second, results, genContext);
                }
            }

            return true;
        }

        return false;
    }

    // what a for...of of a value of the type gives, for a type whose iterator is known: null for any other
    mlir::Type MLIRGenImpl::elementTypeOfIterated(mlir::Type type)
    {
        type = mth.stripLiteralType(type);
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            return arrayType.getElementType();
        }

        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
        {
            return constArrayType.getElementType();
        }

        if (isa<mlir_ts::StringType>(type))
        {
            return type;
        }

        auto classType = dyn_cast<mlir_ts::ClassType>(type);
        auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
        auto *iterator = classInfo ? classInfo->findMethod(SYMBOL_ITERATOR) : nullptr;
        if (!iterator || !iterator->funcType || iterator->funcType.getNumResults() != 1)
        {
            return mlir::Type();
        }

        auto iteratorType = iterator->funcType.getResult(0);
        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(iteratorType))
        {
            return iteratorElementType(interfaceType);
        }

        auto fieldOf = [&](mlir::Type holder, StringRef name) {
            llvm::SmallVector<mlir_ts::FieldInfo> fields;
            if (holder && mlir::succeeded(mth.getFields(holder, fields)))
            {
                for (auto &field : fields)
                {
                    if (auto id = dyn_cast_or_null<mlir::StringAttr>(field.id); id && id.getValue() == name)
                    {
                        return field.type;
                    }
                }
            }

            return mlir::Type();
        };
        auto next = isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ConstTupleType>(iteratorType)
            ? fieldOf(iteratorType, "next") : mlir::Type();
        return next && mth.isAnyFunctionType(next) ? fieldOf(mth.getReturnTypeFromFuncRef(next), "value") : mlir::Type();
    }

    bool MLIRGenImpl::tryInferInterface(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                           StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        auto tempInterface = dyn_cast<mlir_ts::InterfaceType>(templateType);
        if (tempInterface && !isa<mlir_ts::InterfaceType>(concreteType))
        {
            // `Iterable<U>` given an array, a string or a class with a [Symbol.iterator] (castIterableToIterator): U is the
            // element's type. It was not inferred at all ("can't find type by name: U", #2230)
            if (auto templateElement = iteratorElementType(tempInterface))
            {
                if (auto element = elementTypeOfIterated(concreteType))
                {
                    inferType(location, templateElement, mth.wideStorageType(element), results, genContext);
                    return true;
                }
            }

            // `visit(new Printer())` of a `visit<R>(v: Visitor<R>)`, `class Printer implements Visitor<string>`: R is what the class
            // says. By its members it was `any` where the interface names a class declared further down (#3040)
            if (auto implemented = implementedInterfaceOf(concreteType, tempInterface))
            {
                return tryInferInterface(location, templateType, implemented, results, genContext);
            }

            return tryInferInterfaceFromObject(location, tempInterface, concreteType, results, genContext);
        }

        auto typeInterface = dyn_cast<mlir_ts::InterfaceType>(concreteType);
        if (!tempInterface || !typeInterface)
        {
            return false;
        }

        auto typeInterfaceInfo = getInterfaceInfoByFullName(typeInterface.getName().getValue());
        // the argument's interface not declared (yet): nothing to infer from it (its type parameters were read
        // through a null pointer)
        if (!typeInterfaceInfo)
        {
            return false;
        }

        if (auto tempInterfaceInfo = getInterfaceInfoByFullName(tempInterface.getName().getValue()))
        {
            for (auto &templateParam : tempInterfaceInfo->typeParamsWithArgs)
            {
                auto name = templateParam.getValue().first->getName();
                auto found = typeInterfaceInfo->typeParamsWithArgs.find(name);
                if (found != typeInterfaceInfo->typeParamsWithArgs.end())
                {
                    // TODO: convert GenericType -> AnyGenericType,  and NamedGenericType -> GenericType, and
                    // add 2 type Parameters to it Constrain, Default
                    inferType(location, templateParam.getValue().second, found->getValue().second, results, genContext);
                }
            }

            return true;
        }
        else if (auto tempGenericInterfaceInfo = getGenericInterfaceInfoByFullName(tempInterface.getName().getValue()))
        {
            for (auto &templateParam : tempGenericInterfaceInfo->typeParams)
            {
                auto name = templateParam->getName();
                auto found = typeInterfaceInfo->typeParamsWithArgs.find(name);
                if (found != typeInterfaceInfo->typeParamsWithArgs.end())
                {
                    inferType(location, getNamedGenericType(found->getValue().first->getName()),
                              found->getValue().second, results, genContext);
                }
            }

            return true;
        }

        return false;
    }

    // the interface made of the same generic one as `wanted` that the class, or a base of it, says it implements; null for none
    mlir::Type MLIRGenImpl::implementedInterfaceOf(mlir::Type type, mlir_ts::InterfaceType wanted)
    {
        auto classType = dyn_cast<mlir_ts::ClassType>(type);
        auto genericName = wanted.getName().getValue().split('<').first;
        std::function<mlir::Type(InterfaceInfo::TypePtr)> inInterface = [&](InterfaceInfo::TypePtr info) -> mlir::Type {
            if (!info || !info->interfaceType)
            {
                return mlir::Type();
            }

            if (!info->typeParamsWithArgs.empty() && info->interfaceType.getName().getValue().split('<').first == genericName
                && !mth.isGenericType(info->interfaceType))
            {
                return info->interfaceType;
            }

            for (auto &extended : info->extends)
            {
                if (auto found = inInterface(extended.second))
                {
                    return found;
                }
            }

            return mlir::Type();
        };
        std::function<mlir::Type(ClassInfo::TypePtr)> inClass = [&](ClassInfo::TypePtr info) -> mlir::Type {
            if (!info)
            {
                return mlir::Type();
            }

            for (auto &implement : info->implements)
            {
                if (auto found = inInterface(implement.interface))
                {
                    return found;
                }
            }

            for (auto &base : info->baseClasses)
            {
                if (auto found = inClass(base))
                {
                    return found;
                }
            }

            return mlir::Type();
        };
        return classType ? inClass(getClassInfoByFullName(classType.getName().getValue())) : mlir::Type();
    }

    // `Computed<T>` from an object literal (`{ read: () => s, write: (v: string) => ... }`): each member of
    // the object infers from the interface's member of that name - a field from its type, a method from
    // its function type, the `this` both take aside.
    bool MLIRGenImpl::tryInferInterfaceFromObject(mlir::Location location, mlir_ts::InterfaceType tempInterface,
                                                  mlir::Type concreteType, StringMap<mlir::Type> &results,
                                                  const GenContext &genContext)
    {
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(concreteType))
        {
            concreteType = objectType.getStorageType();
        }

        concreteType = MLIRTypeHelper::stripValueType(concreteType);
        auto tempInterfaceInfo = getInterfaceInfoByFullName(tempInterface.getName().getValue());
        llvm::SmallVector<mlir_ts::FieldInfo> concreteFields;
        // `read(new Num(4))` of a `read<T>(from: Source<T>)`: by the class's members of the interface's names (#3005)
        if (auto classType = dyn_cast<mlir_ts::ClassType>(concreteType))
        {
            llvm::StringSet<> found;
            std::function<void(ClassInfo::TypePtr)> addMembers = [&](ClassInfo::TypePtr classInfo) {
                if (!classInfo)
                {
                    return;
                }

                for (auto &method : classInfo->methods)
                {
                    if (!method.isStatic && method.funcType && found.insert(method.name).second)
                    {
                        concreteFields.push_back({builder.getStringAttr(method.name), method.funcType, false, mlir_ts::AccessLevel::Public});
                    }
                }

                if (auto storageType = dyn_cast_or_null<mlir_ts::ClassStorageType>(classInfo->classType.getStorageType()))
                {
                    for (auto &field : storageType.getFields())
                    {
                        if (auto name = dyn_cast_or_null<mlir::StringAttr>(field.id); name && found.insert(name.getValue()).second)
                        {
                            concreteFields.push_back(field);
                        }
                    }
                }

                for (auto &base : classInfo->baseClasses)
                {
                    addMembers(base);
                }
            };
            addMembers(tempInterfaceInfo ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr());
            if (concreteFields.empty())
            {
                return false;
            }
        }
        else if (!isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectStorageType>(concreteType) || !tempInterfaceInfo
                 || mlir::failed(mth.getFields(concreteType, concreteFields)))
        {
            return false;
        }

        // the function type without its `this` (the first input), so an interface's method and an object's match
        auto withoutThis = [&](mlir::Type type) -> mlir::Type {
            auto funcType = dyn_cast<mlir_ts::FunctionType>(type);
            if (!funcType || funcType.getNumInputs() == 0)
            {
                return type;
            }

            return getFunctionType(funcType.getInputs().drop_front(), funcType.getResults(), funcType.isVarArg());
        };

        auto ofIterator = !!iteratorElementType(tempInterface);
        for (auto &concreteField : concreteFields)
        {
            // (what an iterator gives is what its next() does: a generator's return() takes and gives an `any`, #2355)
            if (auto name = dyn_cast_or_null<mlir::StringAttr>(concreteField.id);
                ofIterator && name && (name.getValue() == "return" || name.getValue() == "throw"))
            {
                continue;
            }

            int vtableOffset = 0;
            if (auto *fieldInfo = tempInterfaceInfo->findField(concreteField.id, vtableOffset))
            {
                // a field of a function type is stored with a `this` first, as a method is (mlirGenInterfaceAddFieldMember):
                // `produce: () => Data` given `() => 42` inferred nothing for Data
                auto fieldFuncType = dyn_cast<mlir_ts::FunctionType>(fieldInfo->type);
                if (fieldFuncType && fieldFuncType.getNumInputs() > 0 && isa<mlir_ts::OpaqueType>(fieldFuncType.getInput(0)))
                {
                    auto concreteFuncType = dyn_cast<mlir_ts::FunctionType>(concreteField.type);
                    auto concreteType = concreteFuncType && concreteFuncType.getNumInputs() == fieldFuncType.getNumInputs()
                        ? withoutThis(concreteField.type) : concreteField.type;
                    inferType(location, withoutThis(fieldInfo->type), concreteType, results, genContext);
                    continue;
                }

                // (an optional member is stored as the optional it is: `state?: State` given `state: 100` is of a number)
                inferType(location, fieldInfo->type,
                          fieldInfo->isConditional ? mth.stripOptionalType(concreteField.type) : concreteField.type, results, genContext);
                continue;
            }

            auto name = dyn_cast<mlir::StringAttr>(concreteField.id);
            auto *methodInfo = name ? tempInterfaceInfo->findMethod(name.getValue(), vtableOffset) : nullptr;
            if (methodInfo && methodInfo->funcType)
            {
                // an object's method takes the object as its `this`, a closure (an arrow function) does not
                auto concreteFuncType = dyn_cast<mlir_ts::FunctionType>(concreteField.type);
                auto concreteType = concreteFuncType && concreteFuncType.getNumInputs() == methodInfo->funcType.getNumInputs()
                    ? withoutThis(concreteField.type) : concreteField.type;
                inferType(location, withoutThis(methodInfo->funcType), concreteType, results, genContext);
            }
        }

        return true;
    }

    bool MLIRGenImpl::tryInferArray(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                       StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        auto tempArray = dyn_cast<mlir_ts::ArrayType>(templateType);
        if (!tempArray)
        {
            return false;
        }

        if (auto typeArray = dyn_cast<mlir_ts::ArrayType>(concreteType))
        {
            inferType(location, tempArray.getElementType(), typeArray.getElementType(), results, genContext);
            return true;
        }

        if (auto typeArray = dyn_cast<mlir_ts::ConstArrayType>(concreteType))
        {
            inferType(location, tempArray.getElementType(), typeArray.getElementType(), results, genContext);
            return true;
        }

        return false;
    }

    // `{ [P in K]: V }` given `{ a: 1, b: 2 }`: K is the names of the fields, `"a" | "b"`, and V is inferred from each of
    // them. Given a union of objects (the element of `[{ a: 1 }, { b: 2 }]`), the names of them all (#1562)
    bool MLIRGenImpl::tryInferMapped(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                        StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        auto mappedType = dyn_cast<mlir_ts::MappedType>(templateType);

        // `{ readonly [K in keyof T]: T[K] }` (`Readonly<T>`, `Partial<T>`) given an object: T is what is given. Nothing was
        // inferred, and T was its constraint, whose every member the object then had to have (#1590)
        if (auto keyOfType = mappedType ? dyn_cast<mlir_ts::KeyOfType>(mappedType.getConstrainType()) : mlir_ts::KeyOfType())
        {
            auto memberType = dyn_cast<mlir_ts::IndexAccessType>(mth.stripOptionalType(mappedType.getElementType()));
            auto isWhole = mappedType.getNameType() == mappedType.getConstrainType() && memberType
                           && memberType.getType() == keyOfType.getElementType()
                           && memberType.getIndexType() == mlir::Type(keyOfType);
            if (!isWhole || !isa<mlir_ts::NamedGenericType>(keyOfType.getElementType())
                || !isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType, mlir_ts::InterfaceType, mlir_ts::ClassType>(
                       concreteType))
            {
                return false;
            }

            inferType(location, keyOfType.getElementType(), concreteType, results, genContext);
            return true;
        }

        auto keysType = mappedType ? dyn_cast<mlir_ts::NamedGenericType>(mappedType.getConstrainType()) : mlir_ts::NamedGenericType();
        if (!keysType || mappedType.getNameType() != mappedType.getConstrainType())
        {
            return false;
        }

        SmallVector<mlir::Type> objects;
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(concreteType))
        {
            objects.append(unionType.getTypes().begin(), unionType.getTypes().end());
        }
        else
        {
            objects.push_back(concreteType);
        }

        SmallVector<mlir::Type> keys;
        SmallVector<mlir::Type> values;
        for (auto object : objects)
        {
            auto tupleType = dyn_cast<mlir_ts::TupleType>(mth.removeConstType(objectTypesAsTuples(object)));
            if (!tupleType)
            {
                return false;
            }

            for (auto &field : tupleType.getFields())
            {
                auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                if (!name)
                {
                    return false;
                }

                mlir::Type key = mlir_ts::LiteralType::get(builder.getStringAttr(name.getValue()), getStringType());
                if (!llvm::is_contained(keys, key))
                {
                    keys.push_back(key);
                }

                values.push_back(field.type);
            }
        }

        if (keys.empty())
        {
            return false;
        }

        inferType(location, keysType, keys.size() == 1 ? keys.front() : getUnionType(keys), results, genContext);
        for (auto value : values)
        {
            inferType(location, mth.stripOptionalType(mappedType.getElementType()), mth.stripOptionalType(value), results, genContext);
        }

        return true;
    }

    // `Ref<T>` from a `Ref<Item>`. Without it a parameter `Ref<T>`, or a tuple alias holding one
    // (`Vec<T> = [first: Ref<T> | null, ...]`), inferred nothing, and T had to be given explicitly.
    bool MLIRGenImpl::tryInferRef(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                     StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        auto tempRef = dyn_cast<mlir_ts::RefType>(templateType);
        auto typeRef = dyn_cast<mlir_ts::RefType>(concreteType);
        if (!tempRef || !typeRef)
        {
            return false;
        }

        inferType(location, tempRef.getElementType(), typeRef.getElementType(), results, genContext);
        return true;
    }

    bool MLIRGenImpl::tryInferTuple(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                       StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        auto tempTuple = dyn_cast<mlir_ts::TupleType>(templateType);
        if (!tempTuple)
        {
            return false;
        }

        // boxed object literal (docs/object-literal-boxing-design.md): a generic argument
        // like `{ methods: { m() {...} } }` now passes ObjectType for the method-bearing
        // property, not a tuple directly -- look through its storage type so inference
        // still matches, same as MLIRTypeHelper::getFields does for property access.
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(concreteType))
        {
            concreteType = objectType.getStorageType();
        }

        // a @value value infers from its fields, as a type literal of them does
        concreteType = MLIRTypeHelper::stripValueType(concreteType);

        if (auto typeTuple = dyn_cast<mlir_ts::TupleType>(concreteType))
        {
            return tryInferTupleFields(location, tempTuple, typeTuple, results, genContext);
        }

        if (auto typeTuple = dyn_cast<mlir_ts::ConstTupleType>(concreteType))
        {
            return tryInferTupleFields(location, tempTuple, typeTuple, results, genContext);
        }

        return false;
    }

    bool MLIRGenImpl::tryInferOptional(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                          StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        auto tempOpt = dyn_cast<mlir_ts::OptionalType>(templateType);
        if (!tempOpt)
        {
            return false;
        }

        if (auto typeOpt = dyn_cast<mlir_ts::OptionalType>(concreteType))
        {
            inferType(location, tempOpt.getElementType(), typeOpt.getElementType(), results, genContext);
            return true;
        }

        // optional -> value
        inferType(location, tempOpt.getElementType(), concreteType, results, genContext);
        return true;
    }

    bool MLIRGenImpl::tryInferFunction(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                          StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        if (!mth.isAnyFunctionType(templateType) || !mth.isAnyFunctionType(concreteType))
        {
            return false;
        }

        // `() => T` from `() => string` too: a function with no parameters infers from its result
        auto tempfuncType = mth.getParamsFromFuncRef(templateType);
        if (tempfuncType.size() > 0 || mth.getReturnsFromFuncRef(templateType).size() > 0)
        {
            auto funcType = mth.getParamsFromFuncRef(concreteType);
            // a closure is its function bound over its captures, which its first parameter takes: not one
            // the callback type has (`each(xs, (v) => { s += v; })` for `f: (v: T, i: number) => void`
            // paired `T` with the captures)
            if (isa<mlir_ts::BoundFunctionType>(concreteType) && !funcType.empty())
            {
                funcType = funcType.drop_front();
            }

            // `(...args: A) => T` given `(n: number) => number` (TSLANG 94): A is the array the rest parameter holds,
            // `number[]`, as the arguments given for a rest parameter make it - not `number`, which with those
            // arguments' `s32[]` made A a union of both
            auto templateIsVarArg = false;
            if (auto tempFunc = dyn_cast<mlir_ts::FunctionType>(templateType))
            {
                templateIsVarArg = tempFunc.isVarArg();
            }
            else if (auto tempHybrid = dyn_cast<mlir_ts::HybridFunctionType>(templateType))
            {
                templateIsVarArg = tempHybrid.isVarArg();
            }

            // (a function with a rest parameter of its own, `(...args: number[]) => ...`, is matched as before)
            auto concreteIsVarArg = false;
            if (auto concreteFunc = dyn_cast<mlir_ts::FunctionType>(concreteType))
            {
                concreteIsVarArg = concreteFunc.isVarArg();
            }
            else if (auto concreteHybrid = dyn_cast<mlir_ts::HybridFunctionType>(concreteType))
            {
                concreteIsVarArg = concreteHybrid.isVarArg();
            }

            if (templateIsVarArg && !concreteIsVarArg && !tempfuncType.empty() &&
                isa<mlir_ts::NamedGenericType>(tempfuncType.back()) && funcType.size() >= tempfuncType.size() - 1)
            {
                auto fixed = tempfuncType.size() - 1;
                {
                    MLIRValueGuard<bool> parametersGuard(inferringCallbackParameters);
                    inferringCallbackParameters = !inferringCallbackParameters;
                    inferTypeFuncType(location, tempfuncType.take_front(fixed), funcType.take_front(fixed), results, genContext);
                }

                // ...a tuple of them where their types differ (`(a: number, b: string) => ...`: A `[number, string]`,
                // TSLANG 184), as tsc infers it - an array of their union would take either at each place
                auto restTypes = funcType.drop_front(fixed);
                auto asTuple = restTypes.size() > 1 && llvm::any_of(restTypes, [&](mlir::Type type) { return type != restTypes.front(); });
                if (asTuple)
                {
                    SmallVector<mlir_ts::FieldInfo> fields;
                    for (auto restType : restTypes)
                    {
                        fields.push_back({mlir::Attribute(), restType, false, mlir_ts::AccessLevel::Public});
                    }

                    inferType(location, tempfuncType.back(), getTupleType(fields), results, genContext);
                }

                struct ArrayInfo arrayInfo{};
                for (auto restType : restTypes)
                {
                    accumulateArrayItemType(location, restType, arrayInfo);
                }

                if (!asTuple && arrayInfo.accumulatedArrayElementType)
                {
                    inferType(location, tempfuncType.back(), getArrayType(arrayInfo.accumulatedArrayElementType),
                              results, genContext);
                }

                auto tempfuncRetType = mth.getReturnsFromFuncRef(templateType);
                auto funcRetType = mth.getReturnsFromFuncRef(concreteType);
                if (tempfuncRetType.size() > 0 && funcRetType.size() > 0)
                {
                    inferTypeFuncType(location, tempfuncRetType, funcRetType, results, genContext);
                }

                return true;
            }

            // a callback may take fewer parameters than it is given (`map(() => [1, 2])`): its result infers all the same.
            // With none it did not, and V was `any` (#1550). Its parameters do not: they are what it can take (`unknown`,
            // a T of its own), not what it is given
            {
                // `(...xs: number[]) => R` given for `(a: T, ...r: T[]) => R` (`partial(Math.max, 5)`): its rest gives each of the
                // parameters the template has more, and the template's own rest (#2362)
                SmallVector<mlir::Type> restExpanded;
                auto restArrayType = concreteIsVarArg && funcType.size() < tempfuncType.size() ? dyn_cast<mlir_ts::ArrayType>(funcType.back())
                                                                                              : mlir_ts::ArrayType();
                if (restArrayType)
                {
                    restExpanded.append(funcType.begin(), funcType.end() - 1);
                    while (restExpanded.size() < tempfuncType.size())
                    {
                        restExpanded.push_back(templateIsVarArg && restExpanded.size() + 1 == tempfuncType.size()
                                                   ? mlir::Type(restArrayType) : restArrayType.getElementType());
                    }

                    funcType = restExpanded;
                }

                {
                    MLIRValueGuard<bool> parametersGuard(inferringCallbackParameters);
                    inferringCallbackParameters = !inferringCallbackParameters;
                    inferTypeFuncType(location, tempfuncType, funcType, results, genContext);
                }

                // lambda(return) -> lambda(return)
                auto tempfuncRetType = mth.getReturnsFromFuncRef(templateType);
                if (tempfuncRetType.size() > 0)
                {
                    auto funcRetType = mth.getReturnsFromFuncRef(concreteType);
                    if (funcRetType.size() > 0)
                    {
                        inferTypeFuncType(location, tempfuncRetType, funcRetType, results, genContext);
                    }
                }

                return true;
            }
        }

        return false;
    }

    bool MLIRGenImpl::tryInferUnion(mlir::Location location, mlir::Type templateType, mlir::Type concreteType,
                       StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        auto tempUnionType = dyn_cast<mlir_ts::UnionType>(templateType);
        if (!tempUnionType)
        {
            return false;
        }

        if (auto typeUnionType = dyn_cast<mlir_ts::UnionType>(concreteType))
        {
            auto types = typeUnionType.getTypes();
            if (types.size() != tempUnionType.getTypes().size())
            {
                return true;
            }

            // a member both unions have (`null` of `T | null` and `Item | null`) binds nothing: pair
            // up the rest. By position alone, the members' order decided, and `T` could take `null`.
            SmallVector<mlir::Type> tempRest;
            SmallVector<mlir::Type> typeRest;
            for (auto tempSubType : tempUnionType.getTypes())
            {
                if (!llvm::is_contained(types, tempSubType))
                {
                    tempRest.push_back(tempSubType);
                }
            }

            for (auto subType : types)
            {
                if (!llvm::is_contained(tempUnionType.getTypes(), subType))
                {
                    typeRest.push_back(subType);
                }
            }

            if (tempRest.size() == typeRest.size())
            {
                for (auto [index, tempSubType] : enumerate(tempRest))
                {
                    inferType(location, tempSubType, typeRest[index], results, genContext);
                }

                return true;
            }

            for (auto [index, tempSubType] : enumerate(tempUnionType.getTypes()))
            {
                inferType(location, tempSubType, types[index], results, genContext);
            }

            return true;
        }

        // TODO: review how to call functions such as: "function* Map<T, R>(a: T[] | Iterable<T>, f: (i: T) => R) { ... }"
        // special case when UnionType is used in generic method
        for (auto tempSubType : tempUnionType.getTypes())
        {
            auto count = results.size();
            inferType(location, tempSubType, concreteType, results, genContext);
            if (count < results.size())
            {
                return true;
            }
        }

        return true;
    }

    void MLIRGenImpl::inferType(mlir::Location location, mlir::Type templateType, mlir::Type concreteType, StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        LLVM_DEBUG(llvm::dbgs() << "\n!! inferring \n\ttemplate type: " << templateType << ", \n\ttype: " << concreteType
                                << "\n";);

        if (!templateType || !concreteType)
        {
            // nothing todo here
            return;
        }

        if (templateType == concreteType)
        {
            // nothing todo here
            return;
        }

        if (tryInferNamedGeneric(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // an object type (object-literal references) is inferred from by its fields' tuple: given a literal (a tuple
        // still) or another object type over a tuple
        if (auto templateObjectType = dyn_cast<mlir_ts::ObjectType>(templateType);
            templateObjectType && isa<mlir_ts::TupleType>(templateObjectType.getStorageType()))
        {
            auto concreteAsTuple = objectTypesAsTuples(concreteType);
            if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(concreteAsTuple))
            {
                inferType(location, templateObjectType.getStorageType(), concreteAsTuple, results, genContext);
                return;
            }
        }

        // `{ x: string } & T` given `{ x: "a", y: 1 }`: T is the argument's type, as TypeScript infers it; the other
        // members are what the argument has too
        // (the intersection getIntersectionType keeps of fields and a type parameter; T of `T & ((arg: string) => any)`
        // is not inferred from the function given, which has types to be inferred from T itself)
        if (auto templateIntersectionType = dyn_cast<mlir_ts::IntersectionType>(templateType);
            templateIntersectionType
            && llvm::any_of(templateIntersectionType.getTypes(),
                            [](mlir::Type member) { return isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(member); }))
        {
            for (auto memberType : templateIntersectionType.getTypes())
            {
                inferType(location, memberType, concreteType, results, genContext);
            }

            return;
        }

        // `(v) => p(v) ? o : new N<T>()` given as a `(v: T) => O<U>`: U is what each of the two classes says (#3037)
        if (auto concreteUnion = dyn_cast<mlir_ts::UnionType>(concreteType);
            concreteUnion && isa<mlir_ts::ClassType, mlir_ts::InterfaceType>(templateType)
            && llvm::all_of(concreteUnion.getTypes(), llvm::IsaPred<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::NullType,
                                                                    mlir_ts::UndefinedType>))
        {
            for (auto member : concreteUnion.getTypes())
            {
                if (isa<mlir_ts::ClassType, mlir_ts::InterfaceType>(member))
                {
                    inferType(location, templateType, member, results, genContext);
                }
            }

            return;
        }

        // class -> class
        if (tryInferClass(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // interface -> interface
        if (tryInferInterface(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // array -> array
        if (tryInferArray(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // { [P in K]: T } -> { a: ..., b: ... }
        if (tryInferMapped(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // Ref<T> -> Ref<T>
        if (tryInferRef(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // `[T, T]` (a tuple of positions) given an array (`swap([1, 2])` of `swap<T>([a, b]: [T, T])`): each position is of
        // the array's element type, as TypeScript reads the literal as the tuple. T was any, and the array was then read
        // as a tuple of anys (#1826)
        if (auto templateTupleType = dyn_cast<mlir_ts::TupleType>(templateType);
            templateTupleType && !templateTupleType.getFields().empty()
            && llvm::all_of(templateTupleType.getFields(), [](const mlir_ts::FieldInfo &field) { return !isa_and_nonnull<mlir::StringAttr>(field.id); })
            && isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(concreteType))
        {
            auto elementType = isa<mlir_ts::ArrayType>(concreteType)
                ? mlir::cast<mlir_ts::ArrayType>(concreteType).getElementType()
                : mlir::cast<mlir_ts::ConstArrayType>(concreteType).getElementType();
            for (auto &field : templateTupleType.getFields())
            {
                inferType(location, field.type, mth.wideStorageType(elementType), results, genContext);
            }

            return;
        }

        // `{ new (): T }` (a tuple of one `.new_ctor`) given a class (`createInstance(Person)`): T is the class's
        // instance type, as for `new () => T` below (it was any, #1795)
        if (auto templateTupleType = dyn_cast<mlir_ts::TupleType>(templateType);
            templateTupleType && templateTupleType.getFields().size() == 1
            && isa<mlir_ts::ClassType, mlir_ts::ClassValueType>(concreteType))
        {
            auto field = templateTupleType.getFields().front();
            auto fieldName = dyn_cast_or_null<mlir::StringAttr>(field.id);
            auto ctorType = dyn_cast<mlir_ts::FunctionType>(field.type);
            if (fieldName && fieldName.getValue() == NEW_CTOR_METHOD_NAME && ctorType && ctorType.getNumResults() == 1)
            {
                mlir::Type instanceType = concreteType;
                if (auto classValueType = dyn_cast<mlir_ts::ClassValueType>(concreteType))
                {
                    instanceType = classValueType.getClassType();
                }

                if (getClassInfoByFullName(mlir::cast<mlir_ts::ClassType>(instanceType).getName().getValue()))
                {
                    inferType(location, ctorType.getResult(0), instanceType, results, genContext);
                    return;
                }
            }
        }

        // tuple -> tuple
        if (tryInferTuple(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // optional -> optional / optional -> value
        if (tryInferOptional(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // `new (...) => T` given a class (`make(Banana, 3)`): T is the class's instance type; with T known the
        // parameter is the class value `typeof Banana` (getConstructorType), which `new ctor(n)` makes one of
        if (auto tempConstructType = dyn_cast<mlir_ts::ConstructFunctionType>(templateType))
        {
            mlir::Type instanceType;
            if (auto classValueType = dyn_cast<mlir_ts::ClassValueType>(concreteType))
            {
                instanceType = classValueType.getClassType();
            }
            else if (auto classType = dyn_cast<mlir_ts::ClassType>(concreteType))
            {
                instanceType = concreteType;

                // a generic class given with no type arguments (`make(Box, 4)` for `new (n: number) => T`): they come
                // from the constructor type's parameters, as `new Box(4)`'s come from its arguments (TSLANG 171)
                if (!getClassInfoByFullName(classType.getName().getValue()))
                {
                    if (auto genericClassInfo = getGenericClassInfoByFullName(classType.getName().getValue()))
                    {
                        // `new (a: string, ...args: any[]) => T`: the rest's element type, given for each parameter
                        // after `a`
                        auto inputs = tempConstructType.getInputs();
                        mlir::Type restArgumentType;
                        if (tempConstructType.isVarArg() && !inputs.empty())
                        {
                            if (auto restArrayType = dyn_cast<mlir_ts::ArrayType>(inputs.back()))
                            {
                                restArgumentType = restArrayType.getElementType();
                                inputs = inputs.drop_back();
                            }
                        }

                        NodeArray<Expression> noArguments;
                        if (auto specClassType = inferClassTypeFromConstructorArguments(
                                location, genericClassInfo, noArguments, genContext, inputs, restArgumentType))
                        {
                            instanceType = specClassType;
                        }
                    }
                }
            }

            if (instanceType && tempConstructType.getNumResults() == 1)
            {
                inferType(location, tempConstructType.getResults().front(), instanceType, results, genContext);
                return;
            }
        }

        // lambda -> lambda
        if (tryInferFunction(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // union -> union / union -> value
        if (tryInferUnion(location, templateType, concreteType, results, genContext))
        {
            return;
        }

        // conditional type
        auto currentTemplateType = templateType;
        if (auto templateCondType = dyn_cast<mlir_ts::ConditionalType>(currentTemplateType))
        {
            inferType(location, templateCondType.getTrueType(), concreteType, results, genContext);
            currentTemplateType = templateCondType.getFalseType();
            inferType(location, currentTemplateType, concreteType, results, genContext);
        }

        // typeref -> type; note: intentionally also tests the false branch of a conditional type from above
        if (auto tempTypeRefType = dyn_cast<mlir_ts::TypeReferenceType>(currentTemplateType))
        {
            inferType(location, getTypeByTypeReference(location, tempTypeRefType, genContext), concreteType, results, genContext);
        }
    }

    void MLIRGenImpl::inferTypeFuncType(mlir::Location location, mlir::ArrayRef<mlir::Type> tempfuncType, mlir::ArrayRef<mlir::Type> funcType,
                           StringMap<mlir::Type> &results, const GenContext &genContext)
    {
        if (tempfuncType.size() != funcType.size())
        {
            return;
        }

        for (size_t paramIndex = 0; paramIndex < tempfuncType.size(); paramIndex++)
        {
            auto currentTemplateType = tempfuncType[paramIndex];
            auto currentType = funcType[paramIndex];
            inferType(location, currentTemplateType, currentType, results, genContext);
        }
    }

    bool MLIRGenImpl::isGenericFunctionReference(mlir::Value functionRefValue)
    {
        auto currValue = functionRefValue;
        if (auto createBoundFunctionOp = currValue.getDefiningOp<mlir_ts::CreateBoundFunctionOp>())
        {
            currValue = createBoundFunctionOp.getFunc();
        }

        if (auto symbolOp = currValue.getDefiningOp<mlir_ts::SymbolRefOp>())
        {
            return symbolOp->hasAttrOfType<mlir::BoolAttr>(GENERIC_ATTR_NAME);
        }

        return false;
    }

    // A class named as a value that is stored, returned or put in a field with no declared type (`let k = C`,
    // `return this` in a static method, `{ cls: C }`): the class's value, `typeof C` - its statics, `new` and
    // `instanceof` through the vtable of the class it holds, as `let k: typeof C = C` has them. Kept a bare
    // reference, it typed as an instance of C and had nothing to lower to ("failed to legalize ts.ClassRef").
    // Other values are returned as they are.
    ValueOrLogicalResult MLIRGenImpl::classRefAsClassValue(mlir::Location location, mlir::Value value,
                                                           const GenContext &genContext)
    {
        auto classRefOp = value ? value.getDefiningOp<mlir_ts::ClassRefOp>() : mlir_ts::ClassRefOp();
        if (!classRefOp)
        {
            return value;
        }

        // a @value class has no vtable to be a class value through
        if (getValueClassInfo(classRefOp.getType()))
        {
            return value;
        }

        return cast(location, mlir_ts::ClassValueType::get(classRefOp.getType()), value, genContext);
    }

    // The function type a generic function value is instantiated against when nothing gives its type
    // parameters: its declared parameters, each generic one `any`, and no result (the instance infers
    // it). The value's own type may start with the captures' parameter, which the receiver leaves out.
    mlir_ts::FunctionType MLIRGenImpl::anyReceiverOfGenericFunction(mlir::Value functionRefValue)
    {
        auto currValue = functionRefValue;
        if (auto createBoundFunctionOp = currValue.getDefiningOp<mlir_ts::CreateBoundFunctionOp>())
        {
            currValue = createBoundFunctionOp.getFunc();
        }

        auto symbolOp = currValue.getDefiningOp<mlir_ts::SymbolRefOp>();
        auto funcType = dyn_cast<mlir_ts::FunctionType>(currValue.getType());
        if (!symbolOp || !funcType)
        {
            return mlir_ts::FunctionType();
        }

        auto functionGenericTypeInfo = getGenericFunctionInfoByFullName(symbolOp.getIdentifier());
        if (!functionGenericTypeInfo || !functionGenericTypeInfo->functionDeclaration)
        {
            return mlir_ts::FunctionType();
        }

        auto declaredParams = functionGenericTypeInfo->functionDeclaration->parameters.size();
        auto allInputs = funcType.getInputs();
        if (allInputs.size() < declaredParams)
        {
            return mlir_ts::FunctionType();
        }

        SmallVector<mlir::Type> inputs;
        for (auto inputType : allInputs.take_back(declaredParams))
        {
            inputs.push_back(mth.isGenericType(inputType) ? mlir::Type(getAnyType()) : inputType);
        }

        return getFunctionType(inputs, {}, funcType.isVarArg());
    }

    // A generic function value (an arrow with an untyped parameter, `x => x`, or `<U>(u: U) => u`)
    // that nothing gives types to - held by a `let`/`var`, or returned from a function with no
    // declared return type. TypeScript types an untyped parameter with no context as `any`, so its
    // type parameters become `any`; the instance infers its return type from its body. Returns the
    // instantiated value, or the value itself when it is not a generic function (TSLANG 106).
    ValueOrLogicalResult MLIRGenImpl::instantiateGenericFunctionWithAny(mlir::Location location,
        mlir::Value functionRefValue, const GenContext &genContext)
    {
        if (!isGenericFunctionReference(functionRefValue))
        {
            return functionRefValue;
        }

        auto receiverType = anyReceiverOfGenericFunction(functionRefValue);
        if (!receiverType)
        {
            return functionRefValue;
        }

        auto instantiated = instantiateSpecializedFunction(location, functionRefValue, receiverType, genContext);
        EXIT_IF_FAILED(instantiated)

        // a new value when the instance captures, else the reference retyped in place
        return instantiated.value ? instantiated.value : functionRefValue;
    }

    // A generic function given as a value to a function type (`apply(identity)` for `apply(f: (x: number) =>
    // number)`, `xs.filter(isDefined)`): its own type parameters are inferred from that type's parameters, as
    // a call infers them from its arguments. They were left out, which failed with "can't find type by name: T".
    void MLIRGenImpl::inferTypeParamsOfGenericFunctionValue(mlir::Location location,
        GenericFunctionInfo::TypePtr functionGenericTypeInfo, mlir::Type receiverType, GenContext &funcGenContext)
    {
        auto &typeParams = functionGenericTypeInfo->typeParams;
        auto funcDecl = functionGenericTypeInfo->functionDeclaration;
        if (typeParams.empty() || !funcDecl || !receiverType || !mth.isAnyFunctionType(receiverType))
        {
            return;
        }

        auto hasMissing = llvm::any_of(typeParams, [&](auto &typeParam) {
            return !funcGenContext.typeParamsWithArgs.count(typeParam->getName());
        });
        if (!hasMissing)
        {
            return;
        }

        // the declared parameters' types, each type parameter itself
        GenContext genericGenContext(funcGenContext);
        genericGenContext.dummyRun = true;
        auto savedErrorMessagesCount = genericGenContext.postponedMessages ? genericGenContext.postponedMessages->size() : 0;
        for (auto &typeParam : typeParams)
        {
            if (!genericGenContext.typeParamsWithArgs.count(typeParam->getName()))
            {
                genericGenContext.typeParamsWithArgs[typeParam->getName()] =
                    std::make_pair(typeParam, getNamedGenericType(typeParam->getName()));
            }
        }

        StringMap<mlir::Type> inferredTypes;
        for (auto [index, param] : enumerate(funcDecl->parameters))
        {
            if (!param->type || param->dotDotDotToken)
            {
                continue;
            }

            auto receiverParamType = mth.getParamFromFuncRef(receiverType, index);
            if (!receiverParamType || mth.isGenericType(receiverParamType))
            {
                continue;
            }

            auto paramType = getType(param->type, genericGenContext);
            if (!paramType || !mth.isGenericType(paramType))
            {
                continue;
            }

            // given `any` for a parameter whose type only holds a type parameter (`cb: () => R`, erased to `any`):
            // that type parameter is `any` - nothing in an `any` gives it one, and left out the instantiation failed
            // with "can't find type by name: R"
            if (isa<mlir_ts::AnyType>(receiverParamType)
                && isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(paramType))
            {
                mth.forEachTypes(paramType, [&](mlir::Type type) {
                    if (auto namedGeneric = dyn_cast_or_null<mlir_ts::NamedGenericType>(type))
                    {
                        inferredTypes.try_emplace(namedGeneric.getName().getValue(), getAnyType());
                    }

                    return true;
                });
                continue;
            }

            inferType(location, paramType, receiverParamType, inferredTypes, genericGenContext);
        }

        if (genericGenContext.postponedMessages)
        {
            rollbackPostponedErrorMessages(genericGenContext.postponedMessages, savedErrorMessagesCount);
        }

        for (auto &typeParam : typeParams)
        {
            if (funcGenContext.typeParamsWithArgs.count(typeParam->getName()))
            {
                continue;
            }

            mlir::Type type;
            if (auto found = inferredTypes.find(typeParam->getName()); found != inferredTypes.end())
            {
                type = found->getValue();
            }

            if (type && (mth.isGenericType(type) || isa<mlir_ts::NeverType>(type)))
            {
                type = mlir::Type();
            }

            // a type parameter nothing gives a type is left to the instantiation, as before. One given `any` (`const f:
            // <p>(a: p) => p = <p>(a: p): p => a`, whose type is erased to `(a: any) => any`; `const f: (a: any) => any
            // = id`) is `any`: left out, the instantiation failed with "can't find type by name: p" (TSLANG 173)
            if (!type)
            {
                continue;
            }

            funcGenContext.typeParamsWithArgs[typeParam->getName()] =
                std::make_pair(typeParam, mth.wideStorageType(type));
        }
    }

    mlir::Type MLIRGenImpl::instantiateSpecializedFunctionTypeHelper(mlir::Location location, mlir::Value functionRefValue,
                                                        mlir::Type recieverType, bool discoverReturnType,
                                                        const GenContext &genContext, bool *capturesFirst)
    {
        auto currValue = functionRefValue;
        if (auto createBoundFunctionOp = currValue.getDefiningOp<mlir_ts::CreateBoundFunctionOp>())
        {
            currValue = createBoundFunctionOp.getFunc();
        }

        if (auto symbolOp = currValue.getDefiningOp<mlir_ts::SymbolRefOp>())
        {
            auto functionName = symbolOp.getIdentifier();

            // it is not generic arrow function
            auto functionGenericTypeInfo = getGenericFunctionInfoByFullName(functionName);

            MLIRNamespaceGuard nsGuard(currentNamespace);
            currentNamespace = functionGenericTypeInfo->elementNamespace;

            SourceFileScope sourceFileScope(*this, functionGenericTypeInfo->sourceFile, functionGenericTypeInfo->fileName, functionGenericTypeInfo->writtenIn);
            // the generic sees the locals of no function it is not declared in (TSLANG_ISSUES 30)
            MLIRValueGuard<bool> isolateGuard(isolateGeneratedBodies);
            isolateGeneratedBodies = !functionGenericTypeInfo->declaredInFunction;
            NoFieldCopyScope noFieldCopyScope(isolateGeneratedBodies);

            // its own type parameters are its own, not those of the same names of the function it is given to
            GenContext valueGenContext(genContext);
            // ...and it is code of the class it is written in: `ps.forEach(p => this.ps.push(p))` (#1752)
            valueGenContext.thisClassType = functionGenericTypeInfo->thisClassType;
            // ...and those of the generic function it is written in are as given there: `a.map((x) => [x, x] as [A, A])`
            // in `pairUp<A>` (#1959: A was not known in it, and the result any[])
            for (auto &outer : functionGenericTypeInfo->typeParamsWithArgs)
            {
                if (outer.getValue().second)
                {
                    valueGenContext.typeParamsWithArgs.insert_or_assign(outer.getKey(), outer.getValue());
                }
            }

            for (auto &typeParam : functionGenericTypeInfo->typeParams)
            {
                valueGenContext.typeParamsWithArgs.erase(typeParam->getName());
            }

            inferTypeParamsOfGenericFunctionValue(location, functionGenericTypeInfo, recieverType, valueGenContext);

            return instantiateSpecializedFunctionTypeHelper(location, functionGenericTypeInfo->functionDeclaration,
                                                            recieverType, discoverReturnType, valueGenContext, capturesFirst);
        }

        // a plausible trigger (a generic function assigned to a variable, then called through
        // that variable) hits a different, earlier "can't instantiate specialized function"
        // error instead of reaching here - this specific shape (functionRefValue resolving to
        // neither a CreateBoundFunctionOp-wrapped nor a bare SymbolRefOp) remains unconfirmed.
        // Fail cleanly instead of crashing.
        emitError(location) << TSLANG_CODE(20526) << "unsupported generic function reference";
        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::instantiateSpecializedFunctionTypeHelper(mlir::Location location, FunctionLikeDeclarationBase funcDecl,
                                                        mlir::Type recieverType, bool discoverReturnType,
                                                        const GenContext &genContext, bool *capturesFirst)
    {
        GenContext funcGenContext(genContext);
        funcGenContext.receiverFuncType = recieverType;
        // (a generic function is not the constructor it is instantiated in: the fields that constructor has still to set
        // were set in its body - `constructor(public rows: number, public d = new Array(3).fill(0))` set the array's
        // `rows`, #2015, as a generic class's did, #1756)
        funcGenContext.generatedStatements.clear();

        mlir::OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(theModule.getBody());

        auto [result, funcOp] = getFuncArgTypesOfGenericMethod(funcDecl, {}, discoverReturnType, funcGenContext);
        if (mlir::failed(result))
        {
            // (a library call inside it was refused at the program's line: #2025)
            if (!genContext.dummyRun && !libraryCallRefused)
            {
                emitError(location) << TSLANG_CODE(20527) << "can't instantiate specialized arrow function.";
            }

            return mlir::Type();
        }

        // a closure's type has its captures as an input ahead of its parameters
        // (discoverFunctionReturnTypeAndCapturedVars)
        if (capturesFirst)
        {
            auto funcType = funcOp->getFuncType();
            *capturesFirst = funcOp->getHasCapturedVars() && funcType &&
                             funcType.getNumInputs() > funcOp->getParams().size();
        }

        return funcOp->getFuncType();
    }

    void MLIRGenImpl::rollbackPostponedErrorMessages(mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> *postponedMessages, size_t size)
    {
        while (size < postponedMessages->size())
            postponedMessages->pop_back();
    }

    // A type argument inferred from an integer (`test(2)`) where the type parameter's constraint says `number` (`M extends
    // number`, `M extends number | string`): a `number`, as one given to a parameter of that type is. It was refused by
    // the constraint (#1516). Not an integer in an object or an array: the argument would be copied to hold a number,
    // and what the function writes lost - an object's field is made a number instead (collectFieldsNumberAtUse).
    bool MLIRGenImpl::isLiteralOrUnionOfThem(mlir::Type type)
    {
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            return llvm::all_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::LiteralType>(member); });
        }

        return isa<mlir_ts::LiteralType>(type);
    }

    // The string literals given for the parameters of a type parameter's type, or of an array of it, as a union. No type where
    // anything else is given for one.
    mlir::Type MLIRGenImpl::literalsGivenFor(GenericFunctionInfo::TypePtr info, StringRef typeParamName, bool skipThisParam,
                                             mlir::ArrayRef<mlir::Value> operands)
    {
        auto isTypeParam = [&](mlir::Type type) {
            auto genericType = dyn_cast_or_null<mlir_ts::NamedGenericType>(type);
            return genericType && genericType.getName().getValue() == typeParamName;
        };

        SmallVector<mlir::Type> literals;
        auto addText = [&](mlir::Attribute attr) {
            auto text = dyn_cast_or_null<mlir::StringAttr>(attr);
            if (!text)
            {
                return false;
            }

            mlir::Type literal = mlir_ts::LiteralType::get(builder.getStringAttr(text.getValue()), getStringType());
            if (!llvm::is_contained(literals, literal))
            {
                literals.push_back(literal);
            }

            return true;
        };

        std::function<bool(mlir::Value, bool)> addLiterals = [&](mlir::Value value, bool elements) {
            while (auto castOp = value.getDefiningOp<mlir_ts::CastOp>())
            {
                value = castOp.getIn();
            }

            if (elements)
            {
                if (auto arrayOp = value.getDefiningOp<mlir_ts::CreateArrayOp>())
                {
                    return llvm::all_of(arrayOp.getItems(), [&](mlir::Value item) { return addLiterals(item, false); });
                }

                auto constantOp = value.getDefiningOp<mlir_ts::ConstantOp>();
                auto items = constantOp ? dyn_cast<mlir::ArrayAttr>(constantOp.getValue()) : mlir::ArrayAttr();
                return items && llvm::all_of(items, addText);
            }

            if (auto literalType = dyn_cast<mlir_ts::LiteralType>(value.getType()))
            {
                return addText(literalType.getValue());
            }

            auto constantOp = value.getDefiningOp<mlir_ts::ConstantOp>();
            return constantOp && addText(constantOp.getValue());
        };

        auto params = info->funcOp ? info->funcOp->getParams() : ArrayRef<FunctionParamDOM::TypePtr>();
        size_t first = skipThisParam ? 1 : 0;
        for (size_t index = first; index < params.size(); index++)
        {
            auto param = params[index];
            auto paramType = param->getType() ? mth.stripOptionalType(param->getType()) : mlir::Type();
            auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(paramType);
            auto ofElements = arrayType && isTypeParam(arrayType.getElementType());
            if (!ofElements && !isTypeParam(paramType))
            {
                continue;
            }

            auto operandIndex = index - first;
            if (param->getIsMultiArgsParam())
            {
                for (; operandIndex < operands.size(); operandIndex++)
                {
                    if (!addLiterals(operands[operandIndex], false) && !addLiterals(operands[operandIndex], true))
                    {
                        return mlir::Type();
                    }
                }
            }
            else if (operandIndex < operands.size() && !addLiterals(operands[operandIndex], ofElements))
            {
                return mlir::Type();
            }
        }

        return literals.empty() ? mlir::Type() : literals.size() == 1 ? literals.front() : getUnionType(literals);
    }

    mlir::Type MLIRGenImpl::numberWhereConstraintSays(mlir::Type type, mlir::Type constraintType)
    {
        // (an index too, what `.length` is, and an f32: #1669; not an f128, which a number does not hold)
        auto isPartOfNumber = [](mlir::Type member) {
            return member.isIntOrIndex() || (isa<mlir::FloatType>(member) && member.getIntOrFloatBitWidth() <= 64);
        };
        if (!constraintType || !isPartOfNumber(type))
        {
            return type;
        }

        constraintType = mth.stripOptionalType(constraintType);
        auto isNumber = [](mlir::Type member) { return isa<mlir_ts::NumberType>(member); };
        auto unionType = dyn_cast<mlir_ts::UnionType>(constraintType);
        auto saysNumber = isNumber(constraintType)
            || (unionType && llvm::any_of(unionType.getTypes(), isNumber) && !llvm::is_contained(unionType.getTypes(), type));
        return saysNumber ? mlir::Type(getNumberType()) : type;
    }
    ValueOrLogicalResult MLIRGenImpl::instantiateSpecializedFunction(mlir::Location location,
        mlir::Value functionRefValue, mlir::Type recieverType, const GenContext &genContext)
    {
        auto currValue = functionRefValue;
        auto createBoundFunctionOp = currValue.getDefiningOp<mlir_ts::CreateBoundFunctionOp>();
        if (createBoundFunctionOp)
        {
            currValue = createBoundFunctionOp.getFunc();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! spec. func ref: " << currValue << "\n";);

        auto symbolOp = currValue.getDefiningOp<mlir_ts::SymbolRefOp>();
        if (!symbolOp)
        {
            emitError(currValue.getLoc()) << TSLANG_CODE(20528) << "generic function should be used in 'const' variable declaration.";
            return mlir::failure();            
        }

        auto functionName = symbolOp.getIdentifier();

        // it is not generic arrow function
        auto functionGenericTypeInfo = getGenericFunctionInfoByFullName(functionName);
        if (!functionGenericTypeInfo)
        {
            emitError(location) << TSLANG_CODE(20529) << "can't find information about generic function. " << functionName;
            return mlir::failure();            
        }

        // A receiver that is an instance's own type (the inferred return type of `function f(n) {
        // return m => m + n; }`) starts with the captures' parameter; the type parameters are matched
        // against the declared parameters only (TSLANG 106)
        // A bound function's first input is its captures; a receiver with more parameters than declared
        // is otherwise a callback that ignores some, kept as it is.
        if (auto receiverBoundType = dyn_cast_or_null<mlir_ts::BoundFunctionType>(recieverType);
            receiverBoundType && functionGenericTypeInfo->functionDeclaration)
        {
            auto declaredParams = functionGenericTypeInfo->functionDeclaration->parameters.size();
            auto receiverInputs = receiverBoundType.getInputs();
            if (receiverInputs.size() == declaredParams + 1)
            {
                recieverType = getFunctionType(receiverInputs.drop_front(), receiverBoundType.getResults(),
                                               receiverBoundType.isVarArg());
            }
        }

        GenContext funcGenContext(genContext);
        funcGenContext.receiverFuncType = recieverType;
        // (a generic function is not the constructor it is instantiated in: the fields that constructor has still to set
        // were set in its body - `constructor(public rows: number, public d = new Array(3).fill(0))` set the array's
        // `rows`, #2015, as a generic class's did, #1756)
        funcGenContext.generatedStatements.clear();
        funcGenContext.specialization = true;
        funcGenContext.instantiateSpecializedFunction = true;
        funcGenContext.typeParamsWithArgs = functionGenericTypeInfo->typeParamsWithArgs;

        // (a class made where it is first looked up has no messages to roll back)
        auto savedErrorMessagesCount = funcGenContext.postponedMessages ? funcGenContext.postponedMessages->size() : 0;

        if (mlir::failed(processTypeArgumentsFromFunctionParameters(
            functionGenericTypeInfo->functionDeclaration, funcGenContext)))
        {
            emitError(location) << TSLANG_CODE(20530) << "can't instantiate specialized function from function parameters.";
            return mlir::failure();
        }

        if (funcGenContext.postponedMessages)
        {
            rollbackPostponedErrorMessages(funcGenContext.postponedMessages, savedErrorMessagesCount);
        }

        inferTypeParamsOfGenericFunctionValue(location, functionGenericTypeInfo, recieverType, funcGenContext);

        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());

            MLIRNamespaceGuard nsGuard(currentNamespace);
            currentNamespace = functionGenericTypeInfo->elementNamespace;
            
            SourceFileScope sourceFileScope(*this, functionGenericTypeInfo->sourceFile, functionGenericTypeInfo->fileName, functionGenericTypeInfo->writtenIn);
            // the generic sees the locals of no function it is not declared in (TSLANG_ISSUES 30)
            MLIRValueGuard<bool> isolateGuard(isolateGeneratedBodies);
            isolateGeneratedBodies = !functionGenericTypeInfo->declaredInFunction;
            NoFieldCopyScope noFieldCopyScope(isolateGeneratedBodies);

            auto [result, specFuncOp, specFuncName, isGeneric] =
                mlirGenFunctionLikeDeclaration(functionGenericTypeInfo->functionDeclaration, funcGenContext);
            // (a library call inside it was refused at the program's line: #2025)
            if (mlir::failed(result) && !libraryCallRefused)
            {
                emitError(location) << TSLANG_CODE(20531) << "can't instantiate specialized function.";
                return mlir::failure();
            }

            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            // nothing was instantiated (the receiver gave no type arguments, e.g. a generic arrow stored in
            // a `let`/`var` with no declared type): it stays generic, which only a `const` can hold
            if (!specFuncOp)
            {
                emitError(currValue.getLoc()) << TSLANG_CODE(20528) << "generic function should be used in 'const' variable declaration.";
                return mlir::failure();
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! fixing spec. func: " << specFuncName << " type: ["
                                    << specFuncOp.getFunctionType() << "\n";);

            // update symbolref
            currValue.setType(specFuncOp.getFunctionType());
            if (functionName != specFuncName)
            {
                symbolOp.setIdentifier(specFuncName);
            }

            if (createBoundFunctionOp)
            {
                auto funcType = specFuncOp.getFunctionType();
                // fix create bound if any
                mlir::TypeSwitch<mlir::Type>(createBoundFunctionOp.getType())
                    .template Case<mlir_ts::BoundFunctionType>([&](auto boundFunc) {
                        functionRefValue.setType(getBoundFunctionType(funcType));
                    })
                    .template Case<mlir_ts::HybridFunctionType>([&](auto hybridFuncType) {
                        functionRefValue.setType(
                            mlir_ts::HybridFunctionType::get(builder.getContext(), funcType));
                    })
                    .Default([&](auto type) {
                        // a CreateBoundFunctionOp's result can only ever be BoundFunctionType or
                        // HybridFunctionType by construction, both handled above; fail cleanly
                        // instead of crashing if that ever stops being true.
                        emitError(location) << TSLANG_CODE(20532) << "unsupported bound function type: " << to_print(type);
                    });
            }

            symbolOp->removeAttr(GENERIC_ATTR_NAME);

            builder.setInsertionPoint(symbolOp);

            // TODO: append captures vars to generic arrow function
            auto newOpWithCapture = resolveFunctionWithCapture(
                location, StringRef(specFuncName), specFuncOp.getFunctionType(), mlir::Value(), false, genContext);
            // (what it captures is not known here)
            if (!newOpWithCapture)
            {
                emitError(location) << TSLANG_CODE(20531) << "can't instantiate specialized function.";
                return mlir::failure();
            }

            if (!newOpWithCapture.getDefiningOp<mlir_ts::SymbolRefOp>())
            {
                // symbolOp will be removed as unsed
                LLVM_DEBUG(llvm::dbgs() << "\n!! newOpWithCapture: " << newOpWithCapture << "\n";);
                return newOpWithCapture;
            }
            else
            {
                // newOpWithCapture will be removed as unsed
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::appendInferredTypes(mlir::Location location,
                                            llvm::SmallVector<TypeParameterDOM::TypePtr> &typeParams,
                                            StringMap<mlir::Type> &inferredTypes, IsGeneric &anyNamedGenericType,
                                            GenContext &genericTypeGenContext,
                                            bool arrayMerge, bool noExtendsTest)
    {
        for (auto &pair : inferredTypes)
        {
            // find typeParam
            auto typeParamName = pair.getKey();
            auto inferredType = pair.getValue();
            // (V of `(v: T) => V` given a function that returns nothing is undefined, what a call of it gives: a variable or an
            // element of a `void` can't be made, #2317)
            if (isa_and_nonnull<mlir_ts::VoidType>(inferredType))
            {
                inferredType = getUndefinedType();
            }

            auto found = std::find_if(typeParams.begin(), typeParams.end(),
                                      [&](auto &paramItem) { return paramItem->getName() == typeParamName; });
            if (found == typeParams.end())
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! can't find : " << typeParamName << " in type params: " << "\n";);
                LLVM_DEBUG(for (auto typeParam : typeParams) llvm::dbgs() << "\t!! type param: " << typeParam->getName() << "\n";);

                // experiment
                //auto typeParameterDOM = std::make_shared<TypeParameterDOM>(typeParamName.str());
                //genericTypeGenContext.typeParamsWithArgs[typeParamName] = {typeParameterDOM, inferredType};
                
                //return mlir::failure();
                // just ignore it
                continue;
            }

            auto typeParam = (*found);

            // what one argument takes and another gives: T is what is given, where the callback can be given that (#2950, #2956)
            auto fromCallback = inferredFromCallback.contains(typeParamName);
            auto known = genericTypeGenContext.typeParamsWithArgs.find(typeParamName);
            auto isKnown = known != genericTypeGenContext.typeParamsWithArgs.end() && known->getValue().second
                && !isa<mlir_ts::NamedGenericType>(known->getValue().second);
            if (isKnown && !arrayMerge && inferredType && !isa<mlir_ts::NamedGenericType>(inferredType)
                && known->getValue().second != inferredType)
            {
                auto knownType = known->getValue().second;
                auto knownFromCallback = typeParamsFromCallbacks.contains(typeParamName);
                // (`[[1, 2], [3]]` given with a `(v: number[] | string) => ...`: its integers are numbers, #2090)
                auto arrayOfNumbersIn = [&](mlir::Type integers, mlir::Type taken) {
                    auto takenUnion = dyn_cast<mlir_ts::UnionType>(taken);
                    auto types = takenUnion ? takenUnion.getTypes() : ArrayRef<mlir::Type>();
                    auto found = llvm::find_if(types, [&](mlir::Type type) { return mth.arrayIntegersWiden(integers, type); });
                    return found == types.end() ? mlir::Type() : *found;
                };
                if (auto numbers = fromCallback && !knownFromCallback ? arrayOfNumbersIn(knownType, inferredType) : mlir::Type())
                {
                    inferredType = numbers;
                }
                else if (auto numbers = !fromCallback && knownFromCallback ? arrayOfNumbersIn(inferredType, knownType) : mlir::Type())
                {
                    known->getValue().second = inferredType = numbers;
                }

                // (`pair(new Dog(), new Animal())`: the base is both)
                auto bothGivenClasses = !fromCallback && !knownFromCallback && isa<mlir_ts::ClassType>(knownType)
                    && isa<mlir_ts::ClassType>(inferredType);
                if (fromCallback && !knownFromCallback ? givenFitsCallbackParameter(knownType, inferredType)
                                                       : bothGivenClasses && givenFitsCallbackParameter(inferredType, knownType))
                {
                    inferredType = knownType;
                }
                else if (!fromCallback && knownFromCallback ? givenFitsCallbackParameter(inferredType, knownType)
                                                            : bothGivenClasses && givenFitsCallbackParameter(knownType, inferredType))
                {
                    known->getValue().second = inferredType;
                }
            }

            if (!fromCallback)
            {
                typeParamsFromCallbacks.erase(typeParamName);
            }
            else if (!isKnown)
            {
                typeParamsFromCallbacks.insert(typeParamName);
            }

            // we need to find out type and constrains is not allowing to do it
            auto [result, hasAnyNamedGenericType] =
                zipTypeParameterWithArgument(location, genericTypeGenContext.typeParamsWithArgs, typeParam,
                                             inferredType, noExtendsTest, genericTypeGenContext, true, arrayMerge);
            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            if (hasAnyNamedGenericType == IsGeneric::True)
            {
                anyNamedGenericType = hasAnyNamedGenericType;
            }
        }

        return mlir::success();
    }

    // `xs.sort((a: number, b: number) => a - b)` of an array of integers (`const xs = [3, 1, 2]`): T is what the array holds, and
    // the function given is called with each made a number (castFunctionToFunction's adapter). T made a number by it, the array
    // was converted into one of numbers, and that copy was sorted (#2802). Where a T goes out of the function given, it is what
    // the function says. The library's others change no array: a copy of numbers is as good there, and its calls are direct
    void MLIRGenImpl::keepElementOfArrayGiven(mlir::Type paramType, GenericFunctionInfo::TypePtr functionGenericTypeInfo,
                                              StringMap<mlir::Type> &inferredTypes, const GenContext &genContext)
    {
        auto declaration = functionGenericTypeInfo->functionDeclaration;
        if (inferredTypes.empty() || !declaration || !paramType || !mth.isAnyFunctionType(paramType)
            || (isLocationInDefaultLib(loc(declaration)) && !functionGenericTypeInfo->name.ends_with(".sort")))
        {
            return;
        }

        SmallVector<std::string> kept;
        for (auto &inferred : inferredTypes)
        {
            auto name = inferred.getKey();
            auto known = genContext.typeParamsWithArgs.find(name);
            if (!isa_and_nonnull<mlir_ts::NumberType>(inferred.getValue()) || known == genContext.typeParamsWithArgs.end()
                || !isa_and_nonnull<mlir::IntegerType, mlir::IndexType>(known->getValue().second))
            {
                continue;
            }

            auto isElementOfArray = llvm::any_of(declaration->parameters, [&](ParameterDeclaration parameter) {
                if (!parameter->type || parameter->type != SyntaxKind::ArrayType)
                {
                    return false;
                }

                auto element = parameter->type.as<ArrayTypeNode>()->elementType;
                return element == SyntaxKind::TypeReference
                    && element.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                    && MLIRHelper::getName(element.as<TypeReferenceNode>()->typeName.as<Identifier>()) == name;
            });
            auto givesOneBack = false;
            if (auto resultType = mth.getReturnTypeFromFuncRef(paramType))
            {
                mth.forEachTypes(resultType, [&](mlir::Type type) {
                    auto namedGeneric = dyn_cast_or_null<mlir_ts::NamedGenericType>(type);
                    givesOneBack = givesOneBack || (namedGeneric && namedGeneric.getName().getValue() == name);
                    return !givesOneBack;
                });
            }

            if (isElementOfArray && !givesOneBack)
            {
                kept.push_back(name.str());
            }
        }

        for (auto &name : kept)
        {
            inferredTypes.erase(name);
        }
    }

    std::pair<mlir::LogicalResult, bool> MLIRGenImpl::resolveGenericParamFromFunctionCall(mlir::Location location, mlir::Type paramType, mlir::Value argOp, int paramIndex,
        GenericFunctionInfo::TypePtr functionGenericTypeInfo, IsGeneric &anyNamedGenericType,  GenContext &genericTypeGenContext)
    {
        if (paramType == argOp.getType())
        {
            return {mlir::success(), true};
        }

        StringMap<mlir::Type> inferredTypes;

        // a generic function given for a parameter that is a type parameter itself (`wrap<X>(x: X)` given
        // `<T>(x: T) => x`, TSLANG 94): X is the function with `any` for its own type parameters, which it is
        // instantiated as where it is given (a value of a type parameter can't stay generic). Its type with T
        // in it was taken for X: "can't find type by name: T".
        if (isa<mlir_ts::NamedGenericType>(paramType) && isGenericFunctionReference(argOp))
        {
            // (the instance's own type: the receiver it is made for says no result, which is found from its body)
            auto instantiated = instantiateGenericFunctionWithAny(location, argOp, genericTypeGenContext);
            if (instantiated && V(instantiated) && !isGenericFunctionReference(V(instantiated)))
            {
                inferType(location, paramType, V(instantiated).getType(), inferredTypes, genericTypeGenContext);
                if (mlir::failed(appendInferredTypes(location, functionGenericTypeInfo->typeParams, inferredTypes,
                                                     anyNamedGenericType, genericTypeGenContext, false, true)))
                {
                    return {mlir::failure(), true};
                }

                return {mlir::success(), true};
            }
        }

        // (`JSON.stringify(x)` of an `x: never`: a call never made, of a T no value is of, #3006)
        inferType(location, paramType, isa<mlir_ts::NeverType>(argOp.getType()) ? mlir::Type(getAnyType()) : argOp.getType(),
                  inferredTypes, genericTypeGenContext);
        keepElementOfArrayGiven(paramType, functionGenericTypeInfo, inferredTypes, genericTypeGenContext);
        if (mlir::failed(appendInferredTypes(location, functionGenericTypeInfo->typeParams, inferredTypes, anyNamedGenericType,
                                                genericTypeGenContext, false, true)))
        {
            return {mlir::failure(), true};
        }

        if (isGenericFunctionReference(argOp))
        {
            GenContext typeGenContext(genericTypeGenContext);
            typeGenContext.dummyRun = true;
            // a type parameter not inferred yet (`U` of `map<T, U>(items: T[], f: (x: T) => U)` given `identity`)
            // stays itself, so the parameter's type is `(x: number) => U` and the argument infers it; it was
            // "can't find type by name: U"
            for (auto &typeParam : functionGenericTypeInfo->typeParams)
            {
                if (!typeGenContext.typeParamsWithArgs.count(typeParam->getName()))
                {
                    typeGenContext.typeParamsWithArgs[typeParam->getName()] =
                        std::make_pair(typeParam, getNamedGenericType(typeParam->getName()));
                }
            }

            auto recreatedFuncType = instantiateSpecializedFunctionTypeHelper(
                location, functionGenericTypeInfo->functionDeclaration, mlir::Type(), false,
                typeGenContext);
            if (!recreatedFuncType)
            {
                // next param
                return {mlir::failure(), true};
            }

            LLVM_DEBUG(llvm::dbgs()
                            << "\n!! instantiate specialized  type function: '"
                            << functionGenericTypeInfo->name << "' type: " << recreatedFuncType << "\n";);

            auto recreatedParamType = mth.getParamFromFuncRef(recreatedFuncType, paramIndex);

            LLVM_DEBUG(llvm::dbgs()
                            << "\n!! param type for arrow func[" << paramIndex << "]: " << recreatedParamType << "\n";);

            // `xs.reduce((a, b) => a + b, 0)`: V is known from the integer literal alone, an s32, and the arrow was given
            // it for its result, so each sum of fractions was cut to an integer (#1672). The arrow's own result says
            // what V is, with an s32 for the V it takes: a number, or an integer, which V stays
            if (auto resultName = dyn_cast_or_null<mlir_ts::NamedGenericType>(
                    mth.isAnyFunctionType(paramType) ? mth.getReturnTypeFromFuncRef(paramType) : mlir::Type()))
            {
                auto &typeParams = genericTypeGenContext.typeParamsWithArgs;
                auto found = typeParams.find(resultName.getName().getValue());
                auto literalType = found != typeParams.end() ? dyn_cast_or_null<mlir_ts::LiteralType>(found->getValue().second)
                                                             : mlir_ts::LiteralType();
                if (literalType && isa<mlir::IntegerType>(literalType.getElementType()))
                {
                    SmallVector<mlir::Type> inputs;
                    for (auto input : mth.getParamsFromFuncRef(recreatedParamType))
                    {
                        inputs.push_back(input == literalType ? mth.wideStorageType(input) : input);
                    }

                    auto openType = mlir_ts::HybridFunctionType::get(
                        builder.getContext(), inputs, {mlir::Type(resultName)}, false);
                    GenContext openGenContext(genericTypeGenContext);
                    openGenContext.typeParamsWithArgs[resultName.getName().getValue()] =
                        std::make_pair(found->getValue().first, mlir::Type(resultName));
                    auto ownType = instantiateSpecializedFunctionTypeHelper(location, argOp, openType, true, openGenContext);
                    auto ownResult = ownType ? mth.getReturnTypeFromFuncRef(ownType) : mlir::Type();
                    if (ownResult && isa<mlir_ts::NumberType, mlir::FloatType>(ownResult))
                    {
                        found->getValue().second = getNumberType();
                        inputs.clear();
                        for (auto input : mth.getParamsFromFuncRef(recreatedParamType))
                        {
                            inputs.push_back(input == literalType ? mlir::Type(getNumberType()) : input);
                        }

                        recreatedParamType = mlir_ts::HybridFunctionType::get(
                            builder.getContext(), inputs, {mlir::Type(getNumberType())}, false);
                    }
                }
            }

            auto capturesFirst = false;
            auto newArrowFuncType = instantiateSpecializedFunctionTypeHelper(location, argOp, recreatedParamType,
                                                                                true, genericTypeGenContext, &capturesFirst);

            LLVM_DEBUG(llvm::dbgs() << "\n!! instantiate specialized arrow type function: "
                                    << newArrowFuncType << "\n";);

            if (!newArrowFuncType)
            {
                return {mlir::failure(), true};
            }

            // ...and so does the arrow's type built again here: bound already, or a closure whose
            // captures were just discovered (the arrow still a bare generic reference), it has them as its
            // first input, which paired with `T` made it `T | captures` - in an order of the members' type
            // addresses, so the arrow's parameter was taken for its captures in some runs and not others
            if (auto funcType = dyn_cast<mlir_ts::FunctionType>(newArrowFuncType);
                funcType && (argOp.getDefiningOp<mlir_ts::CreateBoundFunctionOp>() || capturesFirst) &&
                funcType.getNumInputs() > 0)
            {
                newArrowFuncType = mlir_ts::FunctionType::get(builder.getContext(), funcType.getInputs().drop_front(),
                                                              funcType.getResults(), funcType.isVarArg());
            }

            // infer second type when ArrowType is fully built
            StringMap<mlir::Type> inferredTypes;
            inferType(location, paramType, newArrowFuncType, inferredTypes, genericTypeGenContext);
            if (mlir::failed(appendInferredTypes(location, functionGenericTypeInfo->typeParams, inferredTypes, anyNamedGenericType,
                                                    genericTypeGenContext, false, true)))
            {
                return {mlir::failure(), false};
            }
        }

        return {mlir::success(), true};
    }

    mlir::LogicalResult MLIRGenImpl::resolveGenericParamsFromFunctionCall(mlir::Location location,
                                                             GenericFunctionInfo::TypePtr functionGenericTypeInfo,
                                                             NodeArray<TypeNode> typeArguments,
                                                             bool skipThisParam,
                                                             IsGeneric &anyNamedGenericType,
                                                             GenContext &genericTypeGenContext,
                                                             const ReferenceScope &referredIn,
                                                             const GenContext &callerGenContext)
    {
        // (this call's own: its arguments may hold such calls)
        llvm::StringSet<> typeParamsOfThisCall;
        std::swap(typeParamsOfThisCall, typeParamsFromCallbacks);
        auto restoreTypeParams = llvm::make_scope_exit([&] { std::swap(typeParamsOfThisCall, typeParamsFromCallbacks); });

        // add provided type arguments, ignoring defaults
        auto typeParams = functionGenericTypeInfo->typeParams;
        // `xs.reduce<Record<string, number>>(f, {})` of `reduce<T, V = T>(this: T[], ...)`: T is the array's, which the call
        // has before the dot; the types given are for those after it, as TypeScript's `reduce<U>` has them (#1610)
        if (typeArguments && typeArguments.size() < typeParams.size() && functionGenericTypeInfo->funcOp
            && !functionGenericTypeInfo->funcOp->getParams().empty()
            && functionGenericTypeInfo->funcOp->getParams().front()->getName() == THIS_NAME)
        {
            llvm::StringSet<> ofThis;
            mth.forEachTypes(functionGenericTypeInfo->funcOp->getParams().front()->getType(), [&](mlir::Type type) {
                if (auto namedGeneric = dyn_cast_or_null<mlir_ts::NamedGenericType>(type))
                {
                    ofThis.insert(namedGeneric.getName().getValue());
                }

                return true;
            });
            llvm::SmallVector<TypeParameterDOM::TypePtr> others;
            llvm::copy_if(typeParams, std::back_inserter(others), [&](auto &typeParam) { return !ofThis.contains(typeParam->getName()); });
            if (others.size() >= typeArguments.size())
            {
                typeParams = others;
            }
        }

        llvm::StringSet<> givenNames;
        if (typeArguments)
        {
            for (auto &typeParam : llvm::ArrayRef<TypeParameterDOM::TypePtr>(typeParams).take_front(typeArguments.size()))
            {
                givenNames.insert(typeParam->getName());
            }

            // the types written are the caller's: `xs.reduce<T | undefined>(f, undefined)` in a `last<T>` names the
            // caller's T, not reduce's own (whose T is the array's) - V was taken for `undefined` alone (#1879)
            auto [result, hasAnyNamedGenericType] = zipTypeParametersWithArgumentsNoDefaults(
                location, typeParams, typeArguments, genericTypeGenContext.typeParamsWithArgs, callerGenContext, referredIn);
            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            if (hasAnyNamedGenericType == IsGeneric::True)
            {
                anyNamedGenericType = hasAnyNamedGenericType;
            }
        }

        // (a type argument written is what it says, whatever the arguments are: `reduce<Record<string, number>>(f, {})`)
        auto givenTypes = typeArguments ? genericTypeGenContext.typeParamsWithArgs
                                        : llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>>();
        auto keepGivenTypes = [&]() {
            for (auto &given : givenTypes)
            {
                auto givenType = std::get<1>(given.getValue());
                if (givenType && !mth.isGenericType(givenType) && givenNames.contains(given.getKey()))
                {
                    genericTypeGenContext.typeParamsWithArgs[given.getKey()] = given.getValue();
                }
            }
        };

        // TODO: investigate, in [...].reduce, lambda function does not have funcOp, why?
        auto funcOp = functionGenericTypeInfo->funcOp;
        assert(funcOp);
        if (funcOp)
        {
            // TODO: we have func params.
            for (auto paramInfo : funcOp->getParams())
            {
                paramInfo->processed = false;
            }

            auto callOpsCount = genericTypeGenContext.callOperands.size();
            auto totalProcessed = 0;
            // an arrow of untyped parameters is given what the other arguments say of its type parameters, as in TypeScript:
            // `xs.reduce((a, x) => ({ ...a, n: a.n + x }), { n: 0, s: "" })` was asked first, and spread an `a` of no type (#2992)
            llvm::SmallPtrSet<void *, 4> putOff;
            auto waitsForOthers = [&](mlir::Type paramType, int paramIndex) {
                if (!mth.isAnyFunctionType(paramType) || !isGenericFunctionReference(genericTypeGenContext.callOperands[paramIndex]))
                {
                    return false;
                }

                // (one that says its type, `(a: any, k) => a[k]`, does not wait to be told)
                auto callbackInfo = genericFunctionOf(genericTypeGenContext.callOperands[paramIndex]);
                auto saysType = [&](size_t index) {
                    return callbackInfo && callbackInfo->functionDeclaration && index < callbackInfo->functionDeclaration->parameters.size()
                        && callbackInfo->functionDeclaration->parameters[index]->type;
                };
                llvm::StringSet<> unknown;
                for (auto [index, input] : llvm::enumerate(mth.getParamsFromFuncRef(paramType)))
                {
                    if (saysType(index))
                    {
                        continue;
                    }

                    mth.forEachTypes(input, [&](mlir::Type type) {
                        if (auto namedGeneric = dyn_cast_or_null<mlir_ts::NamedGenericType>(type);
                            namedGeneric && !genericTypeGenContext.typeParamsWithArgs.count(namedGeneric.getName().getValue()))
                        {
                            unknown.insert(namedGeneric.getName().getValue());
                        }

                        return true;
                    });
                }

                auto params = ArrayRef<FunctionParamDOM::TypePtr>(funcOp->getParams()).drop_front(skipThisParam ? 1 : 0);
                for (size_t index = paramIndex + 1; !unknown.empty() && index < params.size() && index < callOpsCount; index++)
                {
                    auto saysOne = false;
                    mth.forEachTypes(params[index]->getType(), [&](mlir::Type type) {
                        auto namedGeneric = dyn_cast_or_null<mlir_ts::NamedGenericType>(type);
                        saysOne = saysOne || (namedGeneric && unknown.contains(namedGeneric.getName().getValue()));
                        return !saysOne;
                    });
                    if (saysOne && !params[index]->processed && !isGenericFunctionReference(genericTypeGenContext.callOperands[index]))
                    {
                        return true;
                    }
                }

                return false;
            };
            do
            {
                auto paramIndex = -1;
                auto processed = 0;
                auto putOffNow = false;
                auto startParamIndex = skipThisParam ? 1 : 0;
                auto skipCount = startParamIndex;
                for (auto paramInfo : funcOp->getParams())
                {
                    if (skipCount-- > 0)
                    {
                        continue;
                    }

                    paramIndex++;
                    if (paramInfo->processed)
                    {
                        continue;
                    }

                    auto paramType = paramInfo->getType();

                    if (callOpsCount <= paramIndex)
                    {
                        // there is no more ops; mark processed so the param is counted once -
                        // recounting it every round inflated totalProcessed past the termination
                        // equality below and spun the loop into the "loop detected" guard
                        if (paramInfo->getIsOptional() || isa<mlir_ts::OptionalType>(paramType))
                        {
                            paramInfo->processed = true;
                            processed++;
                            continue;
                        }

                        if (paramInfo->getIsMultiArgsParam())
                        {
                            paramInfo->processed = true;
                            processed++;
                            continue;
                        }

                        break;
                    }

                    auto argOp = genericTypeGenContext.callOperands[paramIndex];

                    LLVM_DEBUG(llvm::dbgs()
                        << "\n!! resolving param for generic function: '"
                        << functionGenericTypeInfo->name << "'\n\t parameter #" << paramIndex << " type: [ " << paramType << " ] \n\t argument type: [ " << argOp.getType() << " ]\n";);

                    if (!paramInfo->getIsMultiArgsParam())
                    {
                        if (waitsForOthers(paramType, paramIndex) && putOff.insert(paramInfo.get()).second)
                        {
                            putOffNow = true;
                            continue;
                        }

                        auto [result, cont] = resolveGenericParamFromFunctionCall(
                            location, paramType, argOp, paramIndex + startParamIndex, functionGenericTypeInfo, anyNamedGenericType, genericTypeGenContext);
                        keepGivenTypes();
                        if (mlir::succeeded(result))
                        {
                            paramInfo->processed = true;
                            processed++;
                        }
                        else if (!cont)
                        {
                            return mlir::failure();
                        }
                    }
                    else
                    {
                        // a rest parameter whose type parameter is a tuple already (inferred from a function given
                        // for `(...args: A) => T`, TSLANG 184) with as many elements as there are arguments: the
                        // arguments are cast to it at the call, not inferred again as an array of their union
                        if (auto namedGeneric = dyn_cast<mlir_ts::NamedGenericType>(paramType))
                        {
                            auto found = genericTypeGenContext.typeParamsWithArgs.find(namedGeneric.getName().getValue());
                            auto tupleType = found != genericTypeGenContext.typeParamsWithArgs.end()
                                ? dyn_cast_or_null<mlir_ts::TupleType>(found->getValue().second)
                                : mlir_ts::TupleType();
                            if (tupleType && tupleType.size() == callOpsCount - paramIndex)
                            {
                                paramInfo->processed = true;
                                processed++;
                                continue;
                            }
                        }

                        // (`pipe(add(1), x => x * x)` of a `pipe<T>(...fs: ((x: T) => T)[])`: the functions whose types are
                        // known say what T is, and the untyped arrow is given it, as TypeScript does, #2348)
                        auto operandsGiven = ArrayRef<mlir::Value>(genericTypeGenContext.callOperands).drop_front(paramIndex);
                        auto someAreTyped = llvm::any_of(operandsGiven, [&](mlir::Value operand) { return !isGenericFunctionReference(operand); });

                        struct ArrayInfo arrayInfo{};
                        for (auto varArgIndex = paramIndex; varArgIndex < callOpsCount; varArgIndex++)
                        {
                            auto argOp = genericTypeGenContext.callOperands[varArgIndex];
                            if (someAreTyped && isGenericFunctionReference(argOp))
                            {
                                continue;
                            }

                            accumulateArrayItemType(location, argOp.getType(), arrayInfo);                            
                        }

                        mlir::Type arrayType = getArrayType(arrayInfo.accumulatedArrayElementType);
                        // an array spread as the rest parameter itself (`a.concat(...parts)`, processOperandSpreadElement):
                        // its type is the parameter's, not one of its elements' (#1948)
                        if (callOpsCount - paramIndex == 1
                            && isSpreadRestOperand(genericTypeGenContext.callOperands[paramIndex]))
                        {
                            arrayType = genericTypeGenContext.callOperands[paramIndex].getType();
                        }

                        // `tuple(1, "a", true)` of `<T extends unknown[]>(...a: T): T`: T is the tuple of the arguments, as
                        // TypeScript infers it, where they are of different types and the function gives a T back (#2159).
                        // (One that gives none back keeps the array of their union, whose methods its body may call)
                        else if (auto namedGeneric = dyn_cast<mlir_ts::NamedGenericType>(paramType);
                                 namedGeneric && isa<mlir_ts::UnionType>(arrayInfo.accumulatedArrayElementType)
                                 && functionGenericTypeInfo->functionDeclaration && functionGenericTypeInfo->functionDeclaration->type)
                        {
                            auto givesBack = false;
                            auto typeParamName = namedGeneric.getName().getValue();
                            FilterVisitorAST<Identifier> namesVisitor(SyntaxKind::Identifier, [&](Identifier name) {
                                givesBack |= MLIRHelper::getName(name) == typeParamName;
                            });
                            namesVisitor.visit(functionGenericTypeInfo->functionDeclaration->type);
                            auto operands = ArrayRef<mlir::Value>(genericTypeGenContext.callOperands).drop_front(paramIndex);
                            if (givesBack && llvm::none_of(operands, [&](mlir::Value operand) { return isSpreadRestOperand(operand); }))
                            {
                                SmallVector<mlir_ts::FieldInfo> fields;
                                for (auto operand : operands)
                                {
                                    fields.push_back({mlir::Attribute(), mth.wideStorageType(mth.stripLiteralType(operand.getType())), false,
                                                      mlir_ts::AccessLevel::Public});
                                }

                                arrayType = getTupleType(fields);
                            }
                        }

                        StringMap<mlir::Type> inferredTypes;
                        inferType(location, paramType, arrayType, inferredTypes, genericTypeGenContext);
                        if (mlir::failed(appendInferredTypes(location, functionGenericTypeInfo->typeParams, inferredTypes, anyNamedGenericType,
                                                                genericTypeGenContext, true)))
                        {
                            return mlir::failure();
                        }                        

                        paramInfo->processed = true;
                        processed++;
                    }
                }

                if (processed == 0 && !putOffNow)
                {
                    // no progress in a full round: some params (e.g. a callback typed by a
                    // type param that only gets its value from a default) can't be inferred
                    // here; the default zipping and the completeness check below decide
                    // whether that is an error
                    break;
                }

                totalProcessed += processed;

                if (totalProcessed == funcOp->getParams().size() - startParamIndex)
                {
                    break;
                }

                if (totalProcessed > funcOp->getParams().size() + 100)
                {
                    // defensive only: with params counted exactly once this is unreachable
                    emitError(location) << TSLANG_CODE(20533) << "loop detected.";
                    return mlir::failure();
                }
            } while (true);
        }

        // add default params if not provided
        auto [resultDefArg, hasNamedGenericType] = zipTypeParametersWithDefaultArguments(
            location, typeParams, typeArguments, genericTypeGenContext.typeParamsWithArgs, genericTypeGenContext, referredIn);
        if (mlir::failed(resultDefArg))
        {
            return mlir::failure();
        }

        if (hasNamedGenericType == IsGeneric::True)
        {
            anyNamedGenericType = hasNamedGenericType;
        }

        // A type parameter nothing gives a type (`compare((): number => 0)` for `compare<T>(f?: () => T, x?: T)`,
        // `[].map(...)`): as TypeScript's inference does, its constraint, else what nothing is known of - `any`
        // here, as an erased instantiation takes (instantiateErasedGenericFunction). It failed with "not all
        // types could be inferred".
        if (genericTypeGenContext.typeParamsWithArgs.size() < typeParams.size())
        {
            for (auto &typeParam : typeParams)
            {
                if (genericTypeGenContext.typeParamsWithArgs.count(typeParam->getName()))
                {
                    continue;
                }

                mlir::Type uninferredType;
                if (typeParam->hasConstraint())
                {
                    auto savedErrorMessagesCount = genericTypeGenContext.postponedMessages ? genericTypeGenContext.postponedMessages->size() : 0;
                    uninferredType = getType(typeParam->getConstraint(), genericTypeGenContext);
                    if (genericTypeGenContext.postponedMessages)
                    {
                        rollbackPostponedErrorMessages(genericTypeGenContext.postponedMessages, savedErrorMessagesCount);
                    }

                    if (uninferredType && mth.isGenericType(uninferredType))
                    {
                        uninferredType = mlir::Type();
                    }
                }

                genericTypeGenContext.typeParamsWithArgs[typeParam->getName()] =
                    std::make_pair(typeParam, uninferredType ? uninferredType : mlir::Type(getAnyType()));
            }
        }

        // TODO: check if all typeParams are there
        if (genericTypeGenContext.typeParamsWithArgs.size() < typeParams.size())
        {
            // no resolve needed, this type without param
            emitError(location) << TSLANG_CODE(20534) << "not all types could be inferred";
            return mlir::failure();
        }

        return mlir::success();
    }

    // whether a parameter of the function is of a mapped type over the type parameter, `{ [P in K]: T }` or an array of it
    bool MLIRGenImpl::isKeysOfMappedParameter(GenericFunctionInfo::TypePtr functionGenericTypeInfo, StringRef typeParamName)
    {
        auto funcType = functionGenericTypeInfo->funcType;
        return funcType && llvm::any_of(funcType.getInputs(), [&](mlir::Type input) {
            auto type = mth.stripOptionalType(input);
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
            {
                type = arrayType.getElementType();
            }

            auto mappedType = dyn_cast<mlir_ts::MappedType>(type);
            auto keysType = mappedType ? dyn_cast<mlir_ts::NamedGenericType>(mappedType.getConstrainType()) : mlir_ts::NamedGenericType();
            return keysType && keysType.getName().getValue() == typeParamName;
        });
    }

    std::tuple<mlir::LogicalResult, mlir_ts::FunctionType, std::string> MLIRGenImpl::instantiateErasedGenericFunction(
        mlir::Location location, StringRef name, const GenContext &genContext)
    {
        auto functionGenericTypeInfo = getGenericFunctionInfoByFullName(name);
        if (!functionGenericTypeInfo)
        {
            emitError(location) << TSLANG_CODE(20529) << "can't find information about generic function. " << name;
            return {mlir::failure(), mlir_ts::FunctionType(), ""};
        }

        MLIRNamespaceGuard ng(currentNamespace);
        currentNamespace = functionGenericTypeInfo->elementNamespace;

        SourceFileScope sourceFileScope(*this, functionGenericTypeInfo->sourceFile, functionGenericTypeInfo->fileName, functionGenericTypeInfo->writtenIn);
        // the generic sees the locals of no function it is not declared in (TSLANG_ISSUES 30)
        MLIRValueGuard<bool> isolateGuard(isolateGeneratedBodies);
        isolateGeneratedBodies = !functionGenericTypeInfo->declaredInFunction;
        NoFieldCopyScope noFieldCopyScope(isolateGeneratedBodies);

        GenContext genericTypeGenContext(genContext);
        genericTypeGenContext.specialization = true;
        genericTypeGenContext.instantiateSpecializedFunction = true;
        genericTypeGenContext.typeParamsWithArgs = functionGenericTypeInfo->typeParamsWithArgs;
        genericTypeGenContext.thisType = functionGenericTypeInfo->thisType;
        genericTypeGenContext.thisClassType = functionGenericTypeInfo->thisClassType;
        for (auto &typeParam : functionGenericTypeInfo->typeParams)
        {
            genericTypeGenContext.typeParamsWithArgs[typeParam->getName()] = std::make_pair(typeParam, getAnyType());
        }

        auto [anyFullName, anyName] = getNameOfFunction(functionGenericTypeInfo->functionDeclaration, genericTypeGenContext);
        if (functionGenericTypeInfo->processing.contains(anyFullName))
        {
            if (auto funcType = lookupFunctionTypeMap(anyFullName))
            {
                return {mlir::success(), funcType, anyFullName};
            }

            emitError(location) << TSLANG_CODE(20535) << "can't instantiate '" << name << "' with 'any' while it is being instantiated";
            return {mlir::failure(), mlir_ts::FunctionType(), ""};
        }

        mlir::OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(theModule.getBody());

        functionGenericTypeInfo->processing.insert(anyFullName);
        auto [result, funcOp, funcName, isGeneric] =
            mlirGenFunctionLikeDeclaration(functionGenericTypeInfo->functionDeclaration, genericTypeGenContext);
        functionGenericTypeInfo->processing.erase(anyFullName);
        if (mlir::failed(result) || !funcOp)
        {
            return {mlir::failure(), mlir_ts::FunctionType(), ""};
        }

        functionGenericTypeInfo->processed = true;
        return {mlir::success(), funcOp.getFunctionType(), funcName};
    }

    std::tuple<mlir::LogicalResult, mlir_ts::FunctionType, std::string> MLIRGenImpl::instantiateSpecializedFunction(
        mlir::Location location, StringRef name, NodeArray<TypeNode> typeArguments, bool skipThisParam, 
        SmallVector<mlir::Value, 4> &operands, const GenContext &genContext)
    {
        if (instantiationTooDeep(location))
        {
            return {mlir::failure(), mlir_ts::FunctionType(), ""};
        }

        MLIRValueGuard<int> instantiationDepthGuard(instantiationDepth, instantiationDepth + 1);
        SmallVector<FoundArrow> arrows;
        MLIRValueGuard<SmallVector<FoundArrow> *> arrowsGuard(arrowsOfCall);
        arrowsOfCall = &arrows;

        auto referredIn = currentReferenceScope();

        // local copy so the 'this'-type override below stays scoped to this instantiation
        GenContext instantiateGenContext(genContext);
        // (a generic function is not the constructor it is instantiated in: the fields that constructor has still to set
        // were set in its body - `constructor(public rows: number, public d = new Array(3).fill(0))` set the array's
        // `rows`, #2015, as a generic class's did, #1756)
        instantiateGenContext.generatedStatements.clear();

        auto functionGenericTypeInfo = getGenericFunctionInfoByFullName(name);
        if (functionGenericTypeInfo)
        {
            if (functionGenericTypeInfo->functionDeclaration == SyntaxKind::ArrowFunction
                || functionGenericTypeInfo->functionDeclaration == SyntaxKind::FunctionExpression)
            {
                // we need to avoid wrong redeclaration of arrow functions (when thisType is provided it will add THIS parameter as first)
                instantiateGenContext.thisType = nullptr;
            }

            MLIRNamespaceGuard ng(currentNamespace);
            currentNamespace = functionGenericTypeInfo->elementNamespace;

            SourceFileScope sourceFileScope(*this, functionGenericTypeInfo->sourceFile, functionGenericTypeInfo->fileName, functionGenericTypeInfo->writtenIn);
            // the generic sees the locals of no function it is not declared in (TSLANG_ISSUES 30)
            MLIRValueGuard<bool> isolateGuard(isolateGeneratedBodies);
            isolateGeneratedBodies = !functionGenericTypeInfo->declaredInFunction;
            NoFieldCopyScope noFieldCopyScope(isolateGeneratedBodies);

            auto anyNamedGenericType = IsGeneric::False;

            // step 1, add type arguments first
            GenContext genericTypeGenContext(instantiateGenContext);
            genericTypeGenContext.specialization = true;
            genericTypeGenContext.instantiateSpecializedFunction = true;
            genericTypeGenContext.typeParamsWithArgs = functionGenericTypeInfo->typeParamsWithArgs;
            genericTypeGenContext.thisType = functionGenericTypeInfo->thisType; // to support methods
            genericTypeGenContext.thisClassType = functionGenericTypeInfo->thisClassType; // to support methods

            auto typeParams = functionGenericTypeInfo->typeParams;
            if (typeArguments && typeParams.size() == typeArguments.size())
            {
                // create typeParamsWithArgs from typeArguments
                auto [result, hasAnyNamedGenericType] = zipTypeParametersWithArguments(
                    location, typeParams, typeArguments, genericTypeGenContext.typeParamsWithArgs, instantiateGenContext, referredIn);
                if (mlir::failed(result) || typeArgumentsTooLong(location, genericTypeGenContext.typeParamsWithArgs))
                {
                    return {mlir::failure(), mlir_ts::FunctionType(), ""};
                }

                if (hasAnyNamedGenericType == IsGeneric::True)
                {
                    anyNamedGenericType = hasAnyNamedGenericType;
                }
            }
            else if (genericTypeGenContext.callOperands.size() > 0 ||
                     functionGenericTypeInfo->functionDeclaration->parameters.size() > 0)
            {
                auto result =
                    resolveGenericParamsFromFunctionCall(location, functionGenericTypeInfo, typeArguments,
                                                         skipThisParam, anyNamedGenericType, genericTypeGenContext, referredIn,
                                                         instantiateGenContext);
                if (mlir::failed(result))
                {
                    return {mlir::failure(), mlir_ts::FunctionType(), ""};
                }
            }
            else
            {
                // e.g. `function foo<T = string>()` or `function foo<T extends {}>()` called as
                // `foo()` - no explicit type argument and no parameters/call operands to infer
                // `T` from: TS takes the default, then the constraint
                auto [resultDefArg, hasNamedGenericType] = zipTypeParametersWithDefaultArguments(
                    location, typeParams, typeArguments, genericTypeGenContext.typeParamsWithArgs, instantiateGenContext, referredIn);
                if (mlir::failed(resultDefArg))
                {
                    return {mlir::failure(), mlir_ts::FunctionType(), ""};
                }

                if (hasNamedGenericType == IsGeneric::True)
                {
                    anyNamedGenericType = hasNamedGenericType;
                }

                if (genericTypeGenContext.typeParamsWithArgs.size() < typeParams.size())
                {
                    // neither a default nor a constraint: TS infers `unknown`, which a native
                    // function can't be specialised for
                    emitError(location) << TSLANG_CODE(20536) << "generic type arguments for '" << name << "' cannot be inferred";
                    return {mlir::failure(), mlir_ts::FunctionType(), ""};
                }
            }

            // we need to wide all types when initializing function
            // TODO: add checking constraints
            for (auto &typeParam : genericTypeGenContext.typeParamsWithArgs)
            {
                auto &typeParamValue = typeParam.getValue();
                auto typeInfo = std::get<0>(typeParamValue);
                auto name = typeInfo->getName();
                auto type = std::get<1>(typeParamValue);
                // a key of a type (`P extends keyof T`) stays the literal it was given (`"minimizer"`), as in
                // TypeScript: widened to `string`, `T[P]` had no key to read ("indexing a type by 'string'")
                auto constraint = typeInfo->getConstraint();
                // (a constraint may name the other type parameters, `K extends keyof T & string`: read with what the call
                // gives them, #1524)
                GenContext constraintGenContext(instantiateGenContext);
                constraintGenContext.typeParamsWithArgs = genericTypeGenContext.typeParamsWithArgs;
                auto keepsLiteral = constraint && constraint == SyntaxKind::TypeOperator
                                    && constraint.as<TypeOperatorNode>()->_operator == SyntaxKind::KeyOfKeyword
                                    && isa<mlir_ts::LiteralType>(type);
                // ...and so does one whose constraint is literals (`F extends Target` of `type Target = keyof
                // Targets<any>`, `"left" | "right"`): `Ops<"left">` given for `Ops<F>` was an `Ops<string>`, whose
                // `Targets<A>[F]` members could not be read (TSLANG 191)
                if (!keepsLiteral && constraint && isa<mlir_ts::LiteralType>(type))
                {
                    auto constraintType = getType(constraint, constraintGenContext);
                    auto isLiteral = [](mlir::Type member) { return isa<mlir_ts::LiteralType>(member); };
                    if (auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(constraintType))
                    {
                        keepsLiteral = llvm::all_of(unionType.getTypes(), isLiteral);
                    }
                    else
                    {
                        keepsLiteral = constraintType && isLiteral(constraintType);
                    }
                }
                // ...and one given several, each a literal (`pick(o, "a", "b")`, `pick(o, ["a", "b"])` of `K extends keyof T`,
                // `ks: K[]`): K is `"a" | "b"`. Their array is one of `string`, which has no key of T to read (#1602)
                if (!keepsLiteral && constraint && isa<mlir_ts::StringType>(type))
                {
                    if (auto constraintType = getType(constraint, constraintGenContext); constraintType && isLiteralOrUnionOfThem(constraintType))
                    {
                        if (auto literalsType = literalsGivenFor(functionGenericTypeInfo, name, skipThisParam, instantiateGenContext.callOperands))
                        {
                            type = literalsType;
                            keepsLiteral = true;
                        }
                    }
                }
                // ...and the keys of a mapped type, inferred from the fields given (tryInferMapped)
                if (!keepsLiteral && isKeysOfMappedParameter(functionGenericTypeInfo, name))
                {
                    auto unionType = dyn_cast<mlir_ts::UnionType>(type);
                    keepsLiteral = isa<mlir_ts::LiteralType>(type)
                        || (unionType && llvm::all_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::LiteralType>(member); }));
                }

                auto widenType = keepsLiteral ? type : mth.wideStorageType(type);
                if (constraint && widenType && widenType.isIntOrIndexOrFloat())
                {
                    widenType = numberWhereConstraintSays(widenType, getType(constraint, constraintGenContext));
                }

                genericTypeGenContext.typeParamsWithArgs[name] = std::make_pair(typeInfo, widenType);

                if (typeParam.getValue().first->getConstraint())
                {
                    // a type predicate with a failed constraint is a compile-time type test that folds to
                    // `false` (below), not an error: don't warn for it
                    auto isTypePredicate = functionGenericTypeInfo->funcType.getNumResults() > 0
                        && mlir::isa<mlir_ts::TypePredicateType>(functionGenericTypeInfo->funcType.getResult(0));
                    auto reason = testConstraint(location, genericTypeGenContext.typeParamsWithArgs, typeParamValue.first, widenType, instantiateGenContext,
                        /*reportFailure*/ !isTypePredicate);
                    if (reason == Reason::Failure)
                    {
                        LLVM_DEBUG(llvm::dbgs() << "\n!! skip. failed. should be resolved later\n";);
                        return {mlir::failure(), mlir_ts::FunctionType(), ""};
                    }

                    if (reason == Reason::FailedConstraint)
                    {
                        if (isTypePredicate)
                        {
                            return {
                                mlir::success(),
                                mlir_ts::FunctionType::get(builder.getContext(), {}, { getBooleanLiteral(false) }, false), 
                                ""
                            };
                        }

                        return {mlir::failure(), mlir_ts::FunctionType(), ""};
                    }
                }
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! instantiate specialized function: " << functionGenericTypeInfo->name
                                    << " ";
                       for (auto &typeParam
                            : genericTypeGenContext.typeParamsWithArgs) llvm::dbgs()
                       << " param: " << std::get<0>(typeParam.getValue())->getName()
                       << " type: " << std::get<1>(typeParam.getValue());
                       llvm::dbgs() << "\n";);

            LLVM_DEBUG(if (genericTypeGenContext.typeAliasMap.size()) llvm::dbgs() << "\n!! type alias: ";
                       for (auto &typeAlias
                            : genericTypeGenContext.typeAliasMap) llvm::dbgs()
                       << " name: " << typeAlias.getKey() << " type: " << typeAlias.getValue();
                       llvm::dbgs() << "\n";);

            // revalidate all types
            if (anyNamedGenericType == IsGeneric::True)
            {
                anyNamedGenericType = IsGeneric::False;
                for (auto &typeParamWithArg : genericTypeGenContext.typeParamsWithArgs)
                {
                    if (mth.isGenericType(std::get<1>(typeParamWithArg.second)))
                    {
                        anyNamedGenericType = IsGeneric::True;
                    }
                }
            }

            if (anyNamedGenericType == IsGeneric::False)
            {
                // a call of the instance being made, from its own body: recursion, which takes the type it
                // has so far. A call of another instance (`f<number>` from `f<number[]>`) makes that one.
                auto [fullName, name] =
                    getNameOfFunction(functionGenericTypeInfo->functionDeclaration, genericTypeGenContext);
                if (functionGenericTypeInfo->processing.contains(fullName))
                {
                    auto funcType = lookupFunctionTypeMap(fullName);
                    if (funcType)
                    {
                        return {mlir::success(), funcType, fullName};
                    }

                    // its return type is found from its body, which calls it: said below if that fails
                    functionGenericTypeInfo->calledBeforeTyped.insert(fullName);
                    if (instantiateGenContext.allowPartialResolve)
                    {
                        return {mlir::success(), mlir_ts::FunctionType(), fullName};
                    }

                    return {mlir::failure(), mlir_ts::FunctionType(), ""};
                }

                // instatiate all ArrowFunctions which are not yet instantiated
                auto makeArrows = [&](mlir_ts::FunctionType madeType) -> mlir::LogicalResult {
                    auto opIndex = skipThisParam ? 0 : -1;
                    // TODO: this is hack, somehow we have difference between operands and call Operands due to CreateExtentionsFunction call
                    // review example raytrace.ts function addLight in getNaturalColor (due to captured params)
                    long operandsShift = static_cast<long>(operands.size()) - static_cast<long>(instantiateGenContext.callOperands.size());
                    for (auto [callOpIndex, op] : enumerate(instantiateGenContext.callOperands))
                    {
                        opIndex++;
                        if (isGenericFunctionReference(op))
                        {
                            LLVM_DEBUG(llvm::dbgs() << "\n!! delayed arrow func instantiation for func type: "
                                                    << madeType << "\n";);
                            // (one of a rest parameter's is an element of its array: past the first it had no type at all, #2348)
                            auto lastInput = static_cast<int>(madeType.getNumInputs()) - 1;
                            auto receiver = madeType.getInput(std::min(opIndex, lastInput));
                            if (auto restArray = madeType.isVarArg() && opIndex >= lastInput ? dyn_cast<mlir_ts::ArrayType>(receiver) : mlir_ts::ArrayType())
                            {
                                receiver = restArray.getElementType();
                            }

                            // (an argument: its parameter says what it gives, `[12, 18].reduce((a, b) => gcd(a, b))`)
                            GenContext argumentGenContext(instantiateGenContext);
                            auto argumentValue = op;
                            if (auto boundOp = argumentValue.getDefiningOp<mlir_ts::CreateBoundFunctionOp>())
                            {
                                argumentValue = boundOp.getFunc();
                            }

                            if (auto argumentSymbol = argumentValue.getDefiningOp<mlir_ts::SymbolRefOp>())
                            {
                                if (auto argumentInfo = getGenericFunctionInfoByFullName(argumentSymbol.getIdentifier()))
                                {
                                    argumentGenContext.argumentFunction = argumentInfo->functionDeclaration.operator->();
                                }
                            }

                            auto result = instantiateSpecializedFunction(location, op, receiver, argumentGenContext);
                            if (mlir::failed(result))
                            {
                                return mlir::failure();
                            }

                            auto resultValue = V(result);
                            if (resultValue)
                            {
                                operands[callOpIndex + operandsShift] = resultValue;
                            }
                        }
                    }

                    return mlir::success();
                };

                // A discovery pass (dummyRun) whose module is thrown away needs the instance's type only, and an
                // instance made already has it in the function map: its module does not keep the function, so
                // mlirGenFunctionLikeDeclaration found none and made it again - for each call. Every `x[k]` of an
                // `any` made `___any_key<any>` (and its `___unbox`es) again in each such pass: a function of 1300
                // lines of them took 45 s (binaryArithmeticControlFlowGraphNotTooLarge). The instance is named by
                // its type arguments, given or inferred (none of them generic here): one of that name made already
                // is the one this call would make. Inferred too: `Math.max(a, b)`'s helper `.math_max2<any>`, called
                // with none, was made again (with its dry run) for each call in each dry run, 64 times in
                // golden_line_sound.ts. Not a call given an arrow whose types come from the instance (`map(a, (i)
                // => i + 1)`): made below, after the instance, with them ("can't assign '() => void'"). With the type
                // arguments given they are made here, from the instance's type (the second `b.fold<string>(s => s + 1, "")`
                // of a method, #2716).
                auto typeArgumentsGiven = typeArguments && typeArguments.size() == typeParams.size();
                auto arrowsToMake = llvm::any_of(instantiateGenContext.callOperands,
                                                 [&](mlir::Value op) { return isGenericFunctionReference(op); });
                if (genericTypeGenContext.dummyRun && (typeArgumentsGiven || !arrowsToMake))
                {
                    if (auto funcEntry = lookupFunctionMap(name))
                    {
                        if (mlir::failed(makeArrows(funcEntry.funcType)))
                        {
                            return {mlir::failure(), mlir_ts::FunctionType(), ""};
                        }

                        return {mlir::success(), funcEntry.funcType, fullName};
                    }
                }

                // `f<T>` calling `f<T[]>` would make instances without end
                if (functionGenericTypeInfo->processing.size() >= MAX_NESTED_GENERIC_INSTANCES)
                {
                    emitError(location) << TSLANG_CODE(20537) << "can't instantiate '" << functionGenericTypeInfo->name << "': more than "
                                        << MAX_NESTED_GENERIC_INSTANCES
                                        << " of its instances are being made at once, one calling the next";
                    return {mlir::failure(), mlir_ts::FunctionType(), ""};
                }

                // create new instance of function with TypeArguments
                functionGenericTypeInfo->processing.insert(fullName);
                auto [result, funcOp, funcName, isGeneric] =
                    mlirGenFunctionLikeDeclaration(functionGenericTypeInfo->functionDeclaration, genericTypeGenContext);
                functionGenericTypeInfo->processing.erase(fullName);
                if (mlir::failed(result))
                {
                    // An instance whose return type is declared is called from its own body with that type
                    // (mlirGenFunctionPrototype). One whose return type is found from its body could not be:
                    // the body needed the result of a call of itself first.
                    if (functionGenericTypeInfo->calledBeforeTyped.contains(fullName)
                        && !functionGenericTypeInfo->functionDeclaration->type)
                    {
                        emitError(location) << TSLANG_CODE(20538) << "'" << functionGenericTypeInfo->name
                                            << "' calls itself, and its return type is found from its body: "
                                               "declare its return type";
                    }

                    return {mlir::failure(), mlir_ts::FunctionType(), ""};
                }

                functionGenericTypeInfo->processed = true;

                if (mlir::failed(makeArrows(funcOp.getFunctionType())))
                {
                    return {mlir::failure(), mlir_ts::FunctionType(), ""};
                }

                return {mlir::success(), funcOp.getFunctionType(), funcOp.getName().str()};
            }

            emitError(location) << TSLANG_CODE(20539) << "can't instantiate specialized function [" << name << "].";
            return {mlir::failure(), mlir_ts::FunctionType(), ""};
        }

        emitError(location) << TSLANG_CODE(20540) << "can't find generic [" << name << "] function.";
        return {mlir::failure(), mlir_ts::FunctionType(), ""};
    }

    std::pair<mlir::LogicalResult, FunctionPrototypeDOM::TypePtr> MLIRGenImpl::getFuncArgTypesOfGenericMethod(
        FunctionLikeDeclarationBase functionLikeDeclarationAST, ArrayRef<TypeParameterDOM::TypePtr> typeParams,
        bool discoverReturnType, const GenContext &genContext)
    {
        GenContext funcGenContext(genContext);
        funcGenContext.discoverParamsOnly = !discoverReturnType;
        funcGenContext.generatedStatements.clear();

        // we need to map generic parameters to generic types to be able to resolve function parameters which
        // are not generic
        for (auto typeParam : typeParams)
        {
            funcGenContext.typeAliasMap.insert({typeParam->getName(), getNamedGenericType(typeParam->getName())});
        }

        auto [funcOp, funcProto, result, isGenericType] =
            mlirGenFunctionPrototype(functionLikeDeclarationAST, funcGenContext);
        if (mlir::failed(result) || !funcOp)
        {
            return {mlir::failure(), {}};
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! func name: " << funcProto->getName()
                                << ", Op type (resolving from operands): " << funcOp.getFunctionType() << "\n";);

        LLVM_DEBUG(llvm::dbgs() << "\n!! func args: "; for (auto [index, paramInfo]
                                                                            : enumerate(funcProto->getParams())) {
            llvm::dbgs() << "\n_ " << paramInfo->getName() << ": " << paramInfo->getType() << " = (" << index << ") ";
            if (genContext.callOperands.size() > index)
                llvm::dbgs() << genContext.callOperands[index];
            llvm::dbgs() << "\n";
        });

        return {mlir::success(), funcProto};
    }

    // A @sharedElements container (Map, Set) keeps what it is given and hands out borrows of it, so
    // under -mm=own each type argument has to be a value, a string (copied in) or a Shared<T> handle
    // (counted in). Checked where the user names the type, before its members are generated: their
    // errors would point into the library.
    mlir::LogicalResult MLIRGenImpl::checkSharedElements(mlir::Location location,
                                                         GenericClassInfo::TypePtr genericClassInfo,
                                                         const GenContext &genericTypeGenContext,
                                                         const GenContext &genContext)
    {
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            return mlir::success();
        }

        auto sharedElements = false;
        iterateDecorators(genericClassInfo->classDeclaration, genContext, [&](StringRef name, SmallVector<StringRef> args) {
            sharedElements = sharedElements || name == SHARED_ELEMENTS_DECORATOR;
        });
        if (!sharedElements)
        {
            return mlir::success();
        }

        MLIRTypeHelper mth(builder.getContext(), compileOptions);
        auto result = mlir::success();
        for (auto &typeParam : genericClassInfo->typeParams)
        {
            auto found = genericTypeGenContext.typeParamsWithArgs.find(typeParam->getName());
            if (found == genericTypeGenContext.typeParamsWithArgs.end())
            {
                continue;
            }

            // an `any` (or `unknown`, the same box) is copied as a string is, payload and all
            auto type = mth.stripLiteralType(std::get<1>(found->getValue()));
            if (!type || mlir::isa<mlir_ts::NamedGenericType>(type) || mlir::isa<mlir_ts::StringType>(type) ||
                mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type) || MLIRTypeHelper::isSharedHandleType(type) ||
                !mth.ownsHeapMemory(location, type))
            {
                continue;
            }

            // made inside the library for the program's call (`Map.groupBy(...)` makes a Map of arrays, #2025): the
            // program can't write the Shared<T> the message advises, so the call is refused where it is written
            if (libraryCallLocation && isLocationInDefaultLib(location))
            {
                if (!libraryCallRefused)
                {
                    emitError(*libraryCallLocation)
                        << TSLANG_CODE(20541) << "-mm=own: '" << libraryCallName << "' makes a '" << genericClassInfo->name
                        << "' that holds '" << to_print(type) << "' (its '" << typeParam->getName()
                        << "'), which it cannot hold under -mm=own: an element has to be a value, a string, an any or a "
                           "Shared<T> handle"
                        << (libraryCallName == "Map.groupBy" ? "; use 'Object.groupBy'" : "");
                }

                libraryCallRefused = true;
                result = mlir::failure();
                continue;
            }

            std::string refusal;
            llvm::raw_string_ostream(refusal) << TSLANG_CODE(20541) << "-mm=own: '" << genericClassInfo->name << "' cannot hold '"
                                              << to_print(type) << "' (its '" << typeParam->getName()
                                              << "'): an element has to be a value, a string, an any or a Shared<T> handle; use 'Shared<"
                                              << to_print(type) << ">'";
            emitError(location) << refusal;
            if (!sharedElementsRefusal && !isLocationInDefaultLib(location))
            {
                sharedElementsRefusal.emplace(location, refusal);
            }

            // the program's own class refused (not one the library's code made, refused for a reason of its own)
            anySharedElementsRefused = anySharedElementsRefused || !isLocationInDefaultLib(location);
            result = mlir::failure();
        }

        sharedElementsRefused = sharedElementsRefused || mlir::failed(result);

        return result;
    }

    std::pair<mlir::LogicalResult, mlir::Type> MLIRGenImpl::instantiateSpecializedClassType(mlir::Location location,
                                                                               mlir_ts::ClassType genericClassType,
                                                                               NodeArray<TypeNode> typeArguments,
                                                                               const GenContext &genContext,
                                                                               bool allowNamedGenerics,
                                                                               ReferenceScope referredIn)
    {
        if (!referredIn.inNamespace)
        {
            referredIn = currentReferenceScope();
        }

        if (instantiationTooDeep(location))
        {
            return {mlir::failure(), mlir::Type()};
        }

        MLIRValueGuard<int> instantiationDepthGuard(instantiationDepth, instantiationDepth + 1);

        auto fullNameGenericClassTypeName = genericClassType.getName().getValue();
        auto genericClassInfo = getGenericClassInfoByFullName(fullNameGenericClassTypeName);
        if (genericClassInfo)
        {
            MLIRNamespaceGuard ng(currentNamespace);
            currentNamespace = genericClassInfo->elementNamespace;

            SourceFileScope sourceFileScope(*this, genericClassInfo->sourceFile, genericClassInfo->fileName, genericClassInfo->writtenIn);
            // the generic sees the locals of no function it is not declared in (TSLANG_ISSUES 30)
            MLIRValueGuard<bool> isolateGuard(isolateGeneratedBodies);
            isolateGeneratedBodies = !genericClassInfo->declaredInFunction;
            NoFieldCopyScope noFieldCopyScope(isolateGeneratedBodies);

            GenContext genericTypeGenContext(genContext);
            genericTypeGenContext.instantiateSpecializedFunction = false;
            // (the parameters-only discovery of an untyped arrow is the arrow's: a class it makes has its methods' result
            // types found as anywhere else - found nowhere, its calls of them kept no result, `ts.Call` op result type
            // mismatch in ObjectDictionary<T>.delete of a generic function given `(s) => "a"`)
            genericTypeGenContext.discoverParamsOnly = false;
            // ...nor the dummy run of a function's body it is first met in: the class is the module's, and made there
            // its members were erased with the run while its type stayed made ("'ts.Call' op
            // 'ObjectDictionary<si32>.constructor' does not reference a valid function")
            genericTypeGenContext.dummyRun = false;
            genericTypeGenContext.cleanUps = nullptr;
            genericTypeGenContext.cleanUpOps = nullptr;
            leaveInstantiatingCode(genericClassInfo, genericTypeGenContext);
            shadowMethodTypeParameters(genericClassInfo->classDeclaration, genericTypeGenContext);
            auto typeParams = genericClassInfo->typeParams;
            shadowTypeParameters(typeParams, genericTypeGenContext);
            auto [result, hasAnyNamedGenericType] = zipTypeParametersWithArguments(
                location, typeParams, typeArguments, genericTypeGenContext.typeParamsWithArgs, genContext, referredIn);
            shadowTypeParameterAliases(typeParams, genericTypeGenContext);
            if (mlir::failed(result) && hasAnyNamedGenericType == IsGeneric::NoDefaults)
            {
                // can't instantiate generic type, so check if normal type without generic types exists
                return {mlir::success(), mlir::Type()};
            }

            if (mlir::failed(result) || (hasAnyNamedGenericType == IsGeneric::True && !allowNamedGenerics)
                || typeArgumentsTooLong(location, genericTypeGenContext.typeParamsWithArgs))
            {
                return {mlir::failure(), mlir::Type()};
            }

            // (one of its arguments still generic: an instantiation past the limits under it does not fail the module)
            MLIRValueGuard<int> nonFatalGuard(
                nonFatalInstantiations,
                nonFatalInstantiations + (hasAnyNamedGenericType == IsGeneric::True ? 1 : 0));

            LLVM_DEBUG(llvm::dbgs() << "\n!! instantiate specialized class: " << fullNameGenericClassTypeName << " ";
                       for (auto &typeParam
                            : genericTypeGenContext.typeParamsWithArgs) llvm::dbgs()
                       << " param: " << std::get<0>(typeParam.getValue())->getName()
                       << " type: " << std::get<1>(typeParam.getValue());
                       llvm::dbgs() << "\n";);

            LLVM_DEBUG(if (genericTypeGenContext.typeAliasMap.size()) llvm::dbgs() << "\n!! type alias: ";
                       for (auto &typeAlias
                            : genericTypeGenContext.typeAliasMap) llvm::dbgs()
                       << " name: " << typeAlias.getKey() << " type: " << typeAlias.getValue();
                       llvm::dbgs() << "\n";);

            // generated in full even inside an imported file; see the overload below
            MLIRValueGuard<bool> declarationModeGuard(declarationMode);
            declarationMode = false;

            // `Box` of `class Box<T = u8>` in the prototype of `function serve<T>(f: () => Box)` is a Box<u8>, not of serve's
            // T: made there as a `Box<T>`, it was called for a constructor nobody made (#2870)
            MLIRValueGuard<bool> namingClassesGuard(namingClassesOnly);
            if (hasAnyNamedGenericType != IsGeneric::True && !genericClassInfo->declaredInFunction)
            {
                namingClassesOnly = leavePrototypeOfGeneric(genericTypeGenContext) || namingClassesOnly;
            }

            if (auto deferredType = deferClassSpecialization(location, genericClassInfo, genericTypeGenContext))
            {
                return {mlir::success(), deferredType};
            }

            // create new instance of interface with TypeArguments
            if (mlir::failed(checkSharedElements(location, genericClassInfo, genericTypeGenContext, genContext)))
            {
                return {mlir::failure(), mlir::Type()};
            }

            auto ownLayout = suspendValueLayoutFrames();
            classInstantiationsInProgress.push_back(genericClassInfo.get());
            classSpecializationsMade[getSpecializedClassName(genericClassInfo, genericTypeGenContext)] = {theModule.getOperation(), stage};
            auto res = std::get<0>(mlirGen(genericClassInfo->classDeclaration, genericTypeGenContext));
            classInstantiationsInProgress.pop_back();
            if (mlir::failed(res))
            {
                return {mlir::failure(), noteUnfinishedClassSpecialization(location, genericClassInfo, genericTypeGenContext)};
            }

            // get instance of generic interface type
            auto specType = getSpecializationClassType(genericClassInfo, genericTypeGenContext);
            return {mlir::success(), specType};
        }

        // special case: Array<T>
        // if (fullNameGenericClassTypeName == "Array" && typeArguments.size() == 1)
        // {
        //     auto arraySpecType = getEmbeddedTypeWithParam(fullNameGenericClassTypeName, typeArguments, genContext);
        //     return {mlir::success(), arraySpecType};
        // }

        // can't find generic instance
        return {mlir::success(), mlir::Type()};
    }

    std::pair<mlir::LogicalResult, mlir::Type> MLIRGenImpl::instantiateSpecializedClassType(mlir::Location location,
                                                                               mlir_ts::ClassType genericClassType,
                                                                               ArrayRef<mlir::Type> typeArguments,
                                                                               const GenContext &genContext,
                                                                               bool allowNamedGenerics)
    {
        if (instantiationTooDeep(location))
        {
            return {mlir::failure(), mlir::Type()};
        }

        MLIRValueGuard<int> instantiationDepthGuard(instantiationDepth, instantiationDepth + 1);

        auto fullNameGenericClassTypeName = genericClassType.getName().getValue();
        auto genericClassInfo = getGenericClassInfoByFullName(fullNameGenericClassTypeName);
        if (genericClassInfo)
        {
            MLIRNamespaceGuard ng(currentNamespace);
            currentNamespace = genericClassInfo->elementNamespace;

            SourceFileScope sourceFileScope(*this, genericClassInfo->sourceFile, genericClassInfo->fileName, genericClassInfo->writtenIn);
            // the generic sees the locals of no function it is not declared in (TSLANG_ISSUES 30)
            MLIRValueGuard<bool> isolateGuard(isolateGeneratedBodies);
            isolateGeneratedBodies = !genericClassInfo->declaredInFunction;
            NoFieldCopyScope noFieldCopyScope(isolateGeneratedBodies);

            GenContext genericTypeGenContext(genContext);
            genericTypeGenContext.instantiateSpecializedFunction = false;
            // (as above: not the parameters-only discovery of an untyped arrow it is made in, nor its dummy run)
            genericTypeGenContext.discoverParamsOnly = false;
            genericTypeGenContext.dummyRun = false;
            genericTypeGenContext.cleanUps = nullptr;
            genericTypeGenContext.cleanUpOps = nullptr;
            leaveInstantiatingCode(genericClassInfo, genericTypeGenContext);
            shadowMethodTypeParameters(genericClassInfo->classDeclaration, genericTypeGenContext);
            auto typeParams = genericClassInfo->typeParams;
            auto [result, hasAnyNamedGenericType] = zipTypeParametersWithArguments(
                location, typeParams, typeArguments, genericTypeGenContext.typeParamsWithArgs, genContext);
            if (mlir::failed(result) || (hasAnyNamedGenericType == IsGeneric::True && !allowNamedGenerics)
                || typeArgumentsTooLong(location, genericTypeGenContext.typeParamsWithArgs))
            {
                return {mlir::failure(), mlir::Type()};
            }

            // (one of its arguments still generic: an instantiation past the limits under it does not fail the module)
            MLIRValueGuard<int> nonFatalGuard(
                nonFatalInstantiations,
                nonFatalInstantiations + (hasAnyNamedGenericType == IsGeneric::True ? 1 : 0));

            LLVM_DEBUG(llvm::dbgs() << "\n!! instantiate specialized class: " << fullNameGenericClassTypeName << " ";
                       for (auto &typeParam
                            : genericTypeGenContext.typeParamsWithArgs) llvm::dbgs()
                       << " param: " << std::get<0>(typeParam.getValue())->getName()
                       << " type: " << std::get<1>(typeParam.getValue());
                       llvm::dbgs() << "\n";);

            LLVM_DEBUG(if (genericTypeGenContext.typeAliasMap.size()) llvm::dbgs() << "\n!! type alias: ";
                       for (auto &typeAlias
                            : genericTypeGenContext.typeAliasMap) llvm::dbgs()
                       << " name: " << typeAlias.getKey() << " type: " << typeAlias.getValue();
                       llvm::dbgs() << "\n";);

            if (auto deferredType = deferClassSpecialization(location, genericClassInfo, genericTypeGenContext))
            {
                return {mlir::success(), deferredType};
            }

            // how deep the specializations go on this thread: the JIT cache compiles files on several
            static thread_local auto count = 0;
            count++;
            if (count > 99)
            {
                count--;
                emitError(location) << TSLANG_CODE(20542) << "can't instantiate type. '" << genericClassType
                                    << "'. Circular initialization is detected.";
                return {mlir::failure(), mlir::Type()};

                // std::string s;
                // s += "can't instantiate type. '";
                // s += fullNameGenericClassTypeName;
                // s += "'. Circular initialization is detected.";
                // llvm_unreachable(s.c_str());
            }

            // A specialization belongs to every module that uses it (its members are linkonce_odr),
            // so it is generated in full even while an imported file is only being declared: the
            // module keeps this copy for its own uses too, and must not depend on the imported
            // module's object happening to keep the members it needs.
            MLIRValueGuard<bool> declarationModeGuard(declarationMode);
            declarationMode = false;

            if (mlir::failed(checkSharedElements(location, genericClassInfo, genericTypeGenContext, genContext)))
            {
                count--;
                return {mlir::failure(), mlir::Type()};
            }

            auto ownLayout = suspendValueLayoutFrames();
            classInstantiationsInProgress.push_back(genericClassInfo.get());
            classSpecializationsMade[getSpecializedClassName(genericClassInfo, genericTypeGenContext)] = {theModule.getOperation(), stage};
            auto res = std::get<0>(mlirGen(genericClassInfo->classDeclaration, genericTypeGenContext));
            classInstantiationsInProgress.pop_back();
            count--;

            // create new instance of class with TypeArguments
            if (mlir::failed(res))
            {
                return {mlir::failure(), noteUnfinishedClassSpecialization(location, genericClassInfo, genericTypeGenContext)};
            }

            // get instance of generic interface type
            auto specType = getSpecializationClassType(genericClassInfo, genericTypeGenContext);
            return {mlir::success(), specType};
        }

        // can't find generic instance
        return {mlir::success(), mlir::Type()};
    }

    // An instance that could not be made in full: what its body names is declared further on, in the file or in a later file of the
    // default library. Its type is known, and it is made by the next use or once more is declared
    // (finishClassSpecializations). Null when it has no type (an argument still generic).
    mlir::Type MLIRGenImpl::noteUnfinishedClassSpecialization(mlir::Location location, GenericClassInfo::TypePtr genericClassInfo,
                                                              const GenContext &genericTypeGenContext)
    {
        // (one declared in a function is made there: out of it the function's locals its body reads are not known)
        if (genericClassInfo->declaredInFunction)
        {
            return mlir::Type();
        }

        SmallVector<mlir::Type> typeArguments;
        for (auto &typeParam : genericClassInfo->typeParams)
        {
            // (as its name does: `Response` with its default u8 in the prototype of `fetch<T = u8>` is a `Response<T>`, a type only)
            auto typeArgument = getResolveTypeParameter(typeParam->getName(), false, genericTypeGenContext);
            if (!typeArgument || mth.isGenericType(typeArgument))
            {
                return mlir::Type();
            }

            typeArguments.push_back(typeArgument);
        }

        auto name = getSpecializedClassName(genericClassInfo, genericTypeGenContext);
        auto classInfo = fullNameClassesMap.lookup(name);
        if (!classInfo || !classInfo->classType)
        {
            return mlir::Type();
        }

        unfinishedClassSpecializations.insert_or_assign(
            name, DeferredClassSpecialization{genericClassInfo, typeArguments, location, theModule.getOperation()});
        return classInfo->classType;
    }

    // Makes the unfinished instances what is declared by now allows, and says how many are left
    int MLIRGenImpl::finishClassSpecializations(const GenContext &genContext)
    {
        for (auto progress = true; progress && !unfinishedClassSpecializations.empty();)
        {
            progress = false;
            SmallVector<std::string> names;
            for (auto &entry : unfinishedClassSpecializations)
            {
                names.push_back(entry.getKey().str());
            }

            llvm::sort(names);
            for (auto &name : names)
            {
                auto found = unfinishedClassSpecializations.find(name);
                if (found == unfinishedClassSpecializations.end())
                {
                    continue;
                }

                auto unfinished = found->second;
                unfinishedClassSpecializations.erase(found);
                // (of a module that is gone: a discovery pass's)
                if (unfinished.module != theModule.getOperation())
                {
                    continue;
                }

                mlir::OpBuilder::InsertionGuard insertionGuard(builder);
                auto [result, specType] = instantiateSpecializedClassType(
                    unfinished.location, unfinished.genericClassInfo->classType, unfinished.typeArguments, genContext);
                progress = progress || mlir::succeeded(result);
            }
        }

        return static_cast<int>(unfinishedClassSpecializations.size());
    }

    // See DeferredClassSpecialization: the type alone of an instantiation asked for while its generic is being
    // instantiated, or null when it is made in full now.
    mlir_ts::ClassType MLIRGenImpl::deferClassSpecialization(mlir::Location location,
                                                             GenericClassInfo::TypePtr genericClassInfo,
                                                             const GenContext &genericTypeGenContext)
    {
        if (!predeclaringCachedImports && !namingClassesOnly && !llvm::is_contained(classInstantiationsInProgress, genericClassInfo.get()))
        {
            return mlir_ts::ClassType();
        }

        auto name = getSpecializedClassName(genericClassInfo, genericTypeGenContext);
        // made already, or being made; or the deferred one being made in full now
        auto isMade = !!fullNameClassesMap.lookup(name);
        if (isMade && namingClassesOnly)
        {
            auto made = classSpecializationsMade.find(name);
            isMade = made != classSpecializationsMade.end()
                && made->second == std::pair<mlir::Operation *, Stages>(theModule.getOperation(), stage);
        }

        if (isMade || name == realizingClassSpecialization)
        {
            return mlir_ts::ClassType();
        }

        // a @cpp class's storage says so (setCpp) when it is made, and whether its references are counted is read off it
        auto isCpp = false;
        iterateDecorators(genericClassInfo->classDeclaration, genericTypeGenContext,
                          [&](StringRef decoratorName, SmallVector<StringRef> args) {
                              isCpp = isCpp || decoratorName == CPP_VTABLE || decoratorName == CPP_VTABLE_OLD_NAME;
                          });
        if (isCpp)
        {
            return mlir_ts::ClassType();
        }

        SmallVector<mlir::Type> typeArguments;
        for (auto &typeParam : genericClassInfo->typeParams)
        {
            auto found = genericTypeGenContext.typeParamsWithArgs.find(typeParam->getName());
            if (found == genericTypeGenContext.typeParamsWithArgs.end() || !std::get<1>(found->getValue()))
            {
                return mlir_ts::ClassType();
            }

            typeArguments.push_back(std::get<1>(found->getValue()));
        }

        // one of an argument still generic (`flatMap<U>(f: (v: T) => Maybe<U>)` in Maybe) is a type only, nothing of it is
        // generated: deferred, it was never known to be the generic's, and U could not be inferred through it (#1759)
        if (llvm::any_of(typeArguments, [&](mlir::Type type) { return mth.isGenericType(type); }))
        {
            return mlir_ts::ClassType();
        }

        auto namePtr = StringRef(name).copy(stringAllocator);
        // (one deferred while the cached imports are predeclared is made by whichever pass looks it up first: the
        // discovery pass's module is another)
        deferredClassSpecializations.insert_or_assign(
            namePtr, DeferredClassSpecialization{genericClassInfo, typeArguments, location,
                                                 predeclaringCachedImports ? nullptr : theModule.getOperation()});

        LLVM_DEBUG(llvm::dbgs() << "\n!! deferred specialized class: " << namePtr << "\n";);

        auto classFullNameSymbol = mlir::FlatSymbolRefAttr::get(builder.getContext(), namePtr);
        return getClassType(classFullNameSymbol, getClassStorageType(classFullNameSymbol));
    }

    ClassInfo::TypePtr MLIRGenImpl::realizeDeferredClassSpecialization(StringRef fullName)
    {
        auto found = deferredClassSpecializations.find(fullName);
        if (found == deferredClassSpecializations.end())
        {
            return ClassInfo::TypePtr();
        }

        auto deferred = found->second;
        deferredClassSpecializations.erase(found);
        // (of a module that is gone: a discovery pass's; or of a generic one of which failed already)
        if ((deferred.module && deferred.module != theModule.getOperation())
            || failedGenericClasses.contains(deferred.genericClassInfo->fullName))
        {
            return ClassInfo::TypePtr();
        }

        if (nestedClassRealizations >= MaxNestedClassRealizations)
        {
            failedGenericClasses.insert(deferred.genericClassInfo->fullName);
            reportExcessiveInstantiation(deferred.location);
            return ClassInfo::TypePtr();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! realize deferred specialized class: " << fullName << "\n";);

        auto namePtr = StringRef(fullName).copy(stringAllocator);
        MLIRValueGuard<StringRef> realizingGuard(realizingClassSpecialization, namePtr);
        MLIRValueGuard<bool> namingClassesGuard(namingClassesOnly);
        namingClassesOnly = false;
        MLIRValueGuard<int> nestedGuard(nestedClassRealizations, nestedClassRealizations + 1);
        mlir::OpBuilder::InsertionGuard insertionGuard(builder);
        GenContext genContext{};
        auto [result, specType] = instantiateSpecializedClassType(
            deferred.location, deferred.genericClassInfo->classType, deferred.typeArguments, genContext);
        auto classInfo = fullNameClassesMap.lookup(fullName);
        if (mlir::failed(result) || !classInfo)
        {
            failedGenericClasses.insert(deferred.genericClassInfo->fullName);
            return ClassInfo::TypePtr();
        }

        return classInfo;
    }

    // See DeferredInterfaceSpecialization: the type alone of an instantiation asked for while its generic is being
    // instantiated, or null when it is made in full now.
    mlir_ts::InterfaceType MLIRGenImpl::deferInterfaceSpecialization(mlir::Location location,
                                                                     GenericInterfaceInfo::TypePtr genericInterfaceInfo,
                                                                     const GenContext &genericTypeGenContext)
    {
        if (!llvm::is_contained(interfaceInstantiationsInProgress, genericInterfaceInfo.get()))
        {
            return mlir_ts::InterfaceType();
        }

        // One whose arguments are still generic is deferred too: a generic method's result naming the interface again
        // (`groupBy<K>(...): Query<Grouping<K, T>>`) made Query<Grouping<K, T>>, whose groupBy<K> made the next one,
        // until the limits - 70 s and 2 GB to report TS2589 for a program TypeScript accepts (#1462). A use of the
        // method gives K and asks for the concrete one.
        for (auto &typeParamWithArg : genericTypeGenContext.typeParamsWithArgs)
        {
            if (!std::get<1>(typeParamWithArg.getValue()))
            {
                return mlir_ts::InterfaceType();
            }
        }

        auto name = getSpecializedInterfaceName(genericInterfaceInfo, genericTypeGenContext);
        if (fullNameInterfacesMap.lookup(name))
        {
            return mlir_ts::InterfaceType();
        }

        auto namePtr = StringRef(name).copy(stringAllocator);
        deferredInterfaceSpecializations.insert_or_assign(
            namePtr, DeferredInterfaceSpecialization{genericInterfaceInfo, genericTypeGenContext.typeParamsWithArgs,
                                                     location, theModule.getOperation()});

        LLVM_DEBUG(llvm::dbgs() << "\n!! deferred specialized interface: " << namePtr << "\n";);

        return getInterfaceType(namePtr);
    }

    InterfaceInfo::TypePtr MLIRGenImpl::realizeDeferredInterfaceSpecialization(StringRef fullName)
    {
        auto found = deferredInterfaceSpecializations.find(fullName);
        if (found == deferredInterfaceSpecializations.end())
        {
            return InterfaceInfo::TypePtr();
        }

        auto deferred = found->second;
        deferredInterfaceSpecializations.erase(found);
        auto genericInterfaceInfo = deferred.genericInterfaceInfo;
        // (of a module that is gone: a discovery pass's; or of a generic one of which failed already)
        if (deferred.module != theModule.getOperation() || failedGenericInterfaces.contains(genericInterfaceInfo->fullName))
        {
            return InterfaceInfo::TypePtr();
        }

        if (nestedInterfaceRealizations >= MaxNestedClassRealizations || instantiationTooDeep(deferred.location))
        {
            failedGenericInterfaces.insert(genericInterfaceInfo->fullName);
            if (nestedInterfaceRealizations >= MaxNestedClassRealizations)
            {
                reportExcessiveInstantiation(deferred.location);
            }

            return InterfaceInfo::TypePtr();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! realize deferred specialized interface: " << fullName << "\n";);

        MLIRValueGuard<int> instantiationDepthGuard(instantiationDepth, instantiationDepth + 1);
        MLIRValueGuard<int> nestedGuard(nestedInterfaceRealizations, nestedInterfaceRealizations + 1);
        MLIRNamespaceGuard ng(currentNamespace);
        currentNamespace = genericInterfaceInfo->elementNamespace;
        SourceFileScope sourceFileScope(*this, genericInterfaceInfo->sourceFile, genericInterfaceInfo->fileName);
        mlir::OpBuilder::InsertionGuard insertionGuard(builder);

        GenContext genericTypeGenContext{};
        genericTypeGenContext.typeParamsWithArgs = deferred.typeParamsWithArgs;
        shadowTypeParameterAliases(genericInterfaceInfo->typeParams, genericTypeGenContext);
        auto result = instantiateInterfaceDeclaration(genericInterfaceInfo, genericTypeGenContext);
        auto interfaceInfo = fullNameInterfacesMap.lookup(fullName);
        if (mlir::failed(result) || !interfaceInfo)
        {
            failedGenericInterfaces.insert(genericInterfaceInfo->fullName);
            return InterfaceInfo::TypePtr();
        }

        interfaceInfo->originInterfaceType = genericInterfaceInfo->interfaceType;
        interfaceInfo->typeArgs.clear();
        for (auto &typeParam : genericInterfaceInfo->typeParams)
        {
            auto found = deferred.typeParamsWithArgs.find(typeParam->getName());
            interfaceInfo->typeArgs.push_back(found != deferred.typeParamsWithArgs.end() ? std::get<1>(found->getValue()) : mlir::Type());
        }

        return interfaceInfo;
    }

    // An instantiation of a generic interface, its type arguments given (genericTypeGenContext.typeParamsWithArgs)
    mlir::LogicalResult MLIRGenImpl::instantiateInterfaceDeclaration(GenericInterfaceInfo::TypePtr genericInterfaceInfo,
                                                                     const GenContext &genericTypeGenContext)
    {
        auto ownLayout = suspendValueLayoutFrames();
        interfaceInstantiationsInProgress.push_back(genericInterfaceInfo.get());
        auto result = mlirGen(genericInterfaceInfo->interfaceDeclaration, genericTypeGenContext);
        interfaceInstantiationsInProgress.pop_back();
        return result;
    }

    // `new Set([2, 4, 6, 8])`: a generic class written without type arguments takes them from its
    // constructor's arguments, as a generic function's call does (`first([2, 4])` is first<si32>).
    // Nothing did: the class fell back to its defaults (`Set<V = any>` made Set<any>) or, with none,
    // was "missing type arguments". A type parameter the arguments do not reach keeps its default;
    // when one has neither, or anything is still generic, there is no answer here and the caller
    // goes on as before.
    // With overloads (`Array<T>`: `(data: T[])`, `(count: int)`, `(...args: T[])`), the constructors
    // that can take that many arguments are tried in declaration order, and the first that gives
    // every type argument answers: `new Array(10, 20, 30)` is Array<si32> by its rest parameter.
    mlir_ts::ClassType MLIRGenImpl::inferClassTypeFromConstructorArguments(mlir::Location location,
                                                                          GenericClassInfo::TypePtr genericClassInfo,
                                                                          NodeArray<Expression> arguments,
                                                                          const GenContext &genContext,
                                                                          ArrayRef<mlir::Type> knownArgumentTypes,
                                                                          mlir::Type restArgumentType)
    {
        // the arguments' count: of the call, or of the types given for them (a constructor type's parameters,
        // `make(Box, 4)` of `make<T>(c: new (n: number) => T, n)`); with a rest among those (`new (a: string,
        // ...args: any[]) => T`), its element type is given for each parameter after the others, so this many at least
        auto argumentCount = arguments.empty() ? knownArgumentTypes.size() : arguments.size();
        SmallVector<ConstructorDeclaration> constructorDeclarations;
        for (auto member : genericClassInfo->classDeclaration->members)
        {
            if (member == SyntaxKind::Constructor && !hasModifier(member, SyntaxKind::StaticKeyword))
            {
                constructorDeclarations.push_back(member.as<ConstructorDeclaration>());
            }
        }

        // (with arguments, the constructor is a base class's, which is not looked at here); with none, only a class with
        // no constructor and no base class is answered (below)
        if (constructorDeclarations.empty() && argumentCount > 0)
        {
            return mlir_ts::ClassType();
        }

        if (argumentCount == 0 && !restArgumentType
            && (!constructorDeclarations.empty() || !genericClassInfo->classDeclaration->heritageClauses.empty()))
        {
            return mlir_ts::ClassType();
        }

        // the arguments' types, in the caller's scope; a function argument's parameters are typed
        // by the constructor's, which is what is being worked out, so it tells nothing
        SmallVector<mlir::Type> argumentTypes(knownArgumentTypes.begin(), knownArgumentTypes.end());
        // an array literal's type where the parameter asks for a tuple (`[K, V]`) or an array of tuples (`[K, V][]`):
        // made on its own, elements of different types are an array of their union, which tells K and V nothing
        // (`new Pairs([["one", 1]])` is a `Pairs<string, s32>`, as tsc infers it)
        SmallVector<std::pair<mlir::Type, mlir::Type>> argumentTupleTypes(knownArgumentTypes.size());
        auto hasSpread = false;
        for (auto argument : arguments)
        {
            if (argument == SyntaxKind::SpreadElement)
            {
                hasSpread = true;
                break;
            }

            // (one with no parameters says what it returns: `new Lazy(() => { return "v"; })` of `f: () => T`, #2133)
            // (`new Seq(function* () { yield 1; })` too, #3013)
            auto isFunctionWithParameters = argument == SyntaxKind::ArrowFunction && !argument.as<ArrowFunction>()->parameters.empty()
                || argument == SyntaxKind::FunctionExpression && !argument.as<FunctionExpression>()->parameters.empty();
            argumentTypes.push_back(isFunctionWithParameters
                                        ? mlir::Type()
                                        : evaluate(argument, genContext));

            std::pair<mlir::Type, mlir::Type> tupleTypes;
            if (stripParentheses(argument) == SyntaxKind::ArrayLiteralExpression)
            {
                SmallVector<mlir_ts::FieldInfo> noFields;
                auto shapeType = getTupleType(noFields);
                GenContext tupleGenContext(genContext);
                tupleGenContext.clearReceiverTypes();
                tupleGenContext.receiverFuncType = shapeType;
                tupleTypes.first = evaluate(argument, tupleGenContext);
                tupleGenContext.receiverFuncType = getArrayType(shapeType);
                tupleTypes.second = evaluate(argument, tupleGenContext);
            }

            argumentTupleTypes.push_back(tupleTypes);
        }

        // the parameters' types in the class's own scope, its type parameters standing for themselves
        MLIRNamespaceGuard ng(currentNamespace);
        currentNamespace = genericClassInfo->elementNamespace;

        SourceFileScope sourceFileScope(*this, genericClassInfo->sourceFile, genericClassInfo->fileName, genericClassInfo->writtenIn);
        // the generic sees the locals of no function it is not declared in (TSLANG_ISSUES 30)
        MLIRValueGuard<bool> isolateGuard(isolateGeneratedBodies);
        isolateGeneratedBodies = !genericClassInfo->declaredInFunction;
        NoFieldCopyScope noFieldCopyScope(isolateGeneratedBodies);

        GenContext templateGenContext(genContext);
        for (auto &typeParam : genericClassInfo->typeParams)
        {
            templateGenContext.typeParamsWithArgs[typeParam->getName()] = {typeParam, getNamedGenericType(typeParam->getName())};
        }

        // in declaration order: what the arguments gave; then, for the trailing ones they do not reach, their defaults
        // (left to the instantiation); and a type parameter with neither is `any`, as TypeScript's `unknown`
        // (`new SS()`: "missing type arguments"), as an untyped parameter nothing gives a type is (TSLANG 106)
        auto typeArgumentsFrom = [&](StringMap<mlir::Type> &inferredTypes, bool anyForMissing) -> SmallVector<mlir::Type> {
            auto &typeParams = genericClassInfo->typeParams;
            auto trailingDefaults = typeParams.size();
            while (trailingDefaults > 0 && typeParams[trailingDefaults - 1]->hasDefault()
                   && !inferredTypes.count(typeParams[trailingDefaults - 1]->getName()))
            {
                trailingDefaults--;
            }

            SmallVector<mlir::Type> typeArguments;
            for (auto index = 0u; index < trailingDefaults; index++)
            {
                auto found = inferredTypes.find(typeParams[index]->getName());
                if (found == inferredTypes.end())
                {
                    // one with a default before an inferred one: its default is not known here
                    if (typeParams[index]->hasDefault() || !anyForMissing)
                    {
                        return {};
                    }

                    typeArguments.push_back(getAnyType());
                    continue;
                }

                auto type = mth.wideStorageType(found->getValue());
                if (mth.isGenericType(type))
                {
                    return {};
                }

                typeArguments.push_back(type);
            }

            // all left to their defaults: the instantiation has none to take from here
            if (typeArguments.empty())
            {
                return {};
            }

            return typeArguments;
        };

        // the type arguments one constructor's parameters give, or none
        auto inferFromConstructor =[&](ConstructorDeclaration constructorDeclaration) -> SmallVector<mlir::Type> {
            auto parameters = constructorDeclaration->parameters;

            // can it take that many arguments: a spread's count is not known
            auto hasRest = parameters.size() > 0 && parameters[parameters.size() - 1]->dotDotDotToken;
            auto required = 0u;
            for (auto parameter : parameters)
            {
                if (!parameter->dotDotDotToken && !parameter->initializer && !parameter->questionToken)
                {
                    required++;
                }
            }

            // a constructor type's rest (`new (...args: any[]) => T` given `Banana<T>` of `(a: string, property: T)`):
            // its element type is the argument for each parameter the others do not reach - `any` makes T `any`, as
            // TypeScript infers it (`Banana<any>`), `...args: "foo"[]` makes it a string (TSLANG 132)
            SmallVector<mlir::Type> constructorArgumentTypes(argumentTypes.begin(), argumentTypes.end());
            auto constructorArgumentCount = argumentCount;
            if (restArgumentType)
            {
                auto fixedParameters = hasRest ? parameters.size() - 1 : parameters.size();
                while (constructorArgumentTypes.size() < fixedParameters)
                {
                    constructorArgumentTypes.push_back(restArgumentType);
                }

                // ...and for its own rest (`constructor(...items: T[])` of `new (...args: number[]) => L<T>`: T is number)
                if (hasRest)
                {
                    constructorArgumentTypes.push_back(restArgumentType);
                }

                constructorArgumentCount = std::max<size_t>(argumentCount, constructorArgumentTypes.size());
            }

            if (!hasSpread && (constructorArgumentCount < required || (!hasRest && constructorArgumentCount > parameters.size())))
            {
                return {};
            }

            StringMap<mlir::Type> inferredTypes;
            for (auto [index, argumentType] : enumerate(constructorArgumentTypes))
            {
                if (index >= parameters.size() && !hasRest)
                {
                    break;
                }

                // the arguments a rest parameter `...args: T[]` collects each give its element type
                auto parameter = parameters[std::min<size_t>(index, parameters.size() - 1)];
                if (!parameter->type || !argumentType)
                {
                    continue;
                }

                auto parameterType = getType(parameter->type, templateGenContext);
                if (parameterType && parameter->dotDotDotToken)
                {
                    auto arrayType = dyn_cast<mlir_ts::ArrayType>(parameterType);
                    parameterType = arrayType ? arrayType.getElementType() : mlir::Type();
                }

                if (parameterType)
                {
                    auto shape = mth.stripOptionalType(parameterType);
                    auto givenType = argumentType;
                    if (index < argumentTupleTypes.size())
                    {
                        auto arrayShape = dyn_cast<mlir_ts::ArrayType>(shape);
                        auto tupleType = isa<mlir_ts::TupleType>(shape) ? argumentTupleTypes[index].first
                                         : arrayShape && isa<mlir_ts::TupleType>(arrayShape.getElementType())
                                             ? argumentTupleTypes[index].second
                                             : mlir::Type();
                        if (tupleType && !mth.isNoneType(tupleType))
                        {
                            givenType = tupleType;
                        }
                    }

                    inferType(location, parameterType, givenType, inferredTypes, templateGenContext);
                }
            }

            return typeArgumentsFrom(inferredTypes, /*anyForMissing=*/false);
        };

        SmallVector<mlir::Type> typeArguments;
        for (auto constructorDeclaration : constructorDeclarations)
        {
            typeArguments = inferFromConstructor(constructorDeclaration);
            if (!typeArguments.empty())
            {
                break;
            }
        }

        // a class with no constructor of its own and no base class, given no arguments (`new SS()`): nothing to infer
        // from - its type parameters are `any`. (Applied wider, the library's classes were instantiated anew.)
        if (typeArguments.empty() && constructorDeclarations.empty() && argumentCount == 0
            && genericClassInfo->classDeclaration->heritageClauses.empty())
        {
            StringMap<mlir::Type> noneInferred;
            typeArguments = typeArgumentsFrom(noneInferred, /*anyForMissing=*/true);
        }

        if (typeArguments.empty())
        {
            return mlir_ts::ClassType();
        }

        auto [result, specType] =
            instantiateSpecializedClassType(location, genericClassInfo->classType, typeArguments, genContext);
        if (mlir::failed(result))
        {
            return mlir_ts::ClassType();
        }

        return dyn_cast_or_null<mlir_ts::ClassType>(specType);
    }

    std::pair<mlir::LogicalResult, mlir::Type> MLIRGenImpl::instantiateSpecializedInterfaceType(
        mlir::Location location, mlir_ts::InterfaceType genericInterfaceType, NodeArray<TypeNode> typeArguments,
        const GenContext &genContext, bool allowNamedGenerics, ReferenceScope referredIn)
    {
        if (!referredIn.inNamespace)
        {
            referredIn = currentReferenceScope();
        }

        if (instantiationTooDeep(location))
        {
            return {mlir::failure(), mlir::Type()};
        }

        MLIRValueGuard<int> instantiationDepthGuard(instantiationDepth, instantiationDepth + 1);

        auto fullNameGenericInterfaceTypeName = genericInterfaceType.getName().getValue();
        auto genericInterfaceInfo = getGenericInterfaceInfoByFullName(fullNameGenericInterfaceTypeName);
        if (genericInterfaceInfo)
        {
            MLIRNamespaceGuard ng(currentNamespace);
            currentNamespace = genericInterfaceInfo->elementNamespace;

            SourceFileScope sourceFileScope(*this, genericInterfaceInfo->sourceFile, genericInterfaceInfo->fileName);

            GenContext genericTypeGenContext(genContext);
            auto typeParams = genericInterfaceInfo->typeParams;
            shadowTypeParameters(typeParams, genericTypeGenContext);
            auto [result, hasAnyNamedGenericType] = zipTypeParametersWithArguments(
                location, typeParams, typeArguments, genericTypeGenContext.typeParamsWithArgs, genContext, referredIn);
            shadowTypeParameterAliases(typeParams, genericTypeGenContext);
            if (mlir::failed(result) || (hasAnyNamedGenericType == IsGeneric::True && !allowNamedGenerics)
                || typeArgumentsTooLong(location, genericTypeGenContext.typeParamsWithArgs))
            {
                return {mlir::failure(), mlir::Type()};
            }

            // (one of its arguments still generic: an instantiation past the limits under it does not fail the module)
            MLIRValueGuard<int> nonFatalGuard(
                nonFatalInstantiations,
                nonFatalInstantiations + (hasAnyNamedGenericType == IsGeneric::True ? 1 : 0));

            LLVM_DEBUG(llvm::dbgs() << "\n!! instantiate specialized interface: " << fullNameGenericInterfaceTypeName
                                    << " ";
                       for (auto &typeParam
                            : genericTypeGenContext.typeParamsWithArgs) llvm::dbgs()
                       << " param: " << std::get<0>(typeParam.getValue())->getName()
                       << " type: " << std::get<1>(typeParam.getValue());
                       llvm::dbgs() << "\n";);

            LLVM_DEBUG(if (genericTypeGenContext.typeAliasMap.size()) llvm::dbgs() << "\n!! type alias: ";
                       for (auto &typeAlias
                            : genericTypeGenContext.typeAliasMap) llvm::dbgs()
                       << " name: " << typeAlias.getKey() << " type: " << typeAlias.getValue();
                       llvm::dbgs() << "\n";);

            // the type parameters of the generic function whose prototype names it are not its own: `interface P<T = number>
            // { a?: Arr<string> }` in `function f<T>(p?: P)` was made with an `Arr<T>`, for good (#2831). A class it names is
            // a type only there: what a prototype makes is not the module's
            MLIRValueGuard<bool> namingClassesGuard(namingClassesOnly);
            auto inFunction = false;
            for (auto around = genericInterfaceInfo->elementNamespace; around && !inFunction; around = around->parentNamespace)
            {
                inFunction = around->isFunctionNamespace;
            }

            if (hasAnyNamedGenericType != IsGeneric::True && !inFunction)
            {
                namingClassesOnly = leavePrototypeOfGeneric(genericTypeGenContext) || namingClassesOnly;
            }

            if (auto deferredType = deferInterfaceSpecialization(location, genericInterfaceInfo, genericTypeGenContext))
            {
                return {mlir::success(), deferredType};
            }

            // create new instance of interface with TypeArguments
            if (mlir::failed(instantiateInterfaceDeclaration(genericInterfaceInfo, genericTypeGenContext)))
            {
                return {mlir::failure(), mlir::Type()};
            }

            // get instance of generic interface type
            auto specType = getSpecializationInterfaceType(genericInterfaceInfo, genericTypeGenContext);
            return {mlir::success(), specType};
        }

        // can't find generic instance
        return {mlir::success(), mlir::Type()};
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenSpecialized(mlir::Location location, mlir::Value genResult,
                                            NodeArray<TypeNode> typeArguments, SmallVector<mlir::Value, 4> &operands,
                                            const GenContext &genContext)
    {
        // in case it is generic arrow function
        auto currValue = genResult;

        // in case of this.generic_func<T>();
        if (auto extensFuncRef = currValue.getDefiningOp<mlir_ts::CreateExtensionFunctionOp>())
        {
            currValue = extensFuncRef.getFunc();

            SmallVector<mlir::Value, 4> operandsSpec;
            operandsSpec.push_back(extensFuncRef.getThisVal());
            operandsSpec.append(genContext.callOperands.begin(), genContext.callOperands.end());

            GenContext specGenContext(genContext);
            specGenContext.callOperands = operandsSpec;

            auto newFuncRefOrLogicResult = mlirGenSpecialized(location, currValue, typeArguments, operands, specGenContext);
            EXIT_IF_FAILED(newFuncRefOrLogicResult)
            if (newFuncRefOrLogicResult && currValue != newFuncRefOrLogicResult)
            {
                mlir::Value newFuncRefValue = newFuncRefOrLogicResult;

                // special case to work with interfaces
                // TODO: finish it, bug
                auto thisRef = extensFuncRef.getThisVal();
                auto funcType = mlir::cast<mlir_ts::FunctionType>(newFuncRefValue.getType());

                mlir::Value newExtensionFuncVal = builder.create<mlir_ts::CreateExtensionFunctionOp>(
                                location, getExtensionFunctionType(funcType), thisRef, newFuncRefValue);

                extensFuncRef.erase();

                return newExtensionFuncVal;
            }
            else
            {
                return genResult;
            }
        }

        if (currValue.getDefiningOp()->hasAttrOfType<mlir::BoolAttr>(GENERIC_ATTR_NAME))
        {
            // create new function instance
            GenContext initSpecGenContext(genContext);
            initSpecGenContext.forceDiscover = true;
            initSpecGenContext.thisType = mlir::Type();

            auto skipThisParam = false;
            mlir::Value thisValue;
            StringRef funcName;
            if (auto symbolOp = currValue.getDefiningOp<mlir_ts::SymbolRefOp>())
            {
                funcName = symbolOp.getIdentifierAttr().getValue();
            }
            else if (auto thisSymbolOp = currValue.getDefiningOp<mlir_ts::ThisSymbolRefOp>())
            {
                funcName = thisSymbolOp.getIdentifierAttr().getValue();
                skipThisParam = true;
                thisValue = thisSymbolOp.getThisVal();
                initSpecGenContext.thisType = thisValue.getType();
            }
            else
            {
                // tried `super.genericMethod(...)` as a plausible trigger (a generic method
                // reference that isn't a plain SymbolRefOp/ThisSymbolRefOp) - it resolves via
                // SymbolRefOp too and didn't reach here, so this branch's reachability is
                // unconfirmed. Fail cleanly instead of crashing regardless.
                emitError(location) << TSLANG_CODE(20526) << "unsupported generic function reference";
                return mlir::failure();
            }

            // the program's call of a library function: what the library refuses for it is reported here (#2025), at the
            // innermost such call (`xs.map(x => Map.groupBy(...))` is Map.groupBy's); a refusal also ends the calls
            // around it without their own "can't instantiate"
            auto programCall = compileOptions.memoryModel == MemoryModelOwn && !isLocationInDefaultLib(location);
            auto savedLibraryCallLocation = libraryCallLocation;
            auto savedLibraryCallName = libraryCallName;
            auto savedLibraryCallRefused = libraryCallRefused;
            if (programCall)
            {
                libraryCallLocation = location;
                libraryCallName = funcName.str();
                libraryCallRefused = false;
            }

            auto [result, funcType, funcSymbolName] =
                instantiateSpecializedFunction(location, funcName, typeArguments, skipThisParam, operands, initSpecGenContext);
            auto refusedHere = libraryCallRefused;
            if (programCall)
            {
                libraryCallLocation = savedLibraryCallLocation;
                libraryCallName = savedLibraryCallName;
                libraryCallRefused = savedLibraryCallRefused || refusedHere;
            }

            if (mlir::failed(result) && refusedHere)
            {
                return mlir::failure();
            }

            if (mlir::failed(result))
            {
                emitError(location) << TSLANG_CODE(20543) << "can't instantiate function. '" << funcName
                                    << "' not all generic types can be identified";
                return mlir::failure();
            }

            if (!funcType && genContext.allowPartialResolve)
            {
                // an instance not made yet (`fib(n - 1)` in the dry run of `fib<si32>` itself): the call has no value,
                // read as `undefined`, so a type found from the returns is not the function's - it is discovered
                // again when it is made (hasUnresolvedReturn). A dry run around this one had it discovered again
                // anyway; with that dry run skipped (cheap dry runs) `fib<si32>` kept `s32 | undefined`.
                if (genContext.passResult)
                {
                    genContext.passResult->hasUnresolvedReturn = true;
                }

                return mlir::success();
            }

            return resolveFunctionWithCapture(location, StringRef(funcSymbolName), funcType, thisValue, false, genContext);
        }

        if (auto classOp = genResult.getDefiningOp<mlir_ts::ClassRefOp>())
        {
            auto classType = classOp.getType();
            auto [result, specType] = instantiateSpecializedClassType(location, classType, typeArguments, genContext);
            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            if (auto specClassType = dyn_cast_or_null<mlir_ts::ClassType>(specType))
            {
                return V(builder.create<mlir_ts::ClassRefOp>(
                    location, specClassType,
                    mlir::FlatSymbolRefAttr::get(builder.getContext(), specClassType.getName().getValue())));
            }

            if (specType)
            {
                return V(builder.create<mlir_ts::TypeRefOp>(location, specType));
            }

            return genResult;
        }

        if (auto ifaceOp = genResult.getDefiningOp<mlir_ts::InterfaceRefOp>())
        {
            auto interfaceType = ifaceOp.getType();
            auto [result, specType] =
                instantiateSpecializedInterfaceType(location, interfaceType, typeArguments, genContext);
            if (auto specInterfaceType = dyn_cast_or_null<mlir_ts::InterfaceType>(specType))
            {
                return V(builder.create<mlir_ts::InterfaceRefOp>(
                    location, specInterfaceType,
                    mlir::FlatSymbolRefAttr::get(builder.getContext(), specInterfaceType.getName().getValue())));
            }

            return genResult;
        }

        return genResult;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(Expression expression, NodeArray<TypeNode> typeArguments, const GenContext &genContext)
    {
        auto result = mlirGen(expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto genResult = V(result);
        // we can't leave here, template can have all parameters as default
        // if (typeArguments.size() == 0)
        // {
        //     return genResult;
        // }

        auto location = loc(expression);

        SmallVector<mlir::Value, 4> emptyOperands;
        return mlirGenSpecialized(location, genResult, typeArguments, emptyOperands, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ExpressionWithTypeArguments expressionWithTypeArgumentsAST,
                                 const GenContext &genContext)
    {
        return mlirGen(expressionWithTypeArgumentsAST->expression, expressionWithTypeArgumentsAST->typeArguments,
                       genContext);
    }

} // namespace mlirgen
} // namespace typescript
