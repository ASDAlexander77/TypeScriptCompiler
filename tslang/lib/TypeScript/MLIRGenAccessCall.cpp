// Property/element access and call/new code generation methods of MLIRGenImpl (see MLIRGenImpl.h).

#include "MLIRGenImpl.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/xxhash.h"

namespace typescript
{
namespace mlirgen
{

    ValueOrLogicalResult MLIRGenImpl::mlirGenCallThisMethod(mlir::Location location, mlir::Value thisValue, StringRef methodName,
                                               NodeArray<TypeNode> typeArguments, NodeArray<Expression> arguments,
                                               const GenContext &genContext)
    {
        // to remove temp var after call
        SymbolTableScopeT varScope(symbolTable);

        auto varDecl = std::make_shared<VariableDeclarationDOM>(THIS_TEMPVAR_NAME, thisValue.getType(), location);
        // a name for a value, not a variable of the program: where the value is a variable of a function around this one
        // (`for (const e of map)` in an arrow, while what the arrow captures is being found) the variable is what is
        // captured, already, by its own name - this name was captured too, and no function around has it ("can't resolve
        // name: .this", #2587)
        varDecl->setIgnoreCapturing();
        DECLARE(varDecl, thisValue);

        NodeFactory nf(NodeFactoryFlags::None);

        auto thisToken = nf.createIdentifier(S(THIS_TEMPVAR_NAME));
        auto callLogic = nf.createCallExpression(
            nf.createPropertyAccessExpression(thisToken, nf.createIdentifier(stows(methodName.str()))), typeArguments,
            arguments);

        return mlirGen(callLogic, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenPropertyAccessExpression(mlir::Location location, mlir::Value objectValue,
                                                         mlir::StringRef name, const GenContext &genContext)
    {
        assert(objectValue);
        MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, objectValue, name);
        if (!genContext.dummyRun && !genContext.allowPartialResolve)
        {
            cl.setBoundRefMaterializedCache(&boundRefMaterializedCache);
        }
        return mlirGenPropertyAccessExpressionLogic(location, objectValue, false, cl, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenPropertyAccessExpression(mlir::Location location, mlir::Value objectValue,
                                                         mlir::StringRef name, bool isConditional,
                                                         const GenContext &genContext)
    {
        assert(objectValue);
        MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, objectValue, name);
        if (!genContext.dummyRun && !genContext.allowPartialResolve)
        {
            cl.setBoundRefMaterializedCache(&boundRefMaterializedCache);
        }
        return mlirGenPropertyAccessExpressionLogic(location, objectValue, isConditional, cl, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenPropertyAccessExpression(mlir::Location location, mlir::Value objectValue,
                                                         mlir::Attribute id, const GenContext &genContext)
    {
        MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, objectValue, id);
        if (!genContext.dummyRun && !genContext.allowPartialResolve)
        {
            cl.setBoundRefMaterializedCache(&boundRefMaterializedCache);
        }
        return mlirGenPropertyAccessExpressionLogic(location, objectValue, false, cl, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenPropertyAccessExpression(mlir::Location location, mlir::Value objectValue,
                                                         mlir::Attribute id, bool isConditional,
                                                         const GenContext &genContext)
    {
        MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, objectValue, id);
        if (!genContext.dummyRun && !genContext.allowPartialResolve)
        {
            cl.setBoundRefMaterializedCache(&boundRefMaterializedCache);
        }
        return mlirGenPropertyAccessExpressionLogic(location, objectValue, isConditional, cl, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenPropertyAccessExpression(mlir::Location location, mlir::Value objectValue,
                                                         mlir::Attribute id, bool isConditional,
                                                         mlir::Value argument/*for index access*/,
                                                         const GenContext &genContext)
    {
        MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, objectValue, id, argument);
        if (!genContext.dummyRun && !genContext.allowPartialResolve)
        {
            cl.setBoundRefMaterializedCache(&boundRefMaterializedCache);
        }
        return mlirGenPropertyAccessExpressionLogic(location, objectValue, isConditional, cl, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenMemberNamedInBrackets(mlir::Location location, mlir::Value objectValue,
                                                                   mlir::Attribute id, bool isConditional,
                                                                   const GenContext &genContext)
    {
        MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, objectValue, id);
        cl.setNamedInBrackets();
        if (!genContext.dummyRun && !genContext.allowPartialResolve)
        {
            cl.setBoundRefMaterializedCache(&boundRefMaterializedCache);
        }
        return mlirGenPropertyAccessExpressionLogic(location, objectValue, isConditional, cl, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenPropertyAccessExpressionLogic(mlir::Location location, mlir::Value objectValue,
                                                              bool isConditional, MLIRPropertyAccessCodeLogic &cl,
                                                              const GenContext &genContext)
    {
        // `p.then(cb).then(next)`, a cb returning nothing: the first `then` (the default library's) gives an `any` (R of a
        // callback of no value), and `then` of it was looked up in the box at run time - an undefined has no keys, "a key of
        // null or undefined can't be read or written" (#1892). A promise is its value here: the chain goes on with the
        // library's `then`, `catch` (`__catch`) and `finally` (`__finally`)
        if (isa<mlir_ts::AnyType>(objectValue.getType()) && compileOptions.memoryModel != MemoryModelOwn)
        {
            auto name = cl.getName();
            if (name == "then" || name == "catch" || name == "finally")
            {
                auto callee = StringRef();
                if (auto callOp = objectValue.getDefiningOp<mlir_ts::CallOp>())
                {
                    callee = callOp.getCallee();
                }
                else if (auto callIndirectOp = objectValue.getDefiningOp<mlir_ts::CallIndirectOp>())
                {
                    if (auto symbolRefOp = callIndirectOp.getCallee().getDefiningOp<mlir_ts::SymbolRefOp>())
                    {
                        callee = symbolRefOp.getIdentifier();
                    }
                }
                // ...as is that of a call of an async function that gives an `any` (`async function a(): Promise<any>`,
                // #2032): its value, which has no `then` of its own to be found at run time
                if (callee.starts_with("then<") || callee.starts_with("__catch<") || callee.starts_with("__finally<")
                    || (!callee.empty() && asyncFunctionNames.contains(callee)))
                {
                    auto functionName = name == "catch" ? "__catch" : name == "finally" ? "__finally" : "then";
                    MLIRValueGuard<bool> promiseChainGuard(promiseChainOfAny);
                    promiseChainOfAny = true;
                    if (auto funcRef = extensionFunction(location, objectValue, functionName, genContext))
                    {
                        return funcRef;
                    }
                }
            }
        }

        if (isConditional && MLIRTypeCore::isNullableOrOptionalType(objectValue.getType()))
        {
            // TODO: replace with one op "Optional <has_value>, <value>"
            CAST_A(condValue, location, getBooleanType(), objectValue, genContext);

            auto propType = evaluateProperty(location, objectValue, cl.getName().str(), genContext);
            // `o.x?.y` of an `any`: undefined where `o.x` is null or undefined, else looked up at run time (#1637)
            if (!propType && isa<mlir_ts::AnyType>(objectValue.getType()))
            {
                auto isNullish = mlirGenIsNullish(location, objectValue, genContext);
                if (!isNullish)
                {
                    return mlir::failure();
                }

                return conditionalValue(location, isNullish,
                    [&]() -> ValueOrLogicalResult {
                        return cast(location, getAnyType(), builder.create<mlir_ts::UndefOp>(location, getUndefinedType()), genContext);
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        return mlirGenPropertyAccessExpressionBaseLogic(location, objectValue, cl, genContext);
                    });
            }

            if (!propType)
            {
                // (the trial access ignores its errors: one that found the member private says so here)
                if (accessDeniedAt(location))
                {
                    emitError(location) << TSLANG_CODE(20100) << deniedAccessMessage;
                    return mlir::failure();
                }

                emitError(location) << TSLANG_CODE(20101) << "Can't resolve property '" << cl.getName() << "' of type " << to_print(objectValue.getType());
                return mlir::failure();
            }

            auto ifOp = builder.create<mlir_ts::IfOp>(location, getOptionalType(propType), condValue, true);

            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());

            // value if true
            auto result = mlirGenPropertyAccessExpressionBaseLogic(location, objectValue, cl, genContext);
            auto value = V(result);

            // special case: conditional extension function <xxx>?.<ext>();
            if (auto createExtentionFunction = value.getDefiningOp<mlir_ts::CreateExtensionFunctionOp>())
            {
                // we need to convert into CreateBoundFunction, so it should be reference type for this, do I need to case value type into reference type?
                value = createBoundMethodFromExtensionMethod(location, createExtentionFunction);
                ifOp.getResults().front().setType(getOptionalType(value.getType()));
            }

            auto optValue = isa<mlir_ts::OptionalType>(value.getType())
                    ? value : mlirGenOptionalValueOf(location, value);
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{optValue});

            // else
            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());

            auto optUndefValue = builder.create<mlir_ts::OptionalUndefOp>(location, getOptionalType(value.getType()));
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{optUndefValue});

            builder.setInsertionPointAfter(ifOp);

            return ifOp.getResults().front();
        }
        else
        {
            return mlirGenPropertyAccessExpressionBaseLogic(location, objectValue, cl, genContext);
        }
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenPropertyAccessExpressionBaseLogic(mlir::Location location, mlir::Value objectValue,
                                                                  MLIRPropertyAccessCodeLogic &cl,
                                                                  const GenContext &genContext)
    {
        auto name = cl.getName();
        auto argument = cl.getArgument();
        auto actualType = objectValue.getType();
        // an access that failed with an error of its own (a class's member that isn't there) needs no
        // "Can't resolve property" after it
        auto errorsBefore = errorsSaid(genContext);

        LLVM_DEBUG(llvm::dbgs() << "\n\tResolving property '" << name << "' of type " << objectValue.getType(););

        auto accessLevelOf = [&](auto classType) {
            return cl.isNamedInBrackets() ? mlir_ts::AccessLevel::Any : detectAccessLevel(classType, genContext);
        };

        // load reference if needed, except TupleTuple, ConstTupleType
        if (auto refType = dyn_cast<mlir_ts::RefType>(actualType))
        {
            auto elementType = refType.getElementType();
            if (!isa<mlir_ts::TupleType>(elementType) && !isa<mlir_ts::ConstTupleType>(elementType))
            {
                objectValue = builder.create<mlir_ts::LoadOp>(location, elementType, objectValue);
                actualType = objectValue.getType();
                // ...and the access reads through what was loaded (`Ref(es[i]).k` of an object type: a field of
                // the reference itself failed the verifier)
                cl.setExpression(objectValue);
            }
        }

        // collapse union type
        mlir::Value collapsedUnionValue;
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(actualType))
        {
            mlir::Type baseType;
            if (!mth.isUnionTypeNeedsTag(location, unionType, baseType))
            {
                collapsedUnionValue = objectValue;
                LLVM_DEBUG(llvm::dbgs() << "\n!! mlirGenPropertyAccessExpressionBaseLogic: union type " << baseType << "\n";);
                actualType = baseType;
                // The value is the base type as well: a union of object types sharing one layout
                // (`{ kind: "a", r: number } | { kind: "b", r: number }`) is stored as it. Left a
                // union, the field was read through the union's reference - a PropertyRef the
                // verifier rejects.
                objectValue = builder.create<mlir_ts::CastOp>(location, baseType, objectValue);
                cl.setExpression(objectValue);
            }
        }

        // class member access
        auto classAccessWithObject = [&](mlir_ts::ClassType classType, mlir::Value objectValue) {

            LLVM_DEBUG(llvm::dbgs() << "\n\t...field: \t" << cl.getName(););
            auto accessingFromLevel = accessLevelOf(classType);
            LLVM_DEBUG(llvm::dbgs() << "\n\t = Accessing from level '" << accessingFromLevel << "'\n\n";);

            // a @weak field (own spec 93): the slot holds a WeakRef, read as the declared type
            auto weakField = [&](mlir::Value value) {
                if (value && compileOptions.memoryModel == MemoryModelOwn && isa<mlir_ts::WeakRefType>(value.getType()) &&
                    value.getDefiningOp<mlir_ts::LoadOp>())
                {
                    if (auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                        classInfo && classInfo->isWeakField(name))
                    {
                        return weakFieldRead(location, classInfo, name, value, genContext);
                    }
                }

                return value;
            };

            // through the class itself (`C.p` of `static p = 3; p = 4;`) no instance field: its static
            // (an instance field read off the class reference was "failed to legalize 'ts.ClassRef'")
            auto throughClass = objectValue && objectValue.getDefiningOp<mlir_ts::ClassRefOp>();
            if (auto value = throughClass ? mlir::Value() : cl.Class(classType, accessingFromLevel))
            {
                return weakField(value);
            }

            // a private field read from outside: its error is given, and nothing else is looked for
            if (cl.isAccessDenied())
            {
                deniedAccessAt = location;
                deniedAccessMessage = cl.getAccessDeniedMessage();
                return mlir::Value();
            }

            auto value = ClassMembersAccess(location, objectValue, classType.getName().getValue(), name,
                false, argument, accessingFromLevel, genContext);
            if (value && isa<mlir_ts::WeakRefType>(value.getType()))
            {
                return weakField(value);
            }

            // a base's field this class (or one between) declared again with a type of its own: the
            // base's slot, seen as that type. Stores see through the SafeCastOp to the slot
            // (mlirGenSaveLogicOneItem), as they do for a narrowed field
            if (value && value.getDefiningOp<mlir_ts::LoadOp>())
            {
                if (auto classInfo = getClassInfoByFullName(classType.getName().getValue()))
                {
                    if (auto readType = classFieldReadType(classInfo, name); readType && readType != value.getType())
                    {
                        auto castValue = castToNarrowedType(location, value, readType, genContext);
                        if (!castValue)
                        {
                            return mlir::Value();
                        }

                        auto viewOp = builder.create<mlir_ts::SafeCastOp>(location, readType, castValue, value);
                        viewOp->setAttr(DECLARED_FIELD_VIEW_ATTR_NAME, builder.getUnitAttr());
                        return V(viewOp);
                    }
                }
            }

            return value;
        };

        auto classAccess = [&](mlir_ts::ClassType classType) {
            return classAccessWithObject(classType, objectValue);
        };

        auto castFn = [this](mlir::Location location, mlir::Type type, mlir::Value value, const GenContext &genContext, bool disableStrictNullCheck) { return cast(location, type, value, genContext, disableStrictNullCheck); };

        // A tuple is an array as well: `[1, "a"].map(f)`, `[A, B].map(c => new c())`. A member of Array
        // that reads it, a tuple of unnamed elements has not got, is the member of an array of its
        // elements (mlirGenTupleAsArray). Not one that changes it (`t.reverse()`, `t.push(x)`): it would
        // change that array, not the tuple. Nor the protocols (iterator, toString): a tuple has its own.
        auto tupleAccess = [&](auto tupleType) -> mlir::Value {
            MLIRCodeLogic mcl(builder, compileOptions);
            auto [fieldIndex, fieldType, accessLevel] = mcl.TupleFieldTypeNoError(tupleType, cl.getAttribute());

            // ending in a rest element (`[name: string, ...nums: number[]]`, #2018): its length is the elements before
            // it and that array's; an element from it on is the array's, `t[1]` was the array itself
            auto restIndex = tupleType.size() > 0 && tupleType.getFieldInfo(tupleType.size() - 1).isRest
                ? (int)tupleType.size() - 1 : -1;
            if (restIndex >= 0 && fieldIndex < 0 && name == LENGTH_FIELD_NAME && isa<mlir_ts::TupleType>(objectValue.getType()))
            {
                auto restField = tupleType.getFieldInfo(restIndex);
                auto restArray = builder.create<mlir_ts::ExtractPropertyOp>(
                    location, restField.type, objectValue, builder.getDenseI64ArrayAttr({(int64_t)restIndex}));
                auto restLength = builder.create<mlir_ts::LengthOfOp>(location, builder.getIndexType(), restArray);
                auto restLengthNumber = cast(location, getNumberType(), restLength, genContext);
                if (restLengthNumber.failed_or_no_value())
                {
                    return mlir::Value();
                }

                auto fixedCount = builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(restIndex));
                return builder.create<mlir_ts::ArithmeticBinaryOp>(location, getNumberType(),
                    builder.getI32IntegerAttr((int)SyntaxKind::PlusToken), fixedCount, V(restLengthNumber));
            }

            if (restIndex >= 0 && fieldIndex == restIndex && isa<mlir::IntegerAttr>(cl.getAttribute()))
            {
                emitError(location) << TSLANG_CODE(20881) << "element " << restIndex
                                    << " of a tuple ending in a rest element is read by a rest element ('const [..., ...r] = t')";
                return mlir::Value();
            }

            if (fieldIndex < 0)
            {
                // a tuple's length is its number of elements, known here
                if (name == LENGTH_FIELD_NAME && (isTupleOfElements(tupleType) || tupleType.size() == 0))
                {
                    // ...but for its optional elements at the end, which count up to the last one there: `["a", 1]` of a
                    // `[string, number, string?]` is 2 long, as in JavaScript (#1882; it was 3)
                    auto fields = tupleType.getFields();
                    auto required = fields.size();
                    while (required > 0 && isa<mlir_ts::OptionalType>(fields[required - 1].type))
                    {
                        required--;
                    }

                    mlir::Value length = builder.create<mlir_ts::ConstantOp>(location, getNumberType(),
                                                                             builder.getF64FloatAttr(required));
                    if (required < fields.size() && isa<mlir_ts::TupleType>(objectValue.getType()))
                    {
                        for (auto index = required; index < fields.size(); index++)
                        {
                            auto element = builder.create<mlir_ts::ExtractPropertyOp>(
                                location, fields[index].type, objectValue, builder.getDenseI64ArrayAttr({(int64_t)index}));
                            auto there = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), element);
                            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{getNumberType()}, there, true);
                            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                            mlir::Value upTo = builder.create<mlir_ts::ConstantOp>(location, getNumberType(),
                                                                                   builder.getF64FloatAttr(index + 1));
                            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{upTo});
                            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{length});
                            builder.setInsertionPointAfter(ifOp);
                            length = ifOp.getResults().front();
                        }

                        return length;
                    }

                    return builder.create<mlir_ts::ConstantOp>(location, getNumberType(),
                                                               builder.getF64FloatAttr(tupleType.size()));
                }

                if (!isArrayReadMember(name))
                {
                    return cl.Tuple(tupleType);
                }

                if (auto arrayValue = mlirGenTupleAsArray(location, objectValue, genContext))
                {
                    return mlirGenPropertyAccessExpression(location, arrayValue, name, false, genContext);
                }
            }

            return cl.Tuple(tupleType);
        };

        mlir::Value value =
            mlir::TypeSwitch<mlir::Type, mlir::Value>(actualType)
                .Case<mlir_ts::EnumType>([&](auto enumType) -> mlir::Value {
                    auto constantOp = objectValue.getDefiningOp<mlir_ts::ConstantOp>();
                    if (constantOp && isa<mlir::DictionaryAttr>(constantOp.getValue()))
                    {
                        return cl.Enum(enumType);
                    }

                    // a value of the enum, not the enum: a member of the number or the string it is (`s.length`)
                    auto plainValue = cast(location, enumType.getElementType(), objectValue, genContext);
                    if (plainValue.failed_or_no_value())
                    {
                        return mlir::Value();
                    }

                    return mlirGenPropertyAccessExpression(location, V(plainValue), name, false, genContext);
                })
                .Case<mlir_ts::ConstTupleType>(tupleAccess)
                .Case<mlir_ts::TupleType>(tupleAccess)
                // a field of a @value value is a field of its storage tuple
                .Case<mlir_ts::ValueType>([&](auto valueType) {
                    cl.setExpression(valueStorage(location, objectValue));
                    auto storageType = mlir::cast<mlir_ts::TupleType>(valueType.getStorageType());
                    // ...and anything else of a @value class's value is a member of the class
                    if (auto classInfo = getValueClassInfo(valueType))
                    {
                        auto accessingFromLevel = accessLevelOf(classInfo->classType);
                        if (auto value = cl.TupleNoError(storageType, accessingFromLevel))
                        {
                            return value;
                        }

                        if (cl.isAccessDenied())
                        {
                            deniedAccessAt = location;
                            deniedAccessMessage = cl.getAccessDeniedMessage();
                            return mlir::Value();
                        }

                        return ValueClassMembersAccess(location, objectValue, classInfo, name, accessingFromLevel, genContext);
                    }

                    return cl.Tuple(storageType);
                })
                .Case<mlir_ts::StringType>([&](auto stringType) {
                    if (auto value = cl.String(stringType))
                    {
                        return value;
                    }

                    return mlir::Value();
                })
                .Case<mlir_ts::ConstArrayType>([&](auto arrayType) { 
#ifdef ARRAY_TYPE_AS_ARRAY_CLASS                    
                    if (auto genericClassTypeInfo = getGenericClassInfoByFullName("Array"))
                    {
                        auto classType = genericClassTypeInfo->classType;
                        SmallVector<mlir::Type> typeArg{arrayType.getElementType()};
                        auto [result, specType] = instantiateSpecializedClassType(location, classType,
                                typeArg, genContext, true);
                        auto accessFailed = false;
                        if (mlir::succeeded(result))
                        {
                            auto arrayNonConst = cast(location, mlir_ts::ArrayType::get(arrayType.getElementType()), objectValue, genContext);
                            if (arrayNonConst.failed())
                            {
                                return mlir::Value();
                            }

                            if (auto value = classAccessWithObject(mlir::cast<mlir_ts::ClassType>(specType), arrayNonConst))
                            {
                                return value;
                            }

                            accessFailed = true;
                        }

                        if (mlir::failed(result) && !accessFailed)
                        {
                            genContext.stop();
                            return mlir::Value();
                        }

                        genContext.postponedMessages->clear();
                    }
#endif

                    // find Array type
                    // TODO: should I mix use of Array and Array<T>?
                    // if (auto classInfo = getClassInfoByFullName("Array"))
                    // {
                    //     return classAccess(classInfo->classType);
                    // }

                    if (auto value = cl.Array(arrayType, compileOptions, castFn, genContext))
                    {
                        return value;
                    }

                    return mlir::Value();
                })
                .Case<mlir_ts::ArrayType>([&](auto arrayType) { 
#ifdef ARRAY_TYPE_AS_ARRAY_CLASS                    
                    if (auto genericClassTypeInfo = getGenericClassInfoByFullName("Array"))
                    {
                        auto classType = genericClassTypeInfo->classType;
                        SmallVector<mlir::Type> typeArg{arrayType.getElementType()};
                        auto [result, specType] = instantiateSpecializedClassType(location, classType,
                                typeArg, genContext, true);
                        auto accessFailed = false;
                        if (mlir::succeeded(result))
                        {
                            if (auto value = classAccess(mlir::cast<mlir_ts::ClassType>(specType)))
                            {
                                return value;
                            }

                            accessFailed = true;
                        }

                        if (mlir::failed(result) && !accessFailed)
                        {
                            genContext.stop();
                            return mlir::Value();
                        }

                        genContext.postponedMessages->clear();
                    }
#endif
                    // find Array type
                    // TODO: should I mix use of Array and Array<T>?
                    // if (auto classInfo = getClassInfoByFullName("Array"))
                    // {
                    //     return classAccess(classInfo->classType);
                    // }

                    if (auto value = cl.Array(arrayType, compileOptions, castFn, genContext))
                    {
                        return value;
                    }

                    return mlir::Value();
                })
                .Case<mlir_ts::RefType>([&](auto refType) { return cl.Ref(refType); })
                // `s.value` (own spec 23.1): a ts.Load of the place ts.SharedValueRef(s), so `s.value = x`
                // stores through that place the way a field store does (mlirGenSaveLogicOneItem)
                .Case<mlir_ts::SharedType>([&](auto sharedType) -> mlir::Value {
                    // any other member: an extension function, else "Can't resolve property" below
                    if (name != "value")
                    {
                        return mlir::Value();
                    }

                    auto elementType = sharedType.getElementType();
                    auto valueRef = builder.create<mlir_ts::SharedValueRefOp>(
                        location, mlir_ts::RefType::get(elementType), objectValue);
                    return builder.create<mlir_ts::LoadOp>(location, elementType, valueRef);
                })
                // `d.length` of an NpuArray (its elements are read by npuRead)
                .Case<mlir_ts::NpuArrayType>([&](auto npuArrayType) -> mlir::Value {
                    if (name != LENGTH_FIELD_NAME)
                    {
                        return mlir::Value();
                    }

                    auto length = npuArrayFunction(location, "__tslang_npu_array_length", {npuArrayType},
                                                   builder.getIndexType());
                    return builder.create<mlir_ts::CallOp>(location, length, mlir::ValueRange{objectValue}).getResult(0);
                })
                // `d.length` of a GpuArray (its elements are the GPU's, read by gpuRead or a kernel)
                .Case<mlir_ts::GpuArrayType>([&](auto) -> mlir::Value {
                    if (name != LENGTH_FIELD_NAME)
                    {
                        return mlir::Value();
                    }

                    return mlirGenGpuArrayLength(location, objectValue);
                })
                .Case<mlir_ts::ObjectType>([&](auto objectType) {
                    if (auto value = cl.Object(objectType))
                    {
                        // (a field asserted to be there: its value, and a write goes to its place, sameObjectAsserted)
                        auto storage = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType());
                        auto optionalType = dyn_cast<mlir_ts::OptionalType>(value.getType());
                        if (storage && optionalType && llvm::any_of(storage.getFields(), [&](const mlir_ts::FieldInfo &field) {
                                return field.isAsserted && field.id == cl.getAttribute(); }))
                        {
                            // (one that is missing all the same is undefined where its type can say so)
                            auto present = cast(location, optionalType.getElementType(), value, genContext);
                            if (present.failed_or_no_value())
                            {
                                return mlir::Value();
                            }

                            return V(builder.create<mlir_ts::SafeCastOp>(location, optionalType.getElementType(), V(present), value));
                        }

                        return value;
                    }

                    return mlir::Value();                    
                })
                .Case<mlir_ts::ObjectStorageType>([&](auto objectStorageType) { 
                    if (auto value = cl.RefLogic(objectStorageType))
                    {
                        return value;
                    }

                    return mlir::Value();                    
                })
                .Case<mlir_ts::SymbolType>([&](auto symbolType) -> mlir::Value {
                    // `s.description` of a symbol value
                    if (name == "description")
                    {
                        auto description = mlirGenSymbolMember(location, objectValue, name, genContext);
                        return description ? V(description) : mlir::Value();
                    }

                    return cl.Symbol(symbolType);
                })
                .Case<mlir_ts::NamespaceType>([&](auto namespaceType) {
                    auto namespaceInfo = getNamespaceByFullName(namespaceType.getName().getValue());
                    assert(namespaceInfo);

                    MLIRNamespaceGuard ng(currentNamespace);
                    // `ns.value` names the namespace's member and nothing else: a local variable
                    // `value` of the calling function, or a `value` of an outer namespace, is not
                    // `ns.value`. A name the namespace hasn't got is the error below. The names of
                    // `import * as M` are the module's, declared at the top level (see
                    // mlirGenImportBindings).
                    currentNamespace = namespaceInfo->isModuleImport ? rootNamespace : namespaceInfo;
                    return resolveIdentifierInNamespace(location, name, genContext);
                })
                .Case<mlir_ts::ClassStorageType>([&](auto classStorageType) {
                    LLVM_DEBUG(llvm::dbgs() << "\n\t...field: \t" << cl.getName(););
                    auto accessingFromLevel = accessLevelOf(classStorageType);
                    LLVM_DEBUG(llvm::dbgs() << "\n\t = Accessing from level '" << accessingFromLevel << "'\n\n";);

                    if (auto value = cl.TupleNoError(classStorageType, accessingFromLevel))
                    {
                        return value;
                    }

                    if (cl.isAccessDenied())
                    {
                        deniedAccessAt = location;
                        deniedAccessMessage = cl.getAccessDeniedMessage();
                        return mlir::Value();
                    }

                    return ClassMembersAccess(location, objectValue, 
                        classStorageType.getName().getValue(), name, true, argument, accessingFromLevel, genContext);
                })
                .Case<mlir_ts::ClassType>(classAccess)
                // a class as a value (`k: typeof M`): its statics, through the vtable of whichever class it
                // holds (ClassStaticFieldAccess reads VTABLE_NAME of it)
                .Case<mlir_ts::ClassValueType>([&](auto classValueType) -> mlir::Value {
                    if (name == VTABLE_NAME)
                    {
                        return classValuePart(location, objectValue, 0);
                    }

                    auto classType = mlir::cast<mlir_ts::ClassType>(classValueType.getClassType());
                    auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                    if (!classInfo)
                    {
                        return mlir::Value();
                    }

                    // a static class (`static class Helpers`) has no vtable and no subclass: the value is that class,
                    // whose members are read as through its name (its static method, read through the vtable,
                    // was "Expected 0 arguments, but got 1")
                    if (classInfo->isStatic)
                    {
                        auto classRef = builder.create<mlir_ts::ClassRefOp>(
                            location, classType, mlir::FlatSymbolRefAttr::get(builder.getContext(), classType.getName().getValue()));
                        return ClassMembersAccess(location, classRef, classInfo, name, false, argument,
                                                  detectAccessLevel(classType, genContext), genContext);
                    }

                    auto staticFieldIndex = classInfo->getStaticFieldIndex(MLIRHelper::TupleFieldName(name, builder.getContext()));
                    if (staticFieldIndex >= 0)
                    {
                        return ClassStaticFieldAccess(classInfo, location, objectValue, staticFieldIndex,
                                                      detectAccessLevel(classType, genContext), genContext);
                    }

                    // a static method has a vtable slot, which a subclass's static of that name takes
                    // over: through the value it is the static of the class the value holds
                    auto methodIndex = classInfo->getMethodIndex(name, /*preferStatic=*/true);
                    if (methodIndex >= 0 && classInfo->methods[methodIndex].isStatic)
                    {
                        return ClassMethodAccess(classInfo, location, objectValue, methodIndex, false,
                                                 detectAccessLevel(classType, genContext), genContext);
                    }

                    // `C.name` of a class value: the name of the class it holds, read from its table as an object's is (#2215)
                    if (name == "name" && classInfo->getHasVirtualTable() && !classInfo->isCppVTable && !classInfo->isValue)
                    {
                        return builder.create<mlir_ts::ActualClassTextOp>(location, getStringType(), objectValue,
                                                                          builder.getI32IntegerAttr(MEMBERS_HEADER_NAME));
                    }

                    emitError(location) << TSLANG_CODE(20102) << "'" << name << "' through a value of '" << to_print(classValueType)
                                        << "': only a static member can be reached through a class value";
                    return mlir::Value();
                })
                .Case<mlir_ts::InterfaceType>([&](auto interfaceType) {
                    return InterfaceMembers(
                        location, objectValue, interfaceType.getName().getValue(), cl.getAttribute(), 
                        argument, genContext);
                })
                .Case<mlir_ts::OptionalType>([&](auto optionalType) -> mlir::Value {
                    // a member of a missing @value value throws
                    if (MLIRTypeHelper::getMissingValueElement(optionalType))
                    {
                        auto present = mlirGenPresentValue(location, objectValue, genContext);
                        if (present.failed_or_no_value())
                        {
                            return mlir::Value();
                        }

                        return mlirGenPropertyAccessExpression(location, V(present), name, false, genContext);
                    }

                    // this is needed for conditional access to properties
                    auto elementType = optionalType.getElementType();
                    auto loadedValue = builder.create<mlir_ts::ValueOp>(location, elementType, objectValue);
                    return mlirGenPropertyAccessExpression(location, loadedValue, name, false, genContext);                
                })
                .Case<mlir_ts::UnionType>([&](auto unionType) -> mlir::Value {
                    if (MLIRTypeHelper::getMissingValueElement(unionType))
                    {
                        auto present = mlirGenPresentValue(location, objectValue, genContext);
                        if (present.failed_or_no_value())
                        {
                            return mlir::Value();
                        }

                        return mlirGenPropertyAccessExpression(location, V(present), name, false, genContext);
                    }

                    // a field of the member the value holds, where the members differ up to it
                    auto fieldRead = mlirGenUnionFieldRead(location, objectValue, name, genContext);
                    if (fieldRead.failed())
                    {
                        return mlir::Value();
                    }

                    if (fieldRead.value)
                    {
                        return V(fieldRead);
                    }

                    // (a tuple's length is how many elements it has; read as the first member's, it was a garbage number)
                    if (name == LENGTH_FIELD_NAME)
                    {
                        if (auto length = mlirGenUnionTupleElement(location, objectValue, UNION_TUPLE_LENGTH, genContext))
                        {
                            return length->failed_or_no_value() ? mlir::Value() : V((*length));
                        }
                    }

                    // a member of Array reading a union of tuples (`x.slice(1)`): of the array of the member it holds
                    if (isArrayReadMember(name))
                    {
                        auto arrayValue = mlirGenUnionOfTuplesAsArray(location, objectValue, unionType, genContext);
                        if (arrayValue.failed())
                        {
                            return mlir::Value();
                        }

                        if (arrayValue.value)
                        {
                            return mlirGenPropertyAccessExpression(location, V(arrayValue), name, false, genContext);
                        }
                    }

                    // the same field in every member (or a method, dispatched where it is called): read as the first
                    auto frontType = mth.getFirstNonNullUnionType(unionType);
                    //auto casted = cast(location, frontType, objectValue, genContext);
                    auto casted = builder.create<mlir_ts::GetValueFromUnionOp>(location, frontType, objectValue);

                    mlir::Value access = mlirGenPropertyAccessExpression(location, casted, name, false, genContext);

                    // ...but a function of any T (`function then<T, R>(this: T, f: (value: T) => R)`) is of the union, not of its
                    // first member: `f().then(x => ...)` of a `number | string` read its text as a number (#2136), and of a
                    // discriminated union gave the callback one shape (#2150)
                    if (auto extensionOp = access ? access.getDefiningOp<mlir_ts::CreateExtensionFunctionOp>() : mlir_ts::CreateExtensionFunctionOp();
                        extensionOp && isa_and_nonnull<mlir_ts::NamedGenericType>(mth.getFirstParamFromFuncRef(extensionOp.getFunc().getType())))
                    {
                        if (auto ofUnion = extensionFunctionLogic(location, extensionOp.getFunc(), objectValue, name, genContext))
                        {
                            return ofUnion;
                        }
                    }

                    // ...but of the type it has in all of them: `r.ok` of `{ ok: false ... } | { ok: true ... }` read as the
                    // first's literal, `false`, was a constant to an `if` and to `m[u.kind]` (#1604)
                    access = unionLiteralFieldAsDeclared(access, unionType, name);

                    // a method of every class the union may hold (`o.name()` of `A | B`) is the method of
                    // the one it holds: a call of it dispatches on the tag (mlirGenUnionMethodCall)
                    SmallVector<ClassInfo::TypePtr> memberClassInfos;
                    if (access && unionMethodMembers(location, unionType, name, memberClassInfos))
                    {
                        unionMethodAccesses[access] = {objectValue, name.str()};
                    }

                    return access;
                })
                .Case<mlir_ts::LiteralType>([&](auto literalType) {
                    auto elementType = literalType.getElementType();
                    auto castedValue = builder.create<mlir_ts::CastOp>(location, elementType, objectValue);
                    return mlirGenPropertyAccessExpression(location, castedValue, name, false, genContext);
                })
                .Default([&](auto type) {
                    LLVM_DEBUG(llvm::dbgs() << "\n\tCan't resolve property '" << name << "' of type " << objectValue.getType(););
                    return mlir::Value();
                });

        // a union of classes laid out as one, read as the first: a method of each is the method of the
        // class of the object, which a call of it asks (mlirGenUnionMethodCall)
        if (value && collapsedUnionValue)
        {
            SmallVector<ClassInfo::TypePtr> memberClassInfos;
            if (unionMethodMembers(location, mlir::cast<mlir_ts::UnionType>(collapsedUnionValue.getType()), name,
                                   memberClassInfos))
            {
                unionMethodAccesses[value] = {collapsedUnionValue, name.str()};
            }
        }

        // a member of a namespace merged with a function (`function f() {} namespace f { export let x = 5; }`, and the
        // properties a function is given after it, `f.x = 5`, lowerExpandoAssignments): the namespace's (TSLANG 191)
        if (!value)
        {
            if (auto symbolRefOp = objectValue.getDefiningOp<mlir_ts::SymbolRefOp>())
            {
                if (auto namespaceInfo = getNamespaceByFullName(symbolRefOp.getIdentifier()))
                {
                    auto nsName = mlir::FlatSymbolRefAttr::get(builder.getContext(), namespaceInfo->fullName);
                    auto namespaceRef = builder.create<mlir_ts::NamespaceRefOp>(location, namespaceInfo->namespaceType, nsName);
                    auto member = mlirGenPropertyAccessExpression(location, namespaceRef, name, false, genContext);
                    if (!member.failed_or_no_value())
                    {
                        return V(member);
                    }
                }
            }
        }

        // a method the class declares further down, not made yet (its members are made in order, a constructor
        // that calls it before it): the method, once made, not a function of that name called on the object
        // (`set` of `class M { constructor() { this.set(1) } set(v) {} }` was the library's `Reflect.set`)
        auto declaredFurtherDown = false;
        if (!value)
        {
            if (auto classType = dyn_cast<mlir_ts::ClassType>(objectValue.getType()))
            {
                auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                if (classInfo && classInfo->processingDeclaration && classInfo->getMethodIndex(name, false) < 0)
                {
                    for (auto &member : classInfo->processingDeclaration->members)
                    {
                        if (member == SyntaxKind::MethodDeclaration && member.as<MethodDeclaration>()->name == SyntaxKind::Identifier
                            && MLIRHelper::getName(member.as<MethodDeclaration>()->name) == name)
                        {
                            declaredFurtherDown = true;
                            break;
                        }
                    }
                }
            }
        }

        // extention logic: <obj>.<functionName>(this)
        if (!value && !declaredFurtherDown)
        {
            if (auto funcRef = extensionFunction(location, objectValue, name, genContext))
            {
                return funcRef;
            }

            // `p.catch(f)`, `p.finally(f)`: reserved words, which no function can be named. The default library's
            // extension functions for a promise - the value itself (GitHub #1144) - are `__catch` and `__finally`
            if (name == "catch" || name == "finally")
            {
                if (auto funcRef = extensionFunction(location, objectValue, name == "catch" ? "__catch" : "__finally",
                                                     genContext))
                {
                    return funcRef;
                }
            }

            // `a.with(i, v)` of an array, also a reserved word: the default library's is `_with` (#1784)
            if (name == "with" && isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(objectValue.getType()))
            {
                if (auto funcRef = extensionFunction(location, objectValue, "_with", genContext))
                {
                    return funcRef;
                }
            }
        }

        // `s.match(re)!.map(f)`: the map of an array of what it matched (#1706)
        if (!value && isMatchObject(objectValue.getType()) && isArrayReadMember(name))
        {
            auto arrayValue = mlirGenMatchAsArray(location, objectValue, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(arrayValue)
            return mlirGenPropertyAccessExpression(location, V(arrayValue), name, false, genContext);
        }

        // `x.name` of `x: any` is `x["name"]`, looked up at run time (mlirGenAnyKey)
        if (!value && isa<mlir_ts::AnyType>(objectValue.getType()))
        {
            auto key = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(name));
            return mlirGenAnyKey(location, objectValue, key, ANY_KEYS_OP_GET, genContext);
        }

        // an integer (`1..toString()`: an integer literal is an s32) has the members a number has: the default
        // library declares them on `number`. A member `number` has not got either is reported for the integer.
        // (`xs.length.toString()`: a length is an index, #2286; `x.toFixed(2)` of an f32, f16 or f64, #2540)
        if (!value && isa<mlir::IntegerType, mlir::IndexType, mlir::FloatType>(objectValue.getType()))
        {
            auto numberValue = builder.create<mlir_ts::CastOp>(location, getNumberType(), objectValue);
            if (evaluateProperty(location, numberValue, name.str(), genContext))
            {
                return mlirGenPropertyAccessExpression(location, numberValue, name, false, genContext);
            }

            numberValue->erase();
        }

        // ...and a character of a string (`s[0].toUpperCase()`, `for (const c of s) c.length`) the members a string has: it is
        // one in TypeScript (#1541)
        if (!value && isa<mlir_ts::CharType>(objectValue.getType()))
        {
            auto stringValue = cast(location, getStringType(), objectValue, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(stringValue)
            if (evaluateProperty(location, V(stringValue), name.str(), genContext))
            {
                return mlirGenPropertyAccessExpression(location, V(stringValue), name, false, genContext);
            }
        }

        // Without the default library, an array's map/filter/forEach/every/some are builtins, and
        // what map and filter give is a generator. An iterator has them too, as the default
        // library's __Iterator gives them (`a.map(f).map(g)`, `g().filter(f)`): each builtin is a
        // for...of over its receiver. After extension functions, so a user's own `map` wins.
        if (!value && compileOptions.enableBuiltins && compileOptions.noDefaultLib && cl.isIteratorCustomMethod())
        {
            if (auto elementType = getIteratorValueType(location, objectValue, genContext))
            {
                cl.setExpression(objectValue);
                return cl.CustomMethod(elementType);
            }
        }

        // a function with no `this` parameter called as a member, `x.twice()` of `function twice(x: number)`: TypeScript
        // refuses it, and it is taken where the value has no such member
        if (!value && !declaredFurtherDown)
        {
            if (auto funcRef = extensionFunction(location, objectValue, name, genContext, /*plainToo=*/true))
            {
                return funcRef;
            }
        }

        if (!value)
        {
            // -mm=own: a generator with no type written has no return() and throw() (the value given to return() is
            // lent, and the result would keep it, addGeneratorResumeMethods); one typed `Generator<T>` of a T that owns
            // nothing has them. Said so where they are asked for (#2020)
            std::string generatorNote;
            if (compileOptions.memoryModel == MemoryModelOwn && (name == "return" || name == "throw"))
            {
                mlir::SmallVector<mlir_ts::FieldInfo> generatorFields;
                if (auto objectType = dyn_cast<mlir_ts::ObjectType>(objectValue.getType());
                    objectType && mlir::succeeded(mth.getFields(objectType, generatorFields))
                    && llvm::any_of(generatorFields, [](auto &field) {
                           auto fieldName = dyn_cast_or_null<mlir::StringAttr>(field.id);
                           return fieldName && fieldName.getValue() == GENERATOR_STEP;
                       }))
                {
                    generatorNote = ": under -mm=own a generator has return() and throw() only with its type written, "
                                    "`function* g(): Generator<number>`, of values that own nothing";
                }
            }

            // During a speculative discovery/dummy run (e.g. inferring an enclosing
            // function's return type, which recurses into an object literal's method
            // bodies to guess ITS return type too), a sibling method's prototype may
            // not be registered into the literal's (mutable) object-storage type yet -
            // `this.siblingMethod(...)` used in an expression (not a bare statement)
            // then fails to resolve here even though it will resolve fine once real
            // compilation runs with all prototypes registered. Don't hard-fail the
            // whole discovery run over that; let the caller treat this as "unknown for
            // now" (same idiom as mlirGenCallExpression's `!result.value &&
            // genContext.allowPartialResolve` case above).
            //
            // It still says why: a message is shown only if the module then fails to compile,
            // and one that does may fail in this very run, before any other run reaches the
            // access - a function's return type is inferred this way. Without it the only error
            // was what the caller made of no value, "the condition has no value" in an `if` (#442).
            // (a member that may not be read from here has said so: notAccessible)
            if (genContext.dummyRun || genContext.allowPartialResolve)
            {
                if (!cl.isAccessDenied() && !accessDeniedAt(location))
                {
                    emitError(location) << TSLANG_CODE(20101) << "Can't resolve property '" << name << "' of type " << to_print(objectValue.getType())
                                        << generatorNote;
                }

                return mlir::success();
            }

            if (!cl.isAccessDenied() && !accessDeniedAt(location) && errorsSaid(genContext) == errorsBefore)
            {
                emitError(location) << TSLANG_CODE(20101) << "Can't resolve property '" << name << "' of type " << to_print(objectValue.getType())
                                    << generatorNote;
            }

            return mlir::failure();
        }

        return value;
    }

    mlir::Value MLIRGenImpl::extensionFunctionLogic(mlir::Location location, mlir::Value funcRef, mlir::Value thisValue, StringRef name,
                                  const GenContext &genContext)
    {
        if (!mth.isAnyFunctionType(funcRef.getType()))
        {
            return mlir::Value();
        }

        LLVM_DEBUG(llvm::dbgs() << "!! found extension by name for type: " << thisValue.getType()
                                << " function: " << name << ", value: " << funcRef << "\n";);

        auto thisTypeFromFunc = mth.getFirstParamFromFuncRef(funcRef.getType());

        LLVM_DEBUG(llvm::dbgs() << "!! this type of function is : " << thisTypeFromFunc << "\n";);

        // -mm=rc: a new array a method is called on (`[a, b].slice(1)`, `t.slice(1)` of a tuple made an array) is born
        // uncounted, and nothing gave it back: about 100 bytes a call. It gets the standing a new string has
        // (markFreshBlockOwned): a reference of its own, marked so, given back where nothing takes it (§9.30)
        if (compileOptions.isRefCounted() && isa<mlir_ts::ArrayType>(thisValue.getType()))
        {
            // (through casts of arrays only: a box, `const u: any = [{ id: 1 }]; u.map(f)`, took the array's one reference
            // over, and an array given back behind it was freed while the box held it)
            auto source = thisValue;
            while (auto castOp = source.getDefiningOp<mlir_ts::CastOp>())
            {
                if (!isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(castOp.getIn().getType()))
                {
                    break;
                }

                source = castOp.getIn();
            }

            auto *definingOp = source.getDefiningOp();
            auto isNewArray = isa_and_nonnull<mlir_ts::CreateArrayOp>(definingOp)
                || (isa_and_nonnull<mlir_ts::LoadOp>(definingOp) && definingOp->hasAttr(SPREAD_ARRAY_LITERAL_ATTR_NAME));
            if (isNewArray && !definingOp->hasAttr(OWNED_RESULT_ATTR_NAME) && isa<mlir_ts::ArrayType>(source.getType()))
            {
                builder.create<mlir_ts::RetainOp>(location, source);
                definingOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
            }
        }

        // a key of an `any` is read at run time: a function of the same name found in some namespace is no member
        // of it unless it takes an `any` (`foo.get = class {}` with `foo: any` found the library's generic
        // `Reflect.get<T, K>(target: T, ...)`, whose `T` takes anything, and assigned to it)
        if (isa<mlir_ts::AnyType>(thisValue.getType()) && !isa_and_nonnull<mlir_ts::AnyType>(thisTypeFromFunc) && !promiseChainOfAny)
        {
            return mlir::Value();
        }

        if (auto symbolOp = funcRef.getDefiningOp<mlir_ts::SymbolRefOp>())
        {
            // if (!isa<mlir_ts::GenericType>(symbolOp.getType()))
            if (!symbolOp->hasAttrOfType<mlir::BoolAttr>(GENERIC_ATTR_NAME))
            {
                auto funcType = mlir::cast<mlir_ts::FunctionType>(funcRef.getType());
                if (thisTypeFromFunc == thisValue.getType())
                {
                    // return funcRef;
                    auto thisRef = thisValue;
                    auto extensFuncVal = builder.create<mlir_ts::CreateExtensionFunctionOp>(
                        location, getExtensionFunctionType(funcType), thisRef, funcRef);
                    return extensFuncVal;
                }
            }
            else
            {
                // TODO: add checking constraint
                auto funcName = symbolOp.getIdentifierAttr().getValue();
                auto functionGenericTypeInfo = getGenericFunctionInfoByFullName(funcName);
                auto first = functionGenericTypeInfo->typeParams.front();
                if (first->hasConstraint())
                {
                    if (auto constraintType = getType(first->getConstraint(), genContext))
                    {
                        llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr,mlir::Type>> pairs{};
                        auto extendsResult = mth.extendsType(location, thisValue.getType(), constraintType, pairs);
                        if (extendsResult == ExtendsResult::False || extendsResult == ExtendsResult::Never)
                        {
                            // failed due to generic type constraints
                            return mlir::Value();
                        }
                    }                    
                }

                // TODO: finish it
                // it is generic function
                StringMap<mlir::Type> inferredTypes;
                inferType(location, thisTypeFromFunc, thisValue.getType(), inferredTypes, genContext);
                if (inferredTypes.size() > 0)
                {
                    // we found needed function
                    // return funcRef;
                    auto thisRef = thisValue;

                    LLVM_DEBUG(llvm::dbgs() << "\n!! recreate ExtensionFunctionOp (generic interface): '" << name << "'\n this ref: '" << thisRef << "'\n func ref: '" << funcRef
                    << "'\n";);

                    auto funcType = mlir::cast<mlir_ts::FunctionType>(funcRef.getType());
                    auto extensFuncVal = builder.create<mlir_ts::CreateExtensionFunctionOp>(
                        location, getExtensionFunctionType(funcType), thisRef, funcRef);
                    return extensFuncVal;                        
                }
            }
        }

        return mlir::Value();
    }

    mlir::Value MLIRGenImpl::ClassMembersAccess(mlir::Location location, mlir::Value thisValue, mlir::StringRef classFullName,
                             mlir::StringRef name, bool baseClass, mlir::Value argument, mlir_ts::AccessLevel accessingFromLevel, const GenContext &genContext)
    {
        auto classInfo = getClassInfoByFullName(classFullName);
        if (!classInfo)
        {
            auto genericClassInfo = getGenericClassInfoByFullName(classFullName);
            if (genericClassInfo)
            {
                // A static member of a generic class through the class itself (`Box.of(1)`): TypeScript
                // gives a static member no type parameter to use, so the class instantiated with any
                // arguments has it - each parameter's default, or its constraint, or `any`.
                if (thisValue && thisValue.getDefiningOp<mlir_ts::ClassRefOp>())
                {
                    // inside the class itself, `Box` is the instantiation being compiled: making another
                    // from within it is a class that is not finished yet
                    if (auto thisClassType = dyn_cast_or_null<mlir_ts::ClassType>(genContext.thisClassType))
                    {
                        // (its origin is recorded once it is finished; until then its name is the one
                        // these type arguments give the generic)
                        auto thisClassInfo = getClassInfoByFullName(thisClassType.getName().getValue());
                        if (thisClassInfo
                            && (thisClassInfo->originClassType == genericClassInfo->classType
                                || (!genContext.typeParamsWithArgs.empty()
                                    && thisClassType.getName().getValue() == getSpecializedClassName(genericClassInfo, genContext))))
                        {
                            auto thisClassRef = builder.create<mlir_ts::ClassRefOp>(
                                location, thisClassType,
                                mlir::FlatSymbolRefAttr::get(builder.getContext(), thisClassType.getName().getValue()));
                            // and its private members are this class's own: the level was found for the
                            // generic class, which is not the class being compiled
                            return ClassMembersAccess(location, thisClassRef, thisClassInfo, name, baseClass, argument,
                                                      std::max(accessingFromLevel, detectAccessLevel(thisClassType, genContext)),
                                                      genContext);
                        }
                    }
                }

                // (in a pass that only finds types too, as `new Box<number>()` instantiates there: without
                // the member, `const ok = Box.items.length == 0 && ...` found no type)
                if (thisValue && thisValue.getDefiningOp<mlir_ts::ClassRefOp>())
                {
                    SmallVector<mlir::Type> typeArguments;
                    llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> defaultsSoFar;
                    for (auto &typeParam : genericClassInfo->typeParams)
                    {
                        auto typeArgument = getTypeParameterDefault(typeParam, defaultsSoFar, genContext);
                        if (!typeArgument)
                        {
                            typeArgument = getAnyType();
                        }

                        defaultsSoFar.insert_or_assign(typeParam->getName(), std::make_pair(typeParam, typeArgument));
                        typeArguments.push_back(typeArgument);
                    }

                    auto [result, specType] =
                        instantiateSpecializedClassType(location, genericClassInfo->classType, typeArguments, genContext);
                    if (auto specClassType = mlir::succeeded(result) ? dyn_cast_or_null<mlir_ts::ClassType>(specType) : mlir_ts::ClassType())
                    {
                        auto specClassRef = builder.create<mlir_ts::ClassRefOp>(
                            location, specClassType,
                            mlir::FlatSymbolRefAttr::get(builder.getContext(), specClassType.getName().getValue()));
                        // (a class derived from it reaches its protected members)
                        return ClassMembersAccess(location, specClassRef, specClassType.getName().getValue(), name, baseClass,
                                                  argument, std::max(accessingFromLevel, detectAccessLevel(specClassType, genContext)),
                                                  genContext);
                    }
                }

                // we can't discover anything in generic class
                return mlir::Value();
            }

            emitError(location) << TSLANG_CODE(20103) << "Class can't be found " << classFullName;
            return mlir::Value();
        }

        // static field access (a member that failed with an error of its own needs no second one)
        auto errorsBefore = errorsSaid(genContext);
        auto value = ClassMembersAccess(location, thisValue, classInfo, name, baseClass, argument, accessingFromLevel, genContext);
        if (!value && !accessDeniedAt(location) && errorsSaid(genContext) == errorsBefore)
        {
            emitError(location) << TSLANG_CODE(20104) << "Class member '" << name << "' can't be found";
        }

        return value;
    }

    mlir::Value MLIRGenImpl::ClassGenericMethodAccess(ClassInfo::TypePtr classInfo, 
            mlir::Location location, mlir::Value thisValue, int genericMethodIndex, 
            bool isSuperClass, mlir_ts::AccessLevel accessingFromLevel, const GenContext &genContext)
    {
        auto genericMethodInfo = classInfo->staticGenericMethods[genericMethodIndex];
        if (accessingFromLevel < genericMethodInfo.accessLevel) {
            notAccessible(location, genericMethodInfo.name, genericMethodInfo.accessLevel, classInfo);
            return mlir::Value();
        }

        auto paramsArray = genericMethodInfo.funcProto->getParams();
        auto explicitThis = paramsArray.size() > 0 && paramsArray.front()->getName() == THIS_NAME;
        if (genericMethodInfo.isStatic && !explicitThis)
        {
            auto funcSymbolOp = builder.create<mlir_ts::SymbolRefOp>(
                location, genericMethodInfo.funcType,
                mlir::FlatSymbolRefAttr::get(builder.getContext(), genericMethodInfo.funcProto->getName()));
            funcSymbolOp->setAttr(GENERIC_ATTR_NAME, mlir::BoolAttr::get(builder.getContext(), true));
            return funcSymbolOp;
        }
        else
        {
            auto effectiveThisValue = getThisRefOfClass(location, classInfo->classType, thisValue, isSuperClass, genContext);
            auto effectiveFuncType = genericMethodInfo.funcProto->getFuncType();

            auto thisSymbOp = builder.create<mlir_ts::ThisSymbolRefOp>(
                location, getBoundFunctionType(effectiveFuncType), effectiveThisValue,
                mlir::FlatSymbolRefAttr::get(builder.getContext(), genericMethodInfo.funcProto->getName()));
            thisSymbOp->setAttr(GENERIC_ATTR_NAME, mlir::BoolAttr::get(builder.getContext(), true));
            return thisSymbOp;                
        }
    }

    mlir::Value MLIRGenImpl::ClassAccessorAccess(ClassInfo::TypePtr classInfo,
            mlir::Location location, mlir::Value thisValue, int accessorIndex,
            bool isSuperClass, mlir_ts::AccessLevel accessingFromLevel, const GenContext &genContext,
            bool finalReceiver)
    {

        auto accessorInfo = classInfo->accessors[accessorIndex];

        // TODO: finish access check for get/set methods

        auto getFunc = accessorInfo.get;
        auto setFunc = accessorInfo.set;
        mlir::Type accessorResultType;
        if (getFunc)
        {
            auto funcType = getFunc.funcType;
            if (funcType.getNumResults() > 0)
            {
                accessorResultType = funcType.getResult(0);
            }
        }

        if (!accessorResultType && setFunc)
        {
            accessorResultType = setFunc.funcType.getInput(accessorInfo.isStatic ? 0 : 1);
        }

        if (!accessorResultType)
        {
            emitError(location) << TSLANG_CODE(20038) << "can't resolve type of property";
            return mlir::Value();
        }

        // remove funcs if access level is not high
        if (getFunc && accessingFromLevel < accessorInfo.getAccessLevel) {
            getFunc = {};
        }
        if (setFunc && accessingFromLevel < accessorInfo.setAccessLevel) {
            setFunc = {};
        }

        if (accessorInfo.isStatic)
        {
            auto accessorOp = builder.create<mlir_ts::AccessorOp>(
                location, accessorResultType,
                getFunc ? mlir::FlatSymbolRefAttr::get(builder.getContext(), getFunc.name)
                            : mlir::FlatSymbolRefAttr{},
                setFunc ? mlir::FlatSymbolRefAttr::get(builder.getContext(), setFunc.name)
                            : mlir::FlatSymbolRefAttr{},
                mlir::Value());
            return accessorOp.getResult(0);
        }
        else
        {
            auto effectiveThisValue = getThisRefOfClass(location, classInfo->classType, thisValue, isSuperClass, genContext);

            // Accessor vtable dispatch (see accessor-vtable-dispatch-fix memory): overriding
            // a get/set pair in a subclass and accessing it through a BASE-TYPED reference
            // (an ordinary upcast, not `super`) used to always resolve statically to the
            // base's own accessor - accessors were never part of the vtable dispatch
            // decision at all, even though their backing get/set functions are ALREADY
            // registered as ordinary (virtual-by-default) MethodInfo entries with real
            // vtable slots via registerClassMethodMember/getVirtualTable, exactly like
            // regular methods. Mirror ClassMethodAccess's own isVirtual/isStorageType check
            // (isStorageType is true for `super.<accessor>`'s raw-struct thisValue, so this
            // naturally excludes super access from virtual dispatch, same as methods) and
            // route through the vtable via VirtualSymbolRefOp + the existing "indirect"
            // (function-value) ThisIndirectAccessorOp, instead of hardcoding this class's
            // own get/set symbol names. Checked BEFORE the isDynamicImport branch below,
            // same ordering as ClassMethodAccess - the vtable's own construction already
            // resolves dynamic-import-owned slots (mlirGenClassVirtualTableDefinition's
            // isOwnedByDynamicImport handling), so virtual dispatch through it is correct
            // regardless of module boundaries, without needing separate dlsym resolution.
            auto isStorageType = isa<mlir_ts::ClassStorageType>(thisValue.getType());

            auto findMethodInfo = [&](FunctionEntry funcEntry) -> const MethodInfo * {
                if (!funcEntry)
                {
                    return nullptr;
                }

                auto it = llvm::find_if(classInfo->methods,
                    [&](auto &m) { return m.funcName == funcEntry.name; });
                return it != classInfo->methods.end() ? &*it : nullptr;
            };

            auto getMethodInfo = findMethodInfo(getFunc);
            auto setMethodInfo = findMethodInfo(setFunc);

            // @final accessors (TSLANG 48): no subclass overrides them, so the ones this class has run
            if ((getMethodInfo || setMethodInfo) && (!getMethodInfo || getMethodInfo->isFinal) &&
                (!setMethodInfo || setMethodInfo->isFinal))
            {
                finalReceiver = true;
            }

            // a @final receiver's accessor is the one this class has, called directly when the class
            // is defined in this module, as a method is (ClassMethodAccess)
            auto direct = finalReceiver && !classInfo->isDeclaration && !classInfo->isImport &&
                          !classInfo->isDynamicImport && !classInfo->isCppVTable &&
                          !(getMethodInfo && getMethodInfo->isAbstract) && !(setMethodInfo && setMethodInfo->isAbstract);
            auto isVirtualAccessor = !direct && !isStorageType &&
                ((getMethodInfo && (getMethodInfo->isAbstract || getMethodInfo->isVirtual)) ||
                 (setMethodInfo && (setMethodInfo->isAbstract || setMethodInfo->isVirtual)));

            if (isVirtualAccessor)
            {
                // effectiveThisValue can still carry a wider static type here (e.g. a
                // union like `T | null` that the caller narrowed at the type-info level to
                // find classInfo, but never actually cast the VALUE to) - getThisRefOfClass
                // only narrows for the isSuperClass branch, a no-op otherwise.
                // mlirGenPropertyAccessExpression's vtable lookup needs a genuine class
                // reference, unlike the plain-AnyType ThisAccessorOp this branch replaces,
                // so cast explicitly first (same narrowing getThisRefOfClass already does
                // for super).
                CAST_A(vtableThisValue, location, classInfo->classType, effectiveThisValue, genContext);

                auto vtableAccess =
                    mlirGenPropertyAccessExpression(location, vtableThisValue, VTABLE_NAME, genContext);

                if (!vtableAccess)
                {
                    emitError(location) << TSLANG_CODE(20105) << "" << "class '" << classInfo->fullName << "' missing 'virtual table'";
                }

                EXIT_IF_FAILED_OR_NO_VALUE(vtableAccess)

                auto resolveVirtualAccessorFunc = [&](FunctionEntry funcEntry, const MethodInfo *methodInfo) -> mlir::Value {
                    if (!funcEntry)
                    {
                        return mlir::Value();
                    }

                    // a getter known as the accessor before it is a method of the class (one read while its body
                    // is discovered, TSLANG 175) has no slot yet: it is the function itself (a virtual setter beside
                    // it read the missing method's slot and crashed)
                    if (!methodInfo)
                    {
                        return builder.create<mlir_ts::SymbolRefOp>(
                            location, funcEntry.funcType, mlir::FlatSymbolRefAttr::get(builder.getContext(), funcEntry.name));
                    }

                    assert(genContext.allowPartialResolve || methodInfo->virtualIndex >= 0);

                    recordVirtualSlotRead(classInfo->fullName, methodInfo->name);
                    auto virtualSymbOp = builder.create<mlir_ts::VirtualSymbolRefOp>(
                        location, funcEntry.funcType, vtableAccess,
                        builder.getI32IntegerAttr(methodInfo->virtualIndex),
                        mlir::FlatSymbolRefAttr::get(builder.getContext(), funcEntry.name));
                    // a @final receiver of another module's class, as ClassMethodAccess marks it
                    if (finalReceiver && !methodInfo->isAbstract)
                    {
                        virtualSymbOp->setAttr(FINAL_RECEIVER_ATTR_NAME, builder.getUnitAttr());
                    }

                    return virtualSymbOp;
                };

                auto getterValue = resolveVirtualAccessorFunc(getFunc, getMethodInfo);
                auto setterValue = resolveVirtualAccessorFunc(setFunc, setMethodInfo);

                auto opaqueThisType = mlir_ts::OpaqueType::get(builder.getContext());
                if (!getterValue)
                {
                    getterValue = builder.create<mlir_ts::UndefOp>(
                        location, mlir_ts::FunctionType::get(builder.getContext(), {opaqueThisType}, {accessorResultType}, false));
                }

                if (!setterValue)
                {
                    setterValue = builder.create<mlir_ts::UndefOp>(
                        location, mlir_ts::FunctionType::get(builder.getContext(), {opaqueThisType, accessorResultType}, {}, false));
                }

                auto thisIndirectAccessorOp = builder.create<mlir_ts::ThisIndirectAccessorOp>(
                    location, accessorResultType, vtableThisValue, getterValue, setterValue, mlir::Value());
                return thisIndirectAccessorOp.getResult(0);
            }

            if (classInfo->isDynamicImport)
            {
                // A plain FlatSymbolRefAttr (the path below) lowers to a call the static linker
                // must resolve - but a -shared importer never links against the exporter's .lib
                // (see cross-module-instanceof-investigation.md), so it needs the same runtime
                // resolution ClassMethodAccess already does for dynamic-import members: resolve
                // each accessor function to a VALUE (direct ref / dlsym-style global / inline
                // SearchForAddressOfSymbolOp) and drive the call through the "indirect"
                // (function-pointer) accessor op instead of the symbol-attr one.
                auto resolveAccessorFunc = [&](FunctionEntry funcEntry) -> mlir::Value {
                    if (!funcEntry)
                    {
                        return mlir::Value();
                    }

                    StringRef funcName = funcEntry.name;
                    auto effectiveFuncType = funcEntry.funcType;

                    if (auto funcOp = lookupModuleSymbol<mlir_ts::FuncOp>(funcName))
                    {
                        if (!funcOp.getBody().empty())
                        {
                            return builder.create<mlir_ts::SymbolRefOp>(
                                location, effectiveFuncType, mlir::FlatSymbolRefAttr::get(builder.getContext(), funcName));
                        }
                    }

                    auto globalFuncVar = resolveFullNameIdentifier(location, funcName, false, genContext);
                    if (!globalFuncVar)
                    {
                        auto symbolNameValue = V(mlirGenStringValue(location, funcEntry.dllName.empty() ? funcName.str() : funcEntry.dllName, true));
                        auto referenceToFuncOpaque = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(
                            location, getOpaqueType(), symbolNameValue);
                        auto castResult = cast(location, effectiveFuncType, referenceToFuncOpaque, genContext);
                        if (castResult.failed_or_no_value())
                        {
                            emitError(location) << TSLANG_CODE(20106) << "Class member '" << funcName << "' can't be resolved (dynamic import)";
                            return mlir::Value();
                        }

                        globalFuncVar = V(castResult);
                    }

                    return globalFuncVar;
                };

                auto getterValue = resolveAccessorFunc(getFunc);
                auto setterValue = resolveAccessorFunc(setFunc);
                if ((getFunc && !getterValue) || (setFunc && !setterValue))
                {
                    return mlir::Value();
                }

                auto opaqueThisType = mlir_ts::OpaqueType::get(builder.getContext());
                if (!getterValue)
                {
                    getterValue = builder.create<mlir_ts::UndefOp>(
                        location, mlir_ts::FunctionType::get(builder.getContext(), {opaqueThisType}, {accessorResultType}, false));
                }

                if (!setterValue)
                {
                    setterValue = builder.create<mlir_ts::UndefOp>(
                        location, mlir_ts::FunctionType::get(builder.getContext(), {opaqueThisType, accessorResultType}, {}, false));
                }

                auto thisIndirectAccessorOp = builder.create<mlir_ts::ThisIndirectAccessorOp>(
                    location, accessorResultType, effectiveThisValue, getterValue, setterValue, mlir::Value());
                return thisIndirectAccessorOp.getResult(0);
            }

            auto thisAccessorOp = builder.create<mlir_ts::ThisAccessorOp>(
                location, accessorResultType, effectiveThisValue,
                getFunc ? mlir::FlatSymbolRefAttr::get(builder.getContext(), getFunc.name)
                            : mlir::FlatSymbolRefAttr{},
                setFunc ? mlir::FlatSymbolRefAttr::get(builder.getContext(), setFunc.name)
                            : mlir::FlatSymbolRefAttr{},
                mlir::Value());
            return thisAccessorOp.getResult(0);
        }

    }

    mlir::Value MLIRGenImpl::ClassIndexAccess(ClassInfo::TypePtr classInfo,
            mlir::Location location, mlir::Value thisValue, mlir::Value argument, bool isSuperClass, mlir_ts::AccessLevel accessingFromLevel, const GenContext &genContext)
    {

        if (classInfo->indexes.size() == 0)
        {
            emitError(location) << TSLANG_CODE(20107) << "indexer is not declared";
            return mlir::Value();
        }

        auto indexInfo = classInfo->indexes.front();
        auto getFunc = indexInfo.get;
        auto setFunc = indexInfo.set;

        if (!indexInfo.indexSignature || indexInfo.indexSignature.getNumResults() == 0)
        {
            emitError(location) << TSLANG_CODE(20108) << "can't resolve type of indexer";
            return mlir::Value();
        }

        // remove funcs if access level is not high
        if (getFunc && accessingFromLevel < indexInfo.getAccessLevel) {
            getFunc = {};
        }
        if (setFunc && accessingFromLevel < indexInfo.setAccessLevel) {
            setFunc = {};
        }

        auto indexResultType = indexInfo.indexSignature.getResult(0);
        auto argumentType = indexInfo.indexSignature.getInput(0);

        // sync index
        CAST_A(result, location, argumentType, argument, genContext);

        // same repair ClassMethodAccess/ClassAccessorAccess apply: `super[i]`'s
        // thisValue is still the raw by-value ClassStorageType struct at this point,
        // not a pointer - getThisRefOfClass detects that case and materializes it,
        // same as it always did for `super.method()`/`super.<accessor>`.
        auto effectiveThisValue = getThisRefOfClass(location, classInfo->classType, thisValue, isSuperClass, genContext);

        if (classInfo->isDynamicImport)
        {
            // same reasoning as ClassAccessorAccess's isDynamicImport branch: a plain
            // FlatSymbolRefAttr lowers to a call the static linker must resolve, but a
            // -shared importer never links against the exporter's .lib (see
            // cross-module-instanceof-investigation.md) - resolve get/set to VALUEs
            // (direct ref / dlsym-style global / inline SearchForAddressOfSymbolOp) and
            // drive the call through ThisIndirectIndexAccessorOp instead.
            auto resolveIndexFunc = [&](FunctionEntry funcEntry) -> mlir::Value {
                if (!funcEntry)
                {
                    return mlir::Value();
                }

                StringRef funcName = funcEntry.name;
                auto effectiveFuncType = funcEntry.funcType;

                if (auto funcOp = lookupModuleSymbol<mlir_ts::FuncOp>(funcName))
                {
                    if (!funcOp.getBody().empty())
                    {
                        return builder.create<mlir_ts::SymbolRefOp>(
                            location, effectiveFuncType, mlir::FlatSymbolRefAttr::get(builder.getContext(), funcName));
                    }
                }

                auto globalFuncVar = resolveFullNameIdentifier(location, funcName, false, genContext);
                if (!globalFuncVar)
                {
                    auto symbolNameValue = V(mlirGenStringValue(location, funcEntry.dllName.empty() ? funcName.str() : funcEntry.dllName, true));
                    auto referenceToFuncOpaque = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(
                        location, getOpaqueType(), symbolNameValue);
                    auto castResult = cast(location, effectiveFuncType, referenceToFuncOpaque, genContext);
                    if (castResult.failed_or_no_value())
                    {
                        emitError(location) << TSLANG_CODE(20106) << "Class member '" << funcName << "' can't be resolved (dynamic import)";
                        return mlir::Value();
                    }

                    globalFuncVar = V(castResult);
                }

                return globalFuncVar;
            };

            auto getterValue = resolveIndexFunc(getFunc);
            auto setterValue = resolveIndexFunc(setFunc);
            if ((getFunc && !getterValue) || (setFunc && !setterValue))
            {
                return mlir::Value();
            }

            auto opaqueThisType = mlir_ts::OpaqueType::get(builder.getContext());
            if (!getterValue)
            {
                getterValue = builder.create<mlir_ts::UndefOp>(
                    location, mlir_ts::FunctionType::get(builder.getContext(), {opaqueThisType, argumentType}, {indexResultType}, false));
            }

            if (!setterValue)
            {
                setterValue = builder.create<mlir_ts::UndefOp>(
                    location, mlir_ts::FunctionType::get(builder.getContext(), {opaqueThisType, argumentType, indexResultType}, {}, false));
            }

            auto thisIndirectIndexAccessorOp = builder.create<mlir_ts::ThisIndirectIndexAccessorOp>(
                location, indexResultType, effectiveThisValue, V(result), getterValue, setterValue, mlir::Value());
            return elementReadAsNumber(location, classInfo, thisIndirectIndexAccessorOp.getResult(0));
        }

        auto thisIndexAccessorOp = builder.create<mlir_ts::ThisIndexAccessorOp>(
            location, indexResultType, effectiveThisValue, V(result),
            getFunc ? mlir::FlatSymbolRefAttr::get(builder.getContext(), getFunc.name)
                        : mlir::FlatSymbolRefAttr{},
            setFunc ? mlir::FlatSymbolRefAttr::get(builder.getContext(), setFunc.name)
                        : mlir::FlatSymbolRefAttr{},
            mlir::Value());
        return elementReadAsNumber(location, classInfo, thisIndexAccessorOp.getResult(0));
    }

    mlir::Value MLIRGenImpl::ClassBaseClassAccess(ClassInfo::TypePtr classInfo, ClassInfo::TypePtr baseClass, int index,
            mlir::Location location, mlir::Value thisValue, StringRef name, mlir::Value argument, mlir_ts::AccessLevel accessingFromLevel, const GenContext &genContext,
            bool finalReceiver)
    {

        // first base is "super."
        if (index == 0 && name == SUPER_NAME)
        {
            auto result = mlirGenPropertyAccessExpression(location, thisValue, baseClass->fullName, genContext);
            auto value = V(result);
            return value;
        }

        auto value = ClassMembersAccess(location, thisValue, baseClass, name, true, argument, accessingFromLevel, genContext,
                                        finalReceiver);
        if (value)
        {
            return value;
        }

        SmallVector<ClassInfo::TypePtr> fieldPath;
        if (classHasField(baseClass, name, fieldPath))
        {
            // load value from path
            auto currentObject = thisValue;
            for (auto &chain : fieldPath)
            {
                // a class whose fields failed has no base to read (no value, though no failure either): the
                // next read was given a null object and crashed
                auto fieldResult =
                    mlirGenPropertyAccessExpression(location, currentObject, chain->fullName, genContext);
                auto fieldValue = fieldResult.failed() ? mlir::Value() : V(fieldResult);
                if (!fieldValue)
                {
                    emitError(location) << TSLANG_CODE(20109) << "Can't resolve field/property/base '" << chain->fullName
                                        << "' of class '" << classInfo->fullName << "'\n";
                    return mlir::Value();
                }

                currentObject = fieldValue;
            }

            // last value
            auto result = accessingFromLevel == mlir_ts::AccessLevel::Any
                ? mlirGenMemberNamedInBrackets(location, currentObject, builder.getStringAttr(name), false, genContext)
                : mlirGenPropertyAccessExpression(location, currentObject, name, genContext);
            auto value = V(result);
            if (value)
            {
                return value;
            }
        }

        return mlir::Value();
    }    

    mlir::Value MLIRGenImpl::ClassMembersAccess(mlir::Location location, mlir::Value thisValue, ClassInfo::TypePtr classInfo,
                             mlir::StringRef name, bool isSuperClass, mlir::Value argument, mlir_ts::AccessLevel accessingFromLevel, const GenContext &genContext,
                             bool finalReceiver)
    {
        assert(classInfo);

        // A value whose own type is @final has no subclass: whichever class up the chain has the
        // member, that member is the one it runs. Kept through the walk to the base classes, which
        // reach here as `isSuperClass`.
        finalReceiver = finalReceiver || (!isSuperClass && classInfo->isFinal);

        LLVM_DEBUG(llvm::dbgs() << "\n\t looking for member: " << name << " in class '" << classInfo->fullName << "'\n";);

        // indexer access
        if (name == INDEX_ACCESS_FIELD_NAME)
        {
            if (!classInfo->indexes.empty())
            {
                return ClassIndexAccess(classInfo, location, thisValue, argument, isSuperClass, accessingFromLevel, genContext);
            }
        }

        auto staticFieldIndex = classInfo->getStaticFieldIndex(
            MLIRHelper::TupleFieldName(name, builder.getContext()));
        if (staticFieldIndex >= 0)
        {
            return ClassStaticFieldAccess(classInfo, location, thisValue, staticFieldIndex, accessingFromLevel, genContext);
        }

        // check method access: through the class itself (`A.compare`) its static method, through an
        // object its instance one, when it has both
        auto throughClass = thisValue && thisValue.getDefiningOp<mlir_ts::ClassRefOp>();
        auto methodIndex = classInfo->getMethodIndex(name, throughClass);
        // `C.foo` of `class C { foo() }` and `namespace C { export function foo() }`: the namespace's function, not
        // the instance method (TSLANG 178)
        if (methodIndex >= 0 && throughClass && !isSuperClass && !classInfo->methods[methodIndex].isStatic)
        {
            if (auto namespaceInfo = getNamespaceByFullName(classInfo->fullName))
            {
                GenContext partialGenContext(genContext);
                partialGenContext.allowPartialResolve = true;
                auto nsName = mlir::FlatSymbolRefAttr::get(builder.getContext(), namespaceInfo->fullName);
                auto namespaceRef = builder.create<mlir_ts::NamespaceRefOp>(location, namespaceInfo->namespaceType, nsName);
                auto member = mlirGenPropertyAccessExpression(location, namespaceRef, name, partialGenContext);
                if (!member.failed_or_no_value())
                {
                    return V(member);
                }
            }
        }

        if (methodIndex >= 0)
        {
            return ClassMethodAccess(classInfo, location, thisValue, methodIndex, isSuperClass, accessingFromLevel, genContext,
                                     finalReceiver);
        }

        // static generic methods
        auto genericMethodIndex = classInfo->getGenericMethodIndex(name);
        if (genericMethodIndex >= 0)
        {        
            return ClassGenericMethodAccess(classInfo, location, thisValue, genericMethodIndex, isSuperClass, accessingFromLevel, genContext);
        }        

        // check accessor (the static one through the class, as for a method)
        auto accessorIndex = classInfo->getAccessorIndex(name, throughClass);
        if (accessorIndex >= 0)
        {
            return ClassAccessorAccess(classInfo, location, thisValue, accessorIndex, isSuperClass, accessingFromLevel, genContext,
                                       finalReceiver);
        }

        for (auto [index, baseClass] : enumerate(classInfo->baseClasses))
        {
            auto effectiveAccessingFromLevel = accessingFromLevel == mlir_ts::AccessLevel::Private 
                ? mlir_ts::AccessLevel::Protected : accessingFromLevel;
            auto value = ClassBaseClassAccess(classInfo, baseClass, index, location, 
                thisValue, name, argument, effectiveAccessingFromLevel, genContext, finalReceiver);
            if (value)
            {
                return value;
            }
        }

        // a member of a namespace merged with the class (`class C {} namespace C { export var x }`), read through the
        // class (`C.x`): the namespace's
        if (throughClass && !isSuperClass)
        {
            if (auto namespaceInfo = getNamespaceByFullName(classInfo->fullName))
            {
                auto nsName = mlir::FlatSymbolRefAttr::get(builder.getContext(), namespaceInfo->fullName);
                auto namespaceRef = builder.create<mlir_ts::NamespaceRefOp>(location, namespaceInfo->namespaceType, nsName);
                auto member = mlirGenPropertyAccessExpression(location, namespaceRef, name, genContext);
                if (!member.failed_or_no_value())
                {
                    return V(member);
                }
            }
        }

        if (isSuperClass || genContext.allowPartialResolve || accessDeniedAt(location))
        {
            return mlir::Value();
        }

        // a name the class does not have, of a class with a string index signature (`b.y`, `this.x = 1` of
        // `class Bag { [key: string]: any }`): one of its entries, `b["y"]`, as TypeScript has it (#1950)
        // (not of a dictionary, ObjectDictionary: a name it does not have is looked up elsewhere - an extension of it)
        if (!throughClass && !isSuperClass && !classInfo->indexes.empty() && classInfo->indexes.front().indexSignature
            && !dictionaryClassInfoOf(classInfo->classType, genContext)
            && classInfo->indexes.front().indexSignature.getNumInputs() > 0
            && isa<mlir_ts::StringType>(classInfo->indexes.front().indexSignature.getInput(0)))
        {
            auto key = V(mlirGenStringValue(location, name.str()));
            if (auto entry = ClassIndexAccess(classInfo, location, thisValue, key, isSuperClass, accessingFromLevel, genContext))
            {
                return entry;
            }
        }

        emitError(location) << TSLANG_CODE(20110) << "can't resolve property/field/base '" << name << "' of class '" << classInfo->fullName
                            << "'\n";

        return mlir::Value();
    }

    // A member of a @value class's value that is not one of its fields: an instance method, called
    // directly with the value as its `this` (an extension function of it: no vtable, nothing bound),
    // or a getter, called the same way. Anything else is looked up as for any class, which says what
    // it can't find.
    mlir::Value MLIRGenImpl::ValueClassMembersAccess(mlir::Location location, mlir::Value thisValue, ClassInfo::TypePtr classInfo,
                                                     mlir::StringRef name, mlir_ts::AccessLevel accessingFromLevel,
                                                     const GenContext &genContext)
    {
        auto methodIndex = classInfo->getMethodIndex(name);
        if (methodIndex >= 0 && !classInfo->methods[methodIndex].isStatic)
        {
            auto &methodInfo = classInfo->methods[methodIndex];
            if (accessingFromLevel < methodInfo.accessLevel)
            {
                notAccessible(location, methodInfo.name, methodInfo.accessLevel, classInfo);
                return mlir::Value();
            }

            auto funcRef = valueClassFunctionRef(location, classInfo, methodInfo, genContext);
            if (!funcRef)
            {
                return mlir::Value();
            }

            return builder.create<mlir_ts::CreateExtensionFunctionOp>(
                location, getExtensionFunctionType(methodInfo.funcType), thisValue, funcRef);
        }

        auto accessorIndex = classInfo->getAccessorIndex(name);
        if (accessorIndex >= 0 && !classInfo->accessors[accessorIndex].isStatic)
        {
            return ClassAccessorAccess(classInfo, location, thisValue, accessorIndex, false, accessingFromLevel, genContext,
                                       /*finalReceiver=*/true);
        }

        return ClassMembersAccess(location, thisValue, classInfo, name, false, mlir::Value(), accessingFromLevel, genContext);
    }

    // The function of a method or the constructor of a @value class, to call directly: its symbol, or,
    // for a class imported from a DLL loaded at run time, the address the DLL has for it (as
    // ClassMethodAccess resolves a dynamic import's member).
    mlir::Value MLIRGenImpl::valueClassFunctionRef(mlir::Location location, ClassInfo::TypePtr classInfo,
                                                   const MethodInfo &methodInfo, const GenContext &genContext)
    {
        StringRef funcName = methodInfo.funcName;
        auto symbolRef = [&]() -> mlir::Value {
            return builder.create<mlir_ts::SymbolRefOp>(location, methodInfo.funcType,
                                                        mlir::FlatSymbolRefAttr::get(builder.getContext(), funcName));
        };

        if (!classInfo->isDynamicImport)
        {
            return symbolRef();
        }

        if (auto funcOp = lookupModuleSymbol<mlir_ts::FuncOp>(funcName); funcOp && !funcOp.getBody().empty())
        {
            return symbolRef();
        }

        if (auto globalFuncVar = resolveFullNameIdentifier(location, funcName, false, genContext))
        {
            return globalFuncVar;
        }

        auto symbolNameValue = V(mlirGenStringValue(location, methodInfo.dllName.empty() ? funcName.str() : methodInfo.dllName, true));
        auto referenceToFuncOpaque = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(location, getOpaqueType(), symbolNameValue);
        auto castResult = cast(location, methodInfo.funcType, referenceToFuncOpaque, genContext);
        if (castResult.failed_or_no_value())
        {
            emitError(location) << TSLANG_CODE(20106) << "Class member '" << funcName << "' can't be resolved (dynamic import)";
            return mlir::Value();
        }

        return V(castResult);
    }

    mlir::Value MLIRGenImpl::InterfaceMembers(mlir::Location location, mlir::Value interfaceValue, mlir::StringRef interfaceFullName,
                                 mlir::Attribute id, mlir::Value argument, const GenContext &genContext)
    {
        auto interfaceInfo = getInterfaceInfoByFullName(interfaceFullName);
        if (!interfaceInfo)
        {
            auto genericInterfaceInfo = getGenericInterfaceInfoByFullName(interfaceFullName);
            if (genericInterfaceInfo)
            {
                // we can't detect value of generic interface (we can only if it is specialization)
                emitError(location) << TSLANG_CODE(20111) << "Interface can't be found " << interfaceFullName;
                return mlir::Value();
            }

            return mlir::Value();
        }

        assert(interfaceInfo);

        // static field access
        auto value = InterfaceMembers(location, interfaceValue, interfaceInfo, id, argument, genContext);
        if (!value)
        {
            emitError(location) << TSLANG_CODE(20112) << "Interface member " << id << " can't be found in interface '" << interfaceInfo->name << "'";
        }

        return value;
    }

    mlir::Value MLIRGenImpl::InterfaceMembers(mlir::Location location, mlir::Value interfaceValue, InterfaceInfo::TypePtr interfaceInfo, 
        mlir::Attribute id, mlir::Value argument, const GenContext &genContext)
    {
        assert(interfaceInfo);

        // indexer access
        auto nameAttr = mlir::dyn_cast<mlir::StringAttr>(id);
        if (nameAttr && nameAttr.getValue() == INDEX_ACCESS_FIELD_NAME)
        {
            return InterfaceIndexAccess(interfaceInfo, location, interfaceValue, argument, genContext);
        }

        // check field access
        int fieldVTableOffset;
        if (auto fieldInfo = interfaceInfo->findField(id, fieldVTableOffset))
        {
            return InterfaceFieldAccess(location, interfaceValue, fieldInfo, fieldVTableOffset);
        }

        // check method access
        if (nameAttr)
        {
            int methodVTableOffset;
            if (auto methodInfo = interfaceInfo->findMethod(nameAttr.getValue(), methodVTableOffset))
            {
                return InterfaceMethodAccess(location, interfaceValue, methodInfo, methodVTableOffset);
            }

            if (auto accessorInfo = interfaceInfo->findAccessor(nameAttr.getValue()))
            {
                return InterfaceAccessorAccess(location, interfaceInfo, interfaceValue, accessorInfo, genContext);
            }

        }

        return mlir::Value();
    }

    // Whether `name` is a field, method, accessor or static member of the class or of a base class:
    // what `obj["name"]` reaches before a string indexer does.
    static bool classHasMember(ClassInfo::TypePtr classInfo, mlir::StringRef name)
    {
        auto id = MLIRHelper::TupleFieldName(name, classInfo->classType.getContext());
        if (classInfo->getStaticFieldIndex(id) >= 0 || classInfo->getMethodIndex(name) >= 0
            || classInfo->getGenericMethodIndex(name) >= 0 || classInfo->getAccessorIndex(name) >= 0)
        {
            return true;
        }

        auto storageClass = cast<mlir_ts::ClassStorageType>(classInfo->classType.getStorageType());
        if (storageClass.getIndex(id) >= 0)
        {
            return true;
        }

        for (auto &baseClass : classInfo->baseClasses)
        {
            if (classHasMember(baseClass, name))
            {
                return true;
            }
        }

        return false;
    }

    // Whether the class, or a base class, declares any indexer (`[index: int]: T` included)
    static bool classHasAnyIndexer(ClassInfo::TypePtr classInfo)
    {
        if (llvm::any_of(classInfo->indexes, [](auto &indexInfo) { return static_cast<bool>(indexInfo.indexSignature); }))
        {
            return true;
        }

        return llvm::any_of(classInfo->baseClasses, [](auto &baseClass) { return classHasAnyIndexer(baseClass); });
    }

    // Whether the class, or a base class, declares an indexer a string key goes to: `[key: string]: T`,
    // or `[key: number | string]: T`.
    static bool classHasStringIndexer(ClassInfo::TypePtr classInfo)
    {
        auto takesString = [](mlir::Type keyType) {
            if (isa<mlir_ts::StringType>(keyType))
            {
                return true;
            }

            if (auto unionType = dyn_cast<mlir_ts::UnionType>(keyType))
            {
                return llvm::any_of(unionType.getTypes(), [](mlir::Type type) { return isa<mlir_ts::StringType>(type); });
            }

            return false;
        };

        for (auto &indexInfo : classInfo->indexes)
        {
            if (indexInfo.indexSignature && indexInfo.indexSignature.getNumInputs() > 0
                && takesString(indexInfo.indexSignature.getInput(0)))
            {
                return true;
            }
        }

        for (auto &baseClass : classInfo->baseClasses)
        {
            if (classHasStringIndexer(baseClass))
            {
                return true;
            }
        }

        return false;
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenEnumRunTimeLookup(mlir::Location location, mlir_ts::EnumType enumType,
                                                                             mlir::Value key, const GenContext &genContext)
    {
        auto values = enumType.getValues();
        if (!values || values.empty())
        {
            return std::nullopt;
        }

        auto keyType = mth.stripLiteralType(key.getType());
        if (auto keyEnumType = dyn_cast<mlir_ts::EnumType>(keyType))
        {
            keyType = keyEnumType.getElementType();
        }

        // (`k: keyof typeof Flag`: a union of the members' names, #2229)
        if (auto keyUnion = dyn_cast<mlir_ts::UnionType>(keyType))
        {
            if (!keyUnion.getTypes().empty() && llvm::all_of(keyUnion.getTypes(), [&](mlir::Type member) {
                    return isa<mlir_ts::StringType>(mth.stripLiteralType(member));
                }))
            {
                keyType = getStringType();
            }
        }

        auto byName = isa<mlir_ts::StringType>(keyType);
        auto byValue = mth.isNumericType(keyType);
        if (!byName && !byValue)
        {
            return std::nullopt;
        }

        // a reverse mapping is of a numeric enum's members only
        // (an enum with texts too: those have none, #2367)
        auto members = llvm::to_vector(values.getValue());
        if (byValue)
        {
            llvm::erase_if(members, [](mlir::NamedAttribute member) {
                return !isa<mlir::IntegerAttr, mlir::FloatAttr>(member.getValue());
            });
            if (members.empty())
            {
                return std::nullopt;
            }
        }

        mlir::Type resultType = byName ? enumType.getElementType() : mlir::Type(getStringType());
        if (byName && isa<mlir::NoneType>(resultType))
        {
            resultType = getStringType();
        }

        mlir::Type compareType = byName ? mlir::Type(getStringType()) : mlir::Type(getNumberType());
        // (a key of that type as it is: cast, -mm=own copied a borrowed one and refused it)
        mlir::Value keyValue = key;
        if (key.getType() != compareType)
        {
            CAST_A(castKey, location, compareType, key, genContext);
            keyValue = castKey;
        }

        // every member compared first, then the branches pick the result
        SmallVector<mlir::Value> sames;
        SmallVector<mlir::Value> nameValues;
        SmallVector<mlir::Value> memberValues;
        for (auto &member : members)
        {
            auto typedAttr = dyn_cast<mlir::TypedAttr>(member.getValue());
            if (!typedAttr)
            {
                return std::nullopt;
            }

            mlir::Value nameValue = builder.create<mlir_ts::ConstantOp>(location, getStringType(), member.getName());
            // (the type of a text's attribute is none, #2269)
            auto memberType = isa<mlir::StringAttr>(typedAttr) ? mlir::Type(getStringType()) : typedAttr.getType();
            mlir::Value memberValue = builder.create<mlir_ts::ConstantOp>(location, memberType, typedAttr);
            mlir::Value same;
            if (byName)
            {
                // (compared as `k == "Medium"` is: -mm=own reads a LogicalBinaryOp as a borrow of its operands)
                same = builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                                                                builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken),
                                                                keyValue, nameValue);
                CAST_A(memberResult, location, resultType, memberValue, genContext);
                memberValue = memberResult;
            }
            else
            {
                CAST_A(memberNumber, location, getNumberType(), memberValue, genContext);
                same = builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                                                                builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken),
                                                                keyValue, memberNumber);
            }

            sames.push_back(same);
            nameValues.push_back(nameValue);
            memberValues.push_back(memberValue);
        }

        std::function<ValueOrLogicalResult(size_t)> lookup = [&](size_t index) -> ValueOrLogicalResult {
            if (index == members.size())
            {
                // no member: "" for a name, the zero of the value
                return byName ? V(builder.create<mlir_ts::DefaultOp>(location, resultType))
                              : V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr("")));
            }

            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{resultType}, sames[index], true);
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{byName ? memberValues[index] : nameValues[index]});

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto elseValue = lookup(index + 1);
            EXIT_IF_FAILED_OR_NO_VALUE(elseValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});

            builder.setInsertionPointAfter(ifOp);
            return V(ifOp.getResults().front());
        };

        return lookup(0);
    }

    // The first member of a union of tuples, all of elements only, when each has the element at the constant index
    // `index` holds and the same element types up to it: one laid out alike there, whichever member a value holds.
    // No type otherwise.
    // `access`, a field of literal type read through the first member of a union, as the union of the literals the
    // members have for it (`boolean` for `true | false`); `access` as it is where they are all the same one
    mlir::Value MLIRGenImpl::unionLiteralFieldAsDeclared(mlir::Value access, mlir_ts::UnionType unionType, StringRef name)
    {
        auto loadOp = access ? access.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        auto propertyRefOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        auto accessLiteral = access ? dyn_cast<mlir_ts::LiteralType>(access.getType()) : mlir_ts::LiteralType();
        if (!propertyRefOp || !accessLiteral)
        {
            return access;
        }

        SmallVector<mlir::Type> types;
        for (auto member : unionType.getTypes())
        {
            if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member))
            {
                continue;
            }

            auto tupleType = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(member));
            auto index = tupleType ? tupleType.getIndex(builder.getStringAttr(name)) : -1;
            if (index < 0)
            {
                return access;
            }

            auto type = tupleType.getFieldInfo(index).type;
            if (mth.stripLiteralType(type) != accessLiteral.getElementType())
            {
                return access;
            }

            if (!llvm::is_contained(types, type))
            {
                types.push_back(type);
            }
        }

        if (types.size() < 2)
        {
            return access;
        }

        auto type = isa<mlir_ts::BooleanType>(accessLiteral.getElementType()) || !llvm::all_of(types, llvm::IsaPred<mlir_ts::LiteralType>)
            ? accessLiteral.getElementType() : getUnionType(types);
        auto location = loadOp.getLoc();
        auto reference = builder.clone(*propertyRefOp.getOperation())->getResult(0);
        reference.setType(mlir_ts::RefType::get(type));
        return builder.create<mlir_ts::LoadOp>(location, type, reference);
    }

    mlir::Type MLIRGenImpl::unionTuplesCommonPrefixMember(mlir_ts::UnionType unionType, mlir::Value index)
    {
        auto constantOp = index.getDefiningOp<mlir_ts::ConstantOp>();
        if (!constantOp)
        {
            return mlir::Type();
        }

        int64_t position = -1;
        if (auto intAttr = dyn_cast<mlir::IntegerAttr>(constantOp.getValue()))
        {
            position = intAttr.getValue().getSExtValue();
        }
        else if (auto floatAttr = dyn_cast<mlir::FloatAttr>(constantOp.getValue());
                 floatAttr && floatAttr.getValueAsDouble() == (double)(int64_t)floatAttr.getValueAsDouble())
        {
            position = (int64_t)floatAttr.getValueAsDouble();
        }

        if (position < 0)
        {
            return mlir::Type();
        }

        SmallVector<mlir_ts::TupleType> tuples;
        for (auto member : unionType.getTypes())
        {
            auto tupleType = dyn_cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(member));
            if (!tupleType || (int64_t)tupleType.size() <= position || !isTupleOfElements(tupleType))
            {
                return mlir::Type();
            }

            tuples.push_back(tupleType);
        }

        for (auto tupleType : ArrayRef<mlir_ts::TupleType>(tuples).drop_front())
        {
            for (int64_t i = 0; i <= position; i++)
            {
                if (tupleType.getFieldInfo(i).type != tuples.front().getFieldInfo(i).type)
                {
                    return mlir::Type();
                }
            }
        }

        return unionType.getTypes().front();
    }

    // `values[c as "M"]` of a `c` known at run time: the assertion is for the type checker, and the field read is the one
    // `c` names, as in JavaScript (it was always `values.M`, #2672). It is one of the fields of the type of the one asserted
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenFieldOfAssertedKey(mlir::Location location, mlir::Value object,
                                                                               mlir::Value key, const GenContext &genContext)
    {
        auto castOp = key.getDefiningOp<mlir_ts::CastOp>();
        auto literal = dyn_cast<mlir::StringAttr>(mlir::cast<mlir_ts::LiteralType>(key.getType()).getValue());
        if (!castOp || !literal || !isa<mlir_ts::StringType, mlir_ts::CharType>(castOp.getIn().getType()) ||
            !isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ClassType, mlir_ts::InterfaceType>(
                object.getType()))
        {
            return std::nullopt;
        }

        SmallVector<std::string> fields, methods, names;
        anyKeysOfType(object.getType(), fields, methods);
        if (!llvm::is_contained(fields, literal.getValue()))
        {
            return std::nullopt;
        }

        auto fieldType = objectFieldType(object, literal.getValue().str(), genContext);
        for (auto &name : fields)
        {
            if (name != literal.getValue() && fieldType && objectFieldType(object, name, genContext) == fieldType)
            {
                names.push_back(name);
            }
        }

        if (names.empty())
        {
            return std::nullopt;
        }

        // (last: what a key that names none of them reads)
        names.push_back(literal.getValue().str());
        return mlirGenClassKeyRead(location, object, castOp.getIn(), names, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenElementAccess(mlir::Location location, mlir::Value expression, mlir::Value argumentExpression, bool isConditionalAccess, const GenContext &genContext)
    {
        auto arrayType = expression.getType();

        // `o[k]` of `const k = Symbol("d")`: its type says which symbol, as a constant key (mlirGenSymbolCall),
        // also where k is read from a global or a captured variable. So is a key of a string literal's type
        // (`obj[key]` with `key: K`, `K extends keyof T` given `"n"`): its type says which field
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(argumentExpression.getType());
            literalType && isa<mlir_ts::SymbolType, mlir_ts::StringType>(literalType.getElementType())
            && !argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
        {
            if (auto field = mlirGenFieldOfAssertedKey(location, expression, argumentExpression, genContext))
            {
                return *field;
            }

            argumentExpression = builder.create<mlir_ts::ConstantOp>(location, literalType, literalType.getValue());
        }

        // `t[i]` of a tuple ending in a rest element (`[name: string, ...nums: number[]]`, #2018): from it on, an element
        // of its array, `t[2]` is `t.nums[1]` (it was the array itself). An index known at run time only is not taken
        if (auto restTupleType = dyn_cast<mlir_ts::TupleType>(expression.getType());
            restTupleType && restTupleType.size() > 0 && restTupleType.getFields().back().isRest)
        {
            auto restIndex = (int64_t)restTupleType.size() - 1;
            std::optional<int64_t> index;
            if (auto constOp = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                if (auto intAttr = dyn_cast<mlir::IntegerAttr>(constOp.getValue()))
                {
                    index = intAttr.getValue().getSExtValue();
                }
                else if (auto floatAttr = dyn_cast<mlir::FloatAttr>(constOp.getValue());
                         floatAttr && floatAttr.getValueAsDouble() == (double)(int64_t)floatAttr.getValueAsDouble())
                {
                    index = (int64_t)floatAttr.getValueAsDouble();
                }
                else if (isa<mlir::StringAttr>(constOp.getValue()))
                {
                    index = -1;
                }
            }

            if (!index)
            {
                emitError(location) << TSLANG_CODE(20881) << "an element of a tuple ending in a rest element is read at a known "
                                       "index only: take it apart, 'const [a, ...rest] = t', and read 'rest[i]'";
                return mlir::failure();
            }

            if (*index >= restIndex)
            {
                auto restArray = builder.create<mlir_ts::ExtractPropertyOp>(
                    location, restTupleType.getFields().back().type, expression, builder.getDenseI64ArrayAttr({restIndex}));
                auto restPosition = builder.create<mlir_ts::ConstantOp>(location, getNumberType(),
                                                                        builder.getF64FloatAttr((double)(*index - restIndex)));
                return mlirGenElementAccess(location, restArray, restPosition, isConditionalAccess, genContext);
            }
        }

        // collapse union type
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(expression.getType())) 
        {
            mlir::Type baseType;
            if (!mth.isUnionTypeNeedsTag(location, unionType, baseType))
            {
                LLVM_DEBUG(llvm::dbgs() << "\n!! ElementAccessExpression: union type " << baseType << "\n";);
                arrayType = baseType;
                // the value too, not only the type it is indexed as (`m[0]` of a `string[] | null`, one pointer: the
                // union went to ElementRef - "operand #0 must be ... array")
                if (isa<mlir_ts::ArrayType, mlir_ts::StringType>(baseType))
                {
                    expression = builder.create<mlir_ts::CastOp>(location, baseType, expression);
                }
            }
            // `o["kind"]` is `o.kind`
            else if (auto keyOp = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>(); keyOp && isa<mlir::StringAttr>(keyOp.getValue()))
            {
                return mlirGenPropertyAccessExpression(location, expression, keyOp.getValue(), isConditionalAccess, genContext);
            }
            // `x[1]` of a union of tuples (`[number, string] | [number, string, string]`), each holding that element after
            // the same elements: it is where the first member has it, whichever member the value holds (it was "access
            // expression is not applicable")
            else if (auto firstTuple = unionTuplesCommonPrefixMember(unionType, argumentExpression))
            {
                expression = builder.create<mlir_ts::GetValueFromUnionOp>(location, firstTuple, expression);
                arrayType = firstTuple;
            }
            // `x[i]` of a run-time index: the element of the member the value holds (a value, as above: not a place
            // to assign to)
            else if (auto element = mlirGenUnionOfTuplesElementAt(location, expression, unionType, argumentExpression, genContext))
            {
                return *element;
            }
            // `x[i]` of a union of arrays (`[[...t], [3]]`'s element, `number[] | s32[]`)
            else if (auto arrayElement = mlirGenUnionOfArraysElementAt(location, expression, unionType, argumentExpression, genContext))
            {
                return *arrayElement;
            }
        }

        if (isa<mlir_ts::LiteralType>(arrayType))
        {
            arrayType = mth.stripLiteralType(arrayType);
            CAST(expression, location, arrayType, expression, genContext);
        }

        if (auto optType = dyn_cast<mlir_ts::OptionalType>(arrayType))
        {
            arrayType = optType.getElementType();
            // loading value from opt value
            expression = builder.create<mlir_ts::ValueOp>(location, arrayType, expression);
        }

        mlir::Type elementType;
        if (auto arrayTyped = dyn_cast<mlir_ts::ArrayType>(arrayType))
        {
            if (auto fieldName = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                auto attr = fieldName.getValue();
                if (isa<mlir::StringAttr>(attr)) 
                {
                    return mlirGenPropertyAccessExpression(location, expression, attr, isConditionalAccess, genContext);
                }
            }

            elementType = arrayTyped.getElementType();
        }
        else if (auto vectorType = dyn_cast<mlir_ts::ConstArrayType>(arrayType))
        {
            if (auto fieldName = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                auto attr = fieldName.getValue();
                if (isa<mlir::StringAttr>(attr)) 
                {
                    return mlirGenPropertyAccessExpression(location, expression, attr, isConditionalAccess, genContext);
                }
            }

            elementType = vectorType.getElementType();
        }
        else if (isa<mlir_ts::StringType>(arrayType))
        {
            // `"abc"["length"]` is `"abc".length`: its first character was read (#2390). `"abc"["1"]` is a character
            if (auto keyOp = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                if (auto nameAttr = dyn_cast<mlir::StringAttr>(keyOp.getValue()))
                {
                    uint32_t index = 0;
                    if (nameAttr.getValue().getAsInteger(10, index))
                    {
                        return mlirGenPropertyAccessExpression(location, expression, nameAttr, isConditionalAccess, genContext);
                    }

                    argumentExpression = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(),
                                                                             builder.getI32IntegerAttr((int32_t)index));
                }
            }

            elementType = getCharType();
        }
        else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(arrayType))
        {
            if (auto element = mlirGenTupleElementAtIndex(location, expression, argumentExpression, tupleType, genContext))
            {
                return *element;
            }

            if (auto field = mlirGenObjectKeyRead(location, expression, argumentExpression, genContext))
            {
                return *field;
            }

            return mlirGenElementAccessTuple(location, expression, argumentExpression, tupleType);
        }
        // `v["f"]` of a @value value is a field of its storage tuple
        else if (auto valueType = dyn_cast<mlir_ts::ValueType>(arrayType))
        {
            return mlirGenElementAccessTuple(location, valueStorage(location, expression), argumentExpression,
                                             mlir::cast<mlir_ts::TupleType>(valueType.getStorageType()));
        }
        else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(arrayType))
        {
            if (auto element = mlirGenTupleElementAtIndex(location, expression, argumentExpression, constTupleType, genContext))
            {
                return *element;
            }

            if (auto field = mlirGenObjectKeyRead(location, expression, argumentExpression, genContext))
            {
                return *field;
            }

            return mlirGenElementAccessTuple(location, expression, argumentExpression, constTupleType);
        }
        else if (auto objectType = dyn_cast<mlir_ts::ObjectType>(arrayType))
        {
            // boxed object literal (docs/object-literal-boxing-design.md): field access on
            // the pointer already works via mlirGenPropertyAccessExpression's ObjectType
            // case (cl.Object -> RefLogic), same recipe as the ClassType/InterfaceType
            // cases below -- only computed string-key access (`obj[Symbol.x]`,
            // `obj["field"]`) is supported, matching those cases.
            if (auto fieldName = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                // (a string key, or a number one - `car2[7]` of `{ 7: "Mazda" }`, a literal boxed as an object: its
                // field is named by the number, as the tuple's was)
                auto attr = fieldName.getValue();
                if (isa<mlir::StringAttr, mlir::IntegerAttr, mlir::FloatAttr>(attr))
                {
                    if (auto id = objectFieldId(objectType, fieldNameOfKey(attr)); !isa<mlir::StringAttr>(id))
                    {
                        attr = id;
                    }

                    return mlirGenPropertyAccessExpression(location, expression, attr, isConditionalAccess, genContext);
                }
            }

            if (auto field = mlirGenObjectKeyRead(location, expression, argumentExpression, genContext))
            {
                return *field;
            }

            // same architectural limitation as the tuple/object-literal case
            // (mlirGenElementAccessTuple): a boxed object literal is a fixed-layout
            // struct, not a dynamic hash map, so a non-constant (or non-string-typed)
            // index genuinely can't resolve to a field at compile time.
            emitError(location) << TSLANG_CODE(20113) << "Element access with a non-constant index is not supported on this type; "
                                    "only array types and constant string keys (obj[\"literal\"]) can be indexed";
            return ValueOrLogicalResult(mlir::failure());
        }
        else if (auto classType = dyn_cast<mlir_ts::ClassType>(arrayType))
        {
            // `d[k]` of a dictionary is its entry `k`, whatever k names
            if (auto entry = mlirGenDictionaryEntry(location, expression, argumentExpression, isConditionalAccess, genContext))
            {
                return *entry;
            }

            if (auto fieldName = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                auto attr = fieldName.getValue();
                if (auto nameAttr = dyn_cast<mlir::StringAttr>(attr))
                {
                    // `obj["name"]` is the member `name`, as in TypeScript; only a key that names no
                    // member, of a class whose indexer takes a string, is the indexer's key
                    auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                    if (!classInfo || classHasMember(classInfo, nameAttr.getValue()) || !classHasStringIndexer(classInfo))
                    {
                        return mlirGenMemberNamedInBrackets(location, expression, attr, isConditionalAccess, genContext);
                    }
                }

                // `C[0]` of `static 0 = 1`: a number naming a member is that member's name, as `C["0"]` is (it was
                // read as an indexer's key: "can't resolve property/field/base '.index'")
                std::string numberName;
                if (auto intAttr = dyn_cast<mlir::IntegerAttr>(attr))
                {
                    numberName = std::to_string(intAttr.getValue().getSExtValue());
                }
                else if (auto floatAttr = dyn_cast<mlir::FloatAttr>(attr);
                         floatAttr && floatAttr.getValueAsDouble() == (double)(int64_t)floatAttr.getValueAsDouble())
                {
                    numberName = std::to_string((int64_t)floatAttr.getValueAsDouble());
                }

                if (!numberName.empty())
                {
                    auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                    if (classInfo && classHasMember(classInfo, numberName) && !classHasAnyIndexer(classInfo))
                    {
                        return mlirGenMemberNamedInBrackets(location, expression, builder.getStringAttr(numberName),
                                                            isConditionalAccess, genContext);
                    }
                }
            }

            // a key that is one of the class's member names, known only at run time (`keyof C`): a switch over them,
            // each read as `c.name` is
            if (!argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                SmallVector<std::string> names;
                if (classKeyNames(expression, argumentExpression.getType(), names, genContext))
                {
                    return mlirGenClassKeyRead(location, expression, argumentExpression, names, genContext);
                }
            }

            // a key known only at run time, of a class with no indexer: the member of the object's actual class
            // (its keys adapter, which asks the member table), as `any`
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            if (classInfo && !classHasAnyIndexer(classInfo) && !argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                auto keyType = mth.stripLiteralType(mth.getBaseType(argumentExpression.getType()));
                if (isa<mlir_ts::StringType, mlir_ts::AnyType>(keyType) || mth.isNumericType(keyType))
                {
                    if (compileOptions.memoryModel == MemoryModelOwn)
                    {
                        emitError(location) << TSLANG_CODE(20114) << "reading a class by a string key gives any, which -mm=own does not allow: use a keyof key";
                        return mlir::failure();
                    }

                    requestMemberTable(classType);
                    CAST_A(box, location, getAnyType(), expression, genContext);
                    return mlirGenAnyKey(location, box, argumentExpression, ANY_KEYS_OP_GET, genContext);
                }
            }

            // else access of index
            auto indexAccessor = builder.getStringAttr(INDEX_ACCESS_FIELD_NAME);
            return mlirGenPropertyAccessExpression(location, expression, indexAccessor, isConditionalAccess, argumentExpression, genContext);
        }
        else if (auto classStorageType = dyn_cast<mlir_ts::ClassStorageType>(arrayType))
        {
            // seems we are calling "super"
            if (auto fieldName = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                auto attr = fieldName.getValue();
                return mlirGenMemberNamedInBrackets(location, expression, attr, isConditionalAccess, genContext);
            }

            // else access of index, e.g. `super[i]` - mirror the ClassType branch
            // above: route through the ".index" property name so the resolver
            // dispatches to ClassIndexAccess instead of falling off the end
            // unimplemented. `super[i]` had no handling at all here before - it
            // never even reached ClassIndexAccess, unlike `super.method()`/
            // `super.<accessor>` which already went through the normal (string-name)
            // branch above.
            auto indexAccessor = builder.getStringAttr(INDEX_ACCESS_FIELD_NAME);
            return mlirGenPropertyAccessExpression(location, expression, indexAccessor, isConditionalAccess, argumentExpression, genContext);
        }
        else if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(arrayType))
        {
            if (auto fieldName = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>())
            {
                auto attr = fieldName.getValue();
                if (isa<mlir::StringAttr>(attr))
                {
                    return mlirGenPropertyAccessExpression(location, expression, attr, isConditionalAccess, genContext);
                }
            }

            // a key that is any string, known at run time only, of an interface with no index signature: the key of the
            // object the value holds, read through its keys as `any` - the object may have keys the interface does not
            // declare, and `for (const key in v)` walks them: read among the interface's own fields, `v[key]` of such a
            // key was undefined (#2600). Not under -mm=own, which reads no `any` by key: there the interface's fields
            auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
            if (compileOptions.memoryModel != MemoryModelOwn && interfaceInfo && interfaceInfo->indexes.empty() &&
                isa<mlir_ts::StringType>(argumentExpression.getType()))
            {
                CAST_A(box, location, getAnyType(), expression, genContext);
                return mlirGenAnyKey(location, box, argumentExpression, ANY_KEYS_OP_GET, genContext);
            }

            if (auto field = mlirGenObjectKeyRead(location, expression, argumentExpression, genContext))
            {
                return *field;
            }

            // else access of index
            auto indexAccessor = builder.getStringAttr(INDEX_ACCESS_FIELD_NAME);
            return mlirGenPropertyAccessExpression(location, expression, indexAccessor, isConditionalAccess, argumentExpression, genContext);
        }        
        else if (auto enumType = dyn_cast<mlir_ts::EnumType>(arrayType))
        {
            // a member by its name; a number, even a constant one, is the reverse mapping below
            if (auto fieldName = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>();
                fieldName && isa<mlir::StringAttr>(fieldName.getValue()))
            {
                auto attr = fieldName.getValue();
                return mlirGenPropertyAccessExpression(location, expression, attr, isConditionalAccess, genContext);
            }

            // (`default: throw new Error(Op[op])` of a switch every member has a case in: no value is left for the key)
            if (isa<mlir_ts::NeverType>(argumentExpression.getType()))
            {
                return V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
            }

            // a key known at run time: `Color[n]` of a number is the name of the member with that value (the reverse
            // mapping of a numeric enum, "" when none has it), `Color[s]` of a string the value of the member with that
            // name (0 when none has it) - each member compared in turn
            if (auto result = mlirGenEnumRunTimeLookup(location, enumType, argumentExpression, genContext))
            {
                return *result;
            }

            emitError(location) << TSLANG_CODE(20115) << "Enum reverse lookup by index is not supported";
            return ValueOrLogicalResult(mlir::failure());
        }
        else if (auto refType = dyn_cast<mlir_ts::RefType>(arrayType))
        {
            CAST_A(index, location, mth.getIndexType(), argumentExpression, genContext);

            LLVM_DEBUG(llvm::dbgs() << "\n!! ref type: " << refType << " index value: " << index << "\n";);

            auto elemRef = builder.create<mlir_ts::PointerOffsetRefOp>(
                location, refType, expression, index);            

            return V(elemRef);
        }
        else if (auto anyType = dyn_cast<mlir_ts::AnyType>(arrayType))
        {
            // looked up at run time (user ruling 11-19)
            return mlirGenAnyKey(location, expression, argumentExpression, ANY_KEYS_OP_GET, genContext);
        }
        else if (isUnionOfClasses(arrayType, genContext) && !argumentExpression.getDefiningOp<mlir_ts::ConstantOp>()
                 && isStringOrStringLiterals(argumentExpression.getType()))
        {
            // `u[key]` of a `u: Circle | Square` and a key known at run time only: of the object's own class
            CAST_A(box, location, getAnyType(), expression, genContext);
            CAST_A(key, location, getStringType(), argumentExpression, genContext);
            return mlirGenAnyKey(location, box, key, ANY_KEYS_OP_GET, genContext);
        }
        else if (auto constantIndex = argumentExpression.getDefiningOp<mlir_ts::ConstantOp>();
                 isa<mlir_ts::UnionType>(arrayType) && constantIndex && isa<mlir::IntegerAttr>(constantIndex.getValue())
                 && mlir::cast<mlir::IntegerAttr>(constantIndex.getValue()).getValue().isNonNegative())
        {
            auto index = (int)mlir::cast<mlir::IntegerAttr>(constantIndex.getValue()).getValue().getZExtValue();
            if (auto element = mlirGenUnionTupleElement(location, expression, index, genContext))
            {
                return *element;
            }

            emitError(location) << TSLANG_CODE(20116) << "access expression is not applicable to " << to_print(arrayType);
            return mlir::failure();
        }
        else
        {
            LLVM_DEBUG(llvm::dbgs() << "\n!! ElementAccessExpression: " << arrayType
                                    << "\n";);

            emitError(location) << TSLANG_CODE(20116) << "access expression is not applicable to " << to_print(arrayType);
            return mlir::failure();
        }

        auto indexType = argumentExpression.getType();
        CAST(argumentExpression, location, mth.getStructIndexType(), argumentExpression, genContext);
  
        auto elemRef = builder.create<mlir_ts::ElementRefOp>(location, mlir_ts::RefType::get(elementType), expression,
                                                             argumentExpression);
        if (checksReads() && isa<mlir_ts::ArrayType>(expression.getType()))
        {
            if (mlir::failed(makeArrayReadCheck(location)))
            {
                return mlir::failure();
            }

            // (whether there is a check to call, for ArrayReadCheckPass to say when it is missing)
            elemRef->setAttr(ARRAY_CHECK_READ_ATTR_NAME, builder.getBoolAttr(checkedReadsThrow()));
        }

        // a character past the end is the NUL there: undefined (isMissingCharacter)
        if (isa<mlir_ts::StringType>(expression.getType()))
        {
            elemRef->setAttr(STRING_READ_ATTR_NAME, builder.getUnitAttr());
        }

        return V(builder.create<mlir_ts::LoadOp>(location, elementType, elemRef));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenArrayReduce(mlir::Location location, SmallVector<mlir::Value, 4> &operands,
                                            const GenContext &genContext)
    {
        // info, we add "_" extra as scanner append "_" in front of "__";
        auto funcName = ".array_reduce";

        if (!existGenericFunctionMap(funcName))
        {
            auto src = S("function __array_reduce<T, R>(arr: T[], f: (s: R, v: T) => R, init: R) \
            {   \
                let r = init;   \
                for (const v of arr) r = f(r, v);   \
                return r;   \
            }");

            {
                MLIRLocationGuard vgLoc(overwriteLoc); 
                overwriteLoc = location;
                if (mlir::failed(parsePartialStatements(src)))
                {
                    assert(false);
                    return mlir::failure();
                }
            }
        }

        auto funcResult = resolveIdentifier(location, funcName, genContext);

        assert(funcResult);

        return mlirGenCallExpression(location, funcResult, {}, operands, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenCallBuiltInFunction(
        mlir::Location location, mlir::Value actualFuncRefValue, NodeArray<TypeNode> typeArguments, 
        SmallVector<mlir::Value, 4> &operands, const GenContext &genContext)
    {
        // TODO: when you resolve names such as "print", "parseInt" should return names in mlirGen(Identifier)
        auto calleeName = actualFuncRefValue.getDefiningOp()->getAttrOfType<mlir::FlatSymbolRefAttr>(StringRef(IDENTIFIER_ATTR_NAME));
        auto functionName = calleeName.getValue();

        if (auto thisSymbolRefOp = actualFuncRefValue.getDefiningOp<mlir_ts::ThisSymbolRefOp>())
        {
            // do not remove it, it is needed for custom methods to be called correctly
            operands.insert(operands.begin(), thisSymbolRefOp.getThisVal());
        }

        // The receiver of an array builtin, made here from a constant array (`[1, 2, 3].reduce(f, 0)`): a copy on the
        // heap (castToArrayType) that nothing holds. Marked as arriving with a reference, it is given back after the
        // call; as a constant's cast it was taken for an immortal literal and never freed (rc and own).
        // So is a new array literal (`["p" + n, "q"].forEach(f)`) or a spread copy (`[...xs].forEach(f)`, read out of
        // the slot it was filled in, SPREAD_ARRAY_LITERAL_ATTR_NAME) of a builtin run in place (forEach, every, some,
        // reduce): nothing else holds it either. Not map/filter: their iterator keeps the array.
        mlir::Value releaseAfterLoop;
        if (functionName.starts_with("__array_") && !operands.empty() && compileOptions.tracksOwnership())
        {
            auto *receiverOp = operands.front().getDefiningOp();
            auto castOp = dyn_cast_or_null<mlir_ts::CastOp>(receiverOp);
            auto isConstArrayCopy = castOp && mlir::isa<mlir_ts::ConstArrayType>(castOp.getIn().getType()) &&
                                    mlir::isa<mlir_ts::ArrayType>(castOp.getType());
            auto runsInPlace = llvm::is_contained({"__array_foreach", "__array_every", "__array_some", "__array_reduce"},
                                                  functionName);
            auto isNewArrayLiteral =
                runsInPlace && mlir::isa<mlir_ts::ArrayType>(operands.front().getType()) &&
                (mlir::isa_and_nonnull<mlir_ts::CreateArrayOp>(receiverOp) ||
                 (mlir::isa_and_nonnull<mlir_ts::LoadOp>(receiverOp) && receiverOp->hasAttr(SPREAD_ARRAY_LITERAL_ATTR_NAME)));
            if ((isConstArrayCopy || isNewArrayLiteral) && !receiverOp->hasAttr(OWNED_RESULT_ATTR_NAME))
            {
                // under rc the copy is born at count 0: the reference it arrives with is taken where it is made,
                // as markFreshBlockOwned takes a fresh string's
                if (compileOptions.isRefCounted())
                {
                    mlir::OpBuilder::InsertionGuard guard(builder);
                    builder.setInsertionPointAfter(receiverOp);
                    builder.create<mlir_ts::RetainOp>(receiverOp->getLoc(), receiverOp->getResult(0));
                }

                // the loop of a literal's builtin reads the array out of the slot it was filled in, not through this
                // value: given back after its last use here, it was freed before the loop ran. Under rc it is given
                // back after the loop
                if (isNewArrayLiteral && compileOptions.isRefCounted())
                {
                    releaseAfterLoop = operands.front();
                }
                else
                {
                    receiverOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                }
            }
        }

        auto releaseReceiver = [&]() {
            if (releaseAfterLoop)
            {
                builder.create<mlir_ts::ReleaseOp>(location, releaseAfterLoop);
            }
        };

        // temp hack
        if (functionName == "__array_foreach")
        {
            if (mlir::failed(mlirGenArrayForEach(location, operands, genContext)))
            {
                return mlir::failure();
            }

            releaseReceiver();
            return mlir::success();
        }

        if (functionName == "__array_every")
        {
            auto result = mlirGenArrayEvery(location, operands, genContext);
            releaseReceiver();
            return result;
        }

        if (functionName == "__array_some")
        {
            auto result = mlirGenArraySome(location, operands, genContext);
            releaseReceiver();
            return result;
        }

        if (functionName == "__array_map")
        {
            return mlirGenArrayMap(location, operands, genContext);
        }

        if (functionName == "__array_filter")
        {
            return mlirGenArrayFilter(location, operands, genContext);
        }

        if (functionName == "__array_reduce")
        {
            auto result = mlirGenArrayReduce(location, operands, genContext);
            releaseReceiver();
            return result;
        }

        if (functionName == "gpuLaunch" || functionName == "gpuReduce" || functionName == "gpuMin" ||
            functionName == "gpuMax")
        {
            return mlirGenGpuLaunch(location, operands, functionName != "gpuLaunch", genContext, 1, functionName);
        }

        // (.gpuBatch: `__gpuBatch` in the builtins' own sources, gpuScan's and the rest: gc's batch, and under -mm=rc
        // the function called, each launch copying its arrays in and back)
        if (functionName == "gpuBatch" || functionName == ".gpuBatch")
        {
            return mlirGenGpuBatch(location, operands, genContext, functionName == ".gpuBatch");
        }

        if (functionName == "gpuSync" || functionName == "gpuTime" || functionName == "gpuSeed" ||
            functionName == "gpuScan" || functionName == "gpuSort" || functionName == ".gpuBack" ||
            functionName == ".gpuPermute" || functionName == ".gpuBlank" || functionName == ".gpuCopyFields" ||
            functionName == ".gpuFieldsOf" || functionName == ".gpuFieldsInto" ||
            functionName == ".gpuMatMulCall")
        {
            return mlirGenGpuSync(location, functionName, operands, genContext);
        }

        // .npuGroupEnd(): a snippet's check before it throws ends the group its call is in (the calls before it run)
        if (functionName == ".npuGroupEnd")
        {
            mlirGenNpuGroupCall(location, "__tslang_npu_group_end");
            return mlir::success();
        }

        // .npuRunWindow(x, offset, n) and .npuRunMask(op, bound, n): npuLaunch's kernel reading x[i + offset], and
        // comparing its index with a bound, the runtime's __tslang_npu_run_window(x, int, int) and
        // __tslang_npu_run_mask(int, double, int)
        if (functionName == ".npuRunWindow" || functionName == ".npuRunMask")
        {
            auto intType = builder.getIntegerType(32, true);
            auto window = functionName == ".npuRunWindow";
            if (operands.size() != 3 || (window && !isNpuHalfArray(operands[0].getType())))
            {
                emitError(location) << TSLANG_CODE(20117) << functionName << " is npuLaunch's own";
                return mlir::failure();
            }

            SmallVector<mlir::Type> inputs;
            if (window)
            {
                auto half = npuHalfArray(location, operands[0], genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(half)
                operands[0] = V(half);
                inputs = {mlir_ts::ArrayType::get(builder.getF16Type()), intType, intType};
            }
            else
            {
                inputs = {intType, getNumberType(), intType};
            }

            SmallVector<mlir::Value> callArguments;
            for (size_t index = 0; index < inputs.size(); index++)
            {
                CAST_A(argument, location, inputs[index], operands[index], genContext);
                callArguments.push_back(argument);
            }

            auto name = window ? "__tslang_npu_run_window" : "__tslang_npu_run_mask";
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange(callArguments));
            return mlir::success();
        }

        // .npuRunStride(x, scale, offset, n) and .npuRunGather(x, idx, scale, offset, n): npuLaunch's kernel reading
        // x[scale * i + offset] and x[idx[i]] (scale 1, offset 0), the runtime's __tslang_npu_run_stride(x, double,
        // double, int) and __tslang_npu_run_gather(x, idx, double, double, int)
        if (functionName == ".npuRunStride" || functionName == ".npuRunGather")
        {
            auto gather = functionName == ".npuRunGather";
            auto arrays = gather ? 2 : 1;
            if (operands.size() != (size_t)(arrays + 3))
            {
                emitError(location) << TSLANG_CODE(20117) << functionName << " is npuLaunch's own";
                return mlir::failure();
            }

            auto halfArray = mlir_ts::ArrayType::get(builder.getF16Type());
            SmallVector<mlir::Type> inputs;
            for (auto index = 0; index < arrays; index++)
            {
                if (!isNpuHalfArray(operands[index].getType()))
                {
                    emitError(location) << TSLANG_CODE(20117) << functionName << " is npuLaunch's own";
                    return mlir::failure();
                }

                auto half = npuHalfArray(location, operands[index], genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(half)
                operands[index] = V(half);
                inputs.push_back(halfArray);
            }

            inputs.append({getNumberType(), getNumberType(), builder.getIntegerType(32, true)});
            SmallVector<mlir::Value> callArguments;
            for (size_t index = 0; index < inputs.size(); index++)
            {
                CAST_A(argument, location, inputs[index], operands[index], genContext);
                callArguments.push_back(argument);
            }

            auto name = gather ? "__tslang_npu_run_gather" : "__tslang_npu_run_stride";
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange(callArguments));
            return mlir::success();
        }

        // .npuRunGatherOf(x, idx, scale, offset, n): npuLaunch's kernel reading x[scale * idx[i] + offset], idx an
        // int[] or a number[], the runtime's __tslang_npu_run_gather_int(x, idx, double, double, int) or
        // __tslang_npu_run_gather_number
        if (functionName == ".npuRunGatherOf")
        {
            auto kind = operands.size() == 5 ? npuIndexArrayKind(operands[1].getType()) : 0;
            if (operands.size() != 5 || !isNpuHalfArray(operands[0].getType()) || !kind)
            {
                emitError(location) << TSLANG_CODE(20117) << functionName << " is npuLaunch's own";
                return mlir::failure();
            }

            auto half = npuHalfArray(location, operands[0], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(half)
            operands[0] = V(half);
            auto indexView = npuIndexArray(location, operands[1], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(indexView)
            operands[1] = V(indexView);
            auto intType = builder.getIntegerType(32, true);
            auto indexType = kind == 1 ? mlir_ts::ArrayType::get(intType) : mlir_ts::ArrayType::get(getNumberType());
            SmallVector<mlir::Type> inputs{mlir_ts::ArrayType::get(builder.getF16Type()), indexType, getNumberType(),
                                           getNumberType(), intType};
            SmallVector<mlir::Value> callArguments;
            for (size_t index = 0; index < inputs.size(); index++)
            {
                CAST_A(argument, location, inputs[index], operands[index], genContext);
                callArguments.push_back(argument);
            }

            auto name = kind == 1 ? "__tslang_npu_run_gather_int" : "__tslang_npu_run_gather_number";
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange(callArguments));
            return mlir::success();
        }

        // .npuRunIndexMask(idx, op, bound, n): npuLaunch's kernel comparing idx[i] with a bound, idx an int[] or a
        // number[]: the runtime's __tslang_npu_run_mask_int(idx, int, double, int) or __tslang_npu_run_mask_number
        if (functionName == ".npuRunIndexMask")
        {
            auto kind = operands.size() == 4 ? npuIndexArrayKind(operands[0].getType()) : 0;
            if (!kind)
            {
                emitError(location) << TSLANG_CODE(20117) << functionName << " is npuLaunch's own";
                return mlir::failure();
            }

            auto indexView = npuIndexArray(location, operands[0], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(indexView)
            operands[0] = V(indexView);
            auto intType = builder.getIntegerType(32, true);
            auto indexType = kind == 1 ? mlir_ts::ArrayType::get(intType) : mlir_ts::ArrayType::get(getNumberType());
            SmallVector<mlir::Type> inputs{indexType, intType, getNumberType(), intType};
            SmallVector<mlir::Value> callArguments;
            for (size_t index = 0; index < inputs.size(); index++)
            {
                CAST_A(argument, location, inputs[index], operands[index], genContext);
                callArguments.push_back(argument);
            }

            auto name = kind == 1 ? "__tslang_npu_run_mask_int" : "__tslang_npu_run_mask_number";
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange(callArguments));
            return mlir::success();
        }

        // npuLaunch's values made of the kernel's index: .npuRunValues(n), then .npuRunValue(k, value) for each; its
        // elements at such an index: .npuRunElements(x, n), then .npuRunElement(k, index) for each
        if (functionName == ".npuRunValues" || functionName == ".npuRunValue" || functionName == ".npuRunElements" ||
            functionName == ".npuRunElement")
        {
            auto intType = builder.getIntegerType(32, true);
            SmallVector<mlir::Type> inputs;
            if (functionName == ".npuRunValues")
                inputs = {intType};
            else if (functionName == ".npuRunElements")
                inputs = {mlir_ts::ArrayType::get(builder.getF16Type()), intType};
            else
                inputs = {intType, getNumberType()};
            if (operands.size() != inputs.size() ||
                (functionName == ".npuRunElements" && !isNpuHalfArray(operands[0].getType())))
            {
                emitError(location) << TSLANG_CODE(20117) << functionName << " is npuLaunch's own";
                return mlir::failure();
            }

            if (functionName == ".npuRunElements")
            {
                auto half = npuHalfArray(location, operands[0], genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(half)
                operands[0] = V(half);
            }

            SmallVector<mlir::Value> callArguments;
            for (size_t index = 0; index < inputs.size(); index++)
            {
                CAST_A(argument, location, inputs[index], operands[index], genContext);
                callArguments.push_back(argument);
            }

            std::string name = functionName == ".npuRunValues"     ? "__tslang_npu_run_values"
                               : functionName == ".npuRunValue"    ? "__tslang_npu_run_value"
                               : functionName == ".npuRunElements" ? "__tslang_npu_run_elements"
                                                                   : "__tslang_npu_run_element";
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange(callArguments));
            return mlir::success();
        }

        // .npuRunNumber(value): a number as an input (npuLaunch's), the runtime's __tslang_npu_run_number(double): the
        // runtime keeps its value (no array of one made for it, which a group of calls would have to keep alive)
        if (functionName == ".npuRunNumber")
        {
            if (operands.size() != 1)
            {
                emitError(location) << TSLANG_CODE(20117) << functionName << " is npuLaunch's own";
                return mlir::failure();
            }

            auto numberType = getNumberType();
            CAST_A(value, location, numberType, operands[0], genContext);
            auto name = "__tslang_npu_run_number";
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), {numberType}, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange{value});
            return mlir::success();
        }

        // .npuRunBegin(program), .npuRunInput(x, rank, d0, d1, d2, d3, d4), .npuRunOutput(result) per result after
        // the first, .npuRunEnd(result) (npuRun's snippet, mlirGenNpuRun): the runtime's
        // __tslang_npu_run_begin/_input/_output/_end, the program a C string, the arrays f16[]
        if (functionName == ".npuRunBegin" || functionName == ".npuRunInput" || functionName == ".npuRunEnd" ||
            functionName == ".npuRunOutput")
        {
            auto intType = builder.getIntegerType(32, true);
            SmallVector<mlir::Type> inputs;
            std::string name;
            if (functionName == ".npuRunBegin")
            {
                name = "__tslang_npu_run_begin";
                inputs.push_back(getStringType());
            }
            else
            {
                if (operands.empty() || !isNpuHalfArray(operands[0].getType()))
                {
                    emitError(location) << TSLANG_CODE(20118) << functionName << " is npuRun's own";
                    return mlir::failure();
                }

                // a Float16Array: its view
                auto half = npuHalfArray(location, operands[0], genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(half)
                operands[0] = V(half);
                inputs.push_back(mlir_ts::ArrayType::get(builder.getF16Type()));
                if (functionName == ".npuRunInput")
                {
                    name = "__tslang_npu_run_input";
                    inputs.append(6, intType);
                }
                else
                {
                    name = functionName == ".npuRunOutput" ? "__tslang_npu_run_output" : "__tslang_npu_run_end";
                }
            }

            if (operands.size() != inputs.size())
            {
                emitError(location) << TSLANG_CODE(20118) << functionName << " is npuRun's own";
                return mlir::failure();
            }

            SmallVector<mlir::Value> callArguments;
            for (size_t index = 0; index < inputs.size(); index++)
            {
                CAST_A(argument, location, inputs[index], operands[index], genContext);
                callArguments.push_back(argument);
            }

            // one declaration for all inputs' array types: f16[] is one type
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange(callArguments));
            return mlir::success();
        }

        // .npuMatMulCall(c, a, b, m, n, k, form) (`__npuMatMulCall` in npuMatMul's snippet, mlirGenNpuMatMul): the
        // runtime's __tslang_npu_matmul(c, a, b, m, n, k, form), the arrays f16[] (their headers), the rest ints
        if (functionName == ".npuMatMulCall")
        {
            auto arrayType = mlir_ts::ArrayType::get(builder.getF16Type());
            if (operands.size() != 7 || !isNpuHalfArray(operands[0].getType()) ||
                !isNpuHalfArray(operands[1].getType()) || !isNpuHalfArray(operands[2].getType()))
            {
                emitError(location) << TSLANG_CODE(20119) << ".npuMatMulCall(c, a, b, m, n, k, form) is npuMatMul's own";
                return mlir::failure();
            }

            auto intType = builder.getIntegerType(32, true);
            SmallVector<mlir::Value> arguments;
            for (auto index = 0; index < 7; index++)
            {
                auto operand = operands[index];
                if (index < 3)
                {
                    // a Float16Array: its view
                    auto half = npuHalfArray(location, operand, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(half)
                    operand = V(half);
                }

                auto type = index < 3 ? mlir::Type(arrayType) : mlir::Type(intType);
                CAST_A(argument, location, type, operand, genContext);
                arguments.push_back(argument);
            }

            auto name = "__tslang_npu_matmul";
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                SmallVector<mlir::Type> inputs{arrayType, arrayType, arrayType, intType, intType, intType, intType};
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange(arguments));
            return mlir::success();
        }

        if (functionName == "gpuArray" || functionName == "gpuRead" || functionName == "gpuWrite" ||
            functionName == "gpuFree")
        {
            return mlirGenGpuArray(location, functionName, typeArguments, operands, genContext);
        }

        if (functionName == "npuArray" || functionName == "npuRead" || functionName == "npuWrite" ||
            functionName == "npuFree")
        {
            return mlirGenNpuArray(location, functionName, typeArguments, operands, genContext);
        }

        if (functionName == "gpuThreadIndex" || functionName == "gpuBlockIndex" || functionName == "gpuBlockSize" ||
            functionName == "gpuBarrier" || functionName == "gpuShared" || functionName == "gpuLocal")
        {
            return mlirGenGpuBlockBuiltin(location, functionName, typeArguments, operands, genContext);
        }

        if (functionName == "gpuLaneIndex" || functionName == "gpuWarpSize" || functionName == "gpuShuffle" ||
            functionName == "gpuShuffleDown" || functionName == "gpuShuffleUp" || functionName == "gpuShuffleXor" ||
            functionName == "gpuBallot" ||
            functionName == "gpuAll" || functionName == "gpuAny")
        {
            return mlirGenGpuWarpBuiltin(location, functionName, operands, genContext);
        }

        // `print(...)` in a kernel: a call of a function of its own that prints, which the GPU records and the CPU
        // replays after the kernel (mlirGenGpuPrint). In a program with kernels, any function's print of numbers,
        // booleans and literal text is made so, as a kernel may call the function (on the CPU it prints the same)
        if (functionName == "print" && genContext.funcOp &&
            (genContext.funcOp->hasAttr("tslang.gpu_kernel") ||
             (gpuProgram &&
              llvm::all_of(operands, [&](mlir::Value operand) { return gpuPrintable(operand); }))))
        {
            return mlirGenGpuPrint(location, operands, genContext);
        }

        // `print(x)` prints x as console.log does (`[ 1, 'a' ]`), not as String() makes it
        if (functionName == "print")
        {
            for (auto &operand : operands)
            {
                if (!isa<mlir_ts::StringType>(operand.getType()))
                {
                    auto inspected = mlirGenInspectString(location, operand, false, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(inspected)
                    operand = V(inspected);
                }
            }
        }

        // a fraction put into a list of whole numbers (`const a = [1, 2]; a.push(2.5)`)
        if (functionName == "__array_push" || functionName == "__array_unshift" || functionName == "__array_splice")
        {
            if (auto arrayType = operands.empty() ? mlir_ts::ArrayType() : dyn_cast<mlir_ts::ArrayType>(operands.front().getType()))
            {
                for (size_t index = functionName == "__array_splice" ? 3 : 1; index < operands.size(); index++)
                {
                    if (mlir::failed(checkStoredInWholeNumber(location, operands.front(), arrayType.getElementType(), operands[index], genContext, "[]")))
                    {
                        return mlir::failure();
                    }
                }
            }
        }

        // `xs.splice(1, Infinity)`: to the end (#2343)
        if (functionName == "__array_splice")
        {
            for (size_t index = 1; index < operands.size() && index < 3; index++)
            {
                if (operands[index].getType() == getNumberType())
                {
                    auto whole = wholeArgument(location, operands[index], genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(whole)
                    operands[index] = V(whole);
                }
            }
        }

        // resolve function           
        MLIRCustomMethods cm(builder, location, compileOptions);
        mlir::SmallVector<mlir::Type> typeArgs;
        for (auto typeArgNode : typeArguments)
        {
            auto typeArg = getType(typeArgNode, genContext);
            if (!typeArg)
            {
                return mlir::failure();
            }

            typeArgs.push_back(typeArg);
        }

        return cm.callMethod(
            functionName, 
            typeArgs,
            operands, 
            [this](mlir::Location location, mlir::Type type, mlir::Value value, const GenContext &genContext, bool disableStrictNullCheck) { return cast(location, type, value, genContext, disableStrictNullCheck); },
            genContext);
    }

    // `gpuLaunch((i: int) => { c[i] = a[i] * scale + b[i]; }, n)`, and gpuReduce's, gpuMin's and gpuMax's, and a grid's
    // `(x: int, y: int) => ...`: the arrow is made a @kernel function of its own, `.gpu_arrow_<where>`, whose
    // parameters after the arrow's own are the variables it uses of the function it is written in (its captures),
    // each with the variable's type (through a type alias of the kernel's GenContext, so that any type can be
    // written). The call is then `gpuLaunch(.gpu_arrow_<where>, n, ...args, ...captures)`: a number goes to the GPU
    // as its value at the launch, an array is copied there and back as one given to gpuLaunch is (a typed array or a
    // GpuArray as such). A write to a captured variable is an error, as the GPU does not share it; the program's
    // own (module) variables are read as a kernel reads them.
    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuArrowLaunch(mlir::Location location, CallExpression callExpression,
                                                            const GenContext &genContext)
    {
        auto builtin = MLIRHelper::getName(callExpression->expression.as<Identifier>());
        auto arrow = callExpression->arguments[0].as<FunctionLikeDeclarationBase>();
        if (arrow->asteriskToken)
        {
            emitError(location) << TSLANG_CODE(20120) << builtin << "'s kernel is not a generator";
            return mlir::failure();
        }

        if (callExpression->arguments.size() < 2)
        {
            emitError(location) << TSLANG_CODE(20121) << builtin << "(kernel, n, ...args) needs a kernel and a count";
            return mlir::failure();
        }

        // the arrow's indices: i, or a grid's x, y (and z)
        size_t indexCount = 1;
        if (builtin == "gpuLaunch" && callExpression->arguments[1] == SyntaxKind::ArrayLiteralExpression)
        {
            indexCount = callExpression->arguments[1].as<ArrayLiteralExpression>()->elements.size();
        }

        // the names the arrow declares (its parameters, its variables, its functions'), which are not captures
        std::set<std::string> declared;
        std::function<void(Node)> declaredIn = [&](Node node) {
            if (!node)
                return;
            if (node == SyntaxKind::Parameter || node == SyntaxKind::VariableDeclaration ||
                node == SyntaxKind::FunctionDeclaration || node == SyntaxKind::BindingElement)
            {
                auto name = node == SyntaxKind::Parameter ? node.as<ParameterDeclaration>()->name.as<Node>()
                            : node == SyntaxKind::VariableDeclaration ? node.as<VariableDeclaration>()->name.as<Node>()
                            : node == SyntaxKind::BindingElement ? node.as<BindingElement>()->name.as<Node>()
                                                                 : node.as<FunctionDeclaration>()->name.as<Node>();
                if (name == SyntaxKind::Identifier)
                    declared.insert(MLIRHelper::getName(name.as<Identifier>()));
            }

            ts::FuncT<> visitNode = [&](Node child) -> Node {
                declaredIn(child);
                return undefined;
            };
            ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> children) -> Node {
                for (auto child : children)
                    declaredIn(child);
                return undefined;
            };
            ts::forEachChild(node, visitNode, visitArray);
        };
        declaredIn(arrow);

        // the variables of the function it is in that it uses, in the order it first does; those it writes
        std::vector<std::string> captures;
        std::set<std::string> written;
        auto usesThis = false;
        auto isCapture = [&](Node node) -> std::string {
            if (node != SyntaxKind::Identifier)
                return {};
            auto name = MLIRHelper::getName(node.as<Identifier>());
            if (declared.count(name) || !symbolTable.lookup(name).first)
                return {};
            return name;
        };

        std::function<void(Node)> usedIn = [&](Node node) {
            if (!node)
                return;
            if (node == SyntaxKind::ThisKeyword)
                usesThis = true;
            if (auto name = isCapture(node); !name.empty())
            {
                if (!llvm::is_contained(captures, name))
                    captures.push_back(name);
                return;
            }

            // `a.length`: the name after the dot is no variable; `{ x: v }` neither is x
            if (node == SyntaxKind::PropertyAccessExpression)
            {
                usedIn(node.as<PropertyAccessExpression>()->expression);
                return;
            }

            if (node == SyntaxKind::PropertyAssignment)
            {
                auto assignment = node.as<PropertyAssignment>();
                if (assignment->name == SyntaxKind::ComputedPropertyName)
                    usedIn(assignment->name);
                usedIn(assignment->initializer);
                return;
            }

            if (node == SyntaxKind::BinaryExpression)
            {
                auto binary = node.as<BinaryExpression>();
                if (ts::isAssignmentOperator(binary->operatorToken))
                    if (auto name = isCapture(binary->left); !name.empty())
                        written.insert(name);
            }

            if (node == SyntaxKind::PrefixUnaryExpression || node == SyntaxKind::PostfixUnaryExpression)
            {
                auto op = node == SyntaxKind::PrefixUnaryExpression ? node.as<PrefixUnaryExpression>()->_operator
                                                                    : node.as<PostfixUnaryExpression>()->_operator;
                auto operand = node == SyntaxKind::PrefixUnaryExpression
                                   ? node.as<PrefixUnaryExpression>()->operand.as<Node>()
                                   : node.as<PostfixUnaryExpression>()->operand.as<Node>();
                if (op == SyntaxKind::PlusPlusToken || op == SyntaxKind::MinusMinusToken)
                    if (auto name = isCapture(operand); !name.empty())
                        written.insert(name);
            }

            ts::FuncT<> visitNode = [&](Node child) -> Node {
                usedIn(child);
                return undefined;
            };
            ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> children) -> Node {
                for (auto child : children)
                    usedIn(child);
                return undefined;
            };
            ts::forEachChild(node, visitNode, visitArray);
        };
        usedIn(arrow->body);

        if (usesThis)
        {
            emitError(location) << TSLANG_CODE(20122) << builtin << "'s kernel uses 'this', which the GPU does not have: give the kernel what "
                                              "it needs of the object";
            return mlir::failure();
        }

        if (!written.empty())
        {
            emitError(location) << TSLANG_CODE(20123) << builtin << "'s kernel writes '" << *written.begin()
                                << "', a variable of the function it is written in, which the GPU does not share: "
                                   "return it (gpuReduce), or write it to an array";
            return mlir::failure();
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto kernelName = ".gpu_arrow_" + std::to_string(arrow->pos) + "_" + std::to_string(arrow->_end) +
                          gpuArrowNameSuffix;
        GenContext kernelGenContext{};
        // a snippet's types (mlirGenGpuSnippet's `__Name`), which its arrows name too
        for (auto &[alias, type] : genContext.typeAliasMap)
        {
            if (StringRef(alias).starts_with("."))
            {
                kernelGenContext.typeAliasMap.insert({alias, type});
            }
        }

        NodeArray<ParameterDeclaration> parameters;
        // a captured boolean goes to the GPU as an int (a kernel's parameters are numbers), the kernel's first
        // statements making it a boolean again: `const b = .gpu_bool_b != 0`
        NodeArray<Statement> prologue;
        for (auto [index, parameter] : llvm::enumerate(arrow->parameters))
        {
            if (parameter->type)
            {
                parameters.push_back(parameter);
                continue;
            }

            // the index's an int; another's type is written
            if (index >= indexCount)
            {
                emitError(location) << TSLANG_CODE(20124) << builtin << "'s kernel takes '" << MLIRHelper::getName(parameter->name)
                                    << "' with no type: write it (a: number[])";
                return mlir::failure();
            }

            parameters.push_back(nf.createParameterDeclaration(undefined, undefined, parameter->name, undefined,
                                                               nf.createTypeReferenceNode(nf.createIdentifier(S("int")))));
        }

        for (auto &name : captures)
        {
            auto variable = symbolTable.lookup(name);
            auto type = mth.wideStorageType(variable.second ? variable.second->getType() : variable.first.getType());
            if (auto refType = dyn_cast<mlir_ts::RefType>(type))
                type = refType.getElementType();
            if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type);
                optionalType && isa<mlir_ts::GpuArrayType>(optionalType.getElementType()))
                type = optionalType.getElementType();
            // a literal's type, or a union of literals of one type (`let m = n < 64 ? n : 64`): that type
            type = mth.stripLiteralType(type);
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                mlir::Type common;
                for (auto member : unionType.getTypes())
                {
                    auto literalType = dyn_cast<mlir_ts::LiteralType>(member);
                    auto memberType = literalType ? literalType.getElementType() : mlir::Type();
                    common = !memberType || (common && common != memberType) ? mlir::Type() : memberType;
                    if (!common)
                        break;
                }

                if (common)
                    type = common;
            }

            if (isa<mlir_ts::FunctionType>(type) || isa<mlir_ts::HybridFunctionType>(type) ||
                isa<mlir_ts::BoundFunctionType>(type))
            {
                emitError(location) << TSLANG_CODE(20125) << builtin << "'s kernel calls '" << name
                                    << "', a function of the function it is written in: make it a function of the "
                                       "program's (the GPU runs those)";
                return mlir::failure();
            }

            // a kernel has a T[] where a typed array or a GpuArray<T> is given
            if (auto element = typedArrayElementType(type))
                type = mlir_ts::ArrayType::get(element.isF64() ? mlir::Type(getNumberType()) : element);
            else if (auto gpuArrayType = dyn_cast<mlir_ts::GpuArrayType>(type))
                type = mlir_ts::ArrayType::get(gpuArrayType.getElementType());

            if (isa<mlir_ts::BooleanType>(type))
            {
                auto intName = ".gpu_bool_" + name;
                parameters.push_back(nf.createParameterDeclaration(
                    undefined, undefined, nf.createIdentifier(stows(intName)), undefined,
                    nf.createTypeReferenceNode(nf.createIdentifier(S("int")))));
                NodeArray<VariableDeclaration> declarations;
                declarations.push_back(nf.createVariableDeclaration(
                    nf.createIdentifier(stows(name)), undefined, undefined,
                    nf.createBinaryExpression(nf.createIdentifier(stows(intName)),
                                              nf.createToken(SyntaxKind::ExclamationEqualsToken),
                                              nf.createNumericLiteral(S("0")))));
                prologue.push_back(nf.createVariableStatement(
                    undefined, nf.createVariableDeclarationList(declarations, NodeFlags::Const)));
                continue;
            }

            auto alias = kernelName + "." + name;
            kernelGenContext.typeAliasMap.insert({alias, type});
            parameters.push_back(nf.createParameterDeclaration(
                undefined, undefined, nf.createIdentifier(stows(name)), undefined,
                nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)))));
        }

        NodeArray<Statement> statements(prologue);
        if (arrow->body == SyntaxKind::Block)
        {
            for (auto statement : arrow->body.as<ts::Block>()->statements)
                statements.push_back(statement);
        }
        else
        {
            statements.push_back(nf.createReturnStatement(arrow->body.as<Expression>()));
        }

        auto body = nf.createBlock(statements, true);

        NodeArray<ModifierLike> modifiers;
        modifiers.push_back(nf.createDecorator(nf.createIdentifier(S("kernel"))));
        auto kernelDeclaration = nf.createFunctionDeclaration(modifiers, undefined, nf.createIdentifier(stows(kernelName)),
                                                              undefined, parameters, arrow->type, body);
        kernelDeclaration->pos = arrow->pos;
        kernelDeclaration->_end = arrow->_end;

        // made in each of the module's passes, as a source helper is
        // (at the top level of the file, whose names its body reads)
        MLIRNamespaceGuard nsGuard(currentNamespace);
        auto callNamespace = currentNamespace;
        currentNamespace = fileNamespace();
        auto kernelSymbol = concatFullNamespaceName(kernelName);
        if (!theModule.lookupSymbol<mlir_ts::FuncOp>(kernelSymbol))
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            if (mlir::failed(mlirGen(kernelDeclaration, kernelGenContext)))
            {
                return mlir::failure();
            }
        }

        currentNamespace = callNamespace;
        NodeArray<Expression> arguments;
        arguments.push_back(nf.createIdentifier(stows(kernelName)));
        for (auto argument : llvm::drop_begin(callExpression->arguments))
            arguments.push_back(argument);
        for (auto &name : captures)
            arguments.push_back(nf.createIdentifier(stows(name)));

        auto launch = nf.createCallExpression(callExpression->expression, undefined, arguments);
        launch->pos = callExpression->pos;
        launch->_end = callExpression->_end;
        return mlirGen(launch.as<CallExpression>(), genContext);
    }

    // A snippet of TypeScript made where a call is (gpuMap and the rest, mlirGenGpuCallbackBuiltin): its statements,
    // in a scope of their own, at the call. `__x` is the snippet's own name (`.x`, as a helper's is); a variable
    // initialized with `__holeK` gets the call's K-th hole instead (an expression of the program's: an array, a
    // callback, which keeps its own place in the source); `__Name` as a type is `types`' Name. Its arrows' kernels
    // add the call's place to their names (gpuArrowNameSuffix). Gives the value of `__result`, when it has one.
    // -mm=own: the library's GPU source with its launches in blocks of their own, not a batch's function
    // (`__gpuBatch(() => { ... });` becomes `{ ... }`): gpuBatch is not supported under own yet (stage 2 of
    // docs/superpowers/specs/2026-12-14-gpu-own-design.md), and each launch copies its arrays in and back
    static void unbatchGpuSource(std::string &text)
    {
        for (auto at = text.find("__gpuBatch(() => {"); at != std::string::npos; at = text.find("__gpuBatch(() => {", at))
        {
            auto open = at + 17;
            auto depth = 0;
            auto close = std::string::npos;
            for (auto i = open; i < text.size(); i++)
            {
                if (text[i] == '{')
                    depth++;
                else if (text[i] == '}' && --depth == 0)
                {
                    close = i;
                    break;
                }
            }

            if (close == std::string::npos || text.compare(close, 3, "});") != 0)
            {
                break;
            }

            text.replace(close, 3, "}");
            text.replace(at, 18, "{");
        }
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuSnippet(mlir::Location location, CallExpression callExpression,
                                                        const std::string &source, ArrayRef<Expression> holes,
                                                        ArrayRef<std::pair<std::string, mlir::Type>> types,
                                                        const GenContext &genContext)
    {
        // without the default library there is no TypeError or RangeError: the message is thrown
        auto text = source;
        for (auto errorClass : {"TypeError", "RangeError"})
        {
            if (getClassInfoByFullName(errorClass))
            {
                continue;
            }

            auto newError = std::string("new ") + errorClass + "(";
            for (auto at = text.find(newError); at != std::string::npos; at = text.find(newError, at))
            {
                text.replace(at, newError.size(), "(");
            }
        }

        // -mm=own: the snippet's statements are the caller's, and its `__result` a local of the caller's function, read
        // once at the end as the call's value: a `let`, which that read moves out of (a `const` keeps owning it, and
        // the call's value would be its second reference)
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            // ...and its launches in blocks of their own, not a batch's function (`__gpuBatch(() => { ... });`),
            // which would capture `__result` into a cell that read cannot move out of (a batch only saves the copies
            // in between)
            unbatchGpuSource(text);

            for (auto at = text.find("const __result"); at != std::string::npos; at = text.find("const __result", at))
            {
                text.replace(at, 5, "let");
            }

            // ...and a hole that is the caller's variable (`gpuMap(xs, ...)`) used by its name, not named again by a
            // `const __src = __hole0;`: a const alias of a variable a closure captures takes a second reference
            // under own (#1427), and the snippet's own closures capture the variable itself as the caller's do. (The
            // snippet's names all start with `__`: a variable named so is aliased as before.)
            for (size_t hole = 0; hole < holes.size(); hole++)
            {
                auto holeExpression = holes[hole];
                if (!(holeExpression == SyntaxKind::Identifier))
                {
                    continue;
                }

                auto name = MLIRHelper::getName(holeExpression.as<Identifier>());
                if (name.empty() || llvm::StringRef(name).starts_with("__"))
                {
                    continue;
                }

                // `const __X = __holeK;` (not a typed one, `const __m: int = __hole3;`, which converts)
                auto ending = " = __hole" + std::to_string(hole) + ";\n";
                auto at = text.find(ending);
                auto start = at == std::string::npos ? at : text.rfind("const __", at);
                if (start == std::string::npos || (start > 0 && text[start - 1] != '\n'))
                {
                    continue;
                }

                auto alias = text.substr(start + 6, at - start - 6);
                if (!llvm::all_of(alias, [](char c) { return llvm::isAlnum(c) || c == '_'; }))
                {
                    continue;
                }

                text.erase(start, at + ending.size() - start);
                auto isNameChar = [](char c) { return llvm::isAlnum(c) || c == '_' || c == '$'; };
                for (auto use = text.find(alias); use != std::string::npos; use = text.find(alias, use))
                {
                    auto end = use + alias.size();
                    if ((use > 0 && isNameChar(text[use - 1])) || (end < text.size() && isNameChar(text[end])))
                    {
                        use = end;
                        continue;
                    }

                    text.replace(use, alias.size(), name);
                    use += name.size();
                }
            }
        }

        Parser parser;
        auto module = parser.parseSourceFile(S("gpu_snippet.ts"), stows(text), ScriptTarget::Latest);
        gpuSnippetSources.push_back(module);

        auto failedHole = false;
        ts::VisitorAST snippetNames([&](ts::Node node) {
            if (node == SyntaxKind::Identifier)
            {
                // `__x` is escaped by the parser as `___x`
                auto identifier = node.as<Identifier>();
                if (identifier->escapedText.size() > 3 && identifier->escapedText.substr(0, 3) == S("___"))
                {
                    identifier->escapedText = S(".") + identifier->escapedText.substr(3);
                }
            }
        });
        snippetNames.visit(module);

        ts::VisitorAST snippetHoles([&](ts::Node node) {
            if (node != SyntaxKind::VariableDeclaration)
            {
                return;
            }

            auto declaration = node.as<VariableDeclaration>();
            if (declaration->initializer != SyntaxKind::Identifier)
            {
                return;
            }

            auto name = MLIRHelper::getName(declaration->initializer.as<Identifier>());
            if (StringRef(name).starts_with(".hole"))
            {
                auto index = std::stoul(name.substr(5));
                if (index >= holes.size())
                {
                    failedHole = true;
                    return;
                }

                declaration->initializer = holes[index];
            }
        });
        snippetHoles.visit(module);
        if (failedHole)
        {
            emitError(location) << TSLANG_CODE(20126) << "gpu snippet: a hole the call does not have";
            return mlir::failure();
        }

        GenContext snippetGenContext(genContext);
        // (assigned: a snippet in another's hole, gpuMap(gpuMap(a, f), g)'s inner one, has its own `__R`, not the
        // outer one's)
        for (auto &[name, type] : types)
        {
            snippetGenContext.typeAliasMap["." + name] = type;
        }

        MLIRLocationGuard snippetLocation(overwriteLoc);
        overwriteLoc = location;
        MLIRValueGuard<std::string> nameGuard(gpuArrowNameSuffix);
        gpuArrowNameSuffix =
            "_" + std::to_string(callExpression->pos) + "_" + std::to_string(callExpression->_end);

        SymbolTableScopeT snippetScope(symbolTable);
        for (auto statement : module->statements)
        {
            if (mlir::failed(mlirGen(statement, snippetGenContext)))
            {
                return mlir::failure();
            }
        }

        if (!symbolTable.lookup(".result").first && !symbolTable.lookup(".result").second)
        {
            return mlir::success();
        }

        NodeFactory nf(NodeFactoryFlags::None);
        return mlirGen(nf.createIdentifier(S(".result")).as<Expression>(), snippetGenContext);
    }

    // gpuMatMul(c, a, b, m, n, k, options?) (docs/gpu.md): c = a·b (m x n, of a m x k and b k x n), a·bᵀ
    // ({ transposeB: true }, b n x k), aᵀ·b ({ transposeA: true }, a k x m), or c += the product ({ accumulate: true });
    // flat, row-major arrays of floats or of numbers (T[], a typed array, a GpuArray<T>). A snippet at the call checks
    // the arrays' lengths and launches a kernel of its own per element type, form and accumulate, made once here
    // (gpuMatMulKernelSource), on blocks of 8 x 8 threads, each block 64 x 64 of c. Its threads call `.gpuMatMulCall`,
    // whose stub tslang/gpu.cpp makes a call of the kernels generated from MLIR's linalg (tslang/gpumatmul/).
    // A product of few rows (gpuMatMulSmall) goes to the small kernel instead (form `small_<form>`): blocks of 256
    // threads, each block gpuMatMulSmallShape's columns x rows of c, its threads splitting k.
    static std::string gpuMatMulKernelSource(const std::string &type, const std::string &form, bool accumulate)
    {
        auto name = "__gpu_matmul_" + type + "_" + form + (accumulate ? "_1" : "_0");
        auto block = form.rfind("small_", 0) == 0 ? "[256, 1, 1]" : "[8, 8, 1]";
        return std::string("@kernel({ block: ") + block + " })\nfunction " + name + "(__x: int, __y: int, __z: int, __c: " +
               type + "[], __a: " + type + "[], __b: " + type + "[], __m: int, __n: int, __k: int) {\n    "
               "__gpuMatMulCall(__c, __a, __b, __m, __n, __k, \"" + form + "\", " + (accumulate ? "1" : "0") + ");\n}\n";
    }

    // The small kernel's block, as log2 of its columns and of its rows of c: gpumatmul/generate.py's SMALL (a·b and
    // aᵀ·b 32 x 16, a·bᵀ 8 x 8)
    // `inline_asm<T>(asm, constraints, ...operands, { volatile: true, intel: true, alignStack: true })`: the call made
    // without its last argument, then the asm it made given the flags. `volatile` is LLVM's `sideeffect` (asm of no
    // result has it unless `volatile: false`), `intel` is Intel syntax in place of AT&T, `alignStack` is `alignstack`
    ValueOrLogicalResult MLIRGenImpl::mlirGenInlineAsmWithFlags(mlir::Location location, CallExpression callExpression,
                                                                const GenContext &genContext)
    {
        const char *notWritten = "inline_asm's flags are written in the call, with constant values: "
                                 "{ volatile: true }, { intel: true }, { alignStack: true }";
        std::optional<bool> isVolatile;
        auto intel = false;
        auto alignStack = false;
        for (auto property : callExpression->arguments.back().as<ObjectLiteralExpression>()->properties)
        {
            if (property != SyntaxKind::PropertyAssignment)
            {
                emitError(location) << TSLANG_CODE(20127) << notWritten;
                return mlir::failure();
            }

            auto assignment = property.as<PropertyAssignment>();
            auto initializer = assignment->initializer;
            if (initializer != SyntaxKind::TrueKeyword && initializer != SyntaxKind::FalseKeyword)
            {
                emitError(location) << TSLANG_CODE(20128) << notWritten;
                return mlir::failure();
            }

            auto value = initializer == SyntaxKind::TrueKeyword;
            auto name = MLIRHelper::getName(assignment->name);
            if (name == "volatile")
                isVolatile = value;
            else if (name == "intel")
                intel = value;
            else if (name == "alignStack")
                alignStack = value;
            else
            {
                emitError(location) << TSLANG_CODE(20129) << "inline_asm's flags are volatile, intel and alignStack, not '" << name << "'";
                return mlir::failure();
            }
        }

        NodeArray<Expression> arguments;
        for (auto argument : llvm::drop_end(callExpression->arguments))
            arguments.push_back(argument);

        // one flags object: an object literal before it is not an operand of the asm either
        if (arguments.back() == SyntaxKind::ObjectLiteralExpression)
        {
            emitError(location) << TSLANG_CODE(20130) << "inline_asm takes one flags object, its last argument";
            return mlir::failure();
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto call = nf.createCallExpression(callExpression->expression, callExpression->typeArguments, arguments);
        call->pos = callExpression->pos;
        call->_end = callExpression->_end;

        // the asm is the last ts.InlineAsm among the operations the call adds where code is being made
        auto *block = builder.getInsertionBlock();
        auto insertionPoint = builder.getInsertionPoint();
        auto *before = insertionPoint == block->begin() ? nullptr : &*std::prev(insertionPoint);

        auto result = mlirGen(call, genContext);
        EXIT_IF_FAILED(result)

        mlir_ts::InlineAsmOp asmOp;
        if (builder.getInsertionBlock() == block)
        {
            auto first = before ? std::next(before->getIterator()) : block->begin();
            for (auto &op : llvm::make_range(first, builder.getInsertionPoint()))
            {
                if (auto made = dyn_cast<mlir_ts::InlineAsmOp>(op))
                {
                    asmOp = made;
                }
            }
        }

        if (!asmOp)
        {
            emitError(location) << TSLANG_CODE(20131) << "inline_asm's flags: no asm made by the call";
            return mlir::failure();
        }

        if (isVolatile.has_value())
        {
            asmOp.setHasSideEffects(*isVolatile);
        }

        asmOp.setIsAlignStack(alignStack);
        if (intel)
        {
            asmOp.setAsmDialectAttr(builder.getI32IntegerAttr(1));
        }

        return result;
    }

    static std::pair<int, int> gpuMatMulSmallShape(const std::string &form)
    {
        return form == "nt" ? std::make_pair(3, 3) : std::make_pair(5, 4);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuMatMul(mlir::Location location, CallExpression callExpression,
                                                       const GenContext &genContext)
    {
        auto &arguments = callExpression->arguments;

        if (arguments.size() != 6 && arguments.size() != 7)
        {
            emitError(location) << TSLANG_CODE(20132) << "gpuMatMul(c, a, b, m, n, k, options?) takes 6 or 7 arguments: c = a·b of m x k and k x n";
            return mlir::failure();
        }

        // the options pick the kernel: written in the call, as true or false
        auto transposeA = false;
        auto transposeB = false;
        auto accumulate = false;
        if (arguments.size() == 7)
        {
            const char *notWritten = "gpuMatMul's options are written in the call, with constant values: "
                                     "{ transposeA: true }, { transposeB: true }, { accumulate: true }";
            auto options = arguments[6];
            if (options != SyntaxKind::ObjectLiteralExpression)
            {
                emitError(location) << TSLANG_CODE(20133) << notWritten;
                return mlir::failure();
            }

            for (auto property : options.as<ObjectLiteralExpression>()->properties)
            {
                if (property != SyntaxKind::PropertyAssignment)
                {
                    emitError(location) << TSLANG_CODE(20134) << notWritten;
                    return mlir::failure();
                }

                auto assignment = property.as<PropertyAssignment>();
                auto initializer = assignment->initializer;
                if (initializer != SyntaxKind::TrueKeyword && initializer != SyntaxKind::FalseKeyword)
                {
                    emitError(location) << TSLANG_CODE(20135) << notWritten;
                    return mlir::failure();
                }

                auto value = initializer == SyntaxKind::TrueKeyword;
                auto name = MLIRHelper::getName(assignment->name);
                if (name == "transposeA")
                    transposeA = value;
                else if (name == "transposeB")
                    transposeB = value;
                else if (name == "accumulate")
                    accumulate = value;
                else
                {
                    emitError(location) << TSLANG_CODE(20136) << "gpuMatMul's options are transposeA, transposeB and accumulate, not '"
                                        << name << "'";
                    return mlir::failure();
                }
            }
        }

        if (transposeA && transposeB)
        {
            emitError(location) << TSLANG_CODE(20137) << "gpuMatMul takes transposeA or transposeB, not both";
            return mlir::failure();
        }

        // c written while a or b is read, by other blocks: not the same array
        auto sameVariable = [](Expression x, Expression y) {
            return x == SyntaxKind::Identifier && y == SyntaxKind::Identifier &&
                   MLIRHelper::getName(x.as<Identifier>()) == MLIRHelper::getName(y.as<Identifier>());
        };
        if (sameVariable(arguments[0], arguments[1]) || sameVariable(arguments[0], arguments[2]))
        {
            emitError(location) << TSLANG_CODE(20138) << "gpuMatMul's c must not be a or b: it is written while they are read";
            return mlir::failure();
        }

        // the arrays' elements: floats or numbers, the same for the three
        mlir::Type types[3];
        std::string elementNames[3];
        for (auto index = 0; index < 3; index++)
        {
            auto type = evaluate(arguments[index], genContext);
            types[index] = type;
            mlir::Type element;
            if (type)
            {
                type = mth.stripLiteralType(type);
                if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
                    type = optionalType.getElementType();
                if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
                    element = arrayType.getElementType();
                else if (isa<mlir_ts::ConstArrayType>(type))
                {
                    if (auto widened = dyn_cast<mlir_ts::ArrayType>(mth.wideStorageType(type)))
                        element = widened.getElementType();
                }
                else if (auto gpuArrayType = dyn_cast<mlir_ts::GpuArrayType>(type))
                    element = gpuArrayType.getElementType();
                else if (auto typedElement = typedArrayElementType(type))
                    element = typedElement;
            }

            if (element && isa<mlir_ts::NumberType>(element))
                elementNames[index] = "number";
            else if (auto floatType = dyn_cast_or_null<mlir::FloatType>(element))
                elementNames[index] = floatType.getWidth() == 32 ? "float" : floatType.getWidth() == 64 ? "number" : "";
        }

        if (elementNames[0].empty() || elementNames[0] != elementNames[1] || elementNames[0] != elementNames[2])
        {
            auto diagnostic = emitError(location) << TSLANG_CODE(20139) << "gpuMatMul's arrays are all float or all number: ";
            const char *names[] = {"c", "a", "b"};
            for (auto index = 0; index < 3; index++)
            {
                diagnostic << (index ? ", " : "") << names[index] << " is '";
                if (types[index])
                    diagnostic << to_print(types[index]);
                diagnostic << "'";
            }

            return mlir::failure();
        }

        auto type = elementNames[0];
        auto form = transposeA ? std::string("tn") : transposeB ? std::string("nt") : std::string("nn");
        auto kernelName = "gpu_matmul_" + type + "_" + form + (accumulate ? "_1" : "_0");
        auto smallName = "gpu_matmul_" + type + "_small_" + form + (accumulate ? "_1" : "_0");
        // not generic (launched by name): made again in each of the module's passes
        for (auto [name, kernelForm] : {std::make_pair(kernelName, form), std::make_pair(smallName, "small_" + form)})
        {
            if (!theModule.lookupSymbol<mlir_ts::FuncOp>("." + name))
            {
                MLIRLocationGuard vgLoc(overwriteLoc);
                overwriteLoc = location;
                if (mlir::failed(parsePartialStatements(stows(gpuMatMulKernelSource(type, kernelForm, accumulate)))))
                {
                    return mlir::failure();
                }
            }
        }

        // the lengths: as numbers, so that m·k past 2^31 does not wrap
        auto aShape = form == "tn" ? "k x m" : "m x k";
        auto bShape = form == "nt" ? "n x k" : "k x n";
        auto lengthCheck = [](const std::string &array, const std::string &shape, const std::string &product) {
            return "if (__" + array + ".length < " + product + ") throw new RangeError(\"gpuMatMul: " + array +
                   " has \" + __" + array + ".length + \" elements, " + shape + " is \" + " + product + ");\n";
        };
        std::string text = "const __c = __hole0;\nconst __a = __hole1;\nconst __b = __hole2;\n"
                           "const __m: int = __hole3;\nconst __n: int = __hole4;\nconst __k: int = __hole5;\n"
                           "if (__m < 0 || __n < 0 || __k < 0) throw new RangeError(\"gpuMatMul: m, n and k are at "
                           "least 0\");\n"
                           "const __mf: number = __m;\nconst __nf: number = __n;\nconst __kf: number = __k;\n";
        text += lengthCheck("a", aShape, "__mf * __kf");
        text += lengthCheck("b", bShape, "__kf * __nf");
        text += lengthCheck("c", "m x n", "__mf * __nf");
        // C's 64 x 64 tiles: x over its columns, y over its rows, and past 65535 rows of tiles (a CUDA grid's y
        // limit, z's too) z over slabs of 65535 of them: the kernel's row of tiles is z * 65535 + y (no division:
        // one in the tile's numbering cost a·b a quarter of its speed on NVIDIA and over half on AMD)
        // Few rows (under 64, and 16 at most or c 4096 columns at most, 64 tiles): the tiles would leave the GPU
        // mostly idle, each block summing all of k alone, so the small kernel: blocks of its columns x rows of c,
        // over ceil(n / columns) x ceil(m / rows) (on an RTX 5080, float a·b of 1 x 4096 x 4096 takes 0.04 ms instead
        // of 0.8; wider products of more rows read b too many times and stay on the tiles)
        auto [smallColumns, smallRows] = gpuMatMulSmallShape(form);
        text += "if (__m > 0 && __n > 0) {\n"
                "  if (__m < 64 && (__m <= 16 || __n <= 4096)) {\n"
                "    const __sx: int = ((__n - 1) >> " + std::to_string(smallColumns) + ") + 1;\n"
                "    const __sy: int = ((__m - 1) >> " + std::to_string(smallRows) + ") + 1;\n"
                "    gpuLaunch(__" + smallName + ", [__sx * 256, __sy, 1], __c, __a, __b, __m, __n, __k);\n"
                "  } else {\n"
                "    const __tm: int = ((__m - 1) >> 6) + 1;\n"
                "    const __tn: int = ((__n - 1) >> 6) + 1;\n"
                "    const __ty: int = __tm < 65535 ? __tm : 65535;\n"
                "    const __tz: int = (((__tm - 1) / 65535) | 0) + 1;\n"
                "    gpuLaunch(__" + kernelName + ", [__tn * 8, __ty * 8, __tz], __c, __a, __b, __m, __n, __k);\n"
                "  }\n}\n";

        SmallVector<Expression> holes(arguments.begin(), arguments.begin() + 6);
        return mlirGenGpuSnippet(location, callExpression, text, holes, {}, genContext);
    }

    // npuMatMul(c, a, b, m, n, k, options?) (docs/npu.md): c = a·b, a·bᵀ or aᵀ·b of f16 matrices on the NPU. A snippet
    // checking the sizes and lengths as gpuMatMul's does, then `.npuMatMulCall(c, a, b, m, n, k, form)`: the runtime's
    // an NPU call's snippet whose checks throw: each throw ends the group the call is in first, so the calls before it
    // run (NpuRuntime.c's groups), and a group is never left open
    static std::string npuGroupSafe(const std::string &text)
    {
        std::string safe;
        size_t at = 0;
        for (;;)
        {
            auto thrown = text.find(" throw new RangeError(", at);
            if (thrown == std::string::npos)
            {
                break;
            }

            auto end = text.find(");\n", thrown);
            safe += text.substr(at, thrown - at) + " { __npuGroupEnd();" + text.substr(thrown, end + 2 - thrown) + " }";
            at = end + 2;
        }

        return safe + text.substr(at);
    }

    // __tslang_npu_group_begin / _end (NpuRuntime.c): the NPU calls between them kept, then run as one graph
    void MLIRGenImpl::mlirGenNpuGroupCall(mlir::Location location, StringRef name)
    {
        auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
        if (!funcOp)
        {
            auto funcType = mlir_ts::FunctionType::get(builder.getContext(), {}, {}, false);
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());
            funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
            funcOp.setPrivate();
            pushFunction(funcOp);
        }

        builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange{});
    }

    // __tslang_npu_matmul (NpuRuntime.c), which builds the product's graph for the NPU's compiler
    ValueOrLogicalResult MLIRGenImpl::mlirGenNpuMatMul(mlir::Location location, CallExpression callExpression,
                                                       const GenContext &genContext)
    {
        auto &arguments = callExpression->arguments;
        // gc or rc: the arrays are the program's, only read and written by the call (rc counts them as for any call)

        if (arguments.size() != 6 && arguments.size() != 7)
        {
            emitError(location) << TSLANG_CODE(20140) << "npuMatMul(c, a, b, m, n, k, options?) takes 6 or 7 arguments: c = a·b of m x k and k x n";
            return mlir::failure();
        }

        auto transposeA = false;
        auto transposeB = false;
        if (arguments.size() == 7)
        {
            const char *notWritten = "npuMatMul's options are written in the call, with constant values: "
                                     "{ transposeA: true }, { transposeB: true }";
            auto options = arguments[6];
            if (options != SyntaxKind::ObjectLiteralExpression)
            {
                emitError(location) << TSLANG_CODE(20141) << notWritten;
                return mlir::failure();
            }

            for (auto property : options.as<ObjectLiteralExpression>()->properties)
            {
                if (property != SyntaxKind::PropertyAssignment)
                {
                    emitError(location) << TSLANG_CODE(20142) << notWritten;
                    return mlir::failure();
                }

                auto assignment = property.as<PropertyAssignment>();
                auto initializer = assignment->initializer;
                if (initializer != SyntaxKind::TrueKeyword && initializer != SyntaxKind::FalseKeyword)
                {
                    emitError(location) << TSLANG_CODE(20143) << notWritten;
                    return mlir::failure();
                }

                auto value = initializer == SyntaxKind::TrueKeyword;
                auto name = MLIRHelper::getName(assignment->name);
                if (name == "transposeA")
                    transposeA = value;
                else if (name == "transposeB")
                    transposeB = value;
                else
                {
                    emitError(location) << TSLANG_CODE(20144) << "npuMatMul's options are transposeA and transposeB, not '" << name << "'";
                    return mlir::failure();
                }
            }
        }

        if (transposeA && transposeB)
        {
            emitError(location) << TSLANG_CODE(20145) << "npuMatMul takes transposeA or transposeB, not both";
            return mlir::failure();
        }

        // the NPU computes in f16: the arrays are f16[], no number or float narrowed without being asked
        mlir::Type types[3];
        auto allHalf = true;
        for (auto index = 0; index < 3; index++)
        {
            auto type = evaluate(arguments[index], genContext);
            types[index] = type;
            allHalf = allHalf && isNpuHalfArray(type);
        }

        if (!allHalf)
        {
            auto diagnostic =
                emitError(location) << TSLANG_CODE(20146) << "npuMatMul's arrays are f16[], Float16Array or NpuArray (the NPU computes in f16): ";
            const char *names[] = {"c", "a", "b"};
            for (auto index = 0; index < 3; index++)
            {
                diagnostic << (index ? ", " : "") << names[index] << " is '";
                if (types[index])
                    diagnostic << to_print(types[index]);
                diagnostic << "'";
            }

            return mlir::failure();
        }

        // 0 a·b, 1 a·bᵀ, 2 aᵀ·b (NpuRuntime.c's NPU_FORM_*)
        auto form = transposeA ? 2 : transposeB ? 1 : 0;
        auto aShape = transposeA ? "k x m" : "m x k";
        auto bShape = transposeB ? "n x k" : "k x n";
        auto lengthCheck = [](const std::string &array, const std::string &shape, const std::string &product) {
            return "if (__" + array + ".length < " + product + ") throw new RangeError(\"npuMatMul: " + array +
                   " has \" + __" + array + ".length + \" elements, " + shape + " is \" + " + product + ");\n";
        };
        std::string text = "const __c = __hole0;\nconst __a = __hole1;\nconst __b = __hole2;\n"
                           "const __m: int = __hole3;\nconst __n: int = __hole4;\nconst __k: int = __hole5;\n"
                           "if (__m < 0 || __n < 0 || __k < 0) throw new RangeError(\"npuMatMul: m, n and k are at "
                           "least 0\");\n"
                           "const __mf: number = __m;\nconst __nf: number = __n;\nconst __kf: number = __k;\n";
        text += lengthCheck("a", aShape, "__mf * __kf");
        text += lengthCheck("b", bShape, "__kf * __nf");
        text += lengthCheck("c", "m x n", "__mf * __nf");
        text += "__npuMatMulCall(__c, __a, __b, __m, __n, __k, " + std::to_string(form) + ");\n";

        SmallVector<Expression> holes(arguments.begin(), arguments.begin() + 6);
        return mlirGenGpuSnippet(location, callExpression, npuGroupSafe(text), holes, {}, genContext);
    }

    // npuRun's arrow as the runtime's program (NpuRuntime.c): postfix, `p<i>` its i-th parameter, `c<number>` a
    // constant, `mm<a><b>` a matrix product, the element-wise operations by name. Only what the NPU computes: the
    // parameters, numbers, + - * / **, Math's abs/sqrt/exp/log/tanh/floor/ceil/max/min/pow, npuMatMul(x, y,
    // options?), npuSigmoid, npuRelu and npuSoftmax.
    mlir::LogicalResult MLIRGenImpl::npuProgramOf(mlir::Location location, Expression expression,
                                                  const std::map<std::string, int> &parameters, std::string &program)
    {
        auto append = [&](const std::string &token) {
            program += program.empty() ? token : " " + token;
        };
        auto numberText = [](double value) {
            char text[40];
            snprintf(text, sizeof(text), "%.17g", value);
            return std::string(text);
        };
        auto unsupported = [&](const std::string &what) {
            emitError(location) << TSLANG_CODE(20147) << "npuRun's arrow computes on the NPU: its parameters, numbers, + - * / **, "
                                   "comparisons, && || ! and ? :, Math's "
                                   "abs, sqrt, exp, log, tanh, floor, ceil, max, min and pow, npuMatMul, npuConv2d, npuDepthwiseConv2d, npuConv1d, npuConv3d, npuMaxPool3d, npuAvgPool3d, npuMaxPool1d, npuAvgPool1d, npuGlobalMaxPool, npuGlobalAvgPool, "
                                   "npuMaxPool, npuAvgPool, npuBatchNorm, npuReshape, npuTranspose, npuConcat, "
                                   "npuSlice, npuGather, npuPad, npuResize, npuScatter, npuTopK, npuTopKIndices, "
                                   "npuLayerNorm, npuAttention, npuGroupNorm, npuGelu, "
                                   "npuSigmoid, npuRelu, npuSoftmax, npuSum, npuMean, npuReduceMax and npuReduceMin; "
                                   "not "
                                << what;
            return mlir::failure();
        };

        while (expression == SyntaxKind::ParenthesizedExpression)
            expression = expression.as<ParenthesizedExpression>()->expression;

        // npuLaunch's kernel: its locals, scalars and element reads
        if (npuKernelReads && (expression == SyntaxKind::Identifier ||
                               expression == SyntaxKind::ElementAccessExpression ||
                               expression == SyntaxKind::BinaryExpression || expression == SyntaxKind::CallExpression))
        {
            auto handled = false;
            std::string tokens;
            if (mlir::failed(npuKernelReads(expression, tokens, handled)))
                return mlir::failure();
            if (handled)
            {
                append(tokens);
                return mlir::success();
            }
        }

        // `c ? x : y`: x where the condition holds, y where not (Select)
        if (expression == SyntaxKind::ConditionalExpression)
        {
            auto conditional = expression.as<ConditionalExpression>();
            if (mlir::failed(npuProgramOf(location, conditional->condition, parameters, program)) ||
                mlir::failed(npuProgramOf(location, conditional->whenTrue, parameters, program)) ||
                mlir::failed(npuProgramOf(location, conditional->whenFalse, parameters, program)))
                return mlir::failure();
            append("sel");
            return mlir::success();
        }

        if (expression == SyntaxKind::TrueKeyword || expression == SyntaxKind::FalseKeyword)
        {
            append(expression == SyntaxKind::TrueKeyword ? "c1" : "c0");
            return mlir::success();
        }

        if (expression == SyntaxKind::Identifier)
        {
            auto name = MLIRHelper::getName(expression.as<Identifier>());
            auto found = parameters.find(name);
            if (found == parameters.end())
                return unsupported("'" + name + "' (only the arrow's own parameters: give it as an input)");
            append("p" + std::to_string(found->second));
            return mlir::success();
        }

        if (expression == SyntaxKind::NumericLiteral)
        {
            auto text = convertWideToUTF8(expression.as<NumericLiteral>()->text);
            append("c" + numberText(std::stod(text)));
            return mlir::success();
        }

        if (expression == SyntaxKind::PrefixUnaryExpression)
        {
            auto unary = expression.as<PrefixUnaryExpression>();
            auto op = (SyntaxKind)unary->_operator;
            if (op == SyntaxKind::PlusToken)
                return npuProgramOf(location, unary->operand, parameters, program);
            if (op == SyntaxKind::MinusToken)
            {
                if (unary->operand == SyntaxKind::NumericLiteral)
                {
                    auto text = convertWideToUTF8(unary->operand.as<NumericLiteral>()->text);
                    append("c" + numberText(-std::stod(text)));
                    return mlir::success();
                }

                if (mlir::failed(npuProgramOf(location, unary->operand, parameters, program)))
                    return mlir::failure();
                append("neg");
                return mlir::success();
            }

            if (op == SyntaxKind::ExclamationToken)
            {
                if (mlir::failed(npuProgramOf(location, unary->operand, parameters, program)))
                    return mlir::failure();
                append("not");
                return mlir::success();
            }

            return unsupported("this prefix operator");
        }

        if (expression == SyntaxKind::BinaryExpression)
        {
            auto binary = expression.as<BinaryExpression>();
            const char *token = nullptr;
            switch ((SyntaxKind)binary->operatorToken)
            {
            case SyntaxKind::PlusToken:
                token = "add";
                break;
            case SyntaxKind::MinusToken:
                token = "sub";
                break;
            case SyntaxKind::AsteriskToken:
                token = "mul";
                break;
            case SyntaxKind::SlashToken:
                token = "div";
                break;
            case SyntaxKind::AsteriskAsteriskToken:
                token = "pow";
                break;
            // conditions, each element true or false: in `? :`, or 1 and 0 as numbers
            case SyntaxKind::GreaterThanToken:
                token = "gt";
                break;
            case SyntaxKind::GreaterThanEqualsToken:
                token = "ge";
                break;
            case SyntaxKind::LessThanToken:
                token = "lt";
                break;
            case SyntaxKind::LessThanEqualsToken:
                token = "le";
                break;
            case SyntaxKind::EqualsEqualsToken:
            case SyntaxKind::EqualsEqualsEqualsToken:
                token = "eq";
                break;
            case SyntaxKind::ExclamationEqualsToken:
            case SyntaxKind::ExclamationEqualsEqualsToken:
                token = "ne";
                break;
            case SyntaxKind::AmpersandAmpersandToken:
                token = "and";
                break;
            case SyntaxKind::BarBarToken:
                token = "or";
                break;
            default:
                return unsupported("this operator");
            }

            if (mlir::failed(npuProgramOf(location, binary->left, parameters, program)) ||
                mlir::failed(npuProgramOf(location, binary->right, parameters, program)))
                return mlir::failure();
            append(token);
            return mlir::success();
        }

        if (expression == SyntaxKind::CallExpression)
        {
            auto call = expression.as<CallExpression>();
            auto callee = call->expression;
            auto &callArguments = call->arguments;
            std::string name;
            if (callee == SyntaxKind::Identifier)
                name = MLIRHelper::getName(callee.as<Identifier>());
            else if (callee == SyntaxKind::PropertyAccessExpression &&
                     callee.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier &&
                     MLIRHelper::getName(callee.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "Math")
                name = "Math." + MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name);
            else
                return unsupported("this call");

            auto operands = [&](size_t count) -> mlir::LogicalResult {
                if (callArguments.size() != count)
                {
                    emitError(location) << TSLANG_CODE(20148) << "npuRun's arrow: " << name << " takes " << count
                                        << (count == 1 ? " argument" : " arguments");
                    return mlir::failure();
                }

                for (size_t index = 0; index < count; index++)
                    if (mlir::failed(npuProgramOf(location, callArguments[index], parameters, program)))
                        return mlir::failure();
                return mlir::success();
            };

            static const std::map<std::string, std::string> unary = {
                {"Math.abs", "abs"},   {"Math.sqrt", "sqrt"},       {"Math.exp", "exp"},     {"Math.log", "log"},
                {"Math.tanh", "tanh"}, {"Math.floor", "floor"},     {"Math.ceil", "ceil"},   {"npuSigmoid", "sigmoid"},
                {"npuRelu", "relu"},   {"npuSoftmax", "softmax"}};
            auto foundUnary = unary.find(name);
            if (foundUnary != unary.end())
            {
                if (mlir::failed(operands(1)))
                    return mlir::failure();
                append(foundUnary->second);
                return mlir::success();
            }

            if (name == "Math.pow")
            {
                if (mlir::failed(operands(2)))
                    return mlir::failure();
                append("pow");
                return mlir::success();
            }

            // Math.max/min of two or more: folded from the left
            if (name == "Math.max" || name == "Math.min")
            {
                if (callArguments.size() < 2)
                {
                    emitError(location) << TSLANG_CODE(20149) << "npuRun's arrow: " << name << " takes 2 arguments or more";
                    return mlir::failure();
                }

                for (size_t index = 0; index < callArguments.size(); index++)
                {
                    if (mlir::failed(npuProgramOf(location, callArguments[index], parameters, program)))
                        return mlir::failure();
                    if (index > 0)
                        append(name == "Math.max" ? "max" : "min");
                }

                return mlir::success();
            }

            // an integer written in the call: 12, -1 (an axis, a stride, a pad)
            auto integerOf = [&](Expression argument, int64_t &value) -> bool {
                auto negative = false;
                if (argument == SyntaxKind::PrefixUnaryExpression &&
                    (SyntaxKind)argument.as<PrefixUnaryExpression>()->_operator == SyntaxKind::MinusToken)
                {
                    negative = true;
                    argument = argument.as<PrefixUnaryExpression>()->operand;
                }

                if (argument != SyntaxKind::NumericLiteral)
                    return false;
                auto text = convertWideToUTF8(argument.as<NumericLiteral>()->text);
                auto number = std::stod(text);
                if (number != std::floor(number) || std::fabs(number) > 1e9)
                    return false;
                value = (int64_t)(negative ? -number : number);
                return true;
            };

            // npuSum/npuMean/npuReduceMax/npuReduceMin(x, axis = -1, keepDims = false): along one axis, or several
            // ([a, b, ...]), written in the call
            static const std::map<std::string, std::string> reductions = {
                {"npuSum", "rsum"}, {"npuMean", "rmean"}, {"npuReduceMax", "rmax"}, {"npuReduceMin", "rmin"}};
            auto foundReduction = reductions.find(name);
            if (foundReduction != reductions.end())
            {
                const char *written = "takes the array, and the axis (an integer, -1 the last, or the axes [a, b, ...]) "
                                      "and keepDims (true or false) written in the call: (x, axis = -1, keepDims = "
                                      "false)";
                if (callArguments.size() < 1 || callArguments.size() > 3)
                {
                    emitError(location) << TSLANG_CODE(20150) << "npuRun's arrow: " << name << " " << written;
                    return mlir::failure();
                }

                std::string axes = "-1";
                auto keepDims = false;
                if (callArguments.size() >= 2)
                {
                    auto ok = false;
                    int64_t axis;
                    if (callArguments[1] == SyntaxKind::ArrayLiteralExpression)
                    {
                        auto elements = callArguments[1].as<ArrayLiteralExpression>()->elements;
                        ok = elements.size() >= 1 && elements.size() <= 5;
                        axes.clear();
                        for (size_t e = 0; ok && e < elements.size(); e++)
                        {
                            ok = integerOf(elements[e], axis);
                            axes += (e ? "," : "") + std::to_string(axis);
                        }
                    }
                    else if (integerOf(callArguments[1], axis))
                    {
                        axes = std::to_string(axis);
                        ok = true;
                    }

                    if (!ok)
                    {
                        emitError(location) << TSLANG_CODE(20150) << "npuRun's arrow: " << name << " " << written;
                        return mlir::failure();
                    }
                }

                if (callArguments.size() == 3)
                {
                    auto keep = callArguments[2];
                    if (keep != SyntaxKind::TrueKeyword && keep != SyntaxKind::FalseKeyword)
                    {
                        emitError(location) << TSLANG_CODE(20150) << "npuRun's arrow: " << name << " " << written;
                        return mlir::failure();
                    }

                    keepDims = keep == SyntaxKind::TrueKeyword;
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                append(foundReduction->second + axes + (keepDims ? "k1" : "k0"));
                return mlir::success();
            }

            // npuGlobalMaxPool(x) / npuGlobalAvgPool(x): x [N, C, ...] pooled over all its axes after N and C, kept as
            // 1s ([N, C, 1, 1] of [N, C, H, W])
            if (name == "npuGlobalMaxPool" || name == "npuGlobalAvgPool")
            {
                if (callArguments.size() != 1)
                {
                    emitError(location) << TSLANG_CODE(20151) << "npuRun's arrow: " << name << "(x) takes the input [N, C, ...]";
                    return mlir::failure();
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                append(name == "npuGlobalMaxPool" ? "gmax" : "gavg");
                return mlir::success();
            }

            // npuGelu(x, { approximate? }?): GELU, exact (erf) or "tanh"'s approximation, written in the call
            if (name == "npuGelu")
            {
                auto tanh = false;
                auto ok = callArguments.size() == 1 || callArguments.size() == 2;
                if (ok && callArguments.size() == 2)
                    ok = callArguments[1] == SyntaxKind::ObjectLiteralExpression;
                if (ok && callArguments.size() == 2)
                    for (auto property : callArguments[1].as<ObjectLiteralExpression>()->properties)
                    {
                        if (property != SyntaxKind::PropertyAssignment ||
                            MLIRHelper::getName(property.as<PropertyAssignment>()->name) != "approximate" ||
                            property.as<PropertyAssignment>()->initializer != SyntaxKind::StringLiteral)
                        {
                            ok = false;
                            break;
                        }

                        auto text = convertWideToUTF8(
                            property.as<PropertyAssignment>()->initializer.as<ts::StringLiteral>()->text);
                        ok = text == "none" || text == "tanh";
                        tanh = text == "tanh";
                    }

                if (!ok)
                {
                    emitError(location) << TSLANG_CODE(20152) << "npuRun's arrow: npuGelu(x, { approximate? }?) takes approximate \"none\" "
                                        "(exact, by default) or \"tanh\", written in the call";
                    return mlir::failure();
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                append(tanh ? "gelutanh" : "gelu");
                return mlir::success();
            }

            // npuGroupNorm(x, groups, gamma?, beta?, epsilon?): x [N, C, ...] normalized in groups of C / groups
            // channels, times gamma plus beta ([C]); groups and epsilon (1e-5 by default) written in the call
            if (name == "npuGroupNorm")
            {
                const char *written = "npuRun's arrow: npuGroupNorm(x, groups, gamma?, beta?, epsilon?) takes the "
                                      "array [N, C, ...], the groups (an integer written in the call, C a multiple of "
                                      "it), gamma and beta [C], and epsilon, a number written in the call (1e-5 by "
                                      "default)";
                auto count = callArguments.size();
                int64_t groups = 0;
                auto epsilon = 1e-5;
                if (count < 2 || !integerOf(callArguments[1], groups) || groups < 1)
                {
                    emitError(location) << TSLANG_CODE(20153) << written;
                    return mlir::failure();
                }

                if ((count == 3 || count == 5) && callArguments[count - 1] == SyntaxKind::NumericLiteral)
                {
                    epsilon = std::stod(convertWideToUTF8(callArguments[count - 1].as<NumericLiteral>()->text));
                    count--;
                }

                if (count != 2 && count != 4)
                {
                    emitError(location) << TSLANG_CODE(20154) << written;
                    return mlir::failure();
                }

                for (size_t index = 0; index < count; index++)
                    if (index != 1 && mlir::failed(npuProgramOf(location, callArguments[index], parameters, program)))
                        return mlir::failure();
                append("gn" + std::to_string(groups) + "," + numberText(epsilon) + (count == 4 ? ",1" : ",0"));
                return mlir::success();
            }

            // npuLayerNorm(x, gamma?, beta?, epsilon?): x normalized along its last axis, times gamma, plus beta (each
            // [last axis's size], broadcast); epsilon a number written in the call (1e-5 by default)
            if (name == "npuLayerNorm")
            {
                const char *written = "npuRun's arrow: npuLayerNorm(x, gamma?, beta?, epsilon?) takes the array, gamma "
                                      "and beta (sizes of its last axis), and epsilon, a number written in the call "
                                      "(1e-5 by default)";
                auto count = callArguments.size();
                auto epsilon = 1e-5;
                if (count >= 2 && callArguments[count - 1] == SyntaxKind::NumericLiteral && count != 3)
                {
                    epsilon = std::stod(convertWideToUTF8(callArguments[count - 1].as<NumericLiteral>()->text));
                    count--;
                }

                if (count != 1 && count != 3)
                {
                    emitError(location) << TSLANG_CODE(20155) << written;
                    return mlir::failure();
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                append("mvn" + numberText(epsilon));
                if (count == 3)
                {
                    if (mlir::failed(npuProgramOf(location, callArguments[1], parameters, program)))
                        return mlir::failure();
                    append("mul");
                    if (mlir::failed(npuProgramOf(location, callArguments[2], parameters, program)))
                        return mlir::failure();
                    append("add");
                }

                return mlir::success();
            }

            // npuAttention(q, k, v, { causal?, scale? }?): softmax(q k^T * scale) v, q [..., L, d], k [..., S, d],
            // v [..., S, dv]; causal masks the keys after each query (top left aligned); scale 1 / sqrt(d) by default
            if (name == "npuAttention")
            {
                const char *written = "npuRun's arrow: npuAttention(q, k, v, { causal?, scale? }?) takes the queries "
                                      "[..., L, d], keys [..., S, d] and values [..., S, dv], and the options written "
                                      "in the call: causal true or false, scale a number (1 / sqrt(d) by default)";
                if (callArguments.size() != 3 && callArguments.size() != 4)
                {
                    emitError(location) << TSLANG_CODE(20156) << written;
                    return mlir::failure();
                }

                auto causal = false;
                auto scale = 0.0;
                if (callArguments.size() == 4)
                {
                    if (callArguments[3] != SyntaxKind::ObjectLiteralExpression)
                    {
                        emitError(location) << TSLANG_CODE(20157) << written;
                        return mlir::failure();
                    }

                    for (auto property : callArguments[3].as<ObjectLiteralExpression>()->properties)
                    {
                        if (property != SyntaxKind::PropertyAssignment)
                        {
                            emitError(location) << TSLANG_CODE(20158) << written;
                            return mlir::failure();
                        }

                        auto option = MLIRHelper::getName(property.as<PropertyAssignment>()->name);
                        auto initializer = property.as<PropertyAssignment>()->initializer;
                        if (option == "causal" && (initializer == SyntaxKind::TrueKeyword ||
                                                   initializer == SyntaxKind::FalseKeyword))
                            causal = initializer == SyntaxKind::TrueKeyword;
                        else if (option == "scale" && initializer == SyntaxKind::NumericLiteral &&
                                 (scale = std::stod(convertWideToUTF8(initializer.as<NumericLiteral>()->text))) > 0)
                            ;
                        else
                        {
                            emitError(location) << TSLANG_CODE(20159) << "npuAttention's options are causal (true or false) and scale (a "
                                                   "number more than 0), written in the call; not '"
                                                << option << "' as given";
                            return mlir::failure();
                        }
                    }
                }

                for (auto index = 0; index < 3; index++)
                    if (mlir::failed(npuProgramOf(location, callArguments[index], parameters, program)))
                        return mlir::failure();
                append(std::string("attn") + (causal ? "1" : "0") + "," + numberText(scale));
                return mlir::success();
            }

            // npuScatter(x, indices, updates, axis = 0): x with the slices at the indices along the axis replaced by
            // the updates (npuGather's inverse); the axis written in the call
            if (name == "npuScatter")
            {
                int64_t axis = 0;
                if ((callArguments.size() != 3 && callArguments.size() != 4) ||
                    (callArguments.size() == 4 && !integerOf(callArguments[3], axis)))
                {
                    emitError(location) << TSLANG_CODE(20160) << "npuRun's arrow: npuScatter(x, indices, updates, axis?) takes the array, the "
                                        "indices (whole numbers, 0 or more), the updates, and the axis written in the "
                                        "call (an integer, 0 by default)";
                    return mlir::failure();
                }

                for (auto index = 0; index < 3; index++)
                    if (mlir::failed(npuProgramOf(location, callArguments[index], parameters, program)))
                        return mlir::failure();
                append("scatter" + std::to_string(axis));
                return mlir::success();
            }

            // npuTopK / npuTopKIndices(x, k, { axis?, largest? }?): the k largest (or smallest) along the axis (the
            // last by default), sorted, or their indices; k and the options written in the call
            if (name == "npuTopK" || name == "npuTopKIndices")
            {
                std::string written = "npuRun's arrow: " + name +
                                      "(x, k, { axis?, largest? }?) takes k (an integer, 1 or more) and the options "
                                      "written in the call: axis an integer (-1, the last, by default), largest true "
                                      "(by default) or false";
                int64_t k = 0, axis = -1;
                auto largest = true;
                if ((callArguments.size() != 2 && callArguments.size() != 3) || !integerOf(callArguments[1], k) ||
                    k < 1)
                {
                    emitError(location) << TSLANG_CODE(20161) << written;
                    return mlir::failure();
                }

                if (callArguments.size() == 3)
                {
                    if (callArguments[2] != SyntaxKind::ObjectLiteralExpression)
                    {
                        emitError(location) << TSLANG_CODE(20162) << written;
                        return mlir::failure();
                    }

                    for (auto property : callArguments[2].as<ObjectLiteralExpression>()->properties)
                    {
                        if (property != SyntaxKind::PropertyAssignment)
                        {
                            emitError(location) << TSLANG_CODE(20163) << written;
                            return mlir::failure();
                        }

                        auto option = MLIRHelper::getName(property.as<PropertyAssignment>()->name);
                        auto initializer = property.as<PropertyAssignment>()->initializer;
                        if (option == "axis" && integerOf(initializer, axis))
                            continue;
                        if (option == "largest" && (initializer == SyntaxKind::TrueKeyword ||
                                                    initializer == SyntaxKind::FalseKeyword))
                        {
                            largest = initializer == SyntaxKind::TrueKeyword;
                            continue;
                        }

                        emitError(location) << TSLANG_CODE(20164) << name << "'s options are axis (an integer) and largest (true or "
                                                       "false), written in the call, not '"
                                            << option << "'";
                        return mlir::failure();
                    }
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                append("topk" + std::to_string(k) + "," + std::to_string(axis) + "," + (largest ? "1" : "0") + "," +
                       (name == "npuTopKIndices" ? "1" : "0"));
                return mlir::success();
            }

            // npuResize(x, [sizes] | scale, { mode?, alignCorners? }?): the last axes to the sizes, or the last two
            // (one of a vector) scaled; mode "nearest" (default), "linear" or "cubic"; written in the call
            if (name == "npuResize")
            {
                const char *written = "npuRun's arrow: npuResize(x, [sizes] | scale, { mode?, alignCorners? }?) takes, "
                                      "written in the call, the sizes of the last axes (1 to 5 integers) or a scale "
                                      "of the last two (a number more than 0); mode \"nearest\", \"linear\" or "
                                      "\"cubic\", and alignCorners true or false";
                if (callArguments.size() != 2 && callArguments.size() != 3)
                {
                    emitError(location) << TSLANG_CODE(20165) << written;
                    return mlir::failure();
                }

                std::string shape;
                auto target = callArguments[1];
                if (target == SyntaxKind::ArrayLiteralExpression)
                {
                    auto elements = target.as<ArrayLiteralExpression>()->elements;
                    if (elements.size() < 1 || elements.size() > 5)
                    {
                        emitError(location) << TSLANG_CODE(20166) << written;
                        return mlir::failure();
                    }

                    shape = ":";
                    for (auto element : elements)
                    {
                        int64_t size;
                        if (!integerOf(element, size) || size < 1)
                        {
                            emitError(location) << TSLANG_CODE(20167) << written;
                            return mlir::failure();
                        }

                        shape += (shape.size() > 1 ? "," : "") + std::to_string(size);
                    }
                }
                else if (target == SyntaxKind::NumericLiteral)
                {
                    auto scale = std::stod(convertWideToUTF8(target.as<NumericLiteral>()->text));
                    if (!(scale > 0))
                    {
                        emitError(location) << TSLANG_CODE(20168) << written;
                        return mlir::failure();
                    }

                    shape = "x" + numberText(scale);
                }
                else
                {
                    emitError(location) << TSLANG_CODE(20169) << written;
                    return mlir::failure();
                }

                auto mode = 'n';
                auto align = false;
                if (callArguments.size() == 3)
                {
                    if (callArguments[2] != SyntaxKind::ObjectLiteralExpression)
                    {
                        emitError(location) << TSLANG_CODE(20170) << written;
                        return mlir::failure();
                    }

                    for (auto property : callArguments[2].as<ObjectLiteralExpression>()->properties)
                    {
                        if (property != SyntaxKind::PropertyAssignment)
                        {
                            emitError(location) << TSLANG_CODE(20171) << written;
                            return mlir::failure();
                        }

                        auto option = MLIRHelper::getName(property.as<PropertyAssignment>()->name);
                        auto initializer = property.as<PropertyAssignment>()->initializer;
                        if (option == "mode" && initializer == SyntaxKind::StringLiteral)
                        {
                            auto text = convertWideToUTF8(initializer.as<ts::StringLiteral>()->text);
                            if (text != "nearest" && text != "linear" && text != "cubic")
                            {
                                emitError(location) << TSLANG_CODE(20172) << "npuResize's mode is \"nearest\", \"linear\" or \"cubic\", "
                                                       "not \""
                                                    << text << "\"";
                                return mlir::failure();
                            }

                            mode = text[0] == 'n' ? 'n' : text[0] == 'l' ? 'l' : 'c';
                        }
                        else if (option == "alignCorners" && (initializer == SyntaxKind::TrueKeyword ||
                                                              initializer == SyntaxKind::FalseKeyword))
                            align = initializer == SyntaxKind::TrueKeyword;
                        else
                        {
                            emitError(location) << TSLANG_CODE(20173) << "npuResize's options are mode and alignCorners, written in the "
                                                   "call, not '"
                                                << option << "'";
                            return mlir::failure();
                        }
                    }
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                append(std::string("resize") + mode + (align ? "1" : "0") + shape);
                return mlir::success();
            }

            // npuGather(x, indices, axis = 0): x's elements at the indices (an arrow expression of whole numbers)
            // along the axis, the axis written in the call
            if (name == "npuGather")
            {
                int64_t axis = 0;
                if ((callArguments.size() != 2 && callArguments.size() != 3) ||
                    (callArguments.size() == 3 && !integerOf(callArguments[2], axis)))
                {
                    emitError(location) << TSLANG_CODE(20174) << "npuRun's arrow: npuGather(x, indices, axis?) takes the array, the indices "
                                        "(whole numbers, negative from the end), and the axis written in the call (an "
                                        "integer, 0 by default)";
                    return mlir::failure();
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)) ||
                    mlir::failed(npuProgramOf(location, callArguments[1], parameters, program)))
                    return mlir::failure();
                append("gather" + std::to_string(axis));
                return mlir::success();
            }

            // npuPad(x, pads, { mode?, value? }?): pads n (on both sides of every axis) or [[before, after], ...] one
            // pair per axis; mode "constant" (value, 0 by default), "edge", "reflect" or "symmetric"; written in the
            // call
            if (name == "npuPad")
            {
                const char *written = "npuRun's arrow: npuPad(x, pads, { mode?, value? }?) takes the pads written in "
                                      "the call: an integer for both sides of every axis, or [[before, after], ...] "
                                      "one pair per axis; mode \"constant\", \"edge\", \"reflect\" or \"symmetric\", "
                                      "and value a number (constant's, 0 by default)";
                if (callArguments.size() != 2 && callArguments.size() != 3)
                {
                    emitError(location) << TSLANG_CODE(20175) << written;
                    return mlir::failure();
                }

                std::string pads;
                int64_t single;
                if (integerOf(callArguments[1], single))
                    pads = std::to_string(single);
                else if (callArguments[1] == SyntaxKind::ArrayLiteralExpression)
                {
                    auto pairs = callArguments[1].as<ArrayLiteralExpression>()->elements;
                    if (pairs.size() < 1 || pairs.size() > 5)
                    {
                        emitError(location) << TSLANG_CODE(20176) << written;
                        return mlir::failure();
                    }

                    for (auto pair : pairs)
                    {
                        int64_t before, after;
                        if (pair != SyntaxKind::ArrayLiteralExpression ||
                            pair.as<ArrayLiteralExpression>()->elements.size() != 2 ||
                            !integerOf(pair.as<ArrayLiteralExpression>()->elements[0], before) ||
                            !integerOf(pair.as<ArrayLiteralExpression>()->elements[1], after))
                        {
                            emitError(location) << TSLANG_CODE(20177) << written;
                            return mlir::failure();
                        }

                        pads += (pads.empty() ? "" : ",") + std::to_string(before) + "," + std::to_string(after);
                    }
                }
                else
                {
                    emitError(location) << TSLANG_CODE(20178) << written;
                    return mlir::failure();
                }

                auto mode = 'c';
                auto value = 0.0;
                if (callArguments.size() == 3)
                {
                    if (callArguments[2] != SyntaxKind::ObjectLiteralExpression)
                    {
                        emitError(location) << TSLANG_CODE(20179) << written;
                        return mlir::failure();
                    }

                    for (auto property : callArguments[2].as<ObjectLiteralExpression>()->properties)
                    {
                        if (property != SyntaxKind::PropertyAssignment)
                        {
                            emitError(location) << TSLANG_CODE(20180) << written;
                            return mlir::failure();
                        }

                        auto option = MLIRHelper::getName(property.as<PropertyAssignment>()->name);
                        auto initializer = property.as<PropertyAssignment>()->initializer;
                        if (option == "mode" && initializer == SyntaxKind::StringLiteral)
                        {
                            auto text = convertWideToUTF8(initializer.as<ts::StringLiteral>()->text);
                            if (text != "constant" && text != "edge" && text != "reflect" && text != "symmetric")
                            {
                                emitError(location) << TSLANG_CODE(20181) << "npuPad's mode is \"constant\", \"edge\", \"reflect\" or "
                                                       "\"symmetric\", not \""
                                                    << text << "\"";
                                return mlir::failure();
                            }

                            mode = text[0];
                        }
                        else if (option == "value")
                        {
                            auto negative = false;
                            auto number = initializer;
                            if (number == SyntaxKind::PrefixUnaryExpression &&
                                (SyntaxKind)number.as<PrefixUnaryExpression>()->_operator == SyntaxKind::MinusToken)
                            {
                                negative = true;
                                number = number.as<PrefixUnaryExpression>()->operand;
                            }

                            if (number != SyntaxKind::NumericLiteral)
                            {
                                emitError(location) << TSLANG_CODE(20182) << written;
                                return mlir::failure();
                            }

                            value = std::stod(convertWideToUTF8(number.as<NumericLiteral>()->text));
                            value = negative ? -value : value;
                        }
                        else
                        {
                            emitError(location) << TSLANG_CODE(20183) << "npuPad's options are mode and value, not '" << option << "'";
                            return mlir::failure();
                        }
                    }
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                append(std::string("pad") + mode + numberText(value) + ":" + pads);
                return mlir::success();
            }

            // npuConcat([a, b, ...], axis = 0): 1 to 8 arrays joined along the axis; npuSlice(x, axis, start, end?,
            // step = 1): from start to end (not included) along the axis. The integers written in the call
            if (name == "npuConcat")
            {
                const char *written = "npuRun's arrow: npuConcat([a, b, ...], axis?) takes 1 to 8 arrays written in "
                                      "the call, and the axis (an integer, 0 by default; from the end if negative)";
                if ((callArguments.size() != 1 && callArguments.size() != 2) ||
                    callArguments[0] != SyntaxKind::ArrayLiteralExpression)
                {
                    emitError(location) << TSLANG_CODE(20184) << written;
                    return mlir::failure();
                }

                auto parts = callArguments[0].as<ArrayLiteralExpression>()->elements;
                int64_t axis = 0;
                if (parts.size() < 1 || parts.size() > 8 ||
                    (callArguments.size() == 2 && !integerOf(callArguments[1], axis)))
                {
                    emitError(location) << TSLANG_CODE(20185) << written;
                    return mlir::failure();
                }

                for (auto part : parts)
                    if (mlir::failed(npuProgramOf(location, part, parameters, program)))
                        return mlir::failure();
                append("cat" + std::to_string(axis) + "n" + std::to_string(parts.size()));
                return mlir::success();
            }

            if (name == "npuSlice")
            {
                const char *written = "npuRun's arrow: npuSlice(x, axis, start, end?, step?) takes integers written "
                                      "in the call: the axis, start and end (not included; from the end if negative; "
                                      "the end of the axis by default) and the step (1 or more)";
                if (callArguments.size() < 3 || callArguments.size() > 5)
                {
                    emitError(location) << TSLANG_CODE(20186) << written;
                    return mlir::failure();
                }

                int64_t values[4] = {0, 0, INT32_MAX, 1};
                for (size_t index = 1; index < callArguments.size(); index++)
                    if (!integerOf(callArguments[index], values[index - 1]))
                    {
                        emitError(location) << TSLANG_CODE(20187) << written;
                        return mlir::failure();
                    }

                if (values[3] < 1)
                {
                    emitError(location) << TSLANG_CODE(20188) << written;
                    return mlir::failure();
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                append("slice" + std::to_string(values[0]) + "," + std::to_string(values[1]) + "," +
                       std::to_string(values[2]) + "," + std::to_string(values[3]));
                return mlir::success();
            }

            // npuReshape(x, [sizes]) (1 to 5, one -1 at most: what the elements leave) and npuTranspose(x, [order]?)
            // (each axis once; none given: reversed), the integers written in the call
            if (name == "npuReshape" || name == "npuTranspose")
            {
                auto reshape = name == "npuReshape";
                const char *written = reshape ? "npuReshape(x, [sizes]) takes the sizes written in the call: 1 to 5 "
                                                "integers, one of them -1 at most"
                                              : "npuTranspose(x, [order]?) takes the order of the axes written in the "
                                                "call: integers, each axis once";
                if (callArguments.size() != (reshape ? 2u : 1u) && callArguments.size() != 2)
                {
                    emitError(location) << TSLANG_CODE(20189) << "npuRun's arrow: " << written;
                    return mlir::failure();
                }

                std::string list;
                if (callArguments.size() == 2)
                {
                    auto sizes = callArguments[1];
                    if (sizes != SyntaxKind::ArrayLiteralExpression)
                    {
                        emitError(location) << TSLANG_CODE(20189) << "npuRun's arrow: " << written;
                        return mlir::failure();
                    }

                    auto elements = sizes.as<ArrayLiteralExpression>()->elements;
                    if (elements.size() < 1 || elements.size() > 5)
                    {
                        emitError(location) << TSLANG_CODE(20189) << "npuRun's arrow: " << written;
                        return mlir::failure();
                    }

                    for (auto element : elements)
                    {
                        int64_t value;
                        if (!integerOf(element, value) || value < (reshape ? -1 : 0))
                        {
                            emitError(location) << TSLANG_CODE(20189) << "npuRun's arrow: " << written;
                            return mlir::failure();
                        }

                        list += (list.empty() ? "" : ",") + std::to_string(value);
                    }
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                append((reshape ? "reshape" : "transpose") + list);
                return mlir::success();
            }

            // npuBatchNorm(x, gamma, beta, mean, variance, epsilon?): x [N, C, ...] normalized per channel (axis 1),
            // the others [C]; epsilon a number written in the call (1e-5 by default)
            if (name == "npuBatchNorm")
            {
                if (callArguments.size() != 5 && callArguments.size() != 6)
                {
                    emitError(location) << TSLANG_CODE(20190) << "npuRun's arrow: npuBatchNorm(x, gamma, beta, mean, variance, epsilon?) takes "
                                        "the input [N, C, ...] and four [C]";
                    return mlir::failure();
                }

                auto epsilon = 1e-5;
                if (callArguments.size() == 6)
                {
                    auto argument = callArguments[5];
                    if (argument != SyntaxKind::NumericLiteral)
                    {
                        emitError(location) << TSLANG_CODE(20191) << "npuRun's arrow: npuBatchNorm's epsilon is a number written in the call";
                        return mlir::failure();
                    }

                    epsilon = std::stod(convertWideToUTF8(argument.as<NumericLiteral>()->text));
                }

                for (auto index = 0; index < 5; index++)
                    if (mlir::failed(npuProgramOf(location, callArguments[index], parameters, program)))
                        return mlir::failure();
                append("bn" + numberText(epsilon));
                return mlir::success();
            }

            // npuMaxPool / npuAvgPool(x, { kernel, strides?, pads? }): x [N, C, H, W]; each option a number (height
            // and width) or [height, width], written in the call; strides the kernel's by default. npuMaxPool3d /
            // npuAvgPool3d: the same of x [N, C, D, H, W], each option a number or [d, h, w]
            // (npuMaxPool1d / npuAvgPool1d: of x [N, C, L], each option a number)
            if (name == "npuMaxPool" || name == "npuAvgPool" || name == "npuMaxPool3d" || name == "npuAvgPool3d" ||
                name == "npuMaxPool1d" || name == "npuAvgPool1d")
            {
                size_t spatial = name.size() == 10 ? 2 : name[10] == '3' ? 3 : 1;
                std::string written =
                    name + "'s options are written in the call: " +
                    (spatial == 3   ? "{ kernel: k | [kd, kh, kw], strides: s | [sd, sh, sw], pads: p | [pd, ph, pw] }"
                     : spatial == 1 ? "{ kernel: k, strides: s, pads: p }"
                                    : "{ kernel: k | [kh, kw], strides: s | [sh, sw], pads: p | [ph, pw] }") +
                    ", integers, the kernel given";
                if (callArguments.size() != 2 || callArguments[1] != SyntaxKind::ObjectLiteralExpression)
                {
                    emitError(location) << TSLANG_CODE(20192) << "npuRun's arrow: " << name << "(x, { kernel, strides?, pads? }) takes the "
                                        << "input "
                                        << (spatial == 3   ? "[N, C, D, H, W]"
                                            : spatial == 1 ? "[N, C, L]"
                                                           : "[N, C, H, W]")
                                        << " and the window: " << written;
                    return mlir::failure();
                }

                int64_t kernel[3] = {0, 0, 0}, strides[3] = {0, 0, 0}, pads[3] = {0, 0, 0};
                auto stridesGiven = false;
                for (auto property : callArguments[1].as<ObjectLiteralExpression>()->properties)
                {
                    if (property != SyntaxKind::PropertyAssignment)
                    {
                        emitError(location) << TSLANG_CODE(20193) << written;
                        return mlir::failure();
                    }

                    auto option = MLIRHelper::getName(property.as<PropertyAssignment>()->name);
                    auto initializer = property.as<PropertyAssignment>()->initializer;
                    int64_t *values = option == "kernel"    ? kernel
                                      : option == "strides" ? strides
                                      : option == "pads"    ? pads
                                                            : nullptr;
                    if (!values)
                    {
                        emitError(location) << TSLANG_CODE(20194) << name << "'s options are kernel, strides and pads, not '" << option
                                            << "'";
                        return mlir::failure();
                    }

                    // a number for every axis, or one each
                    stridesGiven = stridesGiven || values == strides;
                    auto ok = false;
                    if (initializer == SyntaxKind::ArrayLiteralExpression)
                    {
                        auto elements = initializer.as<ArrayLiteralExpression>()->elements;
                        ok = elements.size() == spatial;
                        for (size_t d = 0; ok && d < spatial; d++)
                            ok = integerOf(elements[d], values[d]);
                    }
                    else if (integerOf(initializer, values[0]))
                    {
                        for (size_t d = 1; d < spatial; d++)
                            values[d] = values[0];
                        ok = true;
                    }

                    for (size_t d = 0; ok && d < spatial; d++)
                        ok = values == pads ? values[d] >= 0 : values[d] >= 1;
                    if (!ok)
                    {
                        emitError(location) << TSLANG_CODE(20195) << written << ": kernel and strides at least 1, pads at least 0";
                        return mlir::failure();
                    }
                }

                if (kernel[0] == 0)
                {
                    emitError(location) << TSLANG_CODE(20196) << written;
                    return mlir::failure();
                }

                if (!stridesGiven)
                    for (size_t d = 0; d < spatial; d++)
                        strides[d] = kernel[d];

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)))
                    return mlir::failure();
                // mpool / apool<kernel>,<strides>,<pads> (mpool3d / apool3d: 3 of each)
                std::string token = std::string(name.substr(3, 3) == "Max" ? "mpool" : "apool") +
                                    (spatial == 3 ? "3d" : spatial == 1 ? "1d" : "");
                auto first = true;
                for (auto values : {kernel, strides, pads})
                    for (size_t d = 0; d < spatial; d++, first = false)
                        token += (first ? "" : ",") + std::to_string(values[d]);
                append(token);
                return mlir::success();
            }

            // npuConv2d(x, w, { strides, pads, dilations }?): x [N, C, H, W], w [O, C, kh, kw]; each option a number
            // (height and width) or [height, width], written in the call
            // (npuDepthwiseConv2d: the same in groups of one channel each, the filters [C x m, 1, kh, kw]; npuConv3d:
            // the same of x [N, C, D, H, W] by filters [O, C / groups, kd, kh, kw], each option a number or [d, h, w])
            // (npuConv1d: of x [N, C, L] by filters [O, C / groups, k], each option a number)
            if (name == "npuConv2d" || name == "npuDepthwiseConv2d" || name == "npuConv3d" || name == "npuConv1d")
            {
                auto depthwise = name == "npuDepthwiseConv2d";
                size_t spatial = name == "npuConv3d" ? 3 : name == "npuConv1d" ? 1 : 2;
                std::string written =
                    name + "'s options are written in the call: " +
                    (spatial == 3   ? "{ strides: s | [sd, sh, sw], pads: p | [pd, ph, pw], dilations: d | [dd, dh, dw]"
                     : spatial == 1 ? "{ strides: s, pads: p, dilations: d"
                                    : "{ strides: s | [sh, sw], pads: p | [ph, pw], dilations: d | [dh, dw]") +
                    (depthwise ? "" : ", groups: g") + " }, integers";
                if (callArguments.size() != 2 && callArguments.size() != 3)
                {
                    emitError(location) << TSLANG_CODE(20197) << "npuRun's arrow: " << name << "(x, w, options?) takes the input "
                                        << (spatial == 3   ? "[N, C, D, H, W]"
                                            : spatial == 1 ? "[N, C, L]"
                                                           : "[N, C, H, W]")
                                        << " and the filters "
                                        << (depthwise         ? "[C x m, 1, kh, kw]"
                                            : spatial == 3    ? "[O, C, kd, kh, kw]"
                                            : spatial == 1    ? "[O, C, k]"
                                                              : "[O, C, kh, kw]");
                    return mlir::failure();
                }

                int64_t strides[3] = {1, 1, 1}, pads[3] = {0, 0, 0}, dilations[3] = {1, 1, 1};
                int64_t groups = depthwise ? 0 : 1;
                if (callArguments.size() == 3)
                {
                    auto options = callArguments[2];
                    if (options != SyntaxKind::ObjectLiteralExpression)
                    {
                        emitError(location) << TSLANG_CODE(20198) << written;
                        return mlir::failure();
                    }

                    for (auto property : options.as<ObjectLiteralExpression>()->properties)
                    {
                        if (property != SyntaxKind::PropertyAssignment)
                        {
                            emitError(location) << TSLANG_CODE(20199) << written;
                            return mlir::failure();
                        }

                        auto option = MLIRHelper::getName(property.as<PropertyAssignment>()->name);
                        auto initializer = property.as<PropertyAssignment>()->initializer;
                        if (option == "groups" && !depthwise)
                        {
                            if (!integerOf(initializer, groups) || groups < 1)
                            {
                                emitError(location) << TSLANG_CODE(20200) << written << ": groups at least 1";
                                return mlir::failure();
                            }

                            continue;
                        }

                        int64_t *values = option == "strides"     ? strides
                                          : option == "pads"      ? pads
                                          : option == "dilations" ? dilations
                                                                  : nullptr;
                        if (!values)
                        {
                            emitError(location) << TSLANG_CODE(20201) << name << "'s options are strides, pads, dilations"
                                                << (depthwise ? "" : " and groups") << ", not '" << option << "'";
                            return mlir::failure();
                        }

                        // a number for every axis, or one each
                        auto ok = false;
                        if (initializer == SyntaxKind::ArrayLiteralExpression)
                        {
                            auto elements = initializer.as<ArrayLiteralExpression>()->elements;
                            ok = elements.size() == spatial;
                            for (size_t d = 0; ok && d < spatial; d++)
                                ok = integerOf(elements[d], values[d]);
                        }
                        else if (integerOf(initializer, values[0]))
                        {
                            for (size_t d = 1; d < spatial; d++)
                                values[d] = values[0];
                            ok = true;
                        }

                        for (size_t d = 0; ok && d < spatial; d++)
                            ok = values == pads ? values[d] >= 0 : values[d] >= 1;
                        if (!ok)
                        {
                            emitError(location) << TSLANG_CODE(20202) << written << ": strides and dilations at least 1, pads at least 0";
                            return mlir::failure();
                        }
                    }
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)) ||
                    mlir::failed(npuProgramOf(location, callArguments[1], parameters, program)))
                    return mlir::failure();
                // conv<strides>,<pads>,<dilations>[,<groups>] (conv3d: 3 of each)
                std::string token = spatial == 3 ? "conv3d" : spatial == 1 ? "conv1d" : "conv";
                for (auto values : {strides, pads, dilations})
                    for (size_t d = 0; d < spatial; d++)
                        token += (token.back() == 'v' || token.back() == 'd' ? "" : ",") + std::to_string(values[d]);
                append(token + (groups == 1 ? "" : "," + std::to_string(groups)));
                return mlir::success();
            }

            if (name == "npuMatMul")
            {
                if (callArguments.size() != 2 && callArguments.size() != 3)
                {
                    emitError(location) << TSLANG_CODE(20203) << "npuRun's arrow: npuMatMul(x, y, options?) takes the two matrices";
                    return mlir::failure();
                }

                auto transposeA = false;
                auto transposeB = false;
                if (callArguments.size() == 3)
                {
                    const char *notWritten = "npuMatMul's options are written in the call, with constant values: "
                                             "{ transposeA: true }, { transposeB: true }";
                    auto options = callArguments[2];
                    if (options != SyntaxKind::ObjectLiteralExpression)
                    {
                        emitError(location) << TSLANG_CODE(20204) << notWritten;
                        return mlir::failure();
                    }

                    for (auto property : options.as<ObjectLiteralExpression>()->properties)
                    {
                        auto initializer = property == SyntaxKind::PropertyAssignment
                                               ? property.as<PropertyAssignment>()->initializer
                                               : Expression();
                        if (!initializer ||
                            (initializer != SyntaxKind::TrueKeyword && initializer != SyntaxKind::FalseKeyword))
                        {
                            emitError(location) << TSLANG_CODE(20205) << notWritten;
                            return mlir::failure();
                        }

                        auto option = MLIRHelper::getName(property.as<PropertyAssignment>()->name);
                        auto value = initializer == SyntaxKind::TrueKeyword;
                        if (option == "transposeA")
                            transposeA = value;
                        else if (option == "transposeB")
                            transposeB = value;
                        else
                        {
                            emitError(location) << TSLANG_CODE(20144) << "npuMatMul's options are transposeA and transposeB, not '"
                                                << option << "'";
                            return mlir::failure();
                        }
                    }
                }

                if (mlir::failed(npuProgramOf(location, callArguments[0], parameters, program)) ||
                    mlir::failed(npuProgramOf(location, callArguments[1], parameters, program)))
                    return mlir::failure();
                append(std::string("mm") + (transposeA ? "1" : "0") + (transposeB ? "1" : "0"));
                return mlir::success();
            }

            return unsupported("'" + name + "'");
        }

        return unsupported("this expression");
    }

    // An array the NPU reads or writes: an f16[], a Float16Array (its elements a binary16's bits, f16 to the NPU), or an
    // NpuArray
    bool MLIRGenImpl::isNpuHalfArray(mlir::Type type)
    {
        if (!type)
            return false;
        type = mth.stripLiteralType(type);
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
            type = optionalType.getElementType();
        if (isa<mlir_ts::NpuArrayType>(type))
            return true;
        mlir::Type element;
        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
            element = arrayType.getElementType();
        else if (convertingTypedArrayInner(type))
            element = typedArrayElementType(type);
        auto floatType = dyn_cast_or_null<mlir::FloatType>(element);
        return floatType && floatType.getWidth() == 16;
    }

    // An index array of npuLaunch's gathers (x[idx[i]]) other than an f16[]: 1 an int[] (32-bit) or Int32Array, 2 a
    // number[] or Float64Array; 0 for neither
    int MLIRGenImpl::npuIndexArrayKind(mlir::Type type)
    {
        if (!type)
            return 0;
        type = mth.stripLiteralType(type);
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
            type = optionalType.getElementType();
        auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
        auto element = arrayType ? arrayType.getElementType() : typedArrayElementType(type);
        if (!element)
            return 0;
        if (auto integerType = dyn_cast<mlir::IntegerType>(element))
            return integerType.getWidth() == 32 && !integerType.isUnsigned() ? 1 : 0;
        if (isa<mlir_ts::NumberType>(element))
            return 2;
        auto floatType = dyn_cast<mlir::FloatType>(element);
        return floatType && floatType.getWidth() == 64 ? 2 : 0;
    }

    // The int[] or number[] the runtime is given for such an index array: a typed array's view, as npuHalfArray's
    ValueOrLogicalResult MLIRGenImpl::npuIndexArray(mlir::Location location, mlir::Value array,
                                                    const GenContext &genContext)
    {
        if (!typedArrayElementType(array.getType()))
            return array;
        auto elementType = npuIndexArrayKind(array.getType()) == 1 ? mlir::Type(builder.getIntegerType(32, true))
                                                                   : mlir::Type(getNumberType());
        return mlirGenTypedArrayView(location, array, genContext, elementType);
    }

    // The f16[] the runtime is given for such an array: an f16[] as it is, a Float16Array's view (its own elements,
    // a subarray's too: mlirGenTypedArrayView), an NpuArray's (its memory, which the runtime knows and does not copy),
    // for the call it is made for
    ValueOrLogicalResult MLIRGenImpl::npuHalfArray(mlir::Location location, mlir::Value array,
                                                   const GenContext &genContext)
    {
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(array.getType());
            optionalType && isa<mlir_ts::NpuArrayType>(optionalType.getElementType()))
        {
            auto unwrapped = cast(location, optionalType.getElementType(), array, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(unwrapped)
            array = V(unwrapped);
        }

        if (isa<mlir_ts::NpuArrayType>(array.getType()))
        {
            auto view = npuArrayFunction(location, "__tslang_npu_array_view", {array.getType()},
                                         mlir_ts::ArrayType::get(builder.getF16Type()));
            return V(builder.create<mlir_ts::CallOp>(location, view, mlir::ValueRange{array}).getResult(0));
        }

        if (convertingTypedArrayInner(array.getType()))
            return mlirGenTypedArrayView(location, array, genContext, builder.getF16Type());
        return array;
    }

    // npuRun(result, (x, w, ...) => expression, [x, d0, d1?, ...], [w, ...], ...) (docs/npu.md): the arrow is one
    // NPU graph (npuRun([r0, r1, ...], (x, ...) => [e0, e1, ...], ...): one of several results, one an expression), made from its body here (npuProgramOf) and from the inputs' shapes when it runs: a snippet checking
    // each input's sizes against its length, then `.npuRunBegin(program)`, `.npuRunInput(x, rank, d0, d1, d2, d3, d4)`
    // per input and `.npuRunEnd(result)`, the runtime's (NpuRuntime.c), which checks the result's length
    ValueOrLogicalResult MLIRGenImpl::mlirGenNpuRun(mlir::Location location, CallExpression callExpression,
                                                    const GenContext &genContext)
    {
        auto &arguments = callExpression->arguments;
        // gc or rc: the arrays are the program's, only read and written by the call (rc counts them as for any call)

        const char *usage = "npuRun(result, (x, ...) => expression, [x, d0, d1?, ...], ...) takes the array for the "
                            "result, an arrow, and for each of its parameters an array and its sizes";
        if (arguments.size() < 3 || (arguments[1] != SyntaxKind::ArrowFunction &&
                                     arguments[1] != SyntaxKind::FunctionExpression))
        {
            emitError(location) << TSLANG_CODE(20206) << usage;
            return mlir::failure();
        }

        auto arrow = arguments[1].as<FunctionLikeDeclarationBase>();
        auto inputCount = arguments.size() - 2;
        if (arrow->parameters.size() != inputCount)
        {
            emitError(location) << TSLANG_CODE(20207) << "npuRun's arrow takes " << arrow->parameters.size()
                                << (arrow->parameters.size() == 1 ? " parameter" : " parameters") << ", and is given "
                                << inputCount << (inputCount == 1 ? " input" : " inputs");
            return mlir::failure();
        }

        if (inputCount > 8)
        {
            emitError(location) << TSLANG_CODE(20208) << "npuRun takes 8 inputs at most";
            return mlir::failure();
        }

        std::map<std::string, int> parameters;
        for (size_t index = 0; index < inputCount; index++)
            parameters[MLIRHelper::getName(arrow->parameters[index]->name)] = (int)index;

        // the body: an expression, or a block of only `return expression;`
        Expression body;
        if (arrow->body == SyntaxKind::Block)
        {
            auto &statements = arrow->body.as<ts::Block>()->statements;
            if (statements.size() == 1 && statements[0] == SyntaxKind::ReturnStatement)
                body = statements[0].as<ReturnStatement>()->expression;
        }
        else
        {
            body = arrow->body.as<Expression>();
        }

        if (!body)
        {
            emitError(location) << TSLANG_CODE(20209) << "npuRun's arrow is one expression: `(x, ...) => expression` or "
                                "`{ return expression; }`";
            return mlir::failure();
        }

        // several results: a list of arrays, and the arrow a list of as many expressions
        SmallVector<Expression> results{arguments[0]};
        SmallVector<Expression> expressions{body};
        auto listed = arguments[0] == SyntaxKind::ArrayLiteralExpression;
        if (listed || body == SyntaxKind::ArrayLiteralExpression)
        {
            auto resultList = listed ? arguments[0].as<ArrayLiteralExpression>()->elements : NodeArray<Expression>();
            auto bodyList = body == SyntaxKind::ArrayLiteralExpression ? body.as<ArrayLiteralExpression>()->elements
                                                                        : NodeArray<Expression>();
            if (!listed || body != SyntaxKind::ArrayLiteralExpression || resultList.size() != bodyList.size() ||
                resultList.size() < 1 || resultList.size() > 8)
            {
                emitError(location) << TSLANG_CODE(20210) << "npuRun's results: a list of 1 to 8 arrays, [r0, r1, ...], and the arrow a list of "
                                    "as many expressions, (x, ...) => [e0, e1, ...]";
                return mlir::failure();
            }

            results.assign(resultList.begin(), resultList.end());
            expressions.assign(bodyList.begin(), bodyList.end());
        }

        std::string program;
        for (auto expression : expressions)
            if (mlir::failed(npuProgramOf(location, expression, parameters, program)))
                return mlir::failure();

        // the arrays: f16[], the results' and the inputs'
        SmallVector<Expression> arrays(results.begin(), results.end());
        SmallVector<SmallVector<Expression>> sizes;
        for (size_t index = 0; index < inputCount; index++)
        {
            auto input = arguments[index + 2];
            auto elements = input == SyntaxKind::ArrayLiteralExpression
                                ? input.as<ArrayLiteralExpression>()->elements
                                : NodeArray<Expression>();
            if (input != SyntaxKind::ArrayLiteralExpression || elements.size() < 2 || elements.size() > 6)
            {
                emitError(location) << TSLANG_CODE(20211) << "npuRun's input " << index + 1
                                    << " is written in the call as [array, its sizes (1 to 5)]";
                return mlir::failure();
            }

            arrays.push_back(elements[0]);
            sizes.emplace_back(elements.begin() + 1, elements.end());
        }

        for (size_t index = 0; index < arrays.size(); index++)
        {
            auto type = evaluate(arrays[index], genContext);
            if (!isNpuHalfArray(type))
            {
                auto diagnostic =
                    emitError(location) << TSLANG_CODE(20212) << "npuRun's arrays are f16[], Float16Array or NpuArray (the NPU computes in f16): ";
                if (index < results.size())
                {
                    if (results.size() == 1)
                        diagnostic << "the result is '";
                    else
                        diagnostic << "result " << index + 1 << " is '";
                }
                else
                    diagnostic << "input " << index - results.size() + 1 << " is '";
                if (type)
                    diagnostic << to_print(type);
                diagnostic << "'";
                return mlir::failure();
            }
        }

        // the snippet: holes the results, then per input its array and sizes
        SmallVector<Expression> holes;
        std::string text;
        for (size_t r = 0; r < results.size(); r++)
        {
            text += "const __r" + std::to_string(r) + " = __hole" + std::to_string(holes.size()) + ";\n";
            holes.push_back(results[r]);
        }
        std::string calls = "__npuRunBegin(\"" + program + "\");\n";
        for (size_t index = 0; index < inputCount; index++)
        {
            auto i = std::to_string(index);
            text += "const __x" + i + " = __hole" + std::to_string(holes.size()) + ";\n";
            holes.push_back(arrays[index + results.size()]);
            std::string product = "1.0";
            std::string dims;
            for (size_t d = 0; d < 5; d++)
            {
                if (d < sizes[index].size())
                {
                    auto name = "__d" + i + "_" + std::to_string(d);
                    text += "const " + name + ": int = __hole" + std::to_string(holes.size()) + ";\n";
                    holes.push_back(sizes[index][d]);
                    text += "if (" + name + " < 0) throw new RangeError(\"npuRun: input " + std::to_string(index + 1) +
                            "'s sizes are at least 0\");\n";
                    product += " * " + name;
                    dims += ", " + name;
                }
                else
                {
                    dims += ", 1";
                }
            }

            text += "if (__x" + i + ".length < " + product + ") throw new RangeError(\"npuRun: input " +
                    std::to_string(index + 1) + " has \" + __x" + i + ".length + \" elements, its sizes \" + (" +
                    product + "));\n";
            calls += "__npuRunInput(__x" + i + ", " + std::to_string(sizes[index].size()) + dims + ");\n";
        }

        for (size_t r = 1; r < results.size(); r++)
            calls += "__npuRunOutput(__r" + std::to_string(r) + ");\n";
        text += calls + "__npuRunEnd(__r0);\n";
        return mlirGenGpuSnippet(location, callExpression, npuGroupSafe(text), holes, {}, genContext);
    }

    // npuLaunch(kernel, n, ...arguments): an element-wise @kernel run on the NPU as one graph (docs/npu.md). Each
    // thread i computes from element i of the kernel's arrays and its numbers, and writes element i: so the kernel's
    // body, followed once, is the graph - its locals inlined, an `if` made a select of what each branch leaves, and
    // each array it writes a result. Anything else a kernel may do on a GPU (another element, a loop, a call, the
    // index as a value) is an error naming it.
    ValueOrLogicalResult MLIRGenImpl::mlirGenNpuLaunch(mlir::Location location, CallExpression callExpression,
                                                       const GenContext &genContext)
    {
        auto &arguments = callExpression->arguments;
        if (arguments.size() < 2 || arguments[0] != SyntaxKind::Identifier)
        {
            emitError(location) << TSLANG_CODE(20213) << "npuLaunch(kernel, n, ...arguments) takes a @kernel function, the number of elements, "
                                "and the kernel's arguments after its index";
            return mlir::failure();
        }

        auto kernelName = MLIRHelper::getName(arguments[0].as<Identifier>());
        auto found = gpuKernelFunctions.find(kernelName);
        if (found == gpuKernelFunctions.end() || !found->second->body || found->second->body != SyntaxKind::Block)
        {
            emitError(location) << TSLANG_CODE(20214) << "npuLaunch: '" << kernelName << "' is not a @kernel function";
            return mlir::failure();
        }

        FunctionDeclaration kernel = found->second;
        auto &kernelParameters = kernel->parameters;
        if (kernelParameters.size() < 2 || kernelParameters.size() != arguments.size() - 1)
        {
            emitError(location) << TSLANG_CODE(20215) << "npuLaunch: '" << kernelName << "' takes its index and "
                                << (kernelParameters.size() ? kernelParameters.size() - 1 : 0)
                                << " arguments; the call gives " << arguments.size() - 2;
            return mlir::failure();
        }

        std::string roundedNumber; // a parameter numberText refused: an f16 or a float
        auto failAt = [&](Node node, const std::string &what) {
            if (!roundedNumber.empty())
                emitError(loc(node)) << TSLANG_CODE(20216) << "npuLaunch: '" << kernelName << "' runs on the NPU element-wise, so an index is "
                                     << "made of int and number parameters: '" << roundedNumber << "' rounds it on the "
                                     << "CPU, declare it number";
            else
                emitError(loc(node)) << TSLANG_CODE(20217) << "npuLaunch: '" << kernelName << "' runs on the NPU element-wise, " << what;
            return mlir::failure();
        };
        // an int[] or number[] used other than as an index array: an array of the NPU's is f16
        std::function<mlir::LogicalResult(Node, const std::string &)> notIndexUse;

        // the kernel's parameters after its index: arrays (f16[] or Float16Array) and numbers
        auto indexName = MLIRHelper::getName(kernelParameters[0]->name);
        std::map<std::string, int> parameterOf;
        SmallVector<bool> isArray;
        SmallVector<int> indexKind; // an int[] or number[] (npuIndexArrayKind): an index array of gathers only
        SmallVector<std::string> typeText;
        for (size_t index = 1; index < kernelParameters.size(); index++)
        {
            auto name = MLIRHelper::getName(kernelParameters[index]->name);
            parameterOf[name] = (int)index - 1;
            auto type = evaluate(arguments[index + 1], genContext);
            indexKind.push_back(npuIndexArrayKind(type));
            typeText.push_back(type ? to_print(type) : std::string("?"));
            if (isNpuHalfArray(type))
            {
                isArray.push_back(true);
                continue;
            }

            if (indexKind.back())
            {
                isArray.push_back(false);
                continue;
            }

            if (type && (isa<mlir_ts::NumberType>(type) || type.isIntOrFloat() || isa<mlir_ts::LiteralType>(type)))
            {
                isArray.push_back(false);
                continue;
            }

            emitError(location) << TSLANG_CODE(20218) << "npuLaunch: '" << name << "' of '" << kernelName
                                << "' is an f16[], Float16Array or NpuArray (the NPU computes in f16), a number, or an int[] or "
                                   "number[] an index array, not '"
                                << (type ? to_print(type) : std::string("?")) << "'";
            return mlir::failure();
        }

        notIndexUse = [&](Node node, const std::string &name) {
            emitError(loc(node)) << TSLANG_CODE(20219) << "npuLaunch: '" << name << "' of '" << kernelName
                                 << "' is an f16[], Float16Array or NpuArray (the NPU computes in f16) or a number, not '"
                                 << typeText[parameterOf[name]] << "': an int[] or number[] is read only, as "
                                 << name << "[" << indexName << "] or at an index made of " << indexName
                                 << " and numbers (a value, or an index: y[" << name << "[" << indexName << "]])";
            return mlir::failure();
        };

        // what the body has made so far: each local's value and each array's element i, as the program's tokens (an
        // input is `p<parameter>` here, renumbered below to the inputs the program reads)
        struct Values
        {
            std::map<std::string, std::string> locals;
            std::map<std::string, std::string> arrays;
            SmallVector<std::string> written; // the arrays, in the order first written
        };
        Values values;
        Values *current = &values;

        // the program's inputs: an array's element i, a number, an array's element i + offset (a window the runtime
        // copies, __tslang_npu_run_window), the index compared with a bound (a 0/1 mask the runtime makes,
        // __tslang_npu_run_mask), an array's element scale * i + offset (__tslang_npu_run_stride) and its element
        // idx[i] (idx an array of the kernel, __tslang_npu_run_gather); `p<source>` in the tokens,
        // renumbered below to the inputs the program reads
        struct Source
        {
            int parameter; // -1 for a mask
            int kind;      // 0 an array, 1 a number, 2 a window, 3 a mask, 4 a stride, 5 a gather, 6 an index
                           // array's mask (its element compared with a bound: parameter the index array), 7 a value
                           // made of the index and numbers (text), 8 an array's element at such an index, 9 a
                           // number made of numbers (text)
            std::string text; // a window's, a stride's or a gather's offset, a mask's bound: the snippet's expression
            int op;           // a mask's comparison (NpuRuntime.c's __tslang_npu_run_mask)
            std::string scale = ""; // a stride's or a gather's scale
            int index = -1;         // a gather's index array
        };
        std::vector<Source> sources;
        std::map<std::string, int> sourceOf;
        auto sourceToken = [&](const Source &source) {
            auto key = std::to_string(source.kind) + ":" + std::to_string(source.parameter) + ":" + source.text + ":" +
                       std::to_string(source.op) + ":" + source.scale + ":" + std::to_string(source.index);
            auto [entry, added] = sourceOf.try_emplace(key, (int)sources.size());
            if (added)
                sources.push_back(source);
            return "p" + std::to_string(entry->second);
        };
        auto plainToken = [&](int parameter) { return sourceToken({parameter, isArray[parameter] ? 0 : 1, "", 0}); };

        // an unrolled loop's variables (`for (let k = 0; k < 4; k++)`): their values in the pass being made, numbers
        // where they are read (a constant, an offset, a bound)
        std::map<std::string, double> loopValues;
        // the locals made of an index array's idx[i] alone (`const j = idx[i]`): read as x[j], a gather by idx
        // (an element's index as scale * v + offset: affineOf below)
        struct Affine
        {
            int at = -1;
            std::string scale = "(1)";
            std::string offset = "(0)";
            bool whole = true; // an int[]'s element, its steps all whole
        };
        std::map<std::string, Affine> indexLocals;
        auto constantText = [](double value) {
            char text[40];
            snprintf(text, sizeof(text), "%.17g", value);
            return std::string(text);
        };

        // an offset or a bound: numbers and the kernel's number parameters, + - * and parentheses, as the snippet's
        // text (a parameter `__v<parameter>`, its argument's value)
        std::set<int> numbersUsed;
        auto stripped = [](Expression expression) {
            while (expression == SyntaxKind::ParenthesizedExpression)
                expression = expression.as<ParenthesizedExpression>()->expression;
            return expression;
        };
        // a helper's body inlined (inlineCall below): it sees its own parameters and locals, not the kernel's
        auto inHelper = 0;
        auto isIndex = [&](Expression expression) {
            expression = stripped(expression);
            return !inHelper && expression == SyntaxKind::Identifier &&
                   MLIRHelper::getName(expression.as<Identifier>()) == indexName;
        };
        std::function<bool(Expression, std::string &)> numberText = [&](Expression expression,
                                                                          std::string &text) -> bool {
            expression = stripped(expression);
            switch ((SyntaxKind)expression)
            {
            case SyntaxKind::NumericLiteral:
                text = "(" + convertWideToUTF8(expression.as<NumericLiteral>()->text) + ")";
                return true;
            case SyntaxKind::Identifier: {
                auto loop = loopValues.find(MLIRHelper::getName(expression.as<Identifier>()));
                if (loop != loopValues.end())
                {
                    text = "(" + constantText(loop->second) + ")";
                    return true;
                }

                auto parameter = parameterOf.find(MLIRHelper::getName(expression.as<Identifier>()));
                if (inHelper || parameter == parameterOf.end() || isArray[parameter->second] ||
                    indexKind[parameter->second])
                    return false;
                // the CPU's `i * s` is an f16 (or a float) if s is one, and rounds; the runtime's is exact
                auto typeNode = kernelParameters[parameter->second + 1]->type;
                auto floatType = typeNode ? dyn_cast_or_null<mlir::FloatType>(getType(typeNode, genContext))
                                          : mlir::FloatType();
                if (floatType && floatType.getWidth() < 64)
                {
                    roundedNumber = parameter->first;
                    return false;
                }
                numbersUsed.insert(parameter->second);
                text = "__v" + std::to_string(parameter->second);
                return true;
            }
            case SyntaxKind::PrefixUnaryExpression: {
                auto unary = expression.as<PrefixUnaryExpression>();
                std::string operand;
                if ((SyntaxKind)unary->_operator != SyntaxKind::MinusToken || !numberText(unary->operand, operand))
                    return false;
                text = "(-" + operand + ")";
                return true;
            }
            case SyntaxKind::BinaryExpression: {
                auto binary = expression.as<BinaryExpression>();
                const char *op = (SyntaxKind)binary->operatorToken == SyntaxKind::PlusToken       ? " + "
                                 : (SyntaxKind)binary->operatorToken == SyntaxKind::MinusToken    ? " - "
                                 : (SyntaxKind)binary->operatorToken == SyntaxKind::AsteriskToken ? " * "
                                                                                                   : nullptr;
                std::string left, right;
                if (!op || !numberText(binary->left, left) || !numberText(binary->right, right))
                    return false;
                text = "(" + left + op + right + ")";
                return true;
            }
            default:
                return false;
            }
        };
        std::set<std::string> windowed; // the arrays read at another element than i, and the index arrays

        // a number that is whole whatever the program is given: whole literals, loops' variables, int parameters
        std::function<bool(Expression)> wholeNumber = [&](Expression expression) -> bool {
            expression = stripped(expression);
            if (expression == SyntaxKind::NumericLiteral)
            {
                auto text = convertWideToUTF8(expression.as<NumericLiteral>()->text);
                return !text.empty() && llvm::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
            }
            if (expression == SyntaxKind::Identifier)
            {
                auto name = MLIRHelper::getName(expression.as<Identifier>());
                if (loopValues.count(name))
                    return true;
                auto parameter = parameterOf.find(name);
                auto typeNode = parameter != parameterOf.end() ? kernelParameters[parameter->second + 1]->type
                                                               : decltype(kernelParameters[0]->type)();
                return typeNode && isa_and_nonnull<mlir::IntegerType>(getType(typeNode, genContext));
            }
            if (expression == SyntaxKind::PrefixUnaryExpression)
                return wholeNumber(expression.as<PrefixUnaryExpression>()->operand.as<Expression>());
            if (expression == SyntaxKind::BinaryExpression)
                return wholeNumber(expression.as<BinaryExpression>()->left) &&
                       wholeNumber(expression.as<BinaryExpression>()->right);
            return false;
        };

        // an element's index as scale * v + offset, v the kernel's index, or idx[i] (an array of the kernel read at
        // its index): `at` -1 for the index, else idx's parameter; scale and offset as numberText makes them. An
        // f16[]'s idx[i] is not scaled or offset: that rounds as an f16 or not by the operands' types on the CPU,
        // which the runtime's copy would not follow. An int[]'s or number[]'s is: `idx[i] * a + b` as the CPU
        // computes it, and more steps than those ((idx[i] + 1) * 4) folded into one scale and offset only where
        // each is whole, as a fraction could round otherwise
        std::function<bool(Expression, Affine &)> affineOf = [&](Expression expression, Affine &affine) -> bool {
            expression = stripped(expression);
            if (isIndex(expression))
            {
                affine = Affine{};
                return true;
            }

            if (expression == SyntaxKind::ElementAccessExpression)
            {
                auto access = expression.as<ElementAccessExpression>();
                if (access->expression != SyntaxKind::Identifier || !isIndex(access->argumentExpression))
                    return false;
                auto parameter = parameterOf.find(MLIRHelper::getName(access->expression.as<Identifier>()));
                if (parameter == parameterOf.end() || !(isArray[parameter->second] || indexKind[parameter->second]))
                    return false;
                affine = Affine{};
                affine.at = parameter->second;
                return true;
            }

            // a local made of idx[i] alone (`const j = idx[i]`)
            if (expression == SyntaxKind::Identifier)
            {
                auto local = indexLocals.find(MLIRHelper::getName(expression.as<Identifier>()));
                if (local == indexLocals.end())
                    return false;
                affine = local->second;
                return true;
            }

            if (expression != SyntaxKind::BinaryExpression)
                return false;
            auto binary = expression.as<BinaryExpression>();
            auto op = (SyntaxKind)binary->operatorToken;
            Affine inner;
            std::string k;
            // the step `k` of an index array's element: one the runtime computes as the CPU does
            auto stepOf = [&](Expression step) {
                if (inner.at < 0)
                    return true;
                if (!indexKind[inner.at])
                    return false;
                auto first = inner.offset == "(0)" && (op != SyntaxKind::AsteriskToken || inner.scale == "(1)");
                inner.whole = inner.whole && indexKind[inner.at] == 1 && wholeNumber(step);
                return first || inner.whole;
            };
            auto leftAffine = [&]() {
                return affineOf(binary->left, inner) && stepOf(binary->right) && numberText(binary->right, k);
            };
            auto rightAffine = [&]() {
                return affineOf(binary->right, inner) && stepOf(binary->left) && numberText(binary->left, k);
            };
            if (op == SyntaxKind::AsteriskToken && (leftAffine() || rightAffine()))
            {
                affine = {inner.at, "(" + inner.scale + " * " + k + ")",
                          inner.offset == "(0)" ? inner.offset : "(" + inner.offset + " * " + k + ")", inner.whole};
                return true;
            }

            if (op == SyntaxKind::PlusToken && (leftAffine() || rightAffine()))
            {
                affine = {inner.at, inner.scale, "(" + inner.offset + " + " + k + ")", inner.whole};
                return true;
            }

            if (op == SyntaxKind::MinusToken && leftAffine())
            {
                affine = {inner.at, inner.scale, "(" + inner.offset + " - " + k + ")", inner.whole};
                return true;
            }

            if (op == SyntaxKind::MinusToken && rightAffine())
            {
                affine = {inner.at, "(-" + inner.scale + ")", "(" + k + " - " + inner.offset + ")",
                          inner.whole};
                return true;
            }

            return false;
        };

        // A value made of the kernel's index and numbers only (`i / n`, `i % w == 0`, `Math.floor(i / w)`), as text the
        // snippet computes for each element on the CPU, in the types the kernel itself has: exact where the graph's
        // f16 would not be (an index past 2048, i * i past 65504), and rounded once, where it meets the graph
        struct Choice;
        struct IndexValue
        {
            std::string text;
            bool isBoolean = false;
            bool ofIndex = false; // not of numbers alone
            std::optional<double> constant; // of whole numbers known when compiling
            std::shared_ptr<Choice> choice; // an int's of two, chosen by an array's value: its text only tells it
                                            // from others
            std::string graph; // an int's the graph makes (its tokens), exact: all its steps are within an f16's
                               // whole numbers. Its text only tells it from others
            std::optional<std::pair<double, double>> range; // the least and the most an int may be, where known
            int choices = 0;                                // how many values a choice is of, all told
            bool onCpu() const
            {
                return !choice && graph.empty();
            }
        };
        // an int an `if` on an array's value changed is one of two, each made exactly on the CPU, and the graph chooses
        // (`condition`, its tokens): arithmetic on it is done on both, so none is done in steps of f16s
        struct Choice
        {
            std::string condition;
            IndexValue whenTrue, whenFalse;
        };
        const size_t longestText = 8000;
        auto rangeOf = [&](const IndexValue &value) {
            return value.constant ? std::optional<std::pair<double, double>>({*value.constant, *value.constant})
                                  : value.range;
        };
        // what `left op right` of two ints may be, where each is known to be within some numbers
        auto rangeMade = [&](SyntaxKind op, const IndexValue &left, const IndexValue &right) {
            std::optional<std::pair<double, double>> range, leftRange = rangeOf(left), rightRange = rangeOf(right);
            if (!leftRange || !rightRange)
                return range;
            auto [a, b] = *leftRange;
            auto [c, d] = *rightRange;
            if (op == SyntaxKind::PlusToken)
                range = {a + c, b + d};
            else if (op == SyntaxKind::MinusToken)
                range = {a - d, b - c};
            else if (op == SyntaxKind::AsteriskToken)
                range = {(std::min)({a * c, a * d, b * c, b * d}), (std::max)({a * c, a * d, b * c, b * d})};
            // (past an int it wraps on the CPU)
            if (range && (range->first < -2147483648.0 || range->second > 2147483647.0))
                range.reset();
            return range;
        };
        // the locals made so (`const row = Math.floor(i / w)`), until assigned again; each has its value in locals too
        std::map<std::string, IndexValue> valueLocals;
        // the locals that are an int on the CPU (declared so, or `let p = 0`): a value stored in one loses its
        // fraction there, which the graph does not follow, so one is given whole numbers only (isWhole)
        std::set<std::string> intLocals;
        std::map<std::string, std::string> localTypes; // a local's type in the snippet, of those not an int
        std::set<std::string> indexInts; // those of them ever given a value made of the index
        std::function<bool(Expression)> isWhole;
        // a type's name in the snippet, for a number's; empty for others
        auto numberTypeText = [&](Node typeNode) -> std::string {
            auto type = typeNode ? getType(typeNode, genContext) : mlir::Type();
            if (!type)
                return "";
            if (isa<mlir_ts::NumberType>(type))
                return "number";
            if (auto integerType = dyn_cast<mlir::IntegerType>(type))
                return integerType.getWidth() == 32 && !integerType.isUnsigned() ? "int" : "";
            if (auto floatType = dyn_cast<mlir::FloatType>(type))
                return floatType.getWidth() == 64   ? "number"
                       : floatType.getWidth() == 32 ? "f32"
                       : floatType.getWidth() == 16 ? "f16"
                                                    : "";
            return "";
        };
        // the int[] or number[] whose element i an expression is (idx[i], or a local made of it alone), -1 for none
        auto indexArrayOf = [&](Expression side) -> int {
            side = stripped(side);
            if (side == SyntaxKind::Identifier)
            {
                auto local = indexLocals.find(MLIRHelper::getName(side.as<Identifier>()));
                return local != indexLocals.end() && indexKind[local->second.at] && local->second.scale == "(1)" &&
                               local->second.offset == "(0)"
                           ? local->second.at
                           : -1;
            }
            if (side != SyntaxKind::ElementAccessExpression)
                return -1;
            auto access = side.as<ElementAccessExpression>();
            if (access->expression != SyntaxKind::Identifier || !isIndex(access->argumentExpression))
                return -1;
            auto parameter = parameterOf.find(MLIRHelper::getName(access->expression.as<Identifier>()));
            return parameter != parameterOf.end() && indexKind[parameter->second] ? parameter->second : -1;
        };
        // the int[] or number[] an expression reads an element of, at any index (idx[i + 1]), -1 for none
        auto indexArrayRead = [&](Expression side) -> int {
            side = stripped(side);
            if (inHelper || side != SyntaxKind::ElementAccessExpression)
                return -1;
            auto access = side.as<ElementAccessExpression>();
            if (access->expression != SyntaxKind::Identifier)
                return -1;
            auto parameter = parameterOf.find(MLIRHelper::getName(access->expression.as<Identifier>()));
            return parameter != parameterOf.end() && indexKind[parameter->second] ? parameter->second : -1;
        };
        auto indexIsInt = numberTypeText(kernelParameters[0]->type) == "int";
        std::function<bool(Expression, IndexValue &)> valueText = [&](Expression expression,
                                                                      IndexValue &value) -> bool {
            expression = stripped(expression);
            value = IndexValue{};
            switch ((SyntaxKind)expression)
            {
            case SyntaxKind::NumericLiteral:
                value.text = "(" + convertWideToUTF8(expression.as<NumericLiteral>()->text) + ")";
                if (isWhole(expression))
                    value.constant = std::stod(convertWideToUTF8(expression.as<NumericLiteral>()->text));
                return true;
            case SyntaxKind::Identifier: {
                auto name = MLIRHelper::getName(expression.as<Identifier>());
                auto loop = loopValues.find(name);
                if (loop != loopValues.end())
                {
                    value.constant = loop->second;
                    value.text = "(" + constantText(loop->second) + ")";
                    return true;
                }

                if (current->locals.count(name))
                {
                    auto local = valueLocals.find(name);
                    if (local == valueLocals.end() || !local->second.onCpu())
                        return false;
                    value = local->second;
                    return true;
                }

                if (isIndex(expression))
                {
                    value.text = "__k";
                    value.ofIndex = true;
                    return indexIsInt;
                }

                auto parameter = parameterOf.find(name);
                if (inHelper || parameter == parameterOf.end() || isArray[parameter->second] ||
                    indexKind[parameter->second] ||
                    numberTypeText(kernelParameters[parameter->second + 1]->type).empty())
                    return false;
                value.text = "__p" + std::to_string(parameter->second);
                return true;
            }
            case SyntaxKind::ElementAccessExpression: {
                // an int[]'s or number[]'s element i (`__a<parameter>`, the array in the snippet)
                auto array = indexArrayRead(expression);
                if (array < 0)
                    return false;
                auto name = "__a" + std::to_string(array);
                value.ofIndex = true;
                if (indexArrayOf(expression) >= 0)
                {
                    value.text = name + "[__k]";
                    return true;
                }

                // idx[i + 1], col[start[i] + k]: read for every element, one the kernel guards too, so 0 outside
                // the array
                IndexValue at;
                if (!valueText(expression.as<ElementAccessExpression>()->argumentExpression, at) || at.isBoolean)
                    return false;
                auto type = std::string(indexKind[array] == 1 ? "<int>" : "<number>");
                value.text = "(" + at.text + " > -1 && " + at.text + " < " + name + ".length ? (" + type + name + "[" +
                             at.text + "]) : (" + type + "0))";
                return value.text.size() < 4000;
            }
            case SyntaxKind::PrefixUnaryExpression: {
                auto unary = expression.as<PrefixUnaryExpression>();
                IndexValue operand;
                auto op = (SyntaxKind)unary->_operator;
                auto isNot = op == SyntaxKind::ExclamationToken;
                if ((op != SyntaxKind::MinusToken && !isNot) || !valueText(unary->operand, operand) ||
                    operand.isBoolean != isNot)
                    return false;
                value = {std::string(isNot ? "(!" : "(-") + operand.text + ")", isNot, operand.ofIndex};
                if (!isNot && operand.constant)
                    value.constant = -*operand.constant;
                return true;
            }
            case SyntaxKind::BinaryExpression: {
                auto binary = expression.as<BinaryExpression>();
                const char *op = nullptr;
                auto takesBooleans = false, givesBoolean = false;
                switch ((SyntaxKind)binary->operatorToken)
                {
                case SyntaxKind::PlusToken:
                    op = " + ";
                    break;
                case SyntaxKind::MinusToken:
                    op = " - ";
                    break;
                case SyntaxKind::AsteriskToken:
                    op = " * ";
                    break;
                case SyntaxKind::SlashToken:
                    op = " / ";
                    break;
                case SyntaxKind::PercentToken:
                    op = " % ";
                    break;
                case SyntaxKind::AmpersandAmpersandToken:
                    op = " && ";
                    takesBooleans = givesBoolean = true;
                    break;
                case SyntaxKind::BarBarToken:
                    op = " || ";
                    takesBooleans = givesBoolean = true;
                    break;
                case SyntaxKind::GreaterThanToken:
                    op = " > ";
                    givesBoolean = true;
                    break;
                case SyntaxKind::GreaterThanEqualsToken:
                    op = " >= ";
                    givesBoolean = true;
                    break;
                case SyntaxKind::LessThanToken:
                    op = " < ";
                    givesBoolean = true;
                    break;
                case SyntaxKind::LessThanEqualsToken:
                    op = " <= ";
                    givesBoolean = true;
                    break;
                case SyntaxKind::EqualsEqualsToken:
                case SyntaxKind::EqualsEqualsEqualsToken:
                    op = " == ";
                    givesBoolean = true;
                    break;
                case SyntaxKind::ExclamationEqualsToken:
                case SyntaxKind::ExclamationEqualsEqualsToken:
                    op = " != ";
                    givesBoolean = true;
                    break;
                default:
                    return false;
                }

                IndexValue left, right;
                if (!valueText(binary->left, left) || !valueText(binary->right, right) ||
                    left.isBoolean != takesBooleans || right.isBoolean != takesBooleans)
                    return false;
                value = {"(" + left.text + op + right.text + ")", givesBoolean, left.ofIndex || right.ofIndex};
                value.range = rangeMade((SyntaxKind)binary->operatorToken, left, right);
                if (left.constant && right.constant)
                {
                    auto token = (SyntaxKind)binary->operatorToken;
                    if (token == SyntaxKind::PlusToken)
                        value.constant = *left.constant + *right.constant;
                    else if (token == SyntaxKind::MinusToken)
                        value.constant = *left.constant - *right.constant;
                    else if (token == SyntaxKind::AsteriskToken)
                        value.constant = *left.constant * *right.constant;
                    // (past an int it wraps on the CPU: the snippet's text only)
                    if (value.constant && std::fabs(*value.constant) > 2147483647.0)
                        value.constant.reset();
                }
                // computed for every element, one the kernel guards too (`w != 0 ? i % w : 0`): an int's % by 0 traps
                if (binary->operatorToken == SyntaxKind::PercentToken && isWhole(binary->left) &&
                    isWhole(binary->right) && stripped(binary->right) != SyntaxKind::NumericLiteral)
                    value.text = "(" + right.text + " != 0 ? " + value.text + " : 0)";
                return true;
            }
            case SyntaxKind::CallExpression: {
                auto call = expression.as<CallExpression>();
                if (call->expression != SyntaxKind::PropertyAccessExpression)
                    return false;
                auto access = call->expression.as<PropertyAccessExpression>();
                if (access->expression != SyntaxKind::Identifier ||
                    MLIRHelper::getName(access->expression.as<Identifier>()) != "Math")
                    return false;
                static const std::set<std::string> functions{"abs", "floor", "ceil", "round", "trunc", "sqrt", "exp",
                                                             "log", "sin",   "cos",  "tanh",  "pow",   "max",  "min"};
                auto name = MLIRHelper::getName(access->name);
                if (!functions.count(name) || call->arguments.size() == 0)
                    return false;
                value.text = "Math." + name + "(";
                for (size_t index = 0; index < call->arguments.size(); index++)
                {
                    IndexValue argument;
                    if (!valueText(call->arguments[index], argument) || argument.isBoolean)
                        return false;
                    value.text += (index ? ", " : "") + argument.text;
                    value.ofIndex = value.ofIndex || argument.ofIndex;
                }
                value.text += ")";
                return true;
            }
            default:
                return false;
            }
        };
        // whether an int (isWhole) is made of the index
        std::function<bool(Expression)> mentionsIndex = [&](Expression expression) -> bool {
            expression = stripped(expression);
            if (expression == SyntaxKind::Identifier)
            {
                auto name = MLIRHelper::getName(expression.as<Identifier>());
                if (current->locals.count(name))
                    return indexInts.count(name) || (valueLocals.count(name) && valueLocals[name].ofIndex);
                return isIndex(expression);
            }
            if (expression == SyntaxKind::ElementAccessExpression)
                return indexArrayRead(expression) >= 0;
            if (expression == SyntaxKind::PrefixUnaryExpression)
                return mentionsIndex(expression.as<PrefixUnaryExpression>()->operand.as<Expression>());
            if (expression == SyntaxKind::BinaryExpression)
                return mentionsIndex(expression.as<BinaryExpression>()->left) ||
                       mentionsIndex(expression.as<BinaryExpression>()->right);
            if (expression == SyntaxKind::ConditionalExpression)
                return mentionsIndex(expression.as<ConditionalExpression>()->whenTrue) ||
                       mentionsIndex(expression.as<ConditionalExpression>()->whenFalse);
            return false;
        };
        // an int made of the index the graph would finish (`i * p`, p an int assigned in an if): the CPU rounds its
        // result to f16 once, the graph the index first
        auto roundsIndexEarly = [&](BinaryExpression binary) {
            IndexValue left, right;
            auto leftIs = valueText(binary->left, left), rightIs = valueText(binary->right, right);
            auto leftInt = !leftIs && isWhole(binary->left), rightInt = !rightIs && isWhole(binary->right);
            return (leftInt || rightInt) && (leftIs || leftInt) && (rightIs || rightInt) &&
                   (mentionsIndex(binary->left) || mentionsIndex(binary->right) || left.ofIndex || right.ofIndex);
        };
        auto valueToken = [&](const IndexValue &value) {
            return sourceToken({-1, 7, value.isBoolean ? "(" + value.text + " ? 1 : 0)" : value.text, 0});
        };

        // a value used more than once is made once: `L<k>` stands for shared[k]'s tokens until the program is put
        // together, where its first use is the tokens and `s<k>` and the others `g<k>` (NpuRuntime.c)
        std::vector<std::string> shared;
        std::map<std::string, size_t> sharedAs;
        auto share = [&](const std::string &tokens) -> std::string {
            if (tokens.find(' ') == std::string::npos)
                return tokens;
            // (the same tokens once: a condition asked in each pass of a loop is one)
            auto [entry, added] = sharedAs.try_emplace(tokens, shared.size());
            if (added)
                shared.push_back(tokens);
            return "L" + std::to_string(entry->second);
        };

        std::function<std::string(const IndexValue &)> intToken = [&](const IndexValue &value) -> std::string {
            if (value.choice)
                return share(value.choice->condition + " " + intToken(value.choice->whenTrue) + " " +
                             intToken(value.choice->whenFalse) + " sel");
            return !value.graph.empty() ? value.graph
                   : value.constant     ? "c" + constantText(*value.constant)
                   : value.ofIndex      ? valueToken(value)
                                        : sourceToken({-1, 9, value.text, 0});
        };
        // an f16 has every whole number to 2048: what the graph makes within them is exact
        auto isSmall = [](const std::optional<std::pair<double, double>> &range) {
            return range && range->first >= -2048 && range->second <= 2048;
        };
        auto inGraph = [&](const std::string &tokens, const std::optional<std::pair<double, double>> &range,
                           bool ofIndex) {
            IndexValue value;
            value.graph = share(tokens);
            value.text = "#" + value.graph;
            value.range = range;
            value.ofIndex = ofIndex;
            return value;
        };
        // one of two ints by `condition` (tokens, or the text of one the CPU knows): nothing where it is too long
        std::function<std::optional<IndexValue>(const std::string &, const std::string &, bool, const IndexValue &,
                                                const IndexValue &)>
            chosen = [&](const std::string &condition, const std::string &conditionText, bool conditionOfIndex,
                         const IndexValue &whenTrue, const IndexValue &whenFalse) -> std::optional<IndexValue> {
            // (one chosen by the same condition already, `if (x[i] > 1) p += 7` in a loop: the one it chose)
            if (whenTrue.choice && whenTrue.choice->condition == condition)
                return chosen(condition, conditionText, conditionOfIndex, IndexValue(whenTrue.choice->whenTrue),
                              whenFalse);
            if (whenFalse.choice && whenFalse.choice->condition == condition)
                return chosen(condition, conditionText, conditionOfIndex, whenTrue,
                              IndexValue(whenFalse.choice->whenFalse));
            if (whenTrue.text == whenFalse.text)
                return whenTrue;
            // what the CPU knows is asked in each of a choice's two, so that they stay two (the passes of a loop)
            if (!conditionText.empty() && (whenTrue.choice || whenFalse.choice) && whenTrue.graph.empty() &&
                whenFalse.graph.empty())
            {
                auto choice = whenTrue.choice ? whenTrue.choice : whenFalse.choice;
                auto side = [&](const IndexValue &value, bool first) -> IndexValue {
                    return value.choice && value.choice->condition == choice->condition
                               ? (first ? value.choice->whenTrue : value.choice->whenFalse)
                               : value;
                };
                auto first = chosen(condition, conditionText, conditionOfIndex, side(whenTrue, true),
                                    side(whenFalse, true));
                auto second = chosen(condition, conditionText, conditionOfIndex, side(whenTrue, false),
                                     side(whenFalse, false));
                if (first && second)
                    return chosen(choice->condition, "", false, *first, *second);
            }
            IndexValue value;
            value.ofIndex = whenTrue.ofIndex || whenFalse.ofIndex || (!conditionText.empty() && conditionOfIndex);
            auto rangeTrue = rangeOf(whenTrue), rangeFalse = rangeOf(whenFalse);
            if (rangeTrue && rangeFalse)
                value.range = {(std::min)(rangeTrue->first, rangeFalse->first),
                               (std::max)(rangeTrue->second, rangeFalse->second)};
            if (!conditionText.empty() && whenTrue.onCpu() && whenFalse.onCpu())
            {
                value.text = "(" + conditionText + " ? " + whenTrue.text + " : " + whenFalse.text + ")";
                if (value.text.size() < longestText)
                    return value;
            }
            // (a count an `if` in a loop makes, `if (x[i + k] > 0) hits += 1`, is of twice as many with each pass)
            value.choices = (std::max)(whenTrue.choices, 1) + (std::max)(whenFalse.choices, 1);
            value.text = "?" + condition + "?" + whenTrue.text + ":" + whenFalse.text;
            if (value.choices > 8 || value.text.size() >= longestText * 2)
                return isSmall(value.range)
                           ? std::optional<IndexValue>(inGraph(condition + " " + intToken(whenTrue) + " " +
                                                                   intToken(whenFalse) + " sel",
                                                               value.range, value.ofIndex))
                           : std::nullopt;
            value.choice = std::make_shared<Choice>(Choice{condition, whenTrue, whenFalse});
            return value;
        };
        // `left op right` of ints (add, sub, mul, mod), on each of a choice's two
        std::function<std::optional<IndexValue>(SyntaxKind, const IndexValue &, const IndexValue &)> combined =
            [&](SyntaxKind op, const IndexValue &left, const IndexValue &right) -> std::optional<IndexValue> {
            auto range = rangeMade(op, left, right);
            // by the graph, of two it has exactly
            auto byGraph = [&]() -> std::optional<IndexValue> {
                if (op == SyntaxKind::PercentToken || !isSmall(rangeOf(left)) || !isSmall(rangeOf(right)) ||
                    !isSmall(range))
                    return std::nullopt;
                return inGraph(intToken(left) + " " + intToken(right) +
                                   (op == SyntaxKind::PlusToken    ? " add"
                                    : op == SyntaxKind::MinusToken ? " sub"
                                                                   : " mul"),
                               range, left.ofIndex || right.ofIndex);
            };
            if (!left.graph.empty() || !right.graph.empty())
                return byGraph();
            if (left.choice || right.choice)
            {
                auto &choice = left.choice ? *left.choice : *right.choice;
                // (the other's, where it is chosen by the same condition)
                auto side = [&](const IndexValue &value, bool whenTrue) -> const IndexValue & {
                    return value.choice && value.choice->condition == choice.condition
                               ? (whenTrue ? value.choice->whenTrue : value.choice->whenFalse)
                               : value;
                };
                auto whenTrue = combined(op, side(left, true), side(right, true));
                auto whenFalse = combined(op, side(left, false), side(right, false));
                auto both = whenTrue && whenFalse ? chosen(choice.condition, "", false, *whenTrue, *whenFalse)
                                                  : std::nullopt;
                return both ? both : byGraph();
            }

            IndexValue value;
            value.ofIndex = left.ofIndex || right.ofIndex;
            auto text = op == SyntaxKind::PlusToken       ? " + "
                        : op == SyntaxKind::MinusToken    ? " - "
                        : op == SyntaxKind::AsteriskToken ? " * "
                                                          : " % ";
            value.text = "(" + left.text + text + right.text + ")";
            if (op == SyntaxKind::PercentToken)
                value.text = "(" + right.text + " != 0 ? " + value.text + " : 0)";
            else if (left.constant && right.constant)
            {
                auto number = op == SyntaxKind::PlusToken    ? *left.constant + *right.constant
                              : op == SyntaxKind::MinusToken ? *left.constant - *right.constant
                                                             : *left.constant * *right.constant;
                if (std::fabs(number) <= 2147483647.0)
                {
                    value.constant = number;
                    value.text = "(" + constantText(number) + ")";
                }
            }
            value.range = range;
            return value.text.size() < longestText ? std::optional<IndexValue>(value) : byGraph();
        };
        // an int (isWhole) as the CPU's value or a choice of them; nothing where it is neither
        std::function<std::optional<IndexValue>(Expression)> intValueOf =
            [&](Expression expression) -> std::optional<IndexValue> {
            expression = stripped(expression);
            IndexValue value;
            if (valueText(expression, value) && (value.isBoolean || value.text.size() < longestText))
                return value.isBoolean ? std::nullopt : std::optional<IndexValue>(value);
            if (expression == SyntaxKind::Identifier)
            {
                auto local = valueLocals.find(MLIRHelper::getName(expression.as<Identifier>()));
                return local != valueLocals.end() && !local->second.onCpu() &&
                               current->locals.count(local->first)
                           ? std::optional<IndexValue>(local->second)
                           : std::nullopt;
            }
            if (expression == SyntaxKind::PrefixUnaryExpression)
            {
                auto unary = expression.as<PrefixUnaryExpression>();
                auto operand = intValueOf(unary->operand.as<Expression>());
                IndexValue zero{"(0)"};
                zero.constant = 0;
                return !operand || unary->_operator != SyntaxKind::MinusToken
                           ? operand
                           : combined(SyntaxKind::MinusToken, zero, *operand);
            }
            if (expression == SyntaxKind::ConditionalExpression)
            {
                auto conditional = expression.as<ConditionalExpression>();
                auto whenTrue = intValueOf(conditional->whenTrue);
                auto whenFalse = intValueOf(conditional->whenFalse);
                if (!whenTrue || !whenFalse)
                    return std::nullopt;
                IndexValue condition;
                auto isText = valueText(conditional->condition, condition) && condition.isBoolean;
                std::string tokens;
                if (mlir::failed(npuProgramOf(loc(expression), conditional->condition, {}, tokens)))
                    return std::nullopt;
                return chosen(share(tokens), isText ? condition.text : "", condition.ofIndex, *whenTrue, *whenFalse);
            }
            if (expression == SyntaxKind::BinaryExpression)
            {
                auto binary = expression.as<BinaryExpression>();
                auto op = (SyntaxKind)binary->operatorToken;
                if (op != SyntaxKind::PlusToken && op != SyntaxKind::MinusToken && op != SyntaxKind::AsteriskToken &&
                    op != SyntaxKind::PercentToken)
                    return std::nullopt;
                auto left = intValueOf(binary->left);
                auto right = left ? intValueOf(binary->right) : std::nullopt;
                return right ? combined(op, *left, *right) : std::nullopt;
            }
            return std::nullopt;
        };
        const std::string longInt = "so an int is made on the CPU, in a text this one's is too long for (p = p * p in a "
                                    "loop doubles it), or is one of 8 values at most where it may pass 2048: declare "
                                    "it f16";
        std::function<mlir::LogicalResult(CallExpression, std::string &, bool &)> inlineCall;
        auto reads = [&](Expression expression, std::string &tokens, bool &handled) -> mlir::LogicalResult {
            handled = true;

            // the index, or a value made of it and numbers (but `i < n`, a mask the runtime makes faster, and `&&` and
            // `||` of those, which are the graph's)
            auto isMask = expression == SyntaxKind::BinaryExpression &&
                          (isIndex(expression.as<BinaryExpression>()->left) ||
                           isIndex(expression.as<BinaryExpression>()->right) ||
                           indexArrayOf(expression.as<BinaryExpression>()->left) >= 0 ||
                           indexArrayOf(expression.as<BinaryExpression>()->right) >= 0 ||
                           expression.as<BinaryExpression>()->operatorToken == SyntaxKind::AmpersandAmpersandToken ||
                           expression.as<BinaryExpression>()->operatorToken == SyntaxKind::BarBarToken);
            IndexValue ofIndex;
            if (valueText(expression, ofIndex) && ofIndex.ofIndex && !(isMask && ofIndex.isBoolean))
            {
                tokens = valueToken(ofIndex);
                return mlir::success();
            }

            // an int of numbers alone (`w * h - 1`): made exactly, not in steps of f16s
            if (expression == SyntaxKind::BinaryExpression && !ofIndex.ofIndex && isWhole(expression) &&
                valueText(expression, ofIndex) && !ofIndex.isBoolean)
            {
                tokens = ofIndex.constant ? "c" + constantText(*ofIndex.constant)
                                          : sourceToken({-1, 9, ofIndex.text, 0});
                return mlir::success();
            }

            // ...or of ints an `if` on an array's value changed: on both of its two
            if (expression == SyntaxKind::BinaryExpression && isWhole(expression))
            {
                if (auto value = intValueOf(expression))
                {
                    tokens = intToken(*value);
                    return mlir::success();
                }

                // one step of two the graph has exactly: rounded once, as the CPU's is
                auto binary = expression.as<BinaryExpression>();
                auto left = intValueOf(binary->left), right = intValueOf(binary->right);
                if (binary->operatorToken != SyntaxKind::PercentToken && left && right && isSmall(rangeOf(*left)) &&
                    isSmall(rangeOf(*right)))
                {
                    tokens = intToken(*left) + " " + intToken(*right) +
                             (binary->operatorToken == SyntaxKind::PlusToken    ? " add"
                              : binary->operatorToken == SyntaxKind::MinusToken ? " sub"
                                                                                : " mul");
                    return mlir::success();
                }

                return failAt(expression, longInt);
            }

            // two ints of numbers alone compared (`w > 2048`): as ints, not rounded to f16 first
            if (expression == SyntaxKind::BinaryExpression && ofIndex.isBoolean && !ofIndex.ofIndex &&
                isWhole(expression.as<BinaryExpression>()->left) && isWhole(expression.as<BinaryExpression>()->right) &&
                valueText(expression, ofIndex))
            {
                tokens = sourceToken({-1, 9, "(" + ofIndex.text + " ? 1 : 0)", 0});
                return mlir::success();
            }

            if (expression == SyntaxKind::BinaryExpression && roundsIndexEarly(expression.as<BinaryExpression>()))
                return failAt(expression, "so an int made of its index '" + indexName + "' is made of it and numbers "
                                          "alone: not of an int an if or a loop gives a value, or of a parameter that is not an "
                                          "int or a number (the NPU would round the index first): declare the local "
                                          "f16");

            // a call of a function of the program's: its body inlined
            if (expression == SyntaxKind::CallExpression)
                return inlineCall(expression.as<CallExpression>(), tokens, handled);

            // a helper reads its parameters and locals only
            if (inHelper && expression == SyntaxKind::Identifier &&
                !current->locals.count(MLIRHelper::getName(expression.as<Identifier>())) &&
                !loopValues.count(MLIRHelper::getName(expression.as<Identifier>())))
                return failAt(expression, "so a function it calls reads its own parameters and locals only, not '" +
                                              MLIRHelper::getName(expression.as<Identifier>()) + "'");
            if (inHelper && expression == SyntaxKind::ElementAccessExpression)
                return failAt(expression, "so a function it calls is given values, and reads no array's elements");

            // the index compared with a bound: a mask
            if (expression == SyntaxKind::BinaryExpression)
            {
                auto binary = expression.as<BinaryExpression>();
                int op;
                switch ((SyntaxKind)binary->operatorToken)
                {
                case SyntaxKind::GreaterThanToken:
                    op = 0;
                    break;
                case SyntaxKind::GreaterThanEqualsToken:
                    op = 1;
                    break;
                case SyntaxKind::LessThanToken:
                    op = 2;
                    break;
                case SyntaxKind::LessThanEqualsToken:
                    op = 3;
                    break;
                case SyntaxKind::EqualsEqualsToken:
                case SyntaxKind::EqualsEqualsEqualsToken:
                    op = 4;
                    break;
                case SyntaxKind::ExclamationEqualsToken:
                case SyntaxKind::ExclamationEqualsEqualsToken:
                    op = 5;
                    break;
                default:
                    handled = false;
                    return mlir::success();
                }

                // an int[]'s or number[]'s element (idx[i], or a local made of it) compared with a bound: a mask the
                // runtime makes of its values (`j >= 0 ? x[j] : 0`, an index of "none")
                auto leftArray = indexArrayOf(binary->left);
                auto rightArray = indexArrayOf(binary->right);
                if (leftArray >= 0 || rightArray >= 0)
                {
                    std::string bound;
                    if ((leftArray >= 0) == (rightArray >= 0) ||
                        !numberText(leftArray >= 0 ? binary->right : binary->left, bound))
                    {
                        // a bound the runtime's mask does not take (`idx[i] < i`), or an array's value
                        roundedNumber.clear();
                        if (valueText(expression, ofIndex))
                            tokens = valueToken(ofIndex);
                        else
                            handled = false;
                        return mlir::success();
                    }
                    static const int flippedIndex[] = {2, 3, 0, 1, 4, 5};
                    tokens = sourceToken({leftArray >= 0 ? leftArray : rightArray, 6, bound,
                                          leftArray >= 0 ? op : flippedIndex[op]});
                    return mlir::success();
                }

                auto left = isIndex(binary->left);
                auto right = isIndex(binary->right);
                if (!left && !right)
                {
                    handled = false;
                    return mlir::success();
                }

                std::string bound;
                if (left == right || !numberText(left ? binary->right : binary->left, bound))
                {
                    // a bound the runtime's mask does not take (`i < n / 2`, an f16 one), or an array's value
                    roundedNumber.clear();
                    if (ofIndex.ofIndex && valueText(expression, ofIndex))
                        tokens = valueToken(ofIndex);
                    else
                        handled = false;
                    return mlir::success();
                }
                // `bound < i` is `i > bound`
                static const int flipped[] = {2, 3, 0, 1, 4, 5};
                tokens = sourceToken({-1, 3, bound, left ? op : flipped[op]});
                return mlir::success();
            }

            if (expression == SyntaxKind::Identifier)
            {
                auto name = MLIRHelper::getName(expression.as<Identifier>());
                auto loop = loopValues.find(name);
                if (loop != loopValues.end())
                {
                    tokens = "c" + constantText(loop->second);
                    return mlir::success();
                }

                if (name == indexName && !inHelper)
                    return failAt(expression, "so its index '" + name + "' is no value there: an element is read as "
                                              "x[" + name + "], x[" + name + " + k], x[a * " + name + " + b] or "
                                              "x[idx[" + name + "]], and " + name + " is compared with numbers");
                auto local = current->locals.find(name);
                if (local != current->locals.end())
                {
                    tokens = local->second;
                    return mlir::success();
                }

                auto parameter = parameterOf.find(name);
                if (parameter != parameterOf.end())
                {
                    if (isArray[parameter->second])
                        return failAt(expression, "so its array '" + name + "' is read as " + name + "[" + indexName +
                                                  "] only");
                    if (indexKind[parameter->second])
                        return notIndexUse(expression, name);
                    tokens = plainToken(parameter->second);
                    return mlir::success();
                }

                return failAt(expression, "so it reads only its own parameters and locals, not '" + name + "'");
            }

            auto access = expression.as<ElementAccessExpression>();
            auto arrayName = access->expression == SyntaxKind::Identifier
                                 ? MLIRHelper::getName(access->expression.as<Identifier>())
                                 : std::string();
            auto parameter = parameterOf.find(arrayName);
            if (parameter != parameterOf.end() && indexKind[parameter->second])
                return notIndexUse(expression, arrayName);
            if (parameter == parameterOf.end() || !isArray[parameter->second])
                return failAt(expression, "so it reads elements of its own arrays only");
            // x[i], or x[i + k], x[k + i], x[i - k]: k numbers and number parameters (a window)
            auto argument = stripped(access->argumentExpression);
            if (isIndex(argument))
            {
                auto written = current->arrays.find(arrayName);
                tokens = written != current->arrays.end() ? written->second : plainToken(parameter->second);
                return mlir::success();
            }

            std::string offset;
            auto windowOf = [&]() {
                if (argument != SyntaxKind::BinaryExpression)
                    return false;
                auto binary = argument.as<BinaryExpression>();
                auto op = (SyntaxKind)binary->operatorToken;
                if (op == SyntaxKind::PlusToken && isIndex(binary->left))
                    return numberText(binary->right, offset);
                if (op == SyntaxKind::PlusToken && isIndex(binary->right))
                    return numberText(binary->left, offset);
                if (op == SyntaxKind::MinusToken && isIndex(binary->left) && numberText(binary->right, offset))
                {
                    offset = "(-" + offset + ")";
                    return true;
                }

                return false;
            };
            if (windowOf())
            {
                if (current->arrays.count(arrayName))
                    return failAt(expression, "so it reads another element than " + indexName + " only of an array it "
                                              "does not write: " + arrayName + " is written");
                windowed.insert(arrayName);
                tokens = sourceToken({parameter->second, 2, offset, 0});
                return mlir::success();
            }

            // x[a * i + b] (a stride, a and b numbers and number parameters) or x[idx[i]] (a gather)
            Affine affine;
            IndexValue at;
            if (!affineOf(argument, affine))
            {
                // x[i * i], x[Math.floor(i / 2)]: an index the CPU computes
                if (valueText(argument, at) && !at.isBoolean)
                {
                    roundedNumber.clear();
                    if (current->arrays.count(arrayName))
                        return failAt(expression, "so it reads another element than " + indexName + " only of an "
                                                  "array it does not write: " + arrayName + " is written");
                    windowed.insert(arrayName);
                    tokens = sourceToken({parameter->second, 8, at.text, 0});
                    return mlir::success();
                }

                return failAt(expression, "so it reads " + arrayName + "[" + indexName + "], " + arrayName + "[" +
                                          indexName + " + k], " + arrayName + "[a * " + indexName + " + b] or " +
                                          arrayName + "[idx[" + indexName + "]] of its arrays, k, a and b made of "
                                          "numbers and its number parameters, not this element (idx an int[] or "
                                          "number[]: " + arrayName + "[a * idx[" + indexName + "] + b] too)");
            }

            if (current->arrays.count(arrayName))
                return failAt(expression, "so it reads another element than " + indexName + " only of an array it "
                                          "does not write: " + arrayName + " is written");
            windowed.insert(arrayName);
            if (affine.at >= 0)
            {
                auto indexArray = MLIRHelper::getName(kernelParameters[affine.at + 1]->name);
                if (current->arrays.count(indexArray))
                    return failAt(expression, "so its index arrays are arrays it does not write: " + indexArray +
                                              " is written");
                windowed.insert(indexArray);
            }

            Source source{parameter->second, affine.at >= 0 ? 5 : 4, affine.offset, 0};
            source.scale = affine.scale;
            source.index = affine.at;
            tokens = sourceToken(source);
            return mlir::success();
        };

        npuKernelReads = reads;
        auto clearReads = llvm::make_scope_exit([&]() { npuKernelReads = nullptr; });

        auto valueOf = [&](Expression expression, std::string &tokens) {
            tokens.clear();
            return npuProgramOf(loc(expression), expression, {}, tokens);
        };

        isWhole = [&](Expression expression) -> bool {
            expression = stripped(expression);
            if (expression == SyntaxKind::NumericLiteral)
            {
                auto text = convertWideToUTF8(expression.as<NumericLiteral>()->text);
                return !text.empty() && llvm::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
            }
            if (expression == SyntaxKind::Identifier)
            {
                auto name = MLIRHelper::getName(expression.as<Identifier>());
                return intLocals.count(name) ||
                       (!current->locals.count(name) &&
                        (loopValues.count(name) || (indexIsInt && isIndex(expression)) ||
                         (!inHelper && wholeNumber(expression))));
            }
            if (expression == SyntaxKind::ElementAccessExpression)
            {
                auto array = indexArrayRead(expression);
                return array >= 0 && indexKind[array] == 1;
            }
            if (expression == SyntaxKind::PrefixUnaryExpression)
            {
                auto unary = expression.as<PrefixUnaryExpression>();
                return (unary->_operator == SyntaxKind::MinusToken || unary->_operator == SyntaxKind::PlusToken) &&
                       isWhole(unary->operand.as<Expression>());
            }
            if (expression == SyntaxKind::ConditionalExpression)
            {
                auto conditional = expression.as<ConditionalExpression>();
                return isWhole(conditional->whenTrue) && isWhole(conditional->whenFalse);
            }
            if (expression == SyntaxKind::BinaryExpression)
            {
                auto binary = expression.as<BinaryExpression>();
                auto op = (SyntaxKind)binary->operatorToken;
                return (op == SyntaxKind::PlusToken || op == SyntaxKind::MinusToken ||
                        op == SyntaxKind::AsteriskToken || op == SyntaxKind::PercentToken) &&
                       isWhole(binary->left) && isWhole(binary->right);
            }
            return false;
        };
        auto failInt = [&](Node node, const std::string &name) {
            return failAt(node, "so its int '" + name + "' is given whole numbers only (an int drops a fraction, the "
                                "NPU computes in f16): declare it f16");
        };

        // an assignment of a local or of an array's element i, `=` or an arithmetic `op=`
        auto assign = [&](BinaryExpression binary) -> mlir::LogicalResult {
            const char *token = nullptr;
            switch ((SyntaxKind)binary->operatorToken)
            {
            case SyntaxKind::EqualsToken:
                break;
            case SyntaxKind::PlusEqualsToken:
                token = "add";
                break;
            case SyntaxKind::MinusEqualsToken:
                token = "sub";
                break;
            case SyntaxKind::AsteriskEqualsToken:
                token = "mul";
                break;
            case SyntaxKind::SlashEqualsToken:
                token = "div";
                break;
            default:
                return failAt(binary, "so this is not an assignment it makes");
            }

            std::string value;
            if (mlir::failed(valueOf(binary->right, value)))
                return mlir::failure();
            if (token)
            {
                std::string before;
                if (mlir::failed(valueOf(binary->left, before)))
                    return mlir::failure();
                value = before + " " + value + " " + token;
            }

            auto left = binary->left;
            if (left == SyntaxKind::Identifier)
            {
                auto name = MLIRHelper::getName(left.as<Identifier>());
                if (!current->locals.count(name))
                    return failAt(left, "so it assigns its own locals and its arrays' element " + indexName +
                                        " only, not '" + name + "'");
                if (intLocals.count(name) && (binary->operatorToken == SyntaxKind::SlashEqualsToken ||
                                              !isWhole(binary->right)))
                    return failInt(binary, name);
                // of the index and numbers still (`p += i`): the local's value stays the CPU's, in its type
                auto before = valueLocals.find(name);
                IndexValue given;
                auto isValue = valueText(binary->right, given) && !given.isBoolean;
                auto isInt = intLocals.count(name) > 0;
                auto ofIndex = mentionsIndex(binary->right) || (token && indexInts.count(name));
                if (isValue && token)
                {
                    isValue = before != valueLocals.end() && !before->second.isBoolean && before->second.onCpu();
                    if (isValue)
                    {
                        auto op = !strcmp(token, "add")   ? " + "
                                  : !strcmp(token, "sub") ? " - "
                                  : !strcmp(token, "mul") ? " * "
                                                          : " / ";
                        auto was = before->second.constant, by = given.constant;
                        auto range = rangeMade(!strcmp(token, "add")   ? SyntaxKind::PlusToken
                                               : !strcmp(token, "sub") ? SyntaxKind::MinusToken
                                               : !strcmp(token, "mul") ? SyntaxKind::AsteriskToken
                                                                       : SyntaxKind::SlashToken,
                                               before->second, given);
                        given = {"(" + before->second.text + op + given.text + ")", false,
                                 given.ofIndex || before->second.ofIndex};
                        given.range = range;
                        if (was && by && strcmp(token, "div"))
                            given.constant = !strcmp(token, "add")   ? *was + *by
                                             : !strcmp(token, "sub") ? *was - *by
                                                                     : *was * *by;
                        if (given.constant && std::fabs(*given.constant) > 2147483647.0)
                            given.constant.reset();
                    }
                }
                auto type = isInt ? std::string("int") : localTypes[name];
                // (its text grows with each pass of a loop: not where it is a number known now)
                if (isInt && given.constant)
                    given.text = "(" + constantText(*given.constant) + ")";
                // (p = p * p in a loop: text that doubles each pass is left to the graph)
                isValue = isValue && !type.empty() && given.text.size() < (isInt ? longestText : 2000);
                // of an int an `if` on an array's value changed: on both of its two
                if (isInt && !isValue)
                {
                    auto made = intValueOf(binary->right);
                    if (made && token)
                        made = before == valueLocals.end() || before->second.isBoolean
                                   ? std::nullopt
                                   : combined(!strcmp(token, "add")   ? SyntaxKind::PlusToken
                                              : !strcmp(token, "sub") ? SyntaxKind::MinusToken
                                                                      : SyntaxKind::AsteriskToken,
                                              before->second, *made);
                    if (made)
                    {
                        current->locals[name] = share(intToken(*made));
                        indexLocals.erase(name);
                        valueLocals[name] = *made;
                        if (ofIndex)
                            indexInts.insert(name);
                        else
                            indexInts.erase(name);
                        return mlir::success();
                    }
                    if (token)
                        return failAt(binary, longInt);
                }
                if (isValue)
                    given.text = "(<" + type + ">" + given.text + ")";
                if (isValue && given.ofIndex)
                    value = valueToken(given);
                else if (isValue && isInt && given.constant)
                    value = "c" + constantText(*given.constant); // (the graph would round each step: p = p * 3)
                else if (isValue && isInt)
                    value = sourceToken({-1, 9, given.text, 0});
                current->locals[name] = share(value);
                indexLocals.erase(name);
                if (isValue)
                    valueLocals[name] = given;
                else
                    valueLocals.erase(name);
                if (isInt && ofIndex)
                    indexInts.insert(name);
                else
                    indexInts.erase(name);
                return mlir::success();
            }

            if (left == SyntaxKind::ElementAccessExpression && inHelper)
                return failAt(left, "so a function it calls writes its own locals only, not an array");

            if (left == SyntaxKind::ElementAccessExpression)
            {
                auto access = left.as<ElementAccessExpression>();
                auto arrayName = access->expression == SyntaxKind::Identifier
                                     ? MLIRHelper::getName(access->expression.as<Identifier>())
                                     : std::string();
                auto parameter = parameterOf.find(arrayName);
                if (parameter != parameterOf.end() && indexKind[parameter->second])
                    return notIndexUse(left, arrayName);
                if (parameter != parameterOf.end() && isArray[parameter->second] &&
                    access->argumentExpression == SyntaxKind::Identifier &&
                    MLIRHelper::getName(access->argumentExpression.as<Identifier>()) == indexName)
                {
                    if (!current->arrays.count(arrayName))
                        current->written.push_back(arrayName);
                    current->arrays[arrayName] = share(value);
                    return mlir::success();
                }

                return failAt(left, "so it writes element " + indexName + " of its own arrays only");
            }

            return failAt(left, "so it assigns its own locals and its arrays' element " + indexName + " only");
        };

        // an argument that is a constant: a number, or a `const` of one
        auto argumentConstant = [&](Expression argument, double &value) {
            argument = stripped(argument);
            auto negative = argument == SyntaxKind::PrefixUnaryExpression &&
                            argument.as<PrefixUnaryExpression>()->_operator == SyntaxKind::MinusToken;
            if (negative)
                argument = stripped(argument.as<PrefixUnaryExpression>()->operand.as<Expression>());
            if (argument == SyntaxKind::NumericLiteral)
                value = std::stod(convertWideToUTF8(argument.as<NumericLiteral>()->text));
            else if (argument == SyntaxKind::Identifier)
            {
                auto literalType = dyn_cast_or_null<mlir_ts::LiteralType>(evaluate(argument, genContext));
                auto attribute = literalType ? literalType.getValue() : mlir::Attribute();
                if (auto integer = dyn_cast_or_null<mlir::IntegerAttr>(attribute))
                    value = (double)integer.getValue().getSExtValue();
                else if (auto number = dyn_cast_or_null<mlir::FloatAttr>(attribute))
                    value = number.getValueAsDouble();
                else
                    return false;
            }
            else
                return false;
            value = negative ? -value : value;
            return true;
        };

        // a number known when compiling: numbers, the variables of the loops around it, the parameters given
        // constants, + - * / and parentheses
        std::function<bool(Expression, double &)> constantOf = [&](Expression expression, double &value) -> bool {
            expression = stripped(expression);
            switch ((SyntaxKind)expression)
            {
            case SyntaxKind::NumericLiteral:
                value = std::stod(convertWideToUTF8(expression.as<NumericLiteral>()->text));
                return true;
            case SyntaxKind::Identifier: {
                auto name = MLIRHelper::getName(expression.as<Identifier>());
                auto loop = loopValues.find(name);
                if (loop != loopValues.end())
                {
                    value = loop->second;
                    return true;
                }

                // a number parameter this launch gives a constant (`npuLaunch(filter, n, x, out, 5)`)
                auto parameter = parameterOf.find(name);
                if (inHelper || current->locals.count(name) || parameter == parameterOf.end() ||
                    isArray[parameter->second] || indexKind[parameter->second] ||
                    !argumentConstant(arguments[parameter->second + 2], value))
                    return false;
                auto type = numberTypeText(kernelParameters[parameter->second + 1]->type);
                if (type == "int")
                    value = std::trunc(value);
                return type == "int" || type == "number";
            }
            case SyntaxKind::PrefixUnaryExpression: {
                auto unary = expression.as<PrefixUnaryExpression>();
                if ((SyntaxKind)unary->_operator != SyntaxKind::MinusToken || !constantOf(unary->operand, value))
                    return false;
                value = -value;
                return true;
            }
            case SyntaxKind::BinaryExpression: {
                auto binary = expression.as<BinaryExpression>();
                double left, right;
                if (!constantOf(binary->left, left) || !constantOf(binary->right, right))
                    return false;
                switch ((SyntaxKind)binary->operatorToken)
                {
                case SyntaxKind::PlusToken:
                    value = left + right;
                    return true;
                case SyntaxKind::MinusToken:
                    value = left - right;
                    return true;
                case SyntaxKind::AsteriskToken:
                    value = left * right;
                    return true;
                case SyntaxKind::SlashToken:
                    value = left / right;
                    return true;
                default:
                    return false;
                }
            }
            default:
                return false;
            }
        };

        // `for (let k = a; k < b; k++)`, a and b known when compiling: the body once for each k, k a number in it (the
        // graph grows with each pass: 64 passes a loop at most, 1024 in all)
        std::function<mlir::LogicalResult(Statement)> run;
        auto passes = 0;
        std::set<std::string> protectedLocals; // the locals made before the loops and branches being made
        // what two ways from `before` leave, each value they leave different a select of the two by `condition`
        auto merge = [&](const std::string &condition, Values &before, Values &whenTrue, Values &whenFalse) {
            // a local made in a branch goes with it; an array first written in one keeps its input elsewhere
            for (auto &[name, value] : before.locals)
            {
                auto &t = whenTrue.locals[name];
                auto &f = whenFalse.locals[name];
                current->locals[name] = t == f ? t : share(condition + " " + t + " " + f + " sel");
            }

            for (auto *branch : {&whenTrue, &whenFalse})
                for (auto &name : branch->written)
                    if (!llvm::is_contained(current->written, name))
                        current->written.push_back(name);
            for (auto &name : current->written)
            {
                auto input = plainToken(parameterOf[name]);
                auto t = whenTrue.arrays.count(name) ? whenTrue.arrays[name] : input;
                auto f = whenFalse.arrays.count(name) ? whenFalse.arrays[name] : input;
                current->arrays[name] = t == f ? t : share(condition + " " + t + " " + f + " sel");
            }
        };
        // each branch from what was before, then each value a branch changed a select of the two by `condition`
        // (conditionText: one the CPU knows, its text)
        auto mergeInts = [&](const std::string &condition, const std::string &conditionText, bool conditionOfIndex,
                             Values &before, const std::map<std::string, IndexValue> &valuesTrue,
                             const std::map<std::string, IndexValue> &valuesFalse) {
            std::map<std::string, IndexValue> merged;
            for (auto &[name, whenTrue] : valuesTrue)
            {
                auto whenFalse = valuesFalse.find(name);
                if (whenFalse == valuesFalse.end())
                    continue;
                if (whenFalse->second.text == whenTrue.text)
                    merged[name] = whenTrue;
                else if (before.locals.count(name) && intLocals.count(name) && !whenTrue.isBoolean &&
                         !whenFalse->second.isBoolean)
                    if (auto value = chosen(condition, conditionText, conditionOfIndex, whenTrue, whenFalse->second))
                        merged[name] = *value;
            }
            return merged;
        };
        auto branches = [&](const std::string &condition, const std::string &conditionText, bool conditionOfIndex,
                            std::function<mlir::LogicalResult()> whenHolds,
                            std::function<mlir::LogicalResult()> otherwise) -> mlir::LogicalResult {
            Values before = *current;
            Values whenTrue = before;
            Values whenFalse = before;
            // a branch's locals are its own: none named as a local before it (on the CPU it would hide that one,
            // here replace it), and its index locals end with it
            std::set<std::string> names;
            for (auto &entry : before.locals)
                names.insert(entry.first);
            for (auto &entry : indexLocals)
                names.insert(entry.first);
            auto outerProtected = protectedLocals;
            protectedLocals.insert(names.begin(), names.end());
            auto outer = current;
            current = &whenTrue;
            auto valuesBefore = valueLocals;
            auto ranTrue = whenHolds();
            current = &whenFalse;
            auto valuesTrue = valueLocals;
            valueLocals = valuesBefore;
            auto indexIntsTrue = indexInts;
            auto ranFalse = otherwise();
            indexInts.insert(indexIntsTrue.begin(), indexIntsTrue.end());
            valueLocals = mergeInts(condition, conditionText, conditionOfIndex, before, valuesTrue, valueLocals);
            if (conditionOfIndex)
                for (auto &[name, value] : valueLocals)
                    if (value.ofIndex && intLocals.count(name))
                        indexInts.insert(name);
            current = outer;
            protectedLocals = outerProtected;
            for (auto it = indexLocals.begin(); it != indexLocals.end();)
                it = names.count(it->first) ? std::next(it) : indexLocals.erase(it);
            if (mlir::failed(ranTrue) || mlir::failed(ranFalse))
                return mlir::failure();

            merge(condition, before, whenTrue, whenFalse);
            return mlir::success();
        };
        auto unroll = [&](ForStatement loop) -> mlir::LogicalResult {
            auto form = [&]() {
                return failAt(loop, "so a loop is one it unrolls: `for (let k = a; k < b; k++)`, a and b known when "
                                    "compiling (numbers, the variables of loops around it), the condition k < b, <=, > "
                                    "or >=, the step k++, k--, k += c or k -= c, c a number");
            };

            // let k = a
            if (!loop->initializer || loop->initializer != SyntaxKind::VariableDeclarationList)
                return form();
            auto &declarations = loop->initializer.as<VariableDeclarationList>()->declarations;
            if (declarations.size() != 1 || declarations[0]->name != SyntaxKind::Identifier ||
                !declarations[0]->initializer)
                return form();
            auto name = MLIRHelper::getName(declarations[0]->name.as<Identifier>());
            double value;
            if (!constantOf(declarations[0]->initializer, value))
                return form();
            if ((!inHelper && (name == indexName || parameterOf.count(name))) || current->locals.count(name) ||
                loopValues.count(name) || indexLocals.count(name))
                return failAt(declarations[0], "so a loop's variable is a name of its own, not '" + name + "'");

            // k < b
            auto isVariable = [&](Expression expression) {
                expression = stripped(expression);
                return expression == SyntaxKind::Identifier &&
                       MLIRHelper::getName(expression.as<Identifier>()) == name;
            };
            // (or several, `k < taps && k < 16`: one known when compiling at least, which ends the passes made, and
            // the others, of numbers and the index, say how many of those count)
            struct Bound
            {
                SyntaxKind comparison;
                double value;
                Expression expression;
                std::string text; // of one not known when compiling
            };
            SmallVector<Bound> bounds;
            auto ofIndex = false, known = false, unread = false;
            std::function<bool(Expression)> boundsOf = [&](Expression expression) -> bool {
                expression = stripped(expression);
                if (expression != SyntaxKind::BinaryExpression)
                    return false;
                auto binary = expression.as<BinaryExpression>();
                auto comparison = (SyntaxKind)binary->operatorToken;
                if (comparison == SyntaxKind::AmpersandAmpersandToken)
                    return boundsOf(binary->left) && boundsOf(binary->right);
                if (!isVariable(binary->left) ||
                    (comparison != SyntaxKind::LessThanToken && comparison != SyntaxKind::LessThanEqualsToken &&
                     comparison != SyntaxKind::GreaterThanToken && comparison != SyntaxKind::GreaterThanEqualsToken))
                    return false;
                Bound bound{comparison, 0, binary->right, ""};
                IndexValue value;
                if (constantOf(binary->right, bound.value))
                    known = true;
                else if (valueText(binary->right, value) && !value.isBoolean && value.text.size() < 200)
                {
                    bound.text = value.text;
                    ofIndex = ofIndex || value.ofIndex;
                }
                else
                {
                    unread = true;
                    return false;
                }
                bounds.push_back(bound);
                return true;
            };
            if (!loop->condition || !boundsOf(loop->condition))
                return unread ? failAt(loop, "so a loop's bound is made of numbers, its index and its number "
                                             "parameters, not of an array's value or an int an if or a loop changed")
                              : form();
            if (!known)
                return failAt(loop, "so a loop whose bound is known only when the program runs says its most passes "
                                    "too: `" + name + " < n && " + name + " < 16`");

            // k++, k--, k += c, k -= c
            double step = 0;
            auto incrementor = loop->incrementor ? stripped(loop->incrementor) : Expression();
            if (incrementor == SyntaxKind::PostfixUnaryExpression || incrementor == SyntaxKind::PrefixUnaryExpression)
            {
                auto op = incrementor == SyntaxKind::PostfixUnaryExpression
                              ? (SyntaxKind)incrementor.as<PostfixUnaryExpression>()->_operator
                              : (SyntaxKind)incrementor.as<PrefixUnaryExpression>()->_operator;
                Expression operand = incrementor == SyntaxKind::PostfixUnaryExpression
                                         ? Expression(incrementor.as<PostfixUnaryExpression>()->operand)
                                         : Expression(incrementor.as<PrefixUnaryExpression>()->operand);
                if (isVariable(operand))
                    step = op == SyntaxKind::PlusPlusToken ? 1 : op == SyntaxKind::MinusMinusToken ? -1 : 0;
            }
            else if (incrementor == SyntaxKind::BinaryExpression)
            {
                auto binary = incrementor.as<BinaryExpression>();
                auto op = (SyntaxKind)binary->operatorToken;
                double amount;
                if (isVariable(binary->left) && constantOf(binary->right, amount) &&
                    (op == SyntaxKind::PlusEqualsToken || op == SyntaxKind::MinusEqualsToken))
                    step = op == SyntaxKind::PlusEqualsToken ? amount : -amount;
            }
            if (step == 0 || std::isnan(step))
                return form();
            // `let k = 0` is an int on the CPU (integer literals are s32): a fraction would be dropped there
            if (value != std::floor(value) || step != std::floor(step))
                return failAt(loop, "so a loop's start and step are whole numbers (its variable is an int, as on the "
                                    "CPU, where `k += 0.5` drops the fraction)");

            auto holds = [&](double k) {
                return llvm::all_of(bounds, [&](const Bound &bound) {
                    return !bound.text.empty() ||
                           (bound.comparison == SyntaxKind::LessThanToken          ? k < bound.value
                            : bound.comparison == SyntaxKind::LessThanEqualsToken  ? k <= bound.value
                            : bound.comparison == SyntaxKind::GreaterThanToken     ? k > bound.value
                                                                                   : k >= bound.value);
                });
            };
            // how many passes run, of those made: the CPU counts them, one input of the graph (a number, or a value
            // of each element where a bound is of the index)
            auto dynamic = llvm::any_of(bounds, [](const Bound &bound) { return !bound.text.empty(); });
            std::string passCount;
            SmallVector<std::string> passTests; // whether each runs (the passes before it do then)
            if (dynamic)
            {
                std::string ends;
                auto made = 0;
                for (auto k = value; holds(k) && made < 64; k += step, made++)
                {
                    std::string test;
                    for (auto &bound : bounds)
                        if (!bound.text.empty())
                            test += (test.empty() ? "((" : " && (") + constantText(k) +
                                    (bound.comparison == SyntaxKind::LessThanToken         ? ") < "
                                     : bound.comparison == SyntaxKind::LessThanEqualsToken ? ") <= "
                                     : bound.comparison == SyntaxKind::GreaterThanToken    ? ") > "
                                                                                           : ") >= ") +
                                    bound.text;
                    passCount += "(" + test + ") ? ";
                    passTests.push_back(test + ")"); // (test opens one more than it closes)
                    ends = " : " + std::to_string(made) + ")" + ends;
                }
                passCount = sourceToken({-1, ofIndex ? 7 : 9, passCount + std::to_string(made) + ends, 0});
            }

            // a local of the body is the body's: one named as a local before the loop would hide it on the CPU, and
            // replace it here
            std::set<std::string> before;
            for (auto &entry : current->locals)
                before.insert(entry.first);
            for (auto &entry : indexLocals)
                before.insert(entry.first);
            auto outerProtected = protectedLocals;
            protectedLocals.insert(before.begin(), before.end());
            auto restore = llvm::make_scope_exit([&]() { protectedLocals = outerProtected; });

            auto entered = *current;
            SmallVector<Values> states;
            SmallVector<std::map<std::string, IndexValue>> passValues;
            auto valuesEntered = valueLocals;
            auto intsEver = indexInts;
            auto count = 0;
            for (auto k = value; holds(k); k += step)
            {
                if (++count > 64 || ++passes > 1024)
                    return failAt(loop, "so it unrolls a loop of 64 passes at most, 1024 in all: the graph grows with "
                                        "each");
                auto pass = [&]() {
                    loopValues[name] = k;
                    auto ran = run(loop->statement);
                    loopValues.erase(name);
                    return ran;
                };
                if (mlir::failed(pass()))
                    return mlir::failure();
                // (the passes were counted before the first)
                for (auto &bound : bounds)
                {
                    IndexValue again;
                    if (!bound.text.empty() && (!valueText(bound.expression, again) || again.text != bound.text))
                        return failAt(loop, "so a loop's body does not change its bound");
                }
                for (auto it = current->locals.begin(); it != current->locals.end();)
                    it = before.count(it->first) ? std::next(it) : current->locals.erase(it);
                for (auto it = indexLocals.begin(); it != indexLocals.end();)
                    it = before.count(it->first) ? std::next(it) : indexLocals.erase(it);
                if (dynamic)
                {
                    states.push_back(*current);
                    intsEver.insert(indexInts.begin(), indexInts.end());
                    passValues.push_back(valueLocals);
                }
            }

            // each pass was made as if it runs, as those before it do then; what the loop leaves is what the last of
            // those counted left
            if (dynamic)
            {
                auto left = entered;
                auto valuesLeft = valuesEntered;
                for (size_t index = 0; index < states.size(); index++)
                {
                    auto state = entered;
                    auto outer = current;
                    current = &state;
                    auto ran = share(passCount + " c" + std::to_string(index) + " gt");
                    merge(ran, entered, states[index], left);
                    valuesLeft = mergeInts(ran, passTests[index], ofIndex, entered, passValues[index], valuesLeft);
                    current = outer;
                    left = state;
                }
                *current = left;
                valueLocals = valuesLeft;
                indexInts = intsEver;
                for (auto &[name, value] : valueLocals)
                    if (value.ofIndex && intLocals.count(name))
                        indexInts.insert(name);
            }

            return mlir::success();
        };

        run = [&](Statement statement) -> mlir::LogicalResult {
            roundedNumber.clear();
            switch ((SyntaxKind)statement)
            {
            case SyntaxKind::EmptyStatement:
                return mlir::success();
            case SyntaxKind::Block: {
                for (auto inner : statement.as<ts::Block>()->statements)
                    if (mlir::failed(run(inner)))
                        return mlir::failure();
                return mlir::success();
            }
            case SyntaxKind::VariableStatement: {
                for (auto declaration : statement.as<VariableStatement>()->declarationList->declarations)
                {
                    if (declaration->name != SyntaxKind::Identifier || !declaration->initializer)
                        return failAt(declaration, "so each of its locals is a name given a value");
                    if (protectedLocals.count(MLIRHelper::getName(declaration->name.as<Identifier>())))
                        return failAt(declaration, "so a local of a loop or of an if's branch is a name of its own, "
                                                   "not one of a local before it ('" +
                                                       MLIRHelper::getName(declaration->name.as<Identifier>()) + "')");
                    auto localName = MLIRHelper::getName(declaration->name.as<Identifier>());
                    indexLocals.erase(localName);
                    // idx[i] alone: an index (x[j]); of an f16[], a value too
                    auto initializer = stripped(declaration->initializer);
                    if (initializer == SyntaxKind::ElementAccessExpression)
                    {
                        auto access = initializer.as<ElementAccessExpression>();
                        auto parameter = access->expression == SyntaxKind::Identifier
                                             ? parameterOf.find(MLIRHelper::getName(access->expression.as<Identifier>()))
                                             : parameterOf.end();
                        if (parameter != parameterOf.end() && isIndex(access->argumentExpression) &&
                            (isArray[parameter->second] || indexKind[parameter->second]))
                        {
                            indexLocals[localName] = Affine{parameter->second};
                        }
                    }

                    // an int[]'s or number[]'s element, scaled and offset too (`const row = idx[i] * 4`): an index only
                    Affine affine;
                    if (!inHelper && affineOf(initializer, affine) && affine.at >= 0 && indexKind[affine.at])
                    {
                        auto type = declaration->type ? getType(declaration->type, genContext) : mlir::Type();
                        auto floatType = dyn_cast_or_null<mlir::FloatType>(type);
                        auto kept = !declaration->type || isa_and_nonnull<mlir_ts::NumberType>(type) ||
                                    (floatType && floatType.getWidth() == 64) ||
                                    (isa_and_nonnull<mlir::IntegerType>(type) && indexKind[affine.at] == 1 &&
                                     affine.whole);
                        // (a value too, below; one whose type changes it is that value only)
                        if (kept)
                            indexLocals[localName] = affine;
                        else
                            indexLocals.erase(localName);
                    }
                    roundedNumber.clear();

                    // a value of the index and numbers: the local is it too, in its own type
                    IndexValue ofIndex;
                    auto isValue = valueText(declaration->initializer, ofIndex);
                    auto whole = isWhole(declaration->initializer);
                    valueLocals.erase(localName);
                    if (isValue && declaration->type && !ofIndex.isBoolean)
                    {
                        auto type = numberTypeText(declaration->type);
                        isValue = !type.empty();
                        ofIndex.text = "(<" + type + ">" + ofIndex.text + ")";
                    }

                    std::string value;
                    if (isValue && (ofIndex.ofIndex || (declaration->type && !whole &&
                                                        numberTypeText(declaration->type) == "int")))
                    {
                        value = valueToken(ofIndex);
                        whole = whole || (declaration->type && !ofIndex.isBoolean);
                    }
                    else if (mlir::failed(valueOf(declaration->initializer, value)))
                        return mlir::failure();
                    // its type: declared, else a number's unless a parameter in it is of a smaller one
                    auto typeText = declaration->type ? numberTypeText(declaration->type) : std::string();
                    if (!declaration->type && isValue && !ofIndex.isBoolean)
                    {
                        typeText = "number";
                        for (auto &entry : parameterOf)
                        {
                            auto parameterType = numberTypeText(kernelParameters[entry.second + 1]->type);
                            if (ofIndex.text.find("__p" + std::to_string(entry.second)) != std::string::npos &&
                                (parameterType == "f16" || parameterType == "f32"))
                                typeText.clear();
                        }
                        if (ofIndex.text.find("<f") != std::string::npos)
                            typeText.clear();
                    }
                    localTypes[localName] = typeText;
                    if (mentionsIndex(declaration->initializer))
                        indexInts.insert(localName);
                    else
                        indexInts.erase(localName);
                    if (isValue && ofIndex.text.size() < 2000)
                        valueLocals[localName] = ofIndex;
                    else if (!isValue && whole && (!declaration->type || typeText == "int"))
                        if (auto made = intValueOf(declaration->initializer))
                        {
                            valueLocals[localName] = *made;
                            value = intToken(*made);
                        }
                    auto isInt = declaration->type
                                     ? isa_and_nonnull<mlir::IntegerType>(getType(declaration->type, genContext))
                                     : whole;
                    if (isInt && !whole)
                        return failInt(declaration, localName);
                    if (isInt)
                        intLocals.insert(localName);
                    else
                    {
                        intLocals.erase(localName);
                        indexInts.erase(localName);
                    }
                    current->locals[localName] = share(value);
                }

                return mlir::success();
            }
            case SyntaxKind::ExpressionStatement: {
                auto expression = statement.as<ExpressionStatement>()->expression;
                while (expression == SyntaxKind::ParenthesizedExpression)
                    expression = expression.as<ParenthesizedExpression>()->expression;
                if (expression == SyntaxKind::BinaryExpression)
                    return assign(expression.as<BinaryExpression>());
                return failAt(statement, "so its statements are assignments, locals and ifs, not this one");
            }
            case SyntaxKind::IfStatement: {
                auto ifStatement = statement.as<IfStatement>();
                std::string condition;
                if (mlir::failed(valueOf(ifStatement->expression, condition)))
                    return mlir::failure();
                roundedNumber.clear();
                IndexValue ofNumbers;
                auto isText = valueText(ifStatement->expression, ofNumbers) && ofNumbers.isBoolean;
                roundedNumber.clear();
                return branches(
                    share(condition), isText ? ofNumbers.text : "", isText && ofNumbers.ofIndex, [&]() { return run(ifStatement->thenStatement); },
                    [&]() {
                        return ifStatement->elseStatement ? run(ifStatement->elseStatement) : mlir::success();
                    });
            }
            case SyntaxKind::ForStatement:
                return unroll(statement.as<ForStatement>());
            case SyntaxKind::ReturnStatement:
                if (inHelper)
                    return failAt(statement, "so a function it calls has one return, `return value`, its last "
                                             "statement: not one inside an if or a loop");
                return failAt(statement, "so its statements are assignments, locals, ifs and loops it unrolls: not "
                                         "a return");
            default:
                return failAt(statement, "so its statements are assignments, locals, ifs and loops it unrolls: not a "
                                         "return or this statement");
            }
        };

        // `f(a, b)`, f a function of the program's: its body with its parameters given a's and b's values, and the
        // value its last statement, `return v`, gives. The body is any of the kernel's statements on its own locals
        std::set<std::string> calling;
        inlineCall = [&](CallExpression call, std::string &tokens, bool &handled) -> mlir::LogicalResult {
            auto callee = call->expression;
            auto name = callee == SyntaxKind::Identifier ? MLIRHelper::getName(callee.as<Identifier>()) : "";
            auto found = name.empty() || gpuKernelFunctions.count(name) ? moduleFunctionDeclarations.end()
                                                                        : moduleFunctionDeclarations.find(name);
            if (found == moduleFunctionDeclarations.end())
            {
                handled = false;
                return mlir::success();
            }

            FunctionDeclaration helper = found->second;
            auto &statements = helper->body.as<ts::Block>()->statements;
            if (statements.empty() || statements[statements.size() - 1] != SyntaxKind::ReturnStatement ||
                !statements[statements.size() - 1].as<ReturnStatement>()->expression)
                return failAt(call, "so a function it calls ends in `return value`, its only return: not '" + name +
                                        "'");
            if (calling.count(name))
                return failAt(call, "so a function it calls is not called again inside its own call: '" + name + "'");
            if (call->arguments.size() != helper->parameters.size())
                return failAt(call, "so a function it calls is given each of its parameters: '" + name + "' takes " +
                                        std::to_string(helper->parameters.size()));

            // an f16 or a number, as the graph computes; an int's values lose their fractions on the CPU
            auto isFloat = [&](Node typeNode) {
                auto type = getType(typeNode, genContext);
                return type && (isa<mlir::FloatType>(type) || isa<mlir_ts::NumberType>(type));
            };
            if (helper->type && !isFloat(helper->type))
                return failAt(call, "so a function it calls returns an f16 or a number: not '" + name + "'");

            // the arguments' values, where the call is
            Values inner;
            std::map<std::string, IndexValue> innerValues;
            for (size_t index = 0; index < helper->parameters.size(); index++)
            {
                auto parameter = helper->parameters[index];
                if (parameter->name != SyntaxKind::Identifier || parameter->dotDotDotToken || parameter->initializer)
                    return failAt(call, "so a function it calls takes plain parameters: not '" + name + "'s");
                if (!parameter->type || !isFloat(parameter->type))
                    return failAt(call, "so a function it calls takes f16 and number parameters: not '" +
                                            MLIRHelper::getName(parameter->name.as<Identifier>()) + "' of '" + name +
                                            "'");
                std::string value;
                if (mlir::failed(valueOf(call->arguments[index], value)))
                    return mlir::failure();
                auto parameterName = MLIRHelper::getName(parameter->name.as<Identifier>());
                inner.locals[parameterName] = share(value);
                IndexValue ofIndex;
                if (valueText(call->arguments[index], ofIndex) && !ofIndex.isBoolean)
                {
                    ofIndex.text = "(<" + numberTypeText(parameter->type) + ">" + ofIndex.text + ")";
                    innerValues[parameterName] = ofIndex;
                }
            }

            // the body, on its own locals
            auto outer = current;
            auto outerLoops = loopValues;
            auto outerIndexLocals = indexLocals;
            auto outerValues = valueLocals;
            valueLocals = innerValues;
            auto outerIndexInts = indexInts;
            auto outerTypes = localTypes;
            indexInts.clear();
            auto outerProtected = protectedLocals;
            auto outerInts = intLocals;
            intLocals.clear();
            loopValues.clear();
            indexLocals.clear();
            protectedLocals.clear();
            current = &inner;
            inHelper++;
            calling.insert(name);
            auto restore = llvm::make_scope_exit([&]() {
                calling.erase(name);
                inHelper--;
                current = outer;
                loopValues = outerLoops;
                indexLocals = outerIndexLocals;
                valueLocals = outerValues;
                indexInts = outerIndexInts;
                localTypes = outerTypes;
                protectedLocals = outerProtected;
                intLocals = outerInts;
            });

            for (size_t index = 0; index + 1 < statements.size(); index++)
                if (mlir::failed(run(statements[index])))
                    return mlir::failure();
            std::string value;
            if (mlir::failed(valueOf(statements[statements.size() - 1].as<ReturnStatement>()->expression, value)))
                return mlir::failure();
            // `return p`, p an int: the function's type is int, and so is a local made of the call
            if (!helper->type && isWhole(statements[statements.size() - 1].as<ReturnStatement>()->expression))
                return failAt(call, "so a function it calls returns an f16 or a number: '" + name +
                                        "' returns an int, declare its type");
            tokens = share(value);
            return mlir::success();
        };

        if (mlir::failed(run(kernel->body.as<Statement>())))
            return mlir::failure();

        if (values.written.empty())
        {
            emitError(location) << TSLANG_CODE(20220) << "npuLaunch: '" << kernelName << "' writes none of its arrays";
            return mlir::failure();
        }

        for (auto &name : values.written)
            if (windowed.count(name))
            {
                emitError(location) << TSLANG_CODE(20221) << "npuLaunch: '" << kernelName << "' runs on the NPU element-wise, so it reads "
                                    << "another element than " << indexName << " only of an array it does not "
                                    << "write: '" << name << "' is written";
                return mlir::failure();
            }

        if (values.written.size() > 8)
        {
            emitError(location) << TSLANG_CODE(20222) << "npuLaunch: '" << kernelName << "' writes " << values.written.size()
                                << " arrays; a graph gives 8 results at most";
            return mlir::failure();
        }

        // the program: each written array's element i, a result each; its inputs those it reads, renumbered
        std::string program;
        {
            std::vector<bool> made(shared.size(), false);
            std::function<void(const std::string &)> expand = [&](const std::string &tokens) {
                size_t at = 0;
                while (at < tokens.size())
                {
                    auto end = tokens.find(' ', at);
                    if (end == std::string::npos)
                        end = tokens.size();
                    auto token = tokens.substr(at, end - at);
                    at = end + 1;
                    if (token.size() > 1 && token[0] == 'L' && isdigit((unsigned char)token[1]))
                    {
                        auto k = std::stoi(token.substr(1));
                        if (made[k])
                        {
                            program += (program.empty() ? "g" : " g") + std::to_string(k);
                            continue;
                        }

                        expand(shared[k]);
                        made[k] = true;
                        program += " s" + std::to_string(k);
                        continue;
                    }

                    program += (program.empty() ? "" : " ") + token;
                }
            };
            for (auto &name : values.written)
                expand(values.arrays[name]);
        }

        SmallVector<int> inputs; // sources, in the program's input order
        std::string renumbered;
        {
            std::map<int, int> inputOf;
            size_t at = 0;
            while (at < program.size())
            {
                auto end = program.find(' ', at);
                if (end == std::string::npos)
                    end = program.size();
                auto token = program.substr(at, end - at);
                if (token.size() > 1 && token[0] == 'p' && isdigit((unsigned char)token[1]))
                {
                    auto source = std::stoi(token.substr(1));
                    auto [entry, added] = inputOf.try_emplace(source, (int)inputs.size());
                    if (added)
                        inputs.push_back(source);
                    token = "p" + std::to_string(entry->second);
                }

                renumbered += (renumbered.empty() ? "" : " ") + token;
                at = end + 1;
            }
        }

        // the graph the runtime makes of it (NpuRuntime.c): a node for each constant and operation (an input's p<k>
        // and s<k>, g<k> make none), and one more where a condition is a number: 1022 nodes at most, so 490 such
        // tokens; and its text in the graph's key. Refused here rather than when the program runs
        size_t operationCount = 0;
        {
            size_t at = 0;
            while (at < renumbered.size())
            {
                auto end = renumbered.find(' ', at);
                if (end == std::string::npos)
                    end = renumbered.size();
                auto first = renumbered[at];
                auto digit = at + 1 < end && isdigit((unsigned char)renumbered[at + 1]);
                if (!(digit && (first == 'p' || first == 's' || first == 'g')))
                    operationCount++;
                at = end + 1;
            }
        }
        if (operationCount > 490 || renumbered.size() > 12000)
        {
            emitError(location) << TSLANG_CODE(20223) << "npuLaunch: '" << kernelName << "' makes a graph of " << operationCount
                                << " constants and operations; the NPU's takes 490 at most (an unrolled loop grows "
                                   "with each pass)";
            return mlir::failure();
        }

        if (inputs.size() > 32)
        {
            emitError(location) << TSLANG_CODE(20224) << "npuLaunch: '" << kernelName << "' reads " << inputs.size()
                                << " arrays, numbers, shifted arrays and index comparisons; a graph takes 32 inputs "
                                   "at most";
            return mlir::failure();
        }

        // the snippet, as npuRun's: n, the results, then each input - an array of n elements, a number one of 1
        SmallVector<Expression> holes;
        std::string text = "const __n: int = __hole0;\n"
                           "if (__n < 0) throw new RangeError(\"npuLaunch: the number of elements is at least 0\");\n";
        holes.push_back(arguments[1]);
        auto argumentOf = [&](int parameter) { return arguments[parameter + 2]; };
        auto parameterName = [&](int parameter) { return MLIRHelper::getName(kernelParameters[parameter + 1]->name); };
        for (size_t r = 0; r < values.written.size(); r++)
        {
            auto name = values.written[r];
            auto rs = "__r" + std::to_string(r);
            text += "const " + rs + " = __hole" + std::to_string(holes.size()) + ";\n";
            holes.push_back(argumentOf(parameterOf[name]));
            text += "if (" + rs + ".length < __n) throw new RangeError(\"npuLaunch: '" + name + "' has \" + " + rs +
                    ".length + \" elements, n is \" + __n);\n";
        }

        // each array read once (`__a<parameter>`, n elements at least), each number an offset or bound uses
        // (`__v<parameter>`, as numberText names it)
        std::set<int> arraysRead;
        // (an array read through a stride or a gather alone may be shorter, a table: the runtime reads 0 past it)
        std::set<int> arraysChecked;
        for (auto source : inputs)
        {
            auto kind = sources[source].kind;
            arraysRead.insert(sources[source].parameter);
            if (kind == 0 || kind == 2)
                arraysChecked.insert(sources[source].parameter);
            if (kind == 5)
            {
                arraysRead.insert(sources[source].index);
                arraysChecked.insert(sources[source].index);
            }
            if (kind == 6)
                arraysChecked.insert(sources[source].parameter);
            // the int[] and number[] a value or an index is made of (`__a1[__k]`, valueText's)
            auto &made = sources[source].text;
            if (kind == 7 || kind == 8)
                for (auto at = made.find("__a"); at != std::string::npos; at = made.find("__a", at + 3))
                {
                    auto array = atoi(made.c_str() + at + 3);
                    arraysRead.insert(array);
                    // (at i it has n elements; elsewhere the text checks each index)
                    if (made.compare(at, std::to_string(array).size() + 8, "__a" + std::to_string(array) + "[__k]") == 0)
                        arraysChecked.insert(array);
                }
        }
        arraysRead.erase(-1);
        for (auto parameter : arraysRead)
        {
            if (!isArray[parameter] && !indexKind[parameter])
                continue;
            auto as = "__a" + std::to_string(parameter);
            text += "const " + as + " = __hole" + std::to_string(holes.size()) + ";\n";
            holes.push_back(argumentOf(parameter));
            if (arraysChecked.count(parameter))
                text += "if (" + as + ".length < __n) throw new RangeError(\"npuLaunch: '" + parameterName(parameter) +
                        "' has \" + " + as + ".length + \" elements, n is \" + __n);\n";
        }

        // a number argument as the kernel's parameter has it: an int one drops the argument's fraction
        auto declareNumber = [&](const std::string &name, int parameter) {
            auto typeNode = kernelParameters[parameter + 1]->type;
            auto integerType = typeNode ? dyn_cast_or_null<mlir::IntegerType>(getType(typeNode, genContext))
                                        : mlir::IntegerType();
            auto hole = "__hole" + std::to_string(holes.size());
            if (integerType && integerType.getWidth() == 32 && !integerType.isUnsigned())
                text += "const " + name + "i: int = " + hole + ";\nconst " + name + ": number = " + name + "i;\n";
            else
                text += "const " + name + ": number = " + hole + ";\n";
            holes.push_back(argumentOf(parameter));
        };
        for (auto parameter : numbersUsed)
        {
            declareNumber("__v" + std::to_string(parameter), parameter);
        }

        // the numbers the index's values are made of, in the kernel's types (`__p<parameter>`, valueText's)
        std::set<int> valuesUsed;
        for (auto input : inputs)
        {
            auto &source = sources[input];
            if (source.kind != 7 && source.kind != 8 && source.kind != 9)
                continue;
            for (auto at = source.text.find("__p"); at != std::string::npos; at = source.text.find("__p", at + 3))
                valuesUsed.insert(atoi(source.text.c_str() + at + 3));
        }
        for (auto parameter : valuesUsed)
        {
            text += "const __p" + std::to_string(parameter) + ": " +
                    numberTypeText(kernelParameters[parameter + 1]->type) + " = __hole" +
                    std::to_string(holes.size()) + ";\n";
            holes.push_back(argumentOf(parameter));
        }

        std::string calls = "if (__n > 0) {\n__npuRunBegin(\"" + renumbered + "\");\n";
        for (size_t index = 0; index < inputs.size(); index++)
        {
            auto &source = sources[inputs[index]];
            auto as = "__a" + std::to_string(source.parameter);
            switch (source.kind)
            {
            case 0:
                calls += "__npuRunInput(" + as + ", 1, __n, 1, 1, 1, 1);\n";
                break;
            case 1: {
                // (a hole is a declaration's value, as a whole); the runtime keeps the number itself
                auto xs = "__x" + std::to_string(index);
                declareNumber(xs, source.parameter);
                calls += "__npuRunNumber(" + xs + ");\n";
                break;
            }
            case 2:
                calls += "__npuRunWindow(" + as + ", " + source.text + ", __n);\n";
                break;
            case 9:
                calls += "__npuRunNumber(" + source.text + ");\n";
                break;
            case 7:
                calls += "__npuRunValues(__n);\nfor (let __k: int = 0; __k < __n; __k++) __npuRunValue(__k, " +
                         source.text + ");\n";
                break;
            case 8:
                calls += "__npuRunElements(" + as + ", __n);\nfor (let __k: int = 0; __k < __n; __k++) "
                         "__npuRunElement(__k, " + source.text + ");\n";
                break;
            case 4:
                calls += "__npuRunStride(" + as + ", " + source.scale + ", " + source.text + ", __n);\n";
                break;
            case 6:
                calls += "__npuRunIndexMask(" + as + ", " + std::to_string(source.op) + ", " + source.text +
                         ", __n);\n";
                break;
            case 5:
                if (indexKind[source.index])
                    calls += "__npuRunGatherOf(" + as + ", __a" + std::to_string(source.index) + ", " +
                             source.scale + ", " + source.text + ", __n);\n";
                else
                    calls += "__npuRunGather(" + as + ", __a" + std::to_string(source.index) + ", " + source.scale +
                             ", " + source.text + ", __n);\n";
                break;
            default:
                calls += "__npuRunMask(" + std::to_string(source.op) + ", " + source.text + ", __n);\n";
                break;
            }
        }

        for (size_t r = 1; r < values.written.size(); r++)
            calls += "__npuRunOutput(__r" + std::to_string(r) + ");\n";
        text += calls + "__npuRunEnd(__r0);\n}\n";
        return mlirGenGpuSnippet(location, callExpression, npuGroupSafe(text), holes, {}, genContext);
    }

    // gpuMap(a, f), gpuFilter(a, p), gpuFold(kernel, n, combine, ...args), gpuSort(a, compare) and gpuSort(keys,
    // values[, compare]) (docs/gpu.md): snippets (mlirGenGpuSnippet) of arrow kernels (mlirGenGpuArrowLaunch) that
    // have the callbacks as their own constants, so that a kernel calls them as it calls its own functions.
    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuCallbackBuiltin(mlir::Location location, CallExpression callExpression,
                                                                StringRef builtin, const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        auto &arguments = callExpression->arguments;

        auto isCallback = [&](Expression expression) {
            return expression == SyntaxKind::ArrowFunction || expression == SyntaxKind::FunctionExpression ||
                   expression == SyntaxKind::Identifier;
        };

        // the parameters a callback takes: an arrow's, or a function's (by its type)
        auto parameterCount = [&](Expression callback) -> int {
            if (callback == SyntaxKind::ArrowFunction || callback == SyntaxKind::FunctionExpression)
            {
                return (int)callback.as<FunctionLikeDeclarationBase>()->parameters.size();
            }

            auto type = evaluate(callback, genContext);
            if (auto functionType = dyn_cast_or_null<mlir_ts::FunctionType>(type))
            {
                return (int)functionType.getInputs().size();
            }

            return -1;
        };

        // an array of the program's: the type of its elements
        auto elementTypeOf = [&](Expression array) -> mlir::Type {
            auto type = evaluate(array, genContext);
            if (auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(type))
            {
                return arrayType.getElementType();
            }

            if (auto constArrayType = dyn_cast_or_null<mlir_ts::ConstArrayType>(type))
            {
                return mth.wideStorageType(mth.stripLiteralType(constArrayType.getElementType()));
            }

            return mlir::Type();
        };

        auto call = [&](Expression callee, NodeArray<Expression> callArguments) {
            return nf.createCallExpression(callee, undefined, callArguments).as<Expression>();
        };

        if (builtin == "gpuMap" || builtin == "gpuFilter")
        {
            auto usage = builtin == "gpuMap" ? "gpuMap(a, f) takes an array and the function to make each element of "
                                               "the new one from, f(x) or f(x, i)"
                                             : "gpuFilter(a, p) takes an array and the function that says which "
                                               "elements to keep, p(x) or p(x, i)";
            if (arguments.size() != 2 || !isCallback(arguments[1]))
            {
                emitError(location) << TSLANG_CODE(20225) << usage;
                return mlir::failure();
            }

            auto elementType = elementTypeOf(arguments[0]);
            auto count = parameterCount(arguments[1]);
            if (!elementType || count < 1 || count > 2)
            {
                emitError(location) << TSLANG_CODE(20226) << usage;
                return mlir::failure();
            }

            // f(a[0]) (and 0): what the new array holds
            NodeArray<Expression> probeArguments;
            probeArguments.push_back(nf.createElementAccessExpression(arguments[0], nf.createNumericLiteral(S("0"))));
            if (count == 2)
            {
                probeArguments.push_back(nf.createNumericLiteral(S("0")));
            }

            auto resultType = evaluate(call(nf.createParenthesizedExpression(arguments[1]), probeArguments), genContext);
            if (!resultType)
            {
                emitError(location) << TSLANG_CODE(20227) << usage;
                return mlir::failure();
            }

            resultType = mth.wideStorageType(mth.stripLiteralType(resultType));

            // -mm=own: a map to numbers, or to objects of an object type: the copy back makes each object of what the
            // kernel wrote into its empty slot, and the new array owns it; or to a class's objects (#1448), which the
            // CPU makes, so the new array owns them, and into which the kernel copies each value's fields
            if (compileOptions.memoryModel == MemoryModelOwn && builtin == "gpuMap" &&
                mth.ownsHeapMemory(location, resultType) && !isa<mlir_ts::ObjectType>(resultType) &&
                !isa<mlir_ts::ClassType>(resultType))
            {
                emitError(location) << TSLANG_CODE(20228) << "gpuMap's function returns a number, an integer, a float or a boolean under "
                                       "-mm=own, not '"
                                    << to_print(resultType) << "'";
                return mlir::failure();
            }

            // only its type is wanted (evaluate, as for gpuMap(gpuMap(a, f), g)'s argument): no snippet, whose
            // variables' releases would outlive the evaluation's code
            if (genContext.funcOp && genContext.funcOp == tempFuncOp)
            {
                if (builtin == "gpuFilter" && !isa<mlir_ts::BooleanType>(resultType))
                {
                    return mlir::failure();
                }

                auto arrayType = mlir_ts::ArrayType::get(builtin == "gpuMap" ? resultType : elementType);
                return V(builder.create<mlir_ts::UndefOp>(location, arrayType));
            }

            // a map to class objects (#1448): the result's objects made on the CPU first, each value's fields copied
            // into its own
            auto classResult = builtin == "gpuMap" && isa<mlir_ts::ClassType>(resultType);
            if (classResult && mlir::failed(gpuResultClass(location, mlir::cast<mlir_ts::ClassType>(resultType), builtin)))
            {
                return mlir::failure();
            }

            auto blanks = std::string(classResult ? "for (let __b: int = 0; __b < __n; __b++) __result[__b] = "
                                                    "__gpuBlank(__result);\n"
                                                  : "");
            auto putResult = [&](const std::string &place, const std::string &value) {
                return classResult ? "__gpuCopyFields(" + place + ", " + value + ");\n"
                                   : place + " = " + value + ";\n";
            };

            // a chain written as one expression, gpuMap(gpuFilter(gpuMap(a, f), p), g): its maps are one kernel, or,
            // with a filter, its two kernels have the maps before the filter and those after it, and the arrays
            // between are not made. A chain has one filter at most: after one, an index is the place in the
            // filtered array, which a second filter's marks do not know.
            struct GpuChainStage
            {
                bool filter;
                Expression callback;
                int count;
                // a map's: what it makes; a filter's: what it keeps
                mlir::Type type;
            };

            std::vector<GpuChainStage> stages{
                {builtin == "gpuFilter", arguments[1], count, builtin == "gpuFilter" ? elementType : resultType}};
            auto filters = builtin == "gpuFilter" ? 1 : 0;
            Expression chainSource = arguments[0];
            while (chainSource == SyntaxKind::CallExpression)
            {
                auto inner = chainSource.as<CallExpression>();
                if (inner->expression != SyntaxKind::Identifier)
                {
                    break;
                }

                auto innerName = MLIRHelper::getName(inner->expression.as<Identifier>());
                auto innerFilter = innerName == "gpuFilter";
                auto &innerArguments = inner->arguments;
                if ((innerName != "gpuMap" && !innerFilter) || innerArguments.size() != 2 ||
                    !isCallback(innerArguments[1]) || (innerFilter && filters > 0))
                {
                    break;
                }

                auto innerElement = elementTypeOf(innerArguments[0]);
                auto innerCount = parameterCount(innerArguments[1]);
                if (!innerElement || innerCount < 1 || innerCount > 2)
                {
                    break;
                }

                NodeArray<Expression> innerProbe;
                innerProbe.push_back(
                    nf.createElementAccessExpression(innerArguments[0], nf.createNumericLiteral(S("0"))));
                if (innerCount == 2)
                {
                    innerProbe.push_back(nf.createNumericLiteral(S("0")));
                }

                auto innerResult =
                    evaluate(call(nf.createParenthesizedExpression(innerArguments[1]), innerProbe), genContext);
                if (!innerResult)
                {
                    break;
                }

                innerResult = mth.wideStorageType(mth.stripLiteralType(innerResult));
                if (innerFilter && !isa<mlir_ts::BooleanType>(innerResult))
                {
                    // (its own call says so)
                    break;
                }

                // a map to class objects inside the chain: its own call, which makes them (a fused kernel's value
                // between stages would be an object the thread made, kept in an array)
                if (!innerFilter && isa<mlir_ts::ClassType>(innerResult))
                {
                    break;
                }

                stages.push_back({innerFilter, innerArguments[1], innerCount, innerFilter ? innerElement : innerResult});
                filters += innerFilter ? 1 : 0;
                chainSource = innerArguments[0];
            }

            if (stages.size() > 1)
            {
                std::reverse(stages.begin(), stages.end());
                std::vector<Expression> holes{chainSource};
                std::vector<std::pair<std::string, mlir::Type>> types;
                auto filterAt = -1;
                for (auto index = 0; index < (int)stages.size(); index++)
                {
                    holes.push_back(stages[index].callback);
                    types.push_back({"T" + std::to_string(index), stages[index].type});
                    if (stages[index].filter)
                    {
                        filterAt = index;
                    }
                }

                // the stages from `from` up to `to`, each value of the type its unfused array has
                auto applied = [&](int from, int to, std::string value, const std::string &index, std::string &code) {
                    for (auto at = from; at < to; at++)
                    {
                        auto number = std::to_string(at);
                        code += "        const __f" + number + " = __hole" + std::to_string(at + 1) + ";\n";
                        code += "        const __v" + number + ": __T" + number + " = __f" + number + "(" + value +
                                (stages[at].count == 2 ? ", " + index : std::string()) + ");\n";
                        value = "__v" + number;
                    }

                    return value;
                };

                auto last = "__T" + std::to_string(stages.size() - 1);
                std::string text = "const __src = __hole0;\nconst __n: int = __src.length;\n";
                if (filterAt < 0)
                {
                    std::string body;
                    auto value = applied(0, (int)stages.size(), "__src[__i]", "__i", body);
                    text += "const __result: " + last + "[] = [];\n__result.length = __n;\n" + blanks +
                            "if (__n > 0) {\n"
                            "    gpuLaunch((__i: int) => {\n" +
                            body + "        " + putResult("__result[__i]", value) + "    }, __n);\n}\n";
                }
                else
                {
                    auto filterNumber = std::to_string(filterAt);
                    std::string marks;
                    auto kept = applied(0, filterAt, "__src[__i]", "__i", marks);
                    marks += "        const __f" + filterNumber + " = __hole" + std::to_string(filterAt + 1) + ";\n";
                    // the value the filter is given, for the second kernel: the maps before it run once
                    auto middle = filterAt > 0;
                    if (middle)
                    {
                        marks += "        __mid[__i] = " + kept + ";\n";
                    }

                    marks += "        __keep[__i] = __f" + filterNumber + "(" + kept +
                             (stages[filterAt].count == 2 ? ", __i" : "") + ") ? 1 : 0;\n";

                    std::string places;
                    auto value = applied(filterAt + 1, (int)stages.size(), middle ? "__mid[__i]" : "__src[__i]",
                                         "__before", places);
                    text += "const __keep: int[] = [];\n__keep.length = __n;\n";
                    if (middle)
                    {
                        text += "const __mid: __T" + filterNumber + "[] = [];\n__mid.length = __n;\n";
                    }

                    text += "const __result: " + last + "[] = [];\n__result.length = __n;\n" + blanks +
                            "if (__n > 0) {\n"
                            "    __gpuBatch(() => {\n"
                            "    gpuLaunch((__i: int) => {\n" +
                            marks +
                            "    }, __n);\n"
                            "    gpuScan(__keep);\n"
                            "    gpuLaunch((__i: int) => {\n"
                            "        const __before: int = __i > 0 ? __keep[__i - 1] : 0;\n"
                            "        if (__keep[__i] == __before) return;\n" +
                            places + "        " + putResult("__result[__before]", value) +
                            "    }, __n);\n    });\n"
                            "    __gpuBack(__keep);\n    __gpuBack(__result);\n"
                            "    __result.length = __keep[__n - 1];\n} else {\n    __result.length = 0;\n}\n";
                }

                return mlirGenGpuSnippet(location, callExpression, text, holes, types, genContext);
            }

            auto args = count == 2 ? std::string("__src[__i], __i") : std::string("__src[__i]");
            if (builtin == "gpuMap")
            {
                auto source = R"(
const __src = __hole0;
const __n: int = __src.length;
const __result: __R[] = [];
__result.length = __n;
BLANKSif (__n > 0) {
    gpuLaunch((__i: int) => {
        const __f = __hole1;
        PUT
    }, __n);
}
)";
                auto text = std::string(source);
                text.replace(text.find("PUT"), 3, putResult("__result[__i]", "__f(ARGS)"));
                text.replace(text.find("ARGS"), 4, args);
                text.replace(text.find("BLANKS"), 6, blanks);
                return mlirGenGpuSnippet(location, callExpression, text, {arguments[0], arguments[1]},
                                         {{"R", resultType}}, genContext);
            }

            if (!isa<mlir_ts::BooleanType>(resultType))
            {
                emitError(location) << TSLANG_CODE(20229) << "gpuFilter's function says which elements to keep: it returns a boolean, not '"
                                    << to_print(resultType) << "'";
                return mlir::failure();
            }

            // which to keep (1), their places (a scan of those), and each kept one at its place
            auto source = R"(
const __src = __hole0;
const __n: int = __src.length;
const __keep: int[] = [];
__keep.length = __n;
const __result: __T[] = [];
__result.length = __n;
if (__n > 0) {
    __gpuBatch(() => {
        gpuLaunch((__i: int) => {
            const __p = __hole1;
            __keep[__i] = __p(ARGS) ? 1 : 0;
        }, __n);
        gpuScan(__keep);
        gpuLaunch((__i: int) => {
            const __before: int = __i > 0 ? __keep[__i - 1] : 0;
            if (__keep[__i] != __before) __result[__before] = __src[__i];
        }, __n);
    });
    // in a batch of the caller's (gpuBatch, or launches in a row), whose end is not this one's: __keep and
    // __result are the CPU's again before it reads and sizes them
    __gpuBack(__keep);
    __gpuBack(__result);
    __result.length = __keep[__n - 1];
} else {
    __result.length = 0;
}
)";
            auto text = std::string(source);
            text.replace(text.find("ARGS"), 4, args);
            return mlirGenGpuSnippet(location, callExpression, text, {arguments[0], arguments[1]},
                                     {{"T", elementType}}, genContext);
        }

        if (builtin == "gpuFold")
        {
            auto usage = "gpuFold(kernel, n, combine, ...args) takes a kernel that returns a value for each index, "
                         "their count, and the function that combines two of them, combine(a, b)";
            if (arguments.size() < 3 || !isCallback(arguments[0]) || !isCallback(arguments[2]) ||
                parameterCount(arguments[2]) != 2)
            {
                emitError(location) << TSLANG_CODE(20230) << usage;
                return mlir::failure();
            }

            // the kernel as a function of the index: an arrow's own, or a @kernel function's with the arguments,
            // which are the program's (each a variable of the snippet's, made on the CPU)
            NodeArray<Statement> argumentStatements;
            std::vector<Expression> holes{arguments[1], undefined, arguments[2]};
            std::string argumentsSource;
            Expression kernel = arguments[0];
            if (arguments[0] == SyntaxKind::Identifier)
            {
                NodeArray<Expression> kernelArguments;
                auto index = nf.createIdentifier(S(".j"));
                kernelArguments.push_back(index);
                for (size_t argument = 3; argument < arguments.size(); argument++)
                {
                    auto name = ".arg" + std::to_string(argument - 3);
                    argumentsSource += "const __arg" + std::to_string(argument - 3) + " = __hole" +
                                       std::to_string(holes.size()) + ";\n";
                    holes.push_back(arguments[argument]);
                    kernelArguments.push_back(nf.createIdentifier(stows(name)));
                }

                NodeArray<ParameterDeclaration> parameters;
                parameters.push_back(nf.createParameterDeclaration(undefined, undefined, index, undefined,
                                                                   nf.createTypeReferenceNode(nf.createIdentifier(S("int")))));
                kernel = nf.createArrowFunction(undefined, undefined, parameters, undefined,
                                                nf.createToken(SyntaxKind::EqualsGreaterThanToken),
                                                call(arguments[0], kernelArguments));
            }
            else if (arguments.size() > 3)
            {
                emitError(location) << TSLANG_CODE(20231) << "gpuFold's arrow kernel takes no arguments: it uses the variables it needs";
                return mlir::failure();
            }

            holes[1] = kernel;
            NodeArray<Expression> probeArguments;
            probeArguments.push_back(nf.createNumericLiteral(S("0")));
            auto resultType = evaluate(call(nf.createParenthesizedExpression(kernel), probeArguments), genContext);
            if (!resultType)
            {
                emitError(location) << TSLANG_CODE(20232) << usage;
                return mlir::failure();
            }

            resultType = mth.wideStorageType(mth.stripLiteralType(resultType));
            // a value of a class (#1448): the buffers' objects made on the CPU first, each value's fields copied into
            // one, as gpuMap's
            auto classResult = isa<mlir_ts::ClassType>(resultType);
            if (classResult && mlir::failed(gpuResultClass(location, mlir::cast<mlir_ts::ClassType>(resultType), builtin)))
            {
                return mlir::failure();
            }

            if (!classResult && !gpuElementSize(resultType))
            {
                emitError(location) << TSLANG_CODE(20233) << "gpuFold's kernel returns a number, an integer, a float, a boolean, or a tuple "
                                       "or object type of those, not '"
                                    << to_print(resultType) << "'";
                return mlir::failure();
            }

            // each of at most 65536 threads folds a run of indices in order, then pairs side by side are combined,
            // a launch for each level, the earlier one of each pair first: the order of the indices is kept, and
            // the pairs are the same each run
            auto source = std::string(R"(
const __n: int = __hole0;
ARGUMENTS
if (__n <= 0) throw new TypeError("gpuFold of no indices has no value: n is 0");
const __most: int = 65536;
const __runs: int = __n < __most ? __n : __most;
const __run: int = Math.ceil(__n / __runs);
const __threads: int = Math.ceil(__n / __run);
let __from: __R[] = [];
__from.length = __threads;
let __to: __R[] = [];
__to.length = (__threads + 1) >> 1;
let __len: int = __threads;
let __phase: int = 0;
__gpuBatch(() => {
    while (true) {
        const __count: int = __phase == 0 ? __threads : (__len + 1) >> 1;
        const __pairs: int = __len;
        const __first = __phase == 0;
        const __in = __from;
        const __out = __to;
        gpuLaunch((__t: int) => {
            const __k = __hole1;
            const __c = __hole2;
            if (__first) {
                const __start: int = __t * __run;
                const __end: int = __start + __run < __n ? __start + __run : __n;
                let __acc = __k(__start);
                for (let __j: int = __start + 1; __j < __end; __j++) __acc = __c(__acc, __k(__j));
                __in[__t] = __acc;
            } else {
                __out[__t] = 2 * __t + 1 < __pairs ? __c(__in[2 * __t], __in[2 * __t + 1]) : __in[2 * __t];
            }
        }, __count);
        if (__phase == 0) {
            __phase = 1;
        } else {
            __from = __out;
            __to = __in;
            __len = __count;
        }
        if (__len <= 1) break;
    }
});
// in a batch of the caller's, whose end is not this one's: the folded value is the CPU's again before it reads it
__gpuBack(__from);
const __result = __from[0];
)");
            if (classResult)
            {
                auto replace = [&](StringRef what, StringRef with) {
                    auto at = source.find(what.str());
                    assert(at != std::string::npos);
                    source.replace(at, what.size(), with.str());
                };
                replace("let __len: int = __threads;\n",
                        "for (let __b: int = 0; __b < __threads; __b++) __from[__b] = __gpuBlank(__from);\n"
                        "for (let __b: int = 0; __b < __to.length; __b++) __to[__b] = __gpuBlank(__to);\n"
                        "let __len: int = __threads;\n");
                replace("__in[__t] = __acc;", "__gpuCopyFields(__in[__t], __acc);");
                replace("__out[__t] = 2 * __t + 1 < __pairs ? __c(__in[2 * __t], __in[2 * __t + 1]) : __in[2 * __t];",
                        "__gpuCopyFields(__out[__t], 2 * __t + 1 < __pairs ? __c(__in[2 * __t], __in[2 * __t + 1]) "
                        ": __in[2 * __t]);");
                // the folded value's fields come back as a tuple of numbers, into a new object: a batch of the
                // caller's keeps the buffers' objects on the GPU until it ends
                replace("__gpuBack(__from);\nconst __result = __from[0];\n",
                        "const __last: __F[] = [];\n"
                        "__last.length = 1;\n"
                        "const __top = __from;\n"
                        "gpuLaunch((__t: int) => {\n"
                        "    __last[0] = __gpuFieldsOf(__top[0]);\n"
                        "}, 1);\n"
                        "__gpuBack(__last);\n"
                        "const __result = __gpuBlank(__from);\n"
                        "__gpuFieldsInto(__result, __last[0]);\n");
            }

            // -mm=own: two buffers that stay where they are, and which one holds the values so far (the swap of
            // `__from` and `__to` gives an owning local what another owns). A value of a number type is read out of
            // the buffer; an object type's moves out of it (`pop`), so the result owns it and the buffers free the rest
            if (compileOptions.memoryModel == MemoryModelOwn)
            {
                auto ownsObject = mth.ownsHeapMemory(location, resultType);
                if (ownsObject && !isa<mlir_ts::ObjectType>(resultType) && !classResult)
                {
                    emitError(location) << TSLANG_CODE(20234) << "gpuFold's value is a number, an integer, a float, a boolean, an object type "
                                           "of those or a class under -mm=own, not '"
                                        << to_print(resultType) << "'";
                    return mlir::failure();
                }

                auto loop = source.find("let __from: __R[] = [];");
                source = source.substr(0, loop) + R"(const __bufA: __R[] = [];
__bufA.length = __threads;
const __bufB: __R[] = [];
__bufB.length = (__threads + 1) >> 1;
let __len: int = __threads;
let __phase: int = 0;
let __inA: boolean = true;
while (true) {
    const __count: int = __phase == 0 ? __threads : (__len + 1) >> 1;
    const __pairs: int = __len;
    const __first = __phase == 0;
    const __fromA = __inA;
    gpuLaunch((__t: int) => {
        const __k = __hole1;
        const __c = __hole2;
        if (__first) {
            const __start: int = __t * __run;
            const __end: int = __start + __run < __n ? __start + __run : __n;
            let __acc = __k(__start);
            for (let __j: int = __start + 1; __j < __end; __j++) __acc = __c(__acc, __k(__j));
            __bufA[__t] = __acc;
        } else if (__fromA) {
            __bufB[__t] = 2 * __t + 1 < __pairs ? __c(__bufA[2 * __t], __bufA[2 * __t + 1]) : __bufA[2 * __t];
        } else {
            __bufA[__t] = 2 * __t + 1 < __pairs ? __c(__bufB[2 * __t], __bufB[2 * __t + 1]) : __bufB[2 * __t];
        }
    }, __count);
    if (__phase == 0) {
        __phase = 1;
    } else {
        __inA = !__inA;
        __len = __count;
    }
    if (__len <= 1) break;
}
__gpuBack(__bufA);
__gpuBack(__bufB);
const __result = __inA ? __bufA[0] : __bufB[0];
)";
                if (classResult)
                {
                    // a class's values (#1448): the buffers own objects the CPU makes, the kernel copies each value's
                    // fields into one, and the folded value's fields come back into a new object, as under gc
                    auto replace = [&](StringRef what, StringRef with) {
                        auto at = source.find(what.str());
                        assert(at != std::string::npos);
                        source.replace(at, what.size(), with.str());
                    };
                    replace("let __len: int = __threads;\n",
                            "for (let __b: int = 0; __b < __threads; __b++) __bufA[__b] = __gpuBlank(__bufA);\n"
                            "for (let __b: int = 0; __b < __bufB.length; __b++) __bufB[__b] = __gpuBlank(__bufB);\n"
                            "let __len: int = __threads;\n");
                    // the slot is the run's accumulator, and each pair is copied on its own path: no value moves
                    // between locals or merges from branches, which -mm=own would have to own (a kernel frees nothing)
                    replace("let __acc = __k(__start);\n"
                            "            for (let __j: int = __start + 1; __j < __end; __j++) __acc = __c(__acc, __k(__j));\n"
                            "            __bufA[__t] = __acc;",
                            "__gpuCopyFields(__bufA[__t], __k(__start));\n"
                            "            for (let __j: int = __start + 1; __j < __end; __j++) "
                            "__gpuCopyFields(__bufA[__t], __c(__bufA[__t], __k(__j)));");
                    replace("__bufB[__t] = 2 * __t + 1 < __pairs ? __c(__bufA[2 * __t], __bufA[2 * __t + 1]) : "
                            "__bufA[2 * __t];",
                            "if (2 * __t + 1 < __pairs) __gpuCopyFields(__bufB[__t], __c(__bufA[2 * __t], "
                            "__bufA[2 * __t + 1]));\n"
                            "            else __gpuCopyFields(__bufB[__t], __bufA[2 * __t]);");
                    replace("__bufA[__t] = 2 * __t + 1 < __pairs ? __c(__bufB[2 * __t], __bufB[2 * __t + 1]) : "
                            "__bufB[2 * __t];",
                            "if (2 * __t + 1 < __pairs) __gpuCopyFields(__bufA[__t], __c(__bufB[2 * __t], "
                            "__bufB[2 * __t + 1]));\n"
                            "            else __gpuCopyFields(__bufA[__t], __bufB[2 * __t]);");
                    replace("__gpuBack(__bufA);\n__gpuBack(__bufB);\nconst __result = __inA ? __bufA[0] : __bufB[0];\n",
                            "const __last: __F[] = [];\n"
                            "__last.length = 1;\n"
                            "const __lastA = __inA;\n"
                            "gpuLaunch((__t: int) => {\n"
                            "    __last[0] = __lastA ? __gpuFieldsOf(__bufA[0]) : __gpuFieldsOf(__bufB[0]);\n"
                            "}, 1);\n"
                            "__gpuBack(__last);\n"
                            "const __result = __gpuBlank(__bufA);\n"
                            "__gpuFieldsInto(__result, __last[0]);\n");
                }
                else if (ownsObject)
                {
                    auto last = source.rfind("const __result = ");
                    source = source.substr(0, last) + R"(if (!__inA) {
    __bufB.length = 1;
    __bufA.length = 0;
    __bufA.push(__bufB.pop());
}
__bufA.length = 1;
const __result: __R = __bufA.pop();
)";
                }
            }

            source.replace(source.find("ARGUMENTS"), 9, argumentsSource);
            std::vector<std::pair<std::string, mlir::Type>> types{{"R", resultType}};
            if (classResult)
                types.push_back({"F", gpuClassFieldsTuple(mlir::cast<mlir_ts::ClassType>(resultType))});
            return mlirGenGpuSnippet(location, callExpression, source, holes, types, genContext);
        }

        // gpuSort(a, compare), gpuSort(keys, values), gpuSort(keys, values, compare): the order of the indices is
        // sorted on the GPU (a bitonic network of all-ascending steps: a pair past the end is not compared, as if
        // it held what sorts last), the ties by their index, so the sort is stable; the CPU then puts the elements
        // in that order
        auto usage = "gpuSort(a, compare) takes an array and compare(x, y), negative for x first (as Array's sort); "
                     "gpuSort(keys, values) sorts keys and moves values with them";
        auto withValues = arguments.size() >= 2 && !(arguments[1] == SyntaxKind::ArrowFunction ||
                                                     arguments[1] == SyntaxKind::FunctionExpression);
        auto compareAt = withValues ? 2 : 1;
        if (arguments.size() < 2 || arguments.size() > 3 || (!withValues && arguments.size() != 2) ||
            ((int)arguments.size() > compareAt && parameterCount(arguments[compareAt]) != 2))
        {
            emitError(location) << TSLANG_CODE(20235) << usage;
            return mlir::failure();
        }

        auto elementType = elementTypeOf(arguments[0]);
        if (!elementType)
        {
            emitError(location) << TSLANG_CODE(20236) << usage;
            return mlir::failure();
        }

        std::vector<Expression> holes{arguments[0]};
        std::string compareSource;
        if ((int)arguments.size() > compareAt)
        {
            holes.push_back(arguments[compareAt]);
            compareSource = "const __compare = __hole1;\n            const __c: number = __compare(__y, __x);\n"
                            "            const __swap = __c < 0 || (__c == 0 && __iy < __ix);";
        }
        else
        {
            // keys' own order, as gpuSort(a)'s: NaN last, -0 before 0
            holes.push_back(arguments[0]);
            auto isFloat = isa<mlir_ts::NumberType>(elementType) || isa<mlir::FloatType>(elementType);
            if (!isFloat && !isa<mlir::IntegerType>(elementType))
            {
                emitError(location) << TSLANG_CODE(20237) << "gpuSort(keys, values) sorts keys of numbers, floats or integers by their "
                                       "order, not '"
                                    << to_print(elementType) << "': give it compare(x, y) too";
                return mlir::failure();
            }

            compareSource = isFloat ? "const __before = __x != __x ? false : __y != __y ? true : __x < __y ? true : "
                                      "__x == 0 && __y == 0 ? 1 / __x < 0 && 1 / __y > 0 : false;\n"
                                      "            const __after = __y != __y ? false : __x != __x ? true : __y < __x "
                                      "? true : __x == 0 && __y == 0 ? 1 / __y < 0 && 1 / __x > 0 : false;\n"
                                      "            const __swap = __after || (!__before && __iy < __ix);"
                                    : "const __swap = __y < __x || (__y == __x && __iy < __ix);";
        }

        std::string valuesSource;
        if (withValues)
        {
            holes.push_back(arguments[1]);
            valuesSource = R"(
const __values = __hole2;
if (__values.length != __n) throw new RangeError("gpuSort(keys, values): values has not as many elements as keys");
)";
        }

        auto source = std::string(R"(
const __a = __hole0;
const __n: int = __a.length;
VALUES
if (__n > 1) {
    const __order: int[] = [];
    __order.length = __n;
    for (let __i: int = 0; __i < __n; __i++) __order[__i] = __i;
    let __size: int = 1;
    let __levels: int = 0;
    while (__size < __n) {
        __size = __size * 2;
        __levels++;
    }
    __gpuBatch(() => {
        for (let __k: int = 2; __k <= __size; __k = __k * 2) {
            for (let __j: int = __k >> 1; __j > 0; __j = __j >> 1) {
                const __flip = __j == __k >> 1;
                const __width: int = __j;
                const __block: int = __k;
                gpuLaunch((__t: int) => {
                    const __low: int = __t % __width;
                    const __start: int = (__t - __low) * 2;
                    const __at: int = __start + __low;
                    const __with: int = __flip ? __start + __block - 1 - __low : __at + __width;
                    if (__with < __n) {
                        const __ix: int = __order[__at];
                        const __iy: int = __order[__with];
                        const __x = __a[__ix];
                        const __y = __a[__iy];
                        COMPARE
                        if (__swap) {
                            __order[__at] = __iy;
                            __order[__with] = __ix;
                        }
                    }
                }, __size >> 1);
            }
        }
    });
    PERMUTE
}
)");
        // in a batch of the caller's, whose end is not this one's: the order, and the elements (which the caller's
        // launches may have written on the GPU), are the CPU's again before it reads and moves them; the next launch
        // copies them in again
        std::string permute = "__gpuBack(__order);\n    __gpuBack(__a);\n"
                              "    const __copy: __T[] = [];\n    __copy.length = __n;\n"
                              "    for (let __i: int = 0; __i < __n; __i++) __copy[__i] = __a[__i];\n"
                              "    for (let __i: int = 0; __i < __n; __i++) __a[__i] = __copy[__order[__i]];";
        std::vector<std::pair<std::string, mlir::Type>> types{{"T", elementType}};
        if (withValues)
        {
            auto valuesType = elementTypeOf(arguments[1]);
            if (!valuesType)
            {
                emitError(location) << TSLANG_CODE(20238) << usage;
                return mlir::failure();
            }

            types.push_back({"V", valuesType});
            permute += "\n    __gpuBack(__values);\n    const __valuesCopy: __V[] = [];\n    __valuesCopy.length = __n;\n"
                       "    for (let __i: int = 0; __i < __n; __i++) __valuesCopy[__i] = __values[__i];\n"
                       "    for (let __i: int = 0; __i < __n; __i++) __values[__i] = __valuesCopy[__order[__i]];";
        }

        // -mm=own: in place, by the runtime: a copy holds each element twice, which own refuses for objects
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            permute = "__gpuBack(__order);\n    __gpuBack(__a);\n    __gpuPermute(__a, __order);";
            if (withValues)
            {
                permute += "\n    __gpuBack(__values);\n    __gpuPermute(__values, __order);";
            }
        }

        source.replace(source.find("VALUES"), 6, valuesSource);
        source.replace(source.find("COMPARE"), 7, compareSource);
        source.replace(source.find("PERMUTE"), 7, permute);
        return mlirGenGpuSnippet(location, callExpression, source, holes, types, genContext);
    }

    // A @kernel function given a callback for a parameter of a function type (`gpuLaunch(apply, n, a, (x) => x * 2)`
    // for `apply(i: int, a: number[], f: (x: number) => number)`): a kernel of its own for the call, an arrow
    // (mlirGenGpuArrowLaunch) whose parameters are the kernel's but those, which are its constants, the callbacks
    // given: the GPU calls them as its own functions
    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuKernelWithCallbacks(mlir::Location location,
                                                                    CallExpression callExpression,
                                                                    FunctionDeclaration kernel,
                                                                    const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        auto &arguments = callExpression->arguments;
        size_t indexCount = 1;
        if (arguments.size() >= 2 && arguments[1] == SyntaxKind::ArrayLiteralExpression)
        {
            indexCount = arguments[1].as<ArrayLiteralExpression>()->elements.size();
        }

        NodeArray<ParameterDeclaration> parameters;
        NodeArray<Statement> statements;
        NodeArray<Expression> launchArguments;
        launchArguments.push_back(undefined);
        launchArguments.push_back(arguments[1]);
        for (auto [index, parameter] : llvm::enumerate(kernel->parameters))
        {
            if (index < indexCount)
            {
                parameters.push_back(parameter);
                continue;
            }

            auto argumentIndex = index - indexCount + 2;
            if (argumentIndex >= arguments.size())
            {
                break;
            }

            if (parameter->type == SyntaxKind::FunctionType)
            {
                NodeArray<VariableDeclaration> declarations;
                // (no type written: one makes the callback a value of that type, a closure, which the GPU would call
                // through a pointer; as it is, it is the kernel's own function)
                declarations.push_back(nf.createVariableDeclaration(parameter->name, undefined, undefined,
                                                                    arguments[argumentIndex]));
                statements.push_back(nf.createVariableStatement(
                    undefined, nf.createVariableDeclarationList(declarations, NodeFlags::Const)));
                continue;
            }

            parameters.push_back(parameter);
            launchArguments.push_back(arguments[argumentIndex]);
        }

        for (auto statement : kernel->body.as<ts::Block>()->statements)
        {
            statements.push_back(statement);
        }

        auto arrow = nf.createArrowFunction(undefined, undefined, parameters, kernel->type,
                                            nf.createToken(SyntaxKind::EqualsGreaterThanToken),
                                            nf.createBlock(statements, true));
        arrow->pos = callExpression->pos;
        arrow->_end = callExpression->_end;
        launchArguments[0] = arrow;
        auto launch = nf.createCallExpression(callExpression->expression, undefined, launchArguments);
        launch->pos = callExpression->pos;
        launch->_end = callExpression->_end;

        // the kernel's own functions (an arrow in it) are named for the call too: they are made again here
        // (they are written where the kernel is, not in the call)
        SourceCopyScope copyScope(*this, ".gpu_with_" + std::to_string(callExpression->pos) + "_" + std::to_string(callExpression->_end),
                                  undefined);
        return mlirGenGpuArrowLaunch(location, launch.as<CallExpression>(), genContext);
    }

    // `gpuLaunch(kernel, n, ...args)` (GPU prototype): runs `kernel(i, ...args)` for i in [0, n) on the GPU. The
    // kernel is a `@kernel` function whose first parameter is the thread's index. The call here is to a
    // declared stub, `__tslang_gpu_launch|<kernel>|<kinds>(kernel, n, args...)`, which tslang/gpu.cpp (at the LLVM level) turns into
    // a call of the runtime's launcher, after it compiled the kernel for the GPU (PTX, or an AMD code object). The kinds, one per
    // argument, are what the runtime needs to know to copy it: an array's element size, or 0 (i32), -1 (f64),
    // -2 (i64) for a scalar.
    //
    // `gpuReduce(kernel, n, ...args)`: the sum of `kernel(i, ...args)` for i in [0, n), a kernel that returns a number
    // (`number`, `float` or an integer) adding it up on the GPU. The stub is `__tslang_gpu_reduce|<kernel>|<kinds>`,
    // returning the sum; gpu.cpp gives the kernel a second entry for it. `gpuMin` and `gpuMax` (`reduceBuiltin`) are
    // the least and the greatest of them, as Math.min and Math.max have them (a NaN gives NaN; of none, Infinity and
    // -Infinity), their stubs `__tslang_gpu_reduce_min|` and `__tslang_gpu_reduce_max|`.
    //
    // `gpuLaunch(kernel, [w, h], ...args)` and `[w, h, d]` (mlirGen(CallExpression) gives the extents as operands
    // after the kernel, `dimensions` of them): `kernel(x, y, ...args)` (and z) for every x < w, y < h, as a flat
    // launch of w * h threads whose entry works out x and y. The stub is `__tslang_gpu_launch2|...` (and 3).
    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuLaunch(mlir::Location location, SmallVector<mlir::Value, 4> &operands,
                                                       bool reduce,
                                                       const GenContext &genContext, unsigned dimensions,
                                                       StringRef reduceBuiltin)
    {
        auto builtin = reduce ? reduceBuiltin.str() : std::string("gpuLaunch");
        auto sum = reduceBuiltin == "gpuReduce";
        SmallVector<std::pair<mlir::Value, mlir::Value>> gpuHolds;
        SmallVector<mlir::Value> gpuKeeps;
        // what the reduction does, for its errors
        auto reduces = sum ? "adds up" : reduceBuiltin == "gpuMin" ? "takes the least of" : "takes the greatest of";

        if (operands.size() < 1 + dimensions)
        {
            emitError(location) << TSLANG_CODE(20239) << builtin << "(kernel, n, ...args) needs a kernel and " << (reduce ? "a count" : "a thread count");
            return mlir::failure();
        }

        if (reduce && dimensions > 1)
        {
            emitError(location) << TSLANG_CODE(20240) << builtin << " takes a count, not a grid: " << builtin << "(kernel, n, ...args)";
            return mlir::failure();
        }

        auto symbolRefOp = operands[0].getDefiningOp<mlir_ts::SymbolRefOp>();
        auto kernelType = dyn_cast<mlir_ts::FunctionType>(operands[0].getType());
        if (!symbolRefOp || !kernelType)
        {
            emitError(location) << TSLANG_CODE(20241) << builtin << "'s first argument must name a @kernel function";
            return mlir::failure();
        }

        auto kernelName = symbolRefOp.getIdentifier();
        if (auto kernelOp = theModule.lookupSymbol<mlir_ts::FuncOp>(kernelName))
        {
            if (!kernelOp->hasAttr("tslang.gpu_kernel"))
            {
                emitError(location) << TSLANG_CODE(20242) << "'" << kernelName << "' is not a @kernel function";
                return mlir::failure();
            }

            // a block of 2 or 3 dimensions tiles a grid of as many (a block of one is any launch's); gpuReduce's
            // blocks are its own (tslang/gpu.cpp checks the same for a kernel not generated yet)
            if (auto block = kernelOp->getAttrOfType<mlir::StringAttr>("tslang.gpu_block"))
            {
                if (block.getValue() == "?")
                {
                    emitError(location) << TSLANG_CODE(20243) << "'" << kernelName
                                             << "' has a block that is not one: @kernel({ block: n }), { block: [x, "
                                                "y] } or { block: [x, y, z] }, constants, 1024 threads at most (z 64 "
                                                "at most)";
                    return mlir::failure();
                }

                auto blockDimensions = (unsigned)block.getValue().count(',') + 1;
                if (reduce)
                {
                    emitError(location) << TSLANG_CODE(20244) << builtin << " runs '"
                        << kernelName << "' in blocks of its own: give it no { block } (gpuLaunch takes one)";
                    return mlir::failure();
                }

                if (blockDimensions > 1 && blockDimensions != dimensions)
                {
                    emitError(location) << TSLANG_CODE(20245) << "'" << kernelName << "' has a block of " << blockDimensions
                                             << " dimensions ([" << block.getValue() << "]), which tiles a grid of "
                                             << blockDimensions << ": gpuLaunch(" << kernelName
                                             << (blockDimensions == 2 ? ", [w, h], ...)" : ", [w, h, d], ...)");
                    return mlir::failure();
                }
            }
        }

        auto inputs = kernelType.getInputs();
        if (inputs.size() < dimensions ||
            llvm::any_of(inputs.take_front(dimensions), [](mlir::Type type) { return !isa<mlir::IntegerType>(type); }))
        {
            if (dimensions == 1)
                emitError(location) << TSLANG_CODE(20246) << "a @kernel function takes the thread's index (int) first";
            else
                emitError(location) << TSLANG_CODE(20247) << "a @kernel launched on a grid of "
                    << dimensions << " takes its " << (dimensions == 2 ? "x and y" : "x, y and z") << " (ints) first";
            return mlir::failure();
        }

        // gpuReduce's kernel returns the number to add up (gpuLaunch drops what one returns)
        mlir::Type resultType;
        if (reduce)
        {
            resultType = kernelType.getNumResults() == 1 ? kernelType.getResult(0) : mlir::Type();
            if (!resultType || !(isa<mlir_ts::NumberType>(resultType) || isa<mlir::FloatType>(resultType)
                                 || isa<mlir::IntegerType>(resultType)))
            {
                emitError(location) << TSLANG_CODE(20248) << builtin << " " << reduces << " what its kernel returns: '"
                    << kernelName << "' has to return a number (number, float or an integer)";
                return mlir::failure();
            }

            // a sum of bytes wraps at 256, and a GPU's atomics on them are not everywhere (Intel's SPIR-V)
            if (auto integerType = dyn_cast<mlir::IntegerType>(resultType); integerType && integerType.getWidth() < 32)
            {
                emitError(location) << TSLANG_CODE(20249) << builtin << (sum ? " adds up" : " takes") << " 32- and 64-bit numbers: '"
                    << kernelName << "' returns an integer of " << integerType.getWidth() << " bits (return an int)";
                return mlir::failure();
            }
        }

        if (operands.size() - 1 - dimensions != inputs.size() - dimensions)
        {
            emitError(location) << TSLANG_CODE(20250) << builtin << " passes " << operands.size() - 1 - dimensions << " arguments to '"
                                << kernelName << "', which takes " << inputs.size() - dimensions;
            return mlir::failure();
        }

        auto byteSize = [&](mlir::Type type) -> int { return gpuElementSize(type); };

        std::string kinds;
        // the array fields of the objects' classes (gpuObjectSize), after the kinds in the stub's name
        std::string classArrayFields;
        // (an array of an object type given as a copy of its fields: the copy back after the launch, its objects and the copy)
        SmallVector<std::tuple<mlir_ts::FuncOp, mlir::Value, mlir::Value>> objectArrayCopies;
        auto hasObjectArguments = false;
        // the kernel itself first: it keeps the kernel in the module (under the JIT a program's functions are
        // private, and one inlined into its callers would otherwise be dropped), and it is how gpu.cpp finds it
        SmallVector<mlir::Value> callOperands{operands[0]};
        for (unsigned dimension = 0; dimension < dimensions; dimension++)
        {
            auto count = cast(location, inputs[dimension], operands[1 + dimension], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(count)
            callOperands.push_back(V(count));
        }

        // the stub takes what is given: a GpuArray<T> where the kernel has a T[]
        SmallVector<mlir::Type> stubInputs{kernelType};
        stubInputs.append(inputs.begin(), inputs.begin() + dimensions);
        for (auto [index, type] : llvm::enumerate(inputs.drop_front(dimensions)))
        {
            auto operand = operands[index + 1 + dimensions];
            // `GpuArray<T> | undefined` (a global set later): the runtime stops at an undefined one
            if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(operand.getType());
                optionalType && isa<mlir_ts::GpuArrayType>(optionalType.getElementType()))
            {
                auto unwrapped = cast(location, optionalType.getElementType(), operand, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(unwrapped)
                operand = V(unwrapped);
            }

            // a typed array (Float32Array, ...) where the kernel has a T[] (or the typed array, which a kernel has as
            // a T[]): its view, a header of this launch's own (GpuRuntime.c's GPU_ARRAY_VIEW: gpuBatch keeps it by
            // its elements, not by the header)
            if (auto typedElement = typedArrayElementType(operand.getType()))
            {
                // (a Float64Array's f64 is a number[]'s number)
                auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
                auto sameElements = arrayType && (arrayType.getElementType() == typedElement ||
                                                  (isa<mlir_ts::NumberType>(arrayType.getElementType()) &&
                                                   typedElement.isF64()));
                if (!sameElements)
                {
                    emitError(location) << TSLANG_CODE(20251) << "'" << kernelName << "' takes '" << to_print(type) << "' where a '"
                                             << to_print(operand.getType()) << "' is given";
                    return mlir::failure();
                }

                auto view = mlirGenTypedArrayView(location, operand, genContext, arrayType.getElementType());
                EXIT_IF_FAILED_OR_NO_VALUE(view)
                if (!kinds.empty())
                    kinds += ",";
                kinds += std::to_string(byteSize(typedElement) | 0x80000);
                callOperands.push_back(V(view));
                stubInputs.push_back(arrayType);
                continue;
            }

            if (auto gpuArrayType = dyn_cast<mlir_ts::GpuArrayType>(operand.getType()))
            {
                auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
                if (!arrayType || arrayType.getElementType() != gpuArrayType.getElementType())
                {
                    emitError(location) << TSLANG_CODE(20251) << "'" << kernelName << "' takes '" << to_print(type) << "' where a '"
                                             << to_print(gpuArrayType) << "' is given";
                    return mlir::failure();
                }

                // GpuRuntime.c's GPU_ARRAY_DEVICE: the GPU's own array, neither copied in nor back
                if (!kinds.empty())
                    kinds += ",";
                kinds += std::to_string(byteSize(arrayType.getElementType()) | 0x40000);
                callOperands.push_back(operand);
                stubInputs.push_back(gpuArrayType);
                continue;
            }

            // a class object, or an array of them: GpuRuntime.c's GPU_OBJECT and GPU_OBJECTS, each object copied to
            // the GPU once and its fields back after the kernel (`(kind & 0xffff)` bytes of them, its vtable's
            // pointer the first)
            // (`p: Particle | null` and `(Particle | null)[]` too: null stays null)
            auto objectType = gpuFieldClass(type);
            auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
            if (!objectType && arrayType)
                objectType = gpuFieldClass(arrayType.getElementType());
            if (objectType)
            {
                auto size = gpuObjectSize(objectType, nullptr, &classArrayFields);
                hasObjectArguments = true;
                if (!size)
                {
                    emitError(location) << TSLANG_CODE(20252) << "a class object given to a @kernel has fields of numbers, booleans, tuples "
                                        "and object types of them, arrays of those, or other such objects (or arrays "
                                        "of them): "
                        << to_print(objectType) << " has another";
                    return mlir::failure();
                }

                if (!kinds.empty())
                    kinds += ",";
                kinds += std::to_string(size | (arrayType ? 0x100000 : 0x200000));
                auto arg = cast(location, type, operand, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(arg)
                callOperands.push_back(V(arg));
                stubInputs.push_back(type);
                continue;
            }

            int kind;
            if (arrayType)
            {
                kind = byteSize(arrayType.getElementType());
            }
            else if (isa<mlir_ts::NumberType>(type))
            {
                kind = -1;
            }
            else
            {
                auto size = byteSize(type);
                kind = size == 4 ? 0 : size == 8 && !isa<mlir::FloatType>(type) ? -2 : 1;
            }

            // an array of an object type (`{ x: number }[]`) is an array of objects since object-literal references: the
            // kernel has their fields' tuples, by value (its parameter, MLIRGenFunctions), each object's copied into a
            // new array for the launch and back into the same object after it (USER RULING 2026-12-11, design stage 5).
            // The copy is GPU_ARRAY_PER_LAUNCH (0x20000): inside a gpuBatch too, the objects have the kernel's writes
            // when the launch returns.
            auto operandArray = dyn_cast<mlir_ts::ArrayType>(operand.getType());
            auto operandObject = operandArray ? dyn_cast<mlir_ts::ObjectType>(operandArray.getElementType()) : mlir_ts::ObjectType();
            if (operandObject && arrayType && isa<mlir_ts::TupleType>(arrayType.getElementType()) &&
                gpuValueTupleOf(operandObject) == arrayType.getElementType())
            {
                auto copiers = gpuObjectArrayCopiers(location, operandObject);
                if (mlir::failed(copiers))
                    return mlir::failure();
                auto packed = builder.create<mlir_ts::CallOp>(location, copiers->first, mlir::ValueRange{operand});
                objectArrayCopies.push_back({copiers->second, operand, packed.getResult(0)});
                if (!kinds.empty())
                    kinds += ",";
                kinds += std::to_string(byteSize(arrayType.getElementType()) | 0x20000);
                callOperands.push_back(packed.getResult(0));
                stubInputs.push_back(arrayType);
                continue;
            }

            // a single object of an object type is not taken: a named tuple is (its fields by value, copied in only)
            if (auto elementObject = dyn_cast<mlir_ts::ObjectType>(arrayType ? arrayType.getElementType() : type);
                elementObject && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(elementObject.getStorageType()))
            {
                SmallString<64> tupleText;
                raw_svector_ostream tupleOut(tupleText);
                MLIRPrinter tuplePrinter{};
                tuplePrinter.objectTypesAreReferences = true;
                tuplePrinter.printType<raw_svector_ostream>(
                    tupleOut, arrayType ? (mlir::Type)mlir_ts::ArrayType::get(elementObject.getStorageType()) : elementObject.getStorageType());
                emitError(location) << TSLANG_CODE(20253) << "a @kernel takes an object type as an array's elements ('"
                    << to_print(type) << "[]', each object's fields copied in and back), not one object; give a "
                                         "named tuple, '"
                    << tupleText << "', whose fields the kernel is given by value";
                return mlir::failure();
            }

            // a scalar that is none of those is 1; an array's kind is its element's size (1 for a byte's)
            if (isa<mlir_ts::ArrayType>(type) ? kind == 0 : kind == 1)
            {
                emitError(location) << TSLANG_CODE(20254) << "a @kernel parameter is a number, or an array of numbers or of tuples and object "
                                    "types of numbers: "
                    << type;
                return mlir::failure();
            }

            if (!kinds.empty())
                kinds += ",";
            kinds += std::to_string(kind);

            auto arg = cast(location, type, operand, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(arg)
            callOperands.push_back(V(arg));
            stubInputs.push_back(type);

            // -mm=rc: what a batch holds of the array while it keeps it (GpuRuntime.c's __tslang_gpu_hold): the array,
            // or the typed array a view is of
            if (arrayType && compileOptions.isRefCounted())
            {
                auto viewOf = isa<mlir_ts::ClassType>(operand.getType());
                gpuHolds.push_back({V(arg), viewOf ? operand : V(arg)});
            }

            // -mm=own: each array a batch keeps, with no reference (docs/superpowers/specs/2026-12-14-gpu-own-design.md,
            // R2 as revised): own's free of an array the batch has asks the runtime to forget it first
            // (__tslang_gpu_freeing, from the module's __tslang_free_block: tslang/gpu.cpp); a typed array's view is
            // copied by each launch. Outside a batch the runtime ignores it.
            if (arrayType && compileOptions.memoryModel == MemoryModelOwn && !isa<mlir_ts::ClassType>(operand.getType()))
            {
                gpuKeeps.push_back(V(arg));
            }
        }

        auto stubPrefix = reduce ? std::string(sum ? "__tslang_gpu_reduce|"
                                               : reduceBuiltin == "gpuMin" ? "__tslang_gpu_reduce_min|"
                                                                            : "__tslang_gpu_reduce_max|")
                          : dimensions == 1 ? std::string("__tslang_gpu_launch|")
                                            : "__tslang_gpu_launch" + std::to_string(dimensions) + "|";
        if (hasObjectArguments)
        {
            // every class's, as an object of a subclass may be where its base class is (a Derived in a Base[]), with
            // arrays of its own: each class once
            for (auto &classInfo : moduleClasses)
                if (classInfo && classInfo->classType)
                    gpuObjectSize(classInfo->classType, nullptr, &classArrayFields);
            SmallVector<StringRef> classParts;
            StringRef(classArrayFields).split(classParts, ';', -1, false);
            std::set<std::string> uniqueParts(classParts.begin(), classParts.end());
            classArrayFields.clear();
            for (auto &part : uniqueParts)
                classArrayFields += ";" + part;
        }

        auto stubName = (llvm::Twine(stubPrefix) + kernelName + "|" + kinds + classArrayFields).str();
        auto stubOp = theModule.lookupSymbol<mlir_ts::FuncOp>(stubName);
        if (!stubOp)
        {
            SmallVector<mlir::Type> stubResults;
            if (resultType)
            {
                stubResults.push_back(resultType);
            }

            auto stubType = mlir_ts::FunctionType::get(builder.getContext(), stubInputs, stubResults, false);
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());
            stubOp = mlir_ts::FuncOp::create(stripMetadata(location), stubName, stubType);
            stubOp.setPrivate();
            pushFunction(stubOp);
        }

        if (mlir::failed(mlirGenGpuHolds(location, gpuHolds, genContext)))
        {
            return mlir::failure();
        }

        // -mm=own: `__tslang_gpu_keep.<type>(key)`, the runtime's `__tslang_gpu_keep(ptr)` (tslang/gpu.cpp)
        for (auto key : gpuKeeps)
        {
            auto name = "__tslang_gpu_keep." + std::to_string(MLIRHelper::hashOfType(key.getType()));
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), {key.getType()}, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange{key});
        }

        // -mm=rc: the classes whose objects the launch may copy, each its vtable and its type tag
        // (GpuRuntime.c's __tslang_gpu_class): a kernel may change which object a field holds, and the copy back
        // counts it with the routines of each object's own class
        // -mm=own: the same classes, and the runtime told it is own's (__tslang_gpu_own): the copy back checks that each
        // object has one owner still, and frees what no field holds any longer (R1 as revised)
        if (hasObjectArguments && (compileOptions.isRefCounted() || compileOptions.memoryModel == MemoryModelOwn))
        {
            mlirGenGpuClassTypes(location, genContext);
        }

        auto callOp = builder.create<mlir_ts::CallOp>(location, stubOp, callOperands);
        // the kernel's writes into the copies of arrays of an object type, back into their objects
        for (auto &[unpack, objects, packed] : objectArrayCopies)
        {
            builder.create<mlir_ts::CallOp>(location, unpack, mlir::ValueRange{objects, packed});
        }

        if (reduce)
        {
            return V(callOp.getResult(0));
        }

        return mlir::success();
    }

    // gpuScan(a) and gpuSort(a) for an array of T (number, float or a 32-bit integer): kernels of their own, made
    // from this source once per T. gpuScan: each block of 256 adds up its elements in shared memory (each the sum
    // of those up to it), the blocks' totals are scanned the same way (on the GPU too), and each block's elements
    // get the totals before them. gpuSort: a bitonic sort of a copy padded to a power of two (with what sorts
    // last), then copied back; ascending, NaN last, -0 before 0. Both in a gpuBatch, so that the array stays on
    // the GPU between their launches.
    static std::string gpuScanSortSource(const std::string &type, bool isFloat, const std::string &largest)
    {
        std::string source = R"(
@kernel
function __gpu_scan_blocks_T(__i: int, __a: T[], __sums: T[], __n: int) {
    const __tile = gpuShared<T>(256);
    const __t = gpuThreadIndex();
    __tile[__t] = __i < __n ? __a[__i] : 0;
    gpuBarrier();
    for (let __d = 1; __d < 256; __d = __d * 2) {
        const __add: T = __t >= __d ? __tile[__t - __d] : 0;
        gpuBarrier();
        __tile[__t] = __tile[__t] + __add;
        gpuBarrier();
    }
    if (__i < __n) __a[__i] = __tile[__t];
    if (__t == 255) __sums[gpuBlockIndex()] = __tile[255];
}
@kernel
function __gpu_scan_offsets_T(__i: int, __a: T[], __sums: T[]) {
    const __block = __i >> 8;
    if (__block > 0) __a[__i] = __a[__i] + __sums[__block - 1];
}
function __gpu_scan_T(__a: T[]) {
    const __n = __a.length;
    if (__n <= 1) return;
    const __blocks = (__n + 255) >> 8;
    const __sums: T[] = [];
    for (let __b = 0; __b < __blocks; __b++) __sums.push(0);
    __gpuBatch(() => {
        gpuLaunch(__gpu_scan_blocks_T, __blocks * 256, __a, __sums, __n);
        if (__blocks > 1) {
            __gpu_scan_T(__sums);
            gpuLaunch(__gpu_scan_offsets_T, __n, __a, __sums);
        }
    });
}
function __gpu_before_T(__x: T, __y: T): boolean {
BEFORE}
@kernel
function __gpu_sort_step_T(__i: int, __a: T[], __j: int, __k: int) {
    const __l = __i ^ __j;
    if (__l > __i) {
        const __x = __a[__i];
        const __y = __a[__l];
        if ((__i & __k) == 0 ? __gpu_before_T(__y, __x) : __gpu_before_T(__x, __y)) {
            __a[__i] = __y;
            __a[__l] = __x;
        }
    }
}
@kernel
function __gpu_sort_pad_T(__i: int, __work: T[], __a: T[], __n: int) {
    if (__i < __n) __work[__i] = __a[__i];
    else __work[__i] = LARGEST;
}
@kernel
function __gpu_sort_back_T(__i: int, __a: T[], __work: T[]) {
    __a[__i] = __work[__i];
}
function __gpu_sort_T(__a: T[]) {
    const __n = __a.length;
    if (__n <= 1) return;
    let __size = 1;
    while (__size < __n) __size = __size * 2;
    // the copy, padded, made and copied back on the GPU: inside a gpuBatch of the program's the CPU's elements
    // are not the GPU's until it ends
    const __work: T[] = [];
    for (let __i = 0; __i < __size; __i++) __work.push(0);
    __gpuBatch(() => {
        gpuLaunch(__gpu_sort_pad_T, __size, __work, __a, __n);
        for (let __k = 2; __k <= __size; __k = __k * 2) {
            for (let __j = __k >> 1; __j > 0; __j = __j >> 1) {
                gpuLaunch(__gpu_sort_step_T, __size, __work, __j, __k);
            }
        }
        gpuLaunch(__gpu_sort_back_T, __n, __a, __work);
    });
}
)";
        auto replaceAll = [&](const std::string &from, const std::string &to) {
            for (size_t at = 0; (at = source.find(from, at)) != std::string::npos; at += to.size())
            {
                source.replace(at, from.size(), to);
            }
        };

        // NaN last and -0 before 0 for floats; an integer's order is <
        replaceAll("BEFORE", isFloat ? "    if (__x != __x) return false;\n"
                                       "    if (__y != __y) return true;\n"
                                       "    if (__x < __y) return true;\n"
                                       "    if (__x == 0 && __y == 0) return 1 / __x < 0 && 1 / __y > 0;\n"
                                       "    return false;\n"
                                     : "    return __x < __y;\n");
        replaceAll("LARGEST", largest);
        replaceAll("_T(", "_" + type + "(");
        replaceAll("_T,", "_" + type + ",");
        replaceAll(": T[]", ": " + type + "[]");
        replaceAll(": T,", ": " + type + ",");
        replaceAll(": T)", ": " + type + ")");
        replaceAll(": T =", ": " + type + " =");
        replaceAll("<T>", "<" + type + ">");
        return source;
    }

    // gpuSync(): waits for the kernels still running (a launch whose arrays stay on the GPU returns while its kernel
    // runs), and stops the program on a fault one had, as the next copy back would. gpuTime(fn): the milliseconds fn
    // takes, the GPU's work it starts included: what ran before is waited for first, and fn's kernels at its end.
    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuSync(mlir::Location location, StringRef functionName,
                                                     SmallVector<mlir::Value, 4> &operands,
                                                     const GenContext &genContext)
    {
        auto runtimeFunction = [&](StringRef name, mlir::Type result) {
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                SmallVector<mlir::Type> results;
                if (result)
                    results.push_back(result);
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), {}, results, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            return funcOp;
        };

        // gpuScan(a): each element the sum of those up to it (an inclusive prefix sum), gpuSort(a): ascending; on
        // the GPU, in place, for an array of numbers, floats or 32-bit integers (gpuScanSortSource)
        if (functionName == "gpuScan" || functionName == "gpuSort")
        {
            auto arrayType = operands.size() == 1 ? dyn_cast<mlir_ts::ArrayType>(operands[0].getType())
                                                  : mlir_ts::ArrayType();
            auto elementType = arrayType ? arrayType.getElementType() : mlir::Type();
            std::string typeName;
            std::string largest;
            auto isFloat = false;
            if (elementType && isa<mlir_ts::NumberType>(elementType))
            {
                typeName = "number";
                largest = "0.0 / 0.0";
                isFloat = true;
            }
            else if (auto floatType = dyn_cast_or_null<mlir::FloatType>(elementType); floatType && floatType.getWidth() == 32)
            {
                typeName = "float";
                largest = "0.0 / 0.0";
                isFloat = true;
            }
            else if (auto integerType = dyn_cast_or_null<mlir::IntegerType>(elementType);
                     integerType && integerType.getWidth() == 32)
            {
                typeName = integerType.isUnsigned() ? "u32" : integerType.isSigned() ? "s32" : "i32";
                largest = integerType.isUnsigned() ? "4294967295" : "2147483647";
            }

            if (typeName.empty())
            {
                emitError(location) << TSLANG_CODE(20255) << (functionName + "(a) takes an array of numbers, floats or 32-bit integers");
                return mlir::failure();
            }

            auto helperName = (functionName == "gpuScan" ? "gpu_scan_" : "gpu_sort_") + typeName;
            // not generic (its kernels are launched by name): made again in each of the module's passes
            if (!theModule.lookupSymbol<mlir_ts::FuncOp>("." + helperName))
            {
                MLIRLocationGuard vgLoc(overwriteLoc);
                overwriteLoc = location;
                auto source = gpuScanSortSource(typeName, isFloat, largest);
                if (compileOptions.memoryModel == MemoryModelOwn)
                {
                    unbatchGpuSource(source);
                }

                if (mlir::failed(parsePartialStatements(stows(source))))
                {
                    return mlir::failure();
                }
            }

            auto funcRef = resolveIdentifier(location, "." + helperName, genContext);
            if (!funcRef)
            {
                return mlir::failure();
            }

            SmallVector<mlir::Value, 4> callOperands{operands[0]};
            auto result = mlirGenCallExpression(location, funcRef, {}, callOperands, genContext);
            EXIT_IF_FAILED(result)
            return mlir::success();
        }

        // gpuSeed(s): the launches after it take their Math.random seeds from s on, so a program's kernels give the
        // same numbers each run (on GPUs of the same block size)
        if (functionName == "gpuSeed")
        {
            if (operands.size() != 1)
            {
                emitError(location) << TSLANG_CODE(20256) << "gpuSeed(s) takes the seed, a number: gpuSeed(42)";
                return mlir::failure();
            }

            auto i64Type = builder.getIntegerType(64, true);
            auto seed = cast(location, i64Type, operands[0], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(seed)
            auto name = "__tslang_gpu_seed";
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), {i64Type}, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange{V(seed)});
            return mlir::success();
        }

        // .gpuMatMulCall(c, a, b, m, n, k, form, accumulate) (`__gpuMatMulCall` in gpuMatMul's kernels,
        // gpuMatMulKernelSource): the stub `__tslang_gpu_matmul|<f32|f64>|<form>|<0|1>(c, a, b, m, n, k)`, which
        // tslang/gpu.cpp makes a call of the generated kernel (linkMatMulLibrary)
        if (functionName == ".gpuMatMulCall")
        {
            auto arrayType = operands.size() == 8 ? dyn_cast<mlir_ts::ArrayType>(operands[0].getType())
                                                  : mlir_ts::ArrayType();
            auto literalOf = [&](mlir::Value value) -> mlir::Attribute {
                if (auto constantOp = value.getDefiningOp<mlir_ts::ConstantOp>())
                    return constantOp.getValue();
                if (auto literalType = dyn_cast<mlir_ts::LiteralType>(value.getType()))
                    return literalType.getValue();
                return mlir::Attribute();
            };

            auto form = arrayType ? dyn_cast_or_null<mlir::StringAttr>(literalOf(operands[6])) : mlir::StringAttr();
            auto accumulate = arrayType ? literalOf(operands[7]) : mlir::Attribute();
            std::string elementName;
            if (arrayType && isa<mlir_ts::NumberType>(arrayType.getElementType()))
                elementName = "f64";
            else if (auto floatType = arrayType ? dyn_cast<mlir::FloatType>(arrayType.getElementType()) : nullptr)
                elementName = floatType.getWidth() == 32 ? "f32" : floatType.getWidth() == 64 ? "f64" : "";
            auto accumulating = false;
            if (auto integerAttr = dyn_cast_or_null<mlir::IntegerAttr>(accumulate))
                accumulating = integerAttr.getValue().getSExtValue() != 0;
            else if (auto floatAttr = dyn_cast_or_null<mlir::FloatAttr>(accumulate))
                accumulating = floatAttr.getValueAsDouble() != 0;
            if (elementName.empty() || !form || !accumulate)
            {
                emitError(location) << TSLANG_CODE(20257) << ".gpuMatMulCall(c, a, b, m, n, k, form, accumulate) is gpuMatMul's own";
                return mlir::failure();
            }

            auto name = "__tslang_gpu_matmul|" + elementName + "|" + form.getValue().str() + "|" +
                        (accumulating ? "1" : "0");
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                SmallVector<mlir::Type> inputs;
                for (auto index = 0; index < 6; index++)
                    inputs.push_back(operands[index].getType());
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp,
                                            mlir::ValueRange(ArrayRef<mlir::Value>(operands).take_front(6)));
            return mlir::success();
        }

        // .gpuBack(a) (`__gpuBack` in a snippet), gpuFilter's own (mlirGenGpuCallbackBuiltin): an array a batch the
        // call is in keeps on the GPU is the CPU's again, so the CPU may read it and change its length (GpuRuntime.c's
        // __tslang_gpu_array_back)
        // .gpuPermute(a, order) (gpuSort's snippet under -mm=own): a[i] = the old a[order[i]], in place, by the runtime
        // (GpuRuntime.c's __tslang_gpu_array_permute): no element is held twice on the way, as a copy would hold it
        if (functionName == ".gpuPermute")
        {
            auto arrayType = operands.size() == 2 ? dyn_cast<mlir_ts::ArrayType>(operands[0].getType())
                                                  : mlir_ts::ArrayType();
            auto orderType = operands.size() == 2 ? dyn_cast<mlir_ts::ArrayType>(operands[1].getType())
                                                  : mlir_ts::ArrayType();
            if (!arrayType || !orderType)
            {
                emitError(location) << TSLANG_CODE(20258) << ".gpuPermute(a, order) takes an array and an int[] of its order";
                return mlir::failure();
            }

            builder.create<mlir_ts::CallOp>(
                location, gpuArrayStub(location, "permute", arrayType.getElementType(), {arrayType, orderType}, mlir::Type()),
                mlir::ValueRange{operands[0], operands[1]});
            return mlir::success();
        }

        // .gpuBlank(a) (gpuMap's and gpuFold's snippets, a class result): a new object of the class a's elements are,
        // its constructor not run (its fields zero), for the kernel to copy a result's fields into (.gpuCopyFields)
        if (functionName == ".gpuBlank")
        {
            auto arrayType = operands.size() == 1 ? dyn_cast<mlir_ts::ArrayType>(operands[0].getType())
                                                  : mlir_ts::ArrayType();
            auto classType = arrayType ? dyn_cast<mlir_ts::ClassType>(arrayType.getElementType()) : mlir_ts::ClassType();
            auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
            if (!classInfo)
            {
                emitError(location) << TSLANG_CODE(20259) << ".gpuBlank(a) takes an array of class objects, not "
                    << (operands.empty() ? std::string("nothing") : to_print(operands[0].getType()));
                return mlir::failure();
            }

            return V(NewClassInstanceAsMethodCallOp(location, classInfo, true, genContext));
        }

        // .gpuCopyFields(to, from) (in gpuMap's and gpuFold's kernels, a class result): from's fields copied into to's,
        // the vtable's slot not (an object a kernel makes has the CPU's vtable only where a call chooses by it,
        // tslang/gpu.cpp), so that no kernel stores an object it made where it does not keep it
        if (functionName == ".gpuCopyFields")
        {
            auto classType = operands.size() == 2 ? dyn_cast<mlir_ts::ClassType>(operands[0].getType())
                                                  : mlir_ts::ClassType();
            auto storage = classType ? dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType())
                                     : mlir_ts::ClassStorageType();
            if (!storage)
            {
                emitError(location) << TSLANG_CODE(20260) << ".gpuCopyFields(to, from) takes two objects of a class";
                return mlir::failure();
            }

            CAST_A(from, location, classType, operands[1], genContext);
            gpuCopyFields(location, operands[0], from, storage);
            return mlir::success();
        }

        // .gpuFieldsOf(o) and .gpuFieldsInto(o, t) (gpuFold's snippet, a class value): an object's fields as a tuple of
        // numbers (gpuClassFieldsTuple's), and a tuple's into an object's: the folded value comes back to the CPU as an
        // array of numbers does, inside a batch too, where the objects it keeps come back only when it ends
        if (functionName == ".gpuFieldsOf" || functionName == ".gpuFieldsInto")
        {
            auto into = functionName == ".gpuFieldsInto";
            auto classType = operands.size() == (into ? 2u : 1u) ? dyn_cast<mlir_ts::ClassType>(operands[0].getType())
                                                                : mlir_ts::ClassType();
            auto storage = classType ? dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType())
                                     : mlir_ts::ClassStorageType();
            if (!storage)
            {
                emitError(location) << TSLANG_CODE(20261) << functionName << " takes an object of a class";
                return mlir::failure();
            }

            SmallVector<unsigned> path;
            SmallVector<std::pair<SmallVector<unsigned>, mlir::Type>> leaves;
            gpuClassLeaves(storage, path, leaves);
            auto tupleType = gpuClassFieldsTuple(classType);
            if (into)
            {
                CAST_A(tuple, location, tupleType, operands[1], genContext);
                for (auto [index, leaf] : llvm::enumerate(leaves))
                {
                    auto value = builder.create<mlir_ts::ExtractPropertyOp>(location, leaf.second, tuple,
                                                                           MLIRHelper::getStructIndex(builder, index));
                    builder.create<mlir_ts::StoreOp>(location, value,
                                                     gpuClassFieldRef(location, operands[0], storage, leaf.first));
                }

                return mlir::success();
            }

            mlir::Value tuple = builder.create<mlir_ts::UndefOp>(location, tupleType);
            for (auto [index, leaf] : llvm::enumerate(leaves))
            {
                auto value = builder.create<mlir_ts::LoadOp>(location, leaf.second,
                                                             gpuClassFieldRef(location, operands[0], storage, leaf.first));
                tuple = builder.create<mlir_ts::InsertPropertyOp>(location, tupleType, value, tuple,
                                                                  MLIRHelper::getStructIndex(builder, index));
            }

            return V(tuple);
        }

        if (functionName == ".gpuBack")
        {
            auto arrayType = operands.size() == 1 ? dyn_cast<mlir_ts::ArrayType>(operands[0].getType())
                                                  : mlir_ts::ArrayType();
            if (operands.size() != 1)
            {
                emitError(location) << TSLANG_CODE(20262) << ".gpuBack(a) takes an array";
                return mlir::failure();
            }

            // (the snippets give it their T[] arrays; anything else has nothing to come back)
            if (!arrayType)
            {
                return mlir::success();
            }

            builder.create<mlir_ts::CallOp>(
                location, gpuArrayStub(location, "back", arrayType.getElementType(), {arrayType}, mlir::Type()),
                mlir::ValueRange{operands[0]});
            return mlir::success();
        }

        auto sync = runtimeFunction("__tslang_gpu_sync", mlir::Type());
        if (functionName == "gpuSync")
        {
            if (!operands.empty())
            {
                emitError(location) << TSLANG_CODE(20263) << "gpuSync() takes no arguments";
                return mlir::failure();
            }

            builder.create<mlir_ts::CallOp>(location, sync, mlir::ValueRange{});
            return mlir::success();
        }

        if (operands.size() != 1)
        {
            emitError(location) << TSLANG_CODE(20264) << "gpuTime(fn) takes the function to time: gpuTime(() => gpuLaunch(k, n, a))";
            return mlir::failure();
        }

        auto numberType = getNumberType();
        auto clock = runtimeFunction("__tslang_gpu_clock", numberType);
        builder.create<mlir_ts::CallOp>(location, sync, mlir::ValueRange{});
        auto start = builder.create<mlir_ts::CallOp>(location, clock, mlir::ValueRange{});
        SmallVector<mlir::Value, 4> noOperands;
        auto result = mlirGenCall(location, operands[0], noOperands, genContext);
        EXIT_IF_FAILED(result)
        builder.create<mlir_ts::CallOp>(location, sync, mlir::ValueRange{});
        auto end = builder.create<mlir_ts::CallOp>(location, clock, mlir::ValueRange{});
        return V(builder.create<mlir_ts::ArithmeticBinaryOp>(
            location, numberType, builder.getI32IntegerAttr((int)SyntaxKind::MinusToken), end.getResult(0),
            start.getResult(0)));
    }

    // `gpuBatch(fn)`: runs fn, and the arrays its gpuLaunch calls hand the GPU stay there until it returns (the
    // runtime, lib/TypeScriptAsyncRuntime/GpuRuntime.c, copies in each one once and back the written ones at the
    // end). `__tslang_gpu_batch_begin(); try { fn(); } cleanup { __tslang_gpu_batch_end(); }` and the end on the
    // way out as well: an exception leaving fn still ends the batch, or the launches after it would go on using
    // the GPU's copies of arrays the CPU has since changed.
    // -mm=rc: `__tslang_gpu_hold(key, owner, tag)` for each (key, owner): inside a batch the runtime holds a reference
    // to `owner` while it keeps `key` on the GPU, through the type tag's descriptor (its retain and release routines)
    mlir::LogicalResult MLIRGenImpl::mlirGenGpuHolds(mlir::Location location,
                                                     ArrayRef<std::pair<mlir::Value, mlir::Value>> holds,
                                                     const GenContext &genContext)
    {
        if (holds.empty())
        {
            return mlir::success();
        }

        // (one declaration per type of key and owner, as the program has them: an array is its header there, which a
        // cast to opaque is not; tslang/gpu.cpp makes each `__tslang_gpu_hold.<types>` the runtime's one)
        TypeOfOpHelper toh(builder);
        for (auto &[key, owner] : holds)
        {
            auto tag = toh.typeDescriptorValue(location, owner.getType());
            if (!tag)
            {
                continue;
            }

            auto name = "__tslang_gpu_hold." + std::to_string(MLIRHelper::hashOfType(key.getType())) + "." +
                        std::to_string(MLIRHelper::hashOfType(owner.getType()));
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(
                    builder.getContext(), {key.getType(), owner.getType(), getStringType()}, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange{key, owner, tag});
        }

        return mlir::success();
    }

    void MLIRGenImpl::mlirGenGpuClassTypes(mlir::Location location, const GenContext &genContext)
    {
        auto name = "__tslang_gpu_class";
        auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
        if (!funcOp)
        {
            auto funcType =
                mlir_ts::FunctionType::get(builder.getContext(), {getOpaqueType(), getStringType()}, {}, false);
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());
            funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
            funcOp.setPrivate();
            pushFunction(funcOp);
        }

        auto fieldName = "__tslang_gpu_field";
        auto fieldFuncOp = theModule.lookupSymbol<mlir_ts::FuncOp>(fieldName);
        if (!fieldFuncOp)
        {
            auto funcType = mlir_ts::FunctionType::get(
                builder.getContext(), {getOpaqueType(), builder.getI64Type(), getStringType()}, {}, false);
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());
            fieldFuncOp = mlir_ts::FuncOp::create(stripMetadata(location), fieldName, funcType);
            fieldFuncOp.setPrivate();
            pushFunction(fieldFuncOp);
        }

        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            auto ownName = "__tslang_gpu_own";
            auto ownFuncOp = theModule.lookupSymbol<mlir_ts::FuncOp>(ownName);
            if (!ownFuncOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), {}, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                ownFuncOp = mlir_ts::FuncOp::create(stripMetadata(location), ownName, funcType);
                ownFuncOp.setPrivate();
                pushFunction(ownFuncOp);
            }

            builder.create<mlir_ts::CallOp>(location, ownFuncOp, mlir::ValueRange{});
        }

        TypeOfOpHelper toh(builder);
        for (auto &classInfo : moduleClasses)
        {
            SmallVector<GpuArrayFieldAt> arrayFieldsAt;
            if (!classInfo || !classInfo->classType || !classInfo->getHasVirtualTable() ||
                !gpuObjectSize(classInfo->classType, nullptr, nullptr, &arrayFieldsAt))
            {
                continue;
            }

            auto vtableAddress =
                resolveFullNameIdentifier(location, concat(classInfo->fullName, VTABLE_NAME), true, genContext);
            if (!vtableAddress)
            {
                continue;
            }

            auto vtable = cast(location, getOpaqueType(), vtableAddress, genContext);
            auto tag = toh.typeDescriptorValue(location, classInfo->classType);
            if (vtable.failed_or_no_value() || !tag)
            {
                continue;
            }

            builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange{V(vtable), tag});

            // its array fields (a base class's too), each its offset and its array type's tag: a kernel may put
            // another array of the type into it
            for (auto &arrayField : arrayFieldsAt)
            {
                auto fieldTag = toh.typeDescriptorValue(location, arrayField.type);
                if (!fieldTag)
                {
                    continue;
                }

                auto offset = builder.create<mlir_ts::ConstantOp>(location, builder.getI64Type(),
                                                                  builder.getI64IntegerAttr(arrayField.offset));
                builder.create<mlir_ts::CallOp>(location, fieldFuncOp, mlir::ValueRange{V(vtable), offset, fieldTag});
            }
        }
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuBatch(mlir::Location location, SmallVector<mlir::Value, 4> &operands,
                                                      const GenContext &genContext, bool builtins)
    {
        // (a builtin's own, `__gpuBatch` in its source: the same batch)
        (void)builtins;

        // -mm=rc: the batch holds a reference to each array it keeps (__tslang_gpu_hold, made at each launch), as no
        // collector keeps them alive; and class objects are copied by each launch (GpuRuntime.c's gpuCounted)
        // -mm=own: the batch keeps each array its launches give it (__tslang_gpu_keep, R2 as revised: own's free of one
        // asks the runtime to forget it first, __tslang_gpu_freeing), and class objects are copied in and back at each
        // launch (gpuCounted)

        if (operands.size() != 1)
        {
            emitError(location) << TSLANG_CODE(20265) << "gpuBatch(fn) takes the function to run";
            return mlir::failure();
        }

        auto runtimeFunction = [&](StringRef name) {
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), {}, {}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            return funcOp;
        };

        auto begin = runtimeFunction("__tslang_gpu_batch_begin");
        auto end = runtimeFunction("__tslang_gpu_batch_end");
        auto fn = operands[0];

        if (compileOptions.tracksOwnership())
        {
            builder.create<mlir_ts::CallOp>(location, runtimeFunction("__tslang_gpu_counted"), mlir::ValueRange{});
        }

        builder.create<mlir_ts::CallOp>(location, begin, mlir::ValueRange{});

        // at a module's top level there is no function to unwind through: the plain sequence
        if (!genContext.funcOp)
        {
            SmallVector<mlir::Value, 4> noOperands;
            auto result = mlirGenCall(location, fn, noOperands, genContext);
            EXIT_IF_FAILED(result)
            builder.create<mlir_ts::CallOp>(location, end, mlir::ValueRange{});
            return mlir::success();
        }

        mlir_ts::FuncOp funcOp = genContext.funcOp;
        funcOp.setPersonalityAttr(builder.getBoolAttr(true));

        // as mlirGenBlockWithUnwindCleanup's: a catch-less TryOp, whose cleanup runs on the unwind edge only
        auto tryOp = builder.create<mlir_ts::TryOp>(location);
        SmallVector<mlir::Type, 0> types;
        builder.createBlock(&tryOp.getBody(), {}, types);
        builder.createBlock(&tryOp.getCleanup(), {}, types);
        builder.createBlock(&tryOp.getCatches(), {}, types);
        builder.createBlock(&tryOp.getFinally(), {}, types);

        builder.setInsertionPointToStart(&tryOp.getBody().front());
        {
            GenContext bodyGenContext(genContext);
            bodyGenContext.currentOperation = tryOp;
            bodyGenContext.allocateScopeOwnedVarsOutsideOfOperation = true;
            SmallVector<mlir::Value, 4> noOperands;
            auto result = mlirGenCall(location, fn, noOperands, bodyGenContext);
            EXIT_IF_FAILED(result)
        }
        builder.create<mlir_ts::CallOp>(location, end, mlir::ValueRange{});
        builder.create<mlir_ts::ResultOp>(location);

        builder.setInsertionPointToStart(&tryOp.getCleanup().front());
        builder.create<mlir_ts::CallOp>(location, end, mlir::ValueRange{});
        builder.create<mlir_ts::ResultOp>(location);

        builder.setInsertionPointToStart(&tryOp.getCatches().front());
        builder.create<mlir_ts::ResultOp>(location);

        builder.setInsertionPointToStart(&tryOp.getFinally().front());
        builder.create<mlir_ts::ResultOp>(location);

        builder.setInsertionPointAfter(tryOp);
        return mlir::success();
    }

    // Arrays that live on the GPU (docs/gpu.md), for as long as the program keeps them:
    //   gpuArray(a)       a GpuArray<T> holding a copy of a (a T[]), made on the GPU the program's kernels run on
    //   gpuArray<T>(n)    one of n zeros (T is number when not given)
    //   gpuRead(d, a)     the GPU's elements copied into a (of the same length)
    //   gpuRead(d)        the same into a new array, which it gives back
    //   gpuWrite(d, a)    a's elements copied to the GPU
    //   gpuFree(d)        the GPU's memory given back; d is not to be used after
    //   d.length          its number of elements (mlirGenGpuArrayLength)
    // A GpuArray the program no longer holds has its GPU memory given back when the collector finds it gone
    // (GpuRuntime.c), so gpuFree only says when. gpuLaunch takes a GpuArray<T> where the kernel has a T[]
    // (mlirGenGpuLaunch), with no copy either way. Each is a call of a declared stub named
    // `__tslang_gpu_array_<what>|<element size>|<element type>` (a stub per element type, as each takes its own
    // types), which tslang/gpu.cpp makes a call of the runtime's: gpuArray's with the table of the program's kernels,
    // which says which GPU.
    // a call of a stub that makes a GpuArray: under -mm=rc through its symbol, as a function of the program is called,
    // so that OwnedReturnConsumptionPass sees a callee that returns what its caller owns (the stub says so,
    // gpuArrayStub) and gives it back where the caller is done with it
    mlir::Value MLIRGenImpl::gpuArrayMake(mlir::Location location, mlir_ts::FuncOp stubOp, mlir::Value operand)
    {
        // (-mm=own as well: the result is the caller's, one owner, that pass's)
        if (!compileOptions.tracksOwnership())
        {
            return builder.create<mlir_ts::CallOp>(location, stubOp, mlir::ValueRange{operand}).getResult(0);
        }

        auto symbolOp = builder.create<mlir_ts::SymbolRefOp>(
            location, stubOp.getFunctionType(), mlir::FlatSymbolRefAttr::get(builder.getContext(), stubOp.getName()));
        return builder.create<mlir_ts::CallIndirectOp>(location, symbolOp, mlir::ValueRange{operand}).getResult(0);
    }

    mlir_ts::FuncOp MLIRGenImpl::gpuArrayStub(mlir::Location location, StringRef what, mlir::Type elementType,
                                              ArrayRef<mlir::Type> inputs, mlir::Type result)
    {
        auto elementSize = gpuElementSize(elementType);

        std::string typeName;
        llvm::raw_string_ostream typeStream(typeName);
        elementType.print(typeStream);
        auto name =
            (llvm::Twine("__tslang_gpu_array_") + what + "|" + llvm::Twine(elementSize) + "|" + typeName).str();
        auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
        if (!funcOp)
        {
            SmallVector<mlir::Type> results;
            if (result)
            {
                results.push_back(result);
            }

            auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, results, false);
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());
            funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
            funcOp.setPrivate();
            pushFunction(funcOp);
        }

        // -mm=rc: a new GpuArray's handle is the caller's, its count one (GpuRuntime.c's
        // __tslang_gpu_array_counted_alloc), so its last reference gives its GPU memory back
        // (-mm=own: the caller owns it, one owner; its drop gives the GPU memory back as rc's last reference does)
        if (result && isa<mlir_ts::GpuArrayType>(result) && compileOptions.tracksOwnership())
        {
            funcOp->setAttr(DECLARED_OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        }

        return funcOp;
    }

    // d.length of a GpuArray: the runtime's record has it (it is read there, not on the GPU)
    mlir::Value MLIRGenImpl::mlirGenGpuArrayLength(mlir::Location location, mlir::Value gpuArray)
    {
        auto gpuArrayType = mlir::cast<mlir_ts::GpuArrayType>(gpuArray.getType());
        auto callOp = builder.create<mlir_ts::CallOp>(
            location,
            gpuArrayStub(location, "length", gpuArrayType.getElementType(), {gpuArrayType}, builder.getIndexType()),
            mlir::ValueRange{gpuArray});
        return callOp.getResult(0);
    }

    // A field of a class's storage by name
    static mlir::Type classFieldType(mlir_ts::ClassType classType, StringRef name)
    {
        auto storageType = dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType());
        if (!storageType)
        {
            return mlir::Type();
        }

        for (auto field : storageType.getFields())
        {
            if (auto id = dyn_cast<mlir::StringAttr>(field.id); id && id.getValue() == name)
            {
                return field.type;
            }
        }

        return mlir::Type();
    }

    // The two typed arrays whose element is not a C type, the default library's ConvertingTypedArray<S> around a
    // TypedArray<S>: Uint8ClampedArray (S u8), Float16Array (S u16, a binary16's bits). Its inner TypedArray, or
    // none for another type.
    mlir_ts::ClassType MLIRGenImpl::convertingTypedArrayInner(mlir::Type type)
    {
        auto classType = dyn_cast_or_null<mlir_ts::ClassType>(type);
        if (!classType || !classType.getName().getValue().starts_with("ConvertingTypedArray<"))
        {
            return mlir_ts::ClassType();
        }

        return dyn_cast_or_null<mlir_ts::ClassType>(classFieldType(classType, "elements"));
    }

    // whether a typed array is a Uint8ClampedArray: a kernel's writes to it are clamped (docs/gpu.md)
    bool MLIRGenImpl::isClampedTypedArray(mlir::Type type)
    {
        auto inner = convertingTypedArrayInner(type);
        auto element = inner ? typedArrayElementType(inner) : mlir::Type();
        auto integerType = dyn_cast_or_null<mlir::IntegerType>(element);
        return integerType && integerType.getWidth() == 8;
    }

    // A typed array (Float32Array and the rest: the default library's TypedArray<T>, a view of `count` elements
    // from `first` of a shared T[] store): its T, or none for another type. A kernel's element of the two
    // converting ones: a Uint8ClampedArray's u8, a Float16Array's f16 (its u16 store is a binary16's bits).
    mlir::Type MLIRGenImpl::typedArrayElementType(mlir::Type type)
    {
        if (auto inner = convertingTypedArrayInner(type))
        {
            auto element = typedArrayElementType(inner);
            if (auto integerType = dyn_cast_or_null<mlir::IntegerType>(element))
            {
                if (integerType.getWidth() == 16)
                    return builder.getF16Type();
                if (integerType.getWidth() == 8)
                    return element;
            }

            return mlir::Type();
        }

        auto classType = dyn_cast_or_null<mlir_ts::ClassType>(type);
        if (!classType || !classType.getName().getValue().starts_with("TypedArray<"))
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
            if (auto id = dyn_cast<mlir::StringAttr>(field.id); id && id.getValue() == "store")
            {
                if (auto sharedType = dyn_cast<mlir_ts::SharedType>(field.type))
                {
                    if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(sharedType.getElementType()))
                    {
                        return arrayType.getElementType();
                    }
                }
            }
        }

        return mlir::Type();
    }

    // A kernel takes a typed array as a T[] (docs/gpu.md): its view, an array header { data, length, capacity }
    // whose data is the typed array's first element in its store and whose length is its count, so that a kernel
    // reads and writes the typed array's own elements (a subarray's too). The header is the caller's: a call of the
    // stub `__tslang_gpu_view|<T>(&store[first], count)`, which tslang/gpu.cpp makes a local of the calling
    // function. It is for the call it is made for (a launch, a kernel's call on the CPU), not to be kept.
    // asElementType: the T[] it is seen as, the same in memory (a Float64Array's f64 as a number[]'s number).
    ValueOrLogicalResult MLIRGenImpl::mlirGenTypedArrayView(mlir::Location location, mlir::Value typedArray,
                                                            const GenContext &genContext, mlir::Type asElementType)
    {
        // a Uint8ClampedArray or Float16Array: the view of the TypedArray inside it, seen as its kernel element
        // (a Float16Array's u16 store as f16)
        if (auto inner = convertingTypedArrayInner(typedArray.getType()))
        {
            GenContext classContext(genContext);
            classContext.thisClassType = mlir::cast<mlir_ts::ClassType>(typedArray.getType());
            auto elements = mlirGenPropertyAccessExpression(location, typedArray, "elements", classContext);
            EXIT_IF_FAILED_OR_NO_VALUE(elements)
            return mlirGenTypedArrayView(location, V(elements), genContext,
                                         asElementType ? asElementType : typedArrayElementType(typedArray.getType()));
        }

        auto classType = mlir::cast<mlir_ts::ClassType>(typedArray.getType());
        auto elementType = typedArrayElementType(classType);
        auto arrayType = mlir_ts::ArrayType::get(elementType);
        auto viewType = mlir_ts::ArrayType::get(asElementType ? asElementType : elementType);

        // its private fields, as the class itself reads them
        GenContext classContext(genContext);
        classContext.thisClassType = classType;
        auto store = mlirGenPropertyAccessExpression(location, typedArray, "store", classContext);
        EXIT_IF_FAILED_OR_NO_VALUE(store)
        auto elements = mlirGenPropertyAccessExpression(location, V(store), "value", classContext);
        EXIT_IF_FAILED_OR_NO_VALUE(elements)
        auto first = mlirGenPropertyAccessExpression(location, typedArray, "first", classContext);
        EXIT_IF_FAILED_OR_NO_VALUE(first)
        auto count = mlirGenPropertyAccessExpression(location, typedArray, "count", classContext);
        EXIT_IF_FAILED_OR_NO_VALUE(count)

        auto storeArray = V(elements);
        if (storeArray.getType() != arrayType)
        {
            auto converted = cast(location, arrayType, storeArray, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(converted)
            storeArray = V(converted);
        }

        // the first element's place: its address only (an empty view's is past the end, and not read)
        auto firstIndex = cast(location, builder.getI32Type(), V(first), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(firstIndex)
        auto data = builder.create<mlir_ts::ElementRefOp>(location, mlir_ts::RefType::get(elementType), storeArray,
                                                          V(firstIndex));
        auto i64Type = builder.getIntegerType(64, true);
        auto length = cast(location, i64Type, V(count), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(length)

        std::string typeName;
        llvm::raw_string_ostream typeStream(typeName);
        elementType.print(typeStream);
        typeStream << "|";
        viewType.getElementType().print(typeStream);
        auto name = "__tslang_gpu_view|" + typeName;
        auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
        if (!funcOp)
        {
            auto funcType = mlir_ts::FunctionType::get(
                builder.getContext(), {mlir_ts::RefType::get(elementType), i64Type}, {viewType}, false);
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());
            funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
            funcOp.setPrivate();
            pushFunction(funcOp);
        }

        auto callOp = builder.create<mlir_ts::CallOp>(location, funcOp, mlir::ValueRange{data, V(length)});
        return V(callOp.getResult(0));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuArray(mlir::Location location, StringRef functionName,
                                                      NodeArray<TypeNode> typeArguments,
                                                      SmallVector<mlir::Value, 4> &operands,
                                                      const GenContext &genContext)
    {
        // a GpuArray's GPU memory is given back when the collector finds its handle gone, or, under -mm=rc, when its
        // last reference goes (GpuRuntime.c's __tslang_gpu_array_release)

        if (genContext.funcOp && genContext.funcOp->hasAttr("tslang.gpu_kernel"))
        {
            emitError(location) << TSLANG_CODE(20266) << functionName << " is for the CPU's code: a kernel is given the GpuArray as an array";
            return mlir::failure();
        }

        auto stub = [&](StringRef what, mlir::Type elementType, ArrayRef<mlir::Type> inputs, mlir::Type result) {
            return gpuArrayStub(location, what, elementType, inputs, result);
        };

        auto elementCheck = [&](mlir::Type elementType) {
            if (!gpuElementSize(elementType))
            {
                emitError(location) << TSLANG_CODE(20267) << "a GpuArray's elements are numbers (number, float, int, ...) or tuples and "
                                    "object types of those, not '"
                    << to_print(elementType) << "'";
                return false;
            }

            return true;
        };

        if (functionName == "gpuArray")
        {
            const char *usage = "gpuArray(array) copies an array of numbers to the GPU, gpuArray<T>(n) makes n zeros there";
            if (operands.size() != 1 || typeArguments.size() > 1)
            {
                emitError(location) << TSLANG_CODE(20268) << usage;
                return mlir::failure();
            }

            auto operand = operands[0];
            mlir::Type givenElementType;
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(mth.stripLiteralType(operand.getType())))
                givenElementType = arrayType.getElementType();
            // an array literal: as `const a = [1, 2]` has it
            else if (isa<mlir_ts::ConstArrayType>(operand.getType()))
                if (auto widenedType = dyn_cast<mlir_ts::ArrayType>(mth.wideStorageType(operand.getType())))
                    givenElementType = widenedType.getElementType();
            if (givenElementType)
            {
                auto elementType = givenElementType;
                if (!typeArguments.empty())
                {
                    auto typeArgument = getType(typeArguments.front(), genContext);
                    if (!typeArgument)
                    {
                        return mlir::failure();
                    }

                    // gpuArray<float>([1, 2]): the literal's numbers as floats
                    if (typeArgument != elementType)
                    {
                        auto converted = cast(location, mlir_ts::ArrayType::get(typeArgument), operand, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(converted)
                        operand = V(converted);
                        elementType = typeArgument;
                    }
                }

                if (!elementCheck(elementType))
                {
                    return mlir::failure();
                }

                auto resultType = mlir_ts::GpuArrayType::get(elementType);
                auto arrayOperandType = mlir_ts::ArrayType::get(elementType);
                if (operand.getType() != arrayOperandType)
                {
                    auto converted = cast(location, arrayOperandType, operand, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(converted)
                    operand = V(converted);
                }

                return V(gpuArrayMake(location, stub("from", elementType, {arrayOperandType}, resultType), operand));
            }

            auto operandType = mth.wideStorageType(mth.stripLiteralType(operand.getType()));
            if (!(isa<mlir_ts::NumberType>(operandType) || isa<mlir::IntegerType>(operandType)))
            {
                emitError(location) << TSLANG_CODE(20269) << usage;
                return mlir::failure();
            }

            mlir::Type elementType = getNumberType();
            if (!typeArguments.empty())
            {
                elementType = getType(typeArguments.front(), genContext);
                if (!elementType)
                {
                    return mlir::failure();
                }
            }

            if (!elementCheck(elementType))
            {
                return mlir::failure();
            }

            auto i64Type = builder.getIntegerType(64, true);
            auto count = cast(location, i64Type, operand, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(count)
            auto resultType = mlir_ts::GpuArrayType::get(elementType);
            return V(gpuArrayMake(location, stub("zeros", elementType, {i64Type}, resultType), V(count)));
        }

        // gpuRead(d, a), gpuRead(d), gpuWrite(d, a), gpuWrite(d, a, at[, from[, count]]), gpuFree(d)
        auto isFree = functionName == "gpuFree";
        auto readsNew = functionName == "gpuRead" && operands.size() == 1;
        auto writesPart = functionName == "gpuWrite" && operands.size() >= 3 && operands.size() <= 5;
        auto argumentCount = isFree || readsNew ? 1u : 2u;
        if ((!writesPart && operands.size() != argumentCount) || !typeArguments.empty())
        {
            emitError(location) << TSLANG_CODE(20270) << functionName
                                << (isFree                          ? "(gpuArray) takes the GpuArray to free"
                                    : functionName == "gpuRead" ? "(gpuArray[, array]) takes a GpuArray, and the "
                                                                    "array of its elements to read into"
                                                                  : "(gpuArray, array[, at[, from[, count]]]) takes a "
                                                                    "GpuArray and an array of its elements, and where "
                                                                    "to write in the first, from where in the second "
                                                                    "and how many");
            return mlir::failure();
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(operands[0].getType());
            optionalType && isa<mlir_ts::GpuArrayType>(optionalType.getElementType()))
        {
            auto unwrapped = cast(location, optionalType.getElementType(), operands[0], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(unwrapped)
            operands[0] = V(unwrapped);
        }

        auto gpuArrayType = dyn_cast<mlir_ts::GpuArrayType>(operands[0].getType());
        if (!gpuArrayType)
        {
            emitError(location) << TSLANG_CODE(20271) << functionName << " takes a GpuArray (made by gpuArray) first, not '"
                                << to_print(operands[0].getType()) << "'";
            return mlir::failure();
        }

        auto elementType = gpuArrayType.getElementType();
        if (isFree)
        {
            builder.create<mlir_ts::CallOp>(location, stub("free", elementType, {gpuArrayType}, mlir::Type()),
                                            mlir::ValueRange{operands[0]});
            return mlir::success();
        }

        auto arrayType = mlir_ts::ArrayType::get(elementType);
        if (readsNew)
        {
            // an array of d.length, which the read fills
            auto length = mlirGenGpuArrayLength(location, operands[0]);
            auto newArray = builder.create<mlir_ts::NewArrayOp>(location, arrayType, length);
            // -mm=rc: the array is the caller's, a reference of its own before the read's call takes and gives back
            // one (born with none, `gpuRead(d)[3]` read it after that call had freed it), as an array literal's
            if (compileOptions.isRefCounted())
            {
                builder.create<mlir_ts::RetainOp>(location, newArray);
                newArray->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
            }

            builder.create<mlir_ts::CallOp>(
                location, stub("read", elementType, {gpuArrayType, arrayType}, mlir::Type()),
                mlir::ValueRange{operands[0], newArray});
            return V(newArray);
        }

        auto operandArrayType = dyn_cast<mlir_ts::ArrayType>(mth.stripLiteralType(operands[1].getType()));
        if (!operandArrayType || operandArrayType.getElementType() != elementType)
        {
            emitError(location) << TSLANG_CODE(20272) << functionName << " copies between a '" << to_print(gpuArrayType) << "' and a '"
                                << to_print(arrayType) << "', not a '" << to_print(operands[1].getType()) << "'";
            return mlir::failure();
        }

        auto array = operands[1];
        if (array.getType() != arrayType)
        {
            auto converted = cast(location, arrayType, array, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(converted)
            array = V(converted);
        }

        if (writesPart)
        {
            auto i64Type = builder.getIntegerType(64, true);
            SmallVector<mlir::Value> arguments{operands[0], array};
            EXIT_IF_FAILED(writePartArguments(location, functionName, ArrayRef<mlir::Value>(operands).drop_front(2),
                                              arguments, genContext))
            builder.create<mlir_ts::CallOp>(
                location,
                stub("write_part", elementType, {gpuArrayType, arrayType, i64Type, i64Type, i64Type}, mlir::Type()),
                arguments);
            return mlir::success();
        }

        builder.create<mlir_ts::CallOp>(
            location, stub(functionName == "gpuRead" ? "read" : "write", elementType, {gpuArrayType, arrayType}, mlir::Type()),
            mlir::ValueRange{operands[0], array});
        return mlir::success();
    }

    // gpuWrite's and npuWrite's at, from and count, as given (one to three of them), to the runtime's arguments: numbers
    // as i64s, from 0 and count INT64_MAX when not given (to the array's end: GPU_ARRAY_REST, NPU_ARRAY_REST)
    mlir::LogicalResult MLIRGenImpl::writePartArguments(mlir::Location location, StringRef functionName,
                                                        ArrayRef<mlir::Value> places,
                                                        SmallVector<mlir::Value> &arguments,
                                                        const GenContext &genContext)
    {
        auto i64Type = builder.getIntegerType(64, true);
        for (auto [i, place] : llvm::enumerate(places))
        {
            auto type = mth.wideStorageType(mth.stripLiteralType(place.getType()));
            if (!(isa<mlir_ts::NumberType>(type) || isa<mlir::IntegerType>(type)))
            {
                emitError(location) << TSLANG_CODE(20273) << functionName << "(d, array, at, from, count): '"
                                    << (i == 0 ? "at" : i == 1 ? "from" : "count") << "' is a number, not a '"
                                    << to_print(place.getType()) << "'";
                return mlir::failure();
            }

            auto number = cast(location, i64Type, place, genContext);
            if (number.failed_or_no_value())
                return mlir::failure();

            arguments.push_back(V(number));
        }

        for (auto i = places.size(); i < 3; i++)
            arguments.push_back(builder.create<mlir_ts::ConstantOp>(
                location, i64Type, builder.getIntegerAttr(i64Type, i == 1 ? 0 : INT64_MAX)));
        return mlir::success();
    }

    // A function of the NPU's runtime that takes or gives an NpuArray, declared once
    mlir_ts::FuncOp MLIRGenImpl::npuArrayFunction(mlir::Location location, StringRef name, ArrayRef<mlir::Type> inputs,
                                                  mlir::Type result)
    {
        auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
        if (!funcOp)
        {
            SmallVector<mlir::Type> results;
            if (result)
                results.push_back(result);
            auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, results, false);
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());
            funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
            funcOp.setPrivate();
            pushFunction(funcOp);
        }

        // (a new one is its caller's, as a GpuArray: gpuArrayStub)
        if (result && isa<mlir_ts::NpuArrayType>(result) && compileOptions.tracksOwnership())
            funcOp->setAttr(DECLARED_OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());

        return funcOp;
    }

    // Arrays in memory the NPU reads and writes itself (docs/npu.md), for as long as the program keeps them:
    //   npuArray(a)       an NpuArray holding a copy of a (an f16[] or Float16Array)
    //   npuArray(n)       one of n zeros
    //   npuRead(d, a)     its elements copied into a (of the same length)
    //   npuRead(d)        the same into a new f16[], which it gives back
    //   npuWrite(d, a)    a's elements copied into it
    //   npuWrite(d, a, at[, from[, count]])    a's elements, or count of them from a[from] on, into it from its element
    //                     at on; its others stay
    //   npuFree(d)        its memory given back; d is not to be used after
    //   d.length          its number of elements
    // npuRun, npuMatMul and npuLaunch take one where they take an f16[] (npuHalfArray), with no copy. `_from` and
    // `_zeros` are stubs, which tslang/gpu.cpp makes calls of the runtime's __tslang_npu_array_new with the collector's
    // functions (lowerNpuArrayStubs); the others are the runtime's own (NpuRuntime.c).
    ValueOrLogicalResult MLIRGenImpl::mlirGenNpuArray(mlir::Location location, StringRef functionName,
                                                      NodeArray<TypeNode> typeArguments,
                                                      SmallVector<mlir::Value, 4> &operands,
                                                      const GenContext &genContext)
    {
        if (genContext.funcOp && genContext.funcOp->hasAttr("tslang.gpu_kernel"))
        {
            emitError(location) << TSLANG_CODE(20274) << functionName << " is for the CPU's code: a kernel is given the NpuArray as an array";
            return mlir::failure();
        }

        auto npuArrayType = mlir_ts::NpuArrayType::get(builder.getContext());
        auto halfArrayType = mlir_ts::ArrayType::get(builder.getF16Type());
        auto isCpuArray = [&](mlir::Type type) {
            return isNpuHalfArray(type) && !isa<mlir_ts::NpuArrayType, mlir_ts::OptionalType>(type);
        };
        auto cpuArray = [&](mlir::Value array) -> ValueOrLogicalResult {
            auto half = npuHalfArray(location, array, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(half)
            return cast(location, halfArrayType, V(half), genContext);
        };

        if (functionName == "npuArray")
        {
            auto wrong = [&]() {
                emitError(location) << TSLANG_CODE(20275) << "npuArray(array) copies an f16[] or Float16Array to the NPU (it computes in f16), "
                                    "npuArray(n) makes n zeros there; not '"
                    << (operands.size() == 1 ? to_print(operands[0].getType()) : std::to_string(operands.size()) + " arguments")
                    << "'";
                return mlir::failure();
            };
            if (operands.size() != 1 || !typeArguments.empty())
                return wrong();

            auto operand = operands[0];
            if (isCpuArray(operand.getType()) || isa<mlir_ts::ConstArrayType>(operand.getType()))
            {
                // (an array literal: its numbers as f16)
                auto array = isa<mlir_ts::ConstArrayType>(operand.getType())
                                 ? cast(location, halfArrayType, operand, genContext)
                                 : cpuArray(operand);
                EXIT_IF_FAILED_OR_NO_VALUE(array)
                return V(gpuArrayMake(
                    location, npuArrayFunction(location, "__tslang_npu_array_from", {halfArrayType}, npuArrayType),
                    V(array)));
            }

            auto operandType = mth.wideStorageType(mth.stripLiteralType(operand.getType()));
            if (!(isa<mlir_ts::NumberType>(operandType) || isa<mlir::IntegerType>(operandType)))
                return wrong();

            auto i64Type = builder.getIntegerType(64, true);
            auto count = cast(location, i64Type, operand, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(count)
            return V(gpuArrayMake(location,
                                  npuArrayFunction(location, "__tslang_npu_array_zeros", {i64Type}, npuArrayType),
                                  V(count)));
        }

        auto isFree = functionName == "npuFree";
        auto readsNew = functionName == "npuRead" && operands.size() == 1;
        auto writesPart = functionName == "npuWrite" && operands.size() >= 3 && operands.size() <= 5;
        if ((!writesPart && operands.size() != (isFree || readsNew ? 1u : 2u)) || !typeArguments.empty())
        {
            emitError(location) << TSLANG_CODE(20276) << functionName
                                << (isFree                      ? "(npuArray) takes the NpuArray to free"
                                    : functionName == "npuRead" ? "(npuArray[, array]) takes an NpuArray, and the f16[] "
                                                                  "to read into"
                                                                : "(npuArray, array[, at[, from[, count]]]) takes an "
                                                                  "NpuArray and an f16[], and where to write in the "
                                                                  "first, from where in the second and how many");
            return mlir::failure();
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(operands[0].getType());
            optionalType && isa<mlir_ts::NpuArrayType>(optionalType.getElementType()))
        {
            auto unwrapped = cast(location, optionalType.getElementType(), operands[0], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(unwrapped)
            operands[0] = V(unwrapped);
        }

        if (!isa<mlir_ts::NpuArrayType>(operands[0].getType()))
        {
            emitError(location) << TSLANG_CODE(20277) << functionName << " takes an NpuArray (made by npuArray) first, not '"
                                << to_print(operands[0].getType()) << "'";
            return mlir::failure();
        }

        if (isFree)
        {
            builder.create<mlir_ts::CallOp>(
                location, npuArrayFunction(location, "__tslang_npu_array_free", {npuArrayType}, mlir::Type()),
                mlir::ValueRange{operands[0]});
            return mlir::success();
        }

        mlir::Value array;
        if (readsNew)
        {
            auto length =
                builder.create<mlir_ts::CallOp>(location,
                                                npuArrayFunction(location, "__tslang_npu_array_length", {npuArrayType},
                                                                 builder.getIndexType()),
                                                mlir::ValueRange{operands[0]});
            auto newArray = builder.create<mlir_ts::NewArrayOp>(location, halfArrayType, length.getResult(0));
            // (-mm=rc: a reference of its own before the read's call, as gpuRead(d)'s)
            if (compileOptions.isRefCounted())
            {
                builder.create<mlir_ts::RetainOp>(location, newArray);
                newArray->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
            }

            array = newArray;
        }
        else
        {
            if (!isCpuArray(operands[1].getType()))
            {
                emitError(location) << TSLANG_CODE(20278) << functionName << " copies between an 'NpuArray' and an f16[] or Float16Array, not a '"
                                    << to_print(operands[1].getType()) << "'";
                return mlir::failure();
            }

            auto half = cpuArray(operands[1]);
            EXIT_IF_FAILED_OR_NO_VALUE(half)
            array = V(half);
        }

        if (writesPart)
        {
            auto i64Type = builder.getIntegerType(64, true);
            SmallVector<mlir::Value> arguments{operands[0], array};
            EXIT_IF_FAILED(writePartArguments(location, functionName, ArrayRef<mlir::Value>(operands).drop_front(2),
                                              arguments, genContext))
            builder.create<mlir_ts::CallOp>(
                location,
                npuArrayFunction(location, "__tslang_npu_array_write_part",
                                 {npuArrayType, halfArrayType, i64Type, i64Type, i64Type}, mlir::Type()),
                arguments);
            return mlir::success();
        }

        auto name = functionName == "npuRead" ? "__tslang_npu_array_read" : "__tslang_npu_array_write";
        builder.create<mlir_ts::CallOp>(
            location, npuArrayFunction(location, name, {npuArrayType, halfArrayType}, mlir::Type()),
            mlir::ValueRange{operands[0], array});
        if (readsNew)
            return array;
        return mlir::success();
    }

    // What a kernel's threads share within their block (docs/gpu.md): gpuThreadIndex() (the thread's place in its
    // block), gpuBlockIndex(), gpuBlockSize(), gpuBarrier() (every thread of the block waits there for the others) and
    // gpuShared<T>(n) (an array of n in the block's shared memory, one per block). Each is a call of a declared stub,
    // which tslang/gpu.cpp makes the GPU's own in a kernel and, in the program's CPU code, a stop: there is no block
    // on the CPU. gpuShared's stub is `__tslang_gpu_shared|<place>|<element size>|<n>`: the place in the source, so
    // that each gpuShared call is an array of its own, and a call the JIT's inliner copies is still one.
    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuBlockBuiltin(mlir::Location location, StringRef functionName,
                                                             NodeArray<TypeNode> typeArguments,
                                                             SmallVector<mlir::Value, 4> &operands,
                                                             const GenContext &genContext)
    {
        auto stub = [&](StringRef name, mlir::Type result) {
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                SmallVector<mlir::Type> results;
                if (result)
                {
                    results.push_back(result);
                }

                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), {}, results, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            return funcOp;
        };

        // gpuLocal<T>(n): an array of n of the thread's own, on its stack (in a kernel, and as well on the CPU), its
        // stub `__tslang_gpu_local|<element size>|<n>` (tslang/gpu.cpp's lowerLocalArrays)
        auto local = functionName == "gpuLocal";
        if (functionName == "gpuShared" || local)
        {

            const char *usage = local ? "gpuLocal<T>(n) takes the element type and a constant count: gpuLocal<number>(16)"
                                      : "gpuShared<T>(n) takes the element type and a constant count: gpuShared<number>(256)";
            if (typeArguments.size() != 1 || operands.size() != 1)
            {
                emitError(location) << TSLANG_CODE(20279) << usage;
                return mlir::failure();
            }

            auto elementType = getType(typeArguments.front(), genContext);
            if (!elementType)
            {
                return mlir::failure();
            }

            int elementSize = 0;
            if (isa<mlir_ts::NumberType>(elementType))
                elementSize = 8;
            else if (auto floatType = dyn_cast<mlir::FloatType>(elementType))
                elementSize = floatType.getWidth() / 8;
            else if (auto integerType = dyn_cast<mlir::IntegerType>(elementType))
                elementSize = integerType.getWidth() / 8;
            if (elementSize != 2 && elementSize != 4 && elementSize != 8)
            {
                emitError(location) << TSLANG_CODE(20280) << functionName << "'s elements are numbers (number, float, int, ...), not '"
                                     << to_print(elementType) << "'";
                return mlir::failure();
            }

            // the count: a constant, as the GPU's shared memory is laid out when the kernel is compiled
            std::optional<int64_t> count;
            mlir::Attribute countAttr;
            if (auto constantOp = operands[0].getDefiningOp<mlir_ts::ConstantOp>())
                countAttr = constantOp.getValue();
            else if (auto literalType = dyn_cast<mlir_ts::LiteralType>(operands[0].getType()))
                countAttr = literalType.getValue();
            if (auto integerAttr = dyn_cast_or_null<mlir::IntegerAttr>(countAttr))
                count = integerAttr.getValue().getSExtValue();
            else if (auto floatAttr = dyn_cast_or_null<mlir::FloatAttr>(countAttr);
                     floatAttr && floatAttr.getValueAsDouble() == (double)(int64_t)floatAttr.getValueAsDouble())
                count = (int64_t)floatAttr.getValueAsDouble();
            // 48 KB: a block's shared memory on NVIDIA's GPUs (without asking for more), and within AMD's and Intel's;
            // a thread's own, 16 KB (its stack: more spills a GPU's threads to slow memory, or runs out)
            auto most = local ? 16 * 1024 : 48 * 1024;
            if (!count || *count <= 0 || *count * elementSize > most)
            {
                emitError(location) << TSLANG_CODE(20281) << usage << ", of " << most / 1024 << " KB at most";
                return mlir::failure();
            }

            if (local)
            {
                auto name =
                    (llvm::Twine("__tslang_gpu_local|") + llvm::Twine(elementSize) + "|" + llvm::Twine(*count)).str();
                auto callOp = builder.create<mlir_ts::CallOp>(
                    location, stub(name, mlir_ts::ArrayType::get(elementType)), mlir::ValueRange{});
                // (the thread's stack's: -mm=own frees nothing of it)
                callOp->setAttr(OWN_CONSTANT_RESULT_ATTR_NAME, builder.getUnitAttr());
                return V(callOp.getResult(0));
            }

            std::string place;
            llvm::raw_string_ostream placeStream(place);
            location.print(placeStream);
            auto name = (llvm::Twine("__tslang_gpu_shared|") + llvm::utohexstr(llvm::xxh3_64bits(place)) + "|" +
                         llvm::Twine(elementSize) + "|" + llvm::Twine(*count))
                            .str();
            auto callOp = builder.create<mlir_ts::CallOp>(location, stub(name, mlir_ts::ArrayType::get(elementType)),
                                                          mlir::ValueRange{});
            // (the block's memory: -mm=own frees nothing of it)
            callOp->setAttr(OWN_CONSTANT_RESULT_ATTR_NAME, builder.getUnitAttr());
            return V(callOp.getResult(0));
        }

        if (functionName == "gpuBarrier")
        {
            if (!operands.empty())
            {
                emitError(location) << TSLANG_CODE(20282) << functionName << "() takes no arguments";
                return mlir::failure();
            }

            builder.create<mlir_ts::CallOp>(location, stub("__tslang_gpu_barrier", mlir::Type()), mlir::ValueRange{});
            return mlir::success();
        }

        // gpuThreadIndex(d), gpuBlockIndex(d), gpuBlockSize(d): in the block's dimension d (0 x, 1 y, 2 z, a
        // constant), x when not given; the stub of y is `<name>|1`, of z `<name>|2`
        int64_t dimension = 0;
        if (!operands.empty())
        {
            mlir::Attribute dimensionAttr;
            if (auto constantOp = operands[0].getDefiningOp<mlir_ts::ConstantOp>())
                dimensionAttr = constantOp.getValue();
            else if (auto literalType = dyn_cast<mlir_ts::LiteralType>(operands[0].getType()))
                dimensionAttr = literalType.getValue();
            auto integerAttr = dyn_cast_or_null<mlir::IntegerAttr>(dimensionAttr);
            auto floatAttr = dyn_cast_or_null<mlir::FloatAttr>(dimensionAttr);
            if (integerAttr)
                dimension = integerAttr.getValue().getSExtValue();
            else if (floatAttr)
                dimension = (int64_t)floatAttr.getValueAsDouble();
            if (operands.size() != 1 || (!integerAttr && !floatAttr) || dimension < 0 || dimension > 2)
            {
                emitError(location) << TSLANG_CODE(20283) << functionName << "(d) takes the block's dimension, a constant: 0 (x), 1 (y) or 2 (z)";
                return mlir::failure();
            }
        }

        std::string name = functionName == "gpuThreadIndex"  ? "__tslang_gpu_thread_index"
                           : functionName == "gpuBlockIndex" ? "__tslang_gpu_block_index"
                                                             : "__tslang_gpu_block_size";
        if (dimension > 0)
        {
            name += "|" + std::to_string(dimension);
        }

        auto callOp = builder.create<mlir_ts::CallOp>(location, stub(name, builder.getIntegerType(32, true)),
                                                      mlir::ValueRange{});
        return V(callOp.getResult(0));
    }

    // The bytes of a value a kernel's array holds, as LLVM lays it out on the CPU and on every GPU alike (all are
    // 64-bit, each type aligned to its size): a number, an integer, a float, and a tuple or object literal type
    // (`[number, int]`, `{ x: number, y: number }`, held by value) of those and of booleans (a byte), its fields in
    // order, each at its alignment, the whole a multiple of its largest. 0 for anything else (a string, an array,
    // a class: a pointer, which is the CPU's).
    int MLIRGenImpl::gpuElementSize(mlir::Type type, int *alignment)
    {
        int size = 0;
        int align = 0;
        if (isa<mlir_ts::NumberType>(type))
            size = align = 8;
        else if (isa<mlir_ts::BooleanType>(type))
            size = align = 1;
        else if (auto intType = dyn_cast<mlir::IntegerType>(type);
                 intType && (intType.getWidth() == 8 || intType.getWidth() == 16 || intType.getWidth() == 32 ||
                             intType.getWidth() == 64))
            size = align = intType.getWidth() / 8;
        else if (auto floatType = dyn_cast<mlir::FloatType>(type);
                 floatType && (floatType.getWidth() == 16 || floatType.getWidth() == 32 || floatType.getWidth() == 64))
            size = align = floatType.getWidth() / 8;
        else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            align = 1;
            for (auto field : tupleType.getFields())
            {
                int fieldAlign = 0;
                auto fieldSize = gpuElementSize(field.type, &fieldAlign);
                if (!fieldSize)
                    return 0;
                size = (size + fieldAlign - 1) / fieldAlign * fieldAlign + fieldSize;
                align = std::max(align, fieldAlign);
            }

            if (!size)
                return 0;
            size = (size + align - 1) / align * align;
        }

        if (alignment)
            *alignment = align;
        // GpuRuntime.c's kinds keep an element's size in 16 bits
        return size < 0x10000 ? size : 0;
    }

    // `print(...)` in a kernel (docs/gpu.md): a call of `.gpu.print.<n>`, a function of its own (marked
    // tslang.gpu_print, never inlined) that prints what it is given and the literals as the call has them. On the CPU
    // (a kernel called there) it prints. On the GPU tslang/gpu.cpp makes the call a record of its arguments in the
    // device's print buffer, which the runtime (GpuRuntime.c) reads after the kernel and replays through the same
    // function, so the GPU's lines are the CPU's to the digit. What the GPU has to give: numbers, integers, floats
    // and booleans; a string is the CPU's, so only literal text. A string of a literal type, or of a union of literals
    // (`i > 0 ? "yes" : "no"`), is one of texts known when compiling: the GPU gives which (its index), and the
    // function prints that text.
    mlir::LogicalResult MLIRGenImpl::mlirGenGpuPrint(mlir::Location location, ArrayRef<mlir::Value> operands,
                                                     const GenContext &genContext)
    {
        auto indexType = getNumberType();
        SmallVector<mlir::Value> passed;
        SmallVector<mlir::Type> inputs;
        SmallVector<SmallVector<mlir::StringAttr>> textsOf;
        for (auto operand : operands)
        {
            textsOf.push_back(operand.getDefiningOp<mlir_ts::ConstantOp>() ? SmallVector<mlir::StringAttr>()
                                                                             : gpuPrintTexts(operand.getType()));
            if (operand.getDefiningOp<mlir_ts::ConstantOp>() || textsOf.back().size() == 1)
            {
                continue;
            }

            if (textsOf.back().size() > 1)
            {
                // which of its texts the string is: the first that is equal, the last if none before it is
                CAST_A(text, location, getStringType(), operand, genContext);
                auto &texts = textsOf.back();
                std::function<mlir::Value(size_t)> which = [&](size_t index) -> mlir::Value {
                    auto indexValue = builder.create<mlir_ts::ConstantOp>(location, indexType,
                                                                          builder.getF64FloatAttr(index));
                    if (index + 1 == texts.size())
                    {
                        return indexValue;
                    }

                    mlir::Value textValue = builder.create<mlir_ts::ConstantOp>(location, getStringType(), texts[index]);
                    auto same = builder.create<mlir_ts::LogicalBinaryOp>(
                        location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken), text,
                        textValue);
                    auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{indexType}, same, true);
                    builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                    builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{indexValue});
                    builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                    builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{which(index + 1)});
                    builder.setInsertionPointAfter(ifOp);
                    return ifOp.getResults().front();
                };

                passed.push_back(which(0));
                inputs.push_back(indexType);
                continue;
            }

            auto type = operand.getType();
            if (!gpuPrintable(operand))
            {
                emitError(location) << TSLANG_CODE(20284) << "print in a kernel prints numbers, booleans and literal text (`print(\"x =\", x)`, "
                                    "not a string made in the kernel): '"
                    << to_print(type) << "' is the CPU's";
                return mlir::failure();
            }

            passed.push_back(operand);
            inputs.push_back(type);
        }

        auto name = ".gpu.print." + std::to_string(gpuPrintCount++);
        auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {}, false);
        mlir_ts::FuncOp funcOp;
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());
            auto noLocation = stripMetadata(location);
            funcOp = mlir_ts::FuncOp::create(noLocation, name, funcType);
            funcOp.setPrivate();
            funcOp->setAttr("internal_linkage", builder.getUnitAttr());
            funcOp->setAttr("tslang.gpu_print", builder.getUnitAttr());
            funcOp->setAttr("noinline", builder.getUnitAttr());

            auto &entryBlock = *funcOp.addEntryBlock();
            builder.setInsertionPointToStart(&entryBlock);
            builder.create<mlir_ts::EntryOp>(noLocation, mlir::Type());

            GenContext printContext(genContext);
            printContext.funcOp = funcOp;
            SmallVector<mlir::Value> values;
            unsigned index = 0;
            for (auto [operandIndex, operand] : llvm::enumerate(operands))
            {
                mlir::Value value;
                auto &texts = textsOf[operandIndex];
                if (auto constantOp = operand.getDefiningOp<mlir_ts::ConstantOp>())
                {
                    value = builder.clone(*constantOp)->getResult(0);
                }
                else if (texts.size() == 1)
                {
                    value = builder.create<mlir_ts::ConstantOp>(noLocation, getStringType(), texts.front());
                }
                else if (texts.size() > 1)
                {
                    // the text the GPU's index names
                    auto argument = entryBlock.getArgument(index);
                    auto paramOp = builder.create<mlir_ts::ParamOp>(
                        noLocation, mlir_ts::RefType::get(argument.getType()), argument, builder.getBoolAttr(false),
                        builder.getIndexAttr(index + 1));
                    mlir::Value which = builder.create<mlir_ts::LoadOp>(noLocation, argument.getType(), paramOp);
                    index++;
                    std::function<mlir::Value(size_t)> textAt = [&](size_t at) -> mlir::Value {
                        mlir::Value textValue =
                            builder.create<mlir_ts::ConstantOp>(noLocation, getStringType(), texts[at]);
                        if (at + 1 == texts.size())
                        {
                            return textValue;
                        }

                        mlir::Value atValue = builder.create<mlir_ts::ConstantOp>(
                            noLocation, indexType, builder.getF64FloatAttr(at));
                        auto same = builder.create<mlir_ts::LogicalBinaryOp>(
                            noLocation, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken),
                            which, atValue);
                        auto ifOp =
                            builder.create<mlir_ts::IfOp>(noLocation, mlir::TypeRange{getStringType()}, same, true);
                        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                        builder.create<mlir_ts::ResultOp>(noLocation, mlir::ValueRange{textValue});
                        builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                        builder.create<mlir_ts::ResultOp>(noLocation, mlir::ValueRange{textAt(at + 1)});
                        builder.setInsertionPointAfter(ifOp);
                        return ifOp.getResults().front();
                    };
                    value = textAt(0);
                }
                else
                {
                    auto argument = entryBlock.getArgument(index);
                    auto paramOp = builder.create<mlir_ts::ParamOp>(
                        noLocation, mlir_ts::RefType::get(argument.getType()), argument, builder.getBoolAttr(false),
                        builder.getIndexAttr(index + 1));
                    value = builder.create<mlir_ts::LoadOp>(noLocation, argument.getType(), paramOp);
                    index++;
                }

                if (!isa<mlir_ts::StringType>(value.getType()))
                {
                    auto inspected = mlirGenInspectString(noLocation, value, false, printContext);
                    if (inspected.failed_or_no_value())
                    {
                        eraseGeneratedFunction(funcOp);
                        return mlir::failure();
                    }
                    value = V(inspected);
                }

                values.push_back(value);
            }

            builder.create<mlir_ts::PrintOp>(noLocation, values);
            builder.create<mlir_ts::ExitOp>(noLocation, mlir::Value());
            pushFunction(funcOp);
        }

        builder.create<mlir_ts::CallOp>(location, funcOp, passed);
        return mlir::success();
    }

    // The texts a string of a literal type, or of a union of string literals, is one of (in the union's order); none
    // for any other type
    SmallVector<mlir::StringAttr> MLIRGenImpl::gpuPrintTexts(mlir::Type type)
    {
        SmallVector<mlir::StringAttr> texts;
        auto add = [&](mlir::Type member) {
            auto literalType = dyn_cast<mlir_ts::LiteralType>(member);
            auto text = literalType ? dyn_cast<mlir::StringAttr>(literalType.getValue()) : mlir::StringAttr();
            if (!text)
            {
                return false;
            }

            if (!llvm::is_contained(texts, text))
            {
                texts.push_back(text);
            }

            return true;
        };

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            for (auto member : unionType.getTypes())
            {
                if (!add(member))
                {
                    return {};
                }
            }
        }
        else if (!add(type))
        {
            return {};
        }

        return texts;
    }

    // what a GPU can give print: a literal, a number, an integer, a float, a boolean, or a string of literal texts
    bool MLIRGenImpl::gpuPrintable(mlir::Value operand)
    {
        if (operand.getDefiningOp<mlir_ts::ConstantOp>() || !gpuPrintTexts(operand.getType()).empty())
        {
            return true;
        }

        auto type = operand.getType();
        return isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir::IntegerType, mlir::FloatType>(type) &&
               gpuElementSize(type);
    }

    // The bytes of a class object's fields as LLVM lays them out (LowerToLLVM's ClassStorageType: its vtable's pointer
    // first, a base class's fields as a struct of their own): 0 when one is not a number, a boolean, a tuple or
    // object type of them, an array of those, or another class's object whose fields are such (a pointer the runtime
    // follows: the objects it reaches go to the GPU too); a string is the CPU's pointer.
    //
    // An array field (`verts: number[]`) is a pointer to its header, which the runtime copies to the GPU with the
    // object, its elements too: `arrayFields` gets each class's (by its LLVM name) as `;<class>=<offset>:<element
    // size>/...`, which the launch's stub carries to tslang/gpu.cpp (its class table, `.gpu.pointers`).
    // (`arrayFieldsAt`: the type's own array fields, a base class's too, at their offsets, with their types)
    int MLIRGenImpl::gpuObjectSize(mlir::Type type, int *alignment, std::string *arrayFields,
                                   SmallVector<GpuArrayFieldAt> *arrayFieldsAt)
    {
        SmallVector<mlir::Type> checking;
        if (!arrayFieldsAt)
            return gpuObjectSize(type, alignment, checking, arrayFields, nullptr);
        // as the type's own: `own` gathers them, and the string is made here
        SmallVector<GpuArrayFieldAt> mine;
        auto size = gpuObjectSize(type, alignment, checking, nullptr, &mine);
        if (size)
            *arrayFieldsAt = mine;
        return size;
    }

    // (`own`: a base class's fields, whose arrays are the subclass's, at their offsets in the base)
    int MLIRGenImpl::gpuObjectSize(mlir::Type type, int *alignment, SmallVector<mlir::Type> &checking,
                                   std::string *arrayFields, SmallVector<GpuArrayFieldAt> *own)
    {
        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            // a class being checked (a field of its own class, `next: Node`), or checked: its fields are seen to
            // already
            if (llvm::is_contained(checking, type))
                return 8;
            checking.push_back(type);
            type = classType.getStorageType();
        }
        auto storageType = dyn_cast<mlir_ts::ClassStorageType>(type);
        if (!storageType)
            return 0;

        int size = 0;
        int align = 1;
        SmallVector<GpuArrayFieldAt> mine;
        auto arrays = own ? own : &mine;
        auto vtableId = MLIRHelper::TupleFieldName(VTABLE_NAME, builder.getContext());
        for (auto field : storageType.getFields())
        {
            int fieldAlign = 0;
            int fieldSize = 0;
            // arrays in the field, at their offsets in it
            SmallVector<GpuArrayFieldAt> fieldArrays;
            if (isa<mlir_ts::OpaqueType>(field.type) && field.id == vtableId)
                fieldSize = fieldAlign = 8;
            else if (isa<mlir_ts::ClassStorageType>(field.type))
                fieldSize = gpuObjectSize(field.type, &fieldAlign, checking, arrayFields, &fieldArrays);
            else if (auto fieldClass = gpuFieldClass(field.type))
            {
                // another object: a pointer, its class's fields as these
                fieldSize = gpuObjectSize(fieldClass, nullptr, checking, arrayFields, nullptr) ? 8 : 0;
                fieldAlign = 8;
            }
            else if (auto fieldArray = dyn_cast<mlir_ts::ArrayType>(field.type))
            {
                // an array of numbers, or of tuples and object types of them: a pointer to its header; an array of
                // class objects (`bodies: Body[]`) is one too, of pointers, its size 0xffff (GpuRuntime.c's
                // GPU_FIELD_OBJECTS)
                int elementAlign = 0;
                int elementSize = 0;
                if (auto elementClass = gpuFieldClass(fieldArray.getElementType()))
                    elementSize = gpuObjectSize(elementClass, nullptr, checking, arrayFields, nullptr) ? 0xffff : 0;
                else
                    elementSize = gpuElementSize(fieldArray.getElementType(), &elementAlign);
                fieldSize = elementSize > 0 && elementSize <= 0xffff ? 8 : 0;
                fieldAlign = 8;
                fieldArrays.push_back({0, elementSize, field.type});
            }
            else
                fieldSize = gpuElementSize(field.type, &fieldAlign);
            if (!fieldSize)
                return 0;
            auto at = (size + fieldAlign - 1) / fieldAlign * fieldAlign;
            for (auto &fieldArray : fieldArrays)
                arrays->push_back({at + fieldArray.offset, fieldArray.elementSize, fieldArray.type});
            size = at + fieldSize;
            align = std::max(align, fieldAlign);
        }

        if (!size)
            return 0;
        size = (size + align - 1) / align * align;
        if (alignment)
            *alignment = align;
        if (size >= 0x10000)
            return 0;
        if (!own && arrayFields && !mine.empty())
        {
            *arrayFields += ";";
            *arrayFields += storageType.getName().getValue();
            *arrayFields += "=";
            for (auto [index, entry] : llvm::enumerate(mine))
            {
                if (index)
                    *arrayFields += "/";
                *arrayFields += std::to_string(entry.offset) + ":" + std::to_string(entry.elementSize);
            }
        }
        return size;
    }

    // a field's class when it holds another class's object (`next: Node`, `next: Node | null`)
    mlir::Type MLIRGenImpl::gpuFieldClass(mlir::Type type)
    {
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
            type = optionalType.getElementType();
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            mlir::Type found;
            for (auto part : unionType.getTypes())
            {
                if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(part))
                    continue;
                if (found || !isa<mlir_ts::ClassType>(part))
                    return {};
                found = part;
            }
            type = found ? found : type;
        }
        return isa_and_nonnull<mlir_ts::ClassType>(type) ? type : mlir::Type();
    }

    // A class gpuMap's function or gpuFold's kernel returns (#1448): the result's objects are made on the CPU before
    // the launch, as objects of that class (.gpuBlank), and the kernel copies each value's fields into one
    // (.gpuCopyFields). So the class is one whose objects can be made without their constructor and whose fields
    // the GPU copies by value: not abstract, no subclass (whose object, returned, would be copied as the class's), a
    // class of this program, and fields of numbers, integers, floats, booleans and tuples of those (a base class's
    // too). A field holding an object, an array or a string would hold one the thread made, on its stack.
    mlir::LogicalResult MLIRGenImpl::gpuResultClass(mlir::Location location, mlir_ts::ClassType classType,
                                                     StringRef builtin)
    {
        auto what = builtin == "gpuMap" ? "gpuMap's function" : "gpuFold's kernel";
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        if (!classInfo || classInfo->isDeclaration || classInfo->isImport || classInfo->isDynamicImport ||
            classInfo->isCppVTable || classInfo->isValue)
        {
            emitError(location) << TSLANG_CODE(20285) << what << " returns an object of '" << to_print(classType)
                                << "', a class the GPU's results cannot be made of (a class of this program's)";
            return mlir::failure();
        }

        if (classInfo->isAbstract)
        {
            emitError(location) << TSLANG_CODE(20286) << what << " returns an object of the abstract class '" << to_print(classType)
                                << "': the results are made as objects of the class it returns";
            return mlir::failure();
        }

        for (auto &other : moduleClasses)
        {
            for (auto base = other.get(); base; base = base->baseClasses.empty() ? nullptr : base->baseClasses.front().get())
            {
                if (base != other.get() && base == classInfo.get())
                {
                    emitError(location) << TSLANG_CODE(20287) << what << " returns an object of '" << to_print(classType)
                                        << "', which '" << to_print(other->classType)
                                        << "' extends: the results are made as objects of the class it returns, and "
                                           "a subclass's object would lose its own fields";
                    return mlir::failure();
                }
            }
        }

        auto vtableId = MLIRHelper::TupleFieldName(VTABLE_NAME, builder.getContext());
        std::function<mlir::LogicalResult(mlir_ts::ClassStorageType)> fieldsFit =
            [&](mlir_ts::ClassStorageType storage) -> mlir::LogicalResult {
            for (auto field : storage.getFields())
            {
                if (isa<mlir_ts::OpaqueType>(field.type) && field.id == vtableId)
                    continue;
                if (auto base = dyn_cast<mlir_ts::ClassStorageType>(field.type))
                {
                    if (mlir::failed(fieldsFit(base)))
                        return mlir::failure();
                    continue;
                }
                if (!gpuElementSize(field.type))
                {
                    auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                    emitError(location) << TSLANG_CODE(20288) << what << " returns an object of '" << to_print(classType)
                                        << "', whose field '" << (name ? name.getValue() : StringRef("?"))
                                        << "' is not a number, an integer, a float, a boolean or a tuple of those: "
                                           "the GPU copies the results' fields";
                    return mlir::failure();
                }
            }
            return mlir::success();
        };

        auto storage = dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType());
        return storage ? fieldsFit(storage) : mlir::failure();
    }

    // .gpuCopyFields's copy: each field of `from` stored into `to`'s, a base class's (a field of its storage) field by
    // field too, the vtable's slot left as `to` has it
    void MLIRGenImpl::gpuCopyFields(mlir::Location location, mlir::Value to, mlir::Value from,
                                    mlir_ts::ClassStorageType storage)
    {
        auto vtableId = MLIRHelper::TupleFieldName(VTABLE_NAME, builder.getContext());
        for (auto [index, field] : llvm::enumerate(storage.getFields()))
        {
            if (isa<mlir_ts::OpaqueType>(field.type) && field.id == vtableId)
                continue;
            auto position = builder.getI32IntegerAttr(index);
            auto toField = builder.create<mlir_ts::PropertyRefOp>(location, mlir_ts::RefType::get(field.type), to, position);
            auto fromField =
                builder.create<mlir_ts::PropertyRefOp>(location, mlir_ts::RefType::get(field.type), from, position);
            if (auto base = dyn_cast<mlir_ts::ClassStorageType>(field.type))
            {
                gpuCopyFields(location, toField, fromField, base);
                continue;
            }

            auto value = builder.create<mlir_ts::LoadOp>(location, field.type, fromField);
            builder.create<mlir_ts::StoreOp>(location, value, toField);
        }
    }

    // A class's fields the GPU copies (gpuResultClass's), a base class's in their place, as the path of field indices
    // to each through the storage, and the tuple of them all in that order (.gpuFieldsOf, .gpuFieldsInto)
    void MLIRGenImpl::gpuClassLeaves(mlir_ts::ClassStorageType storage, SmallVector<unsigned> &path,
                                     SmallVector<std::pair<SmallVector<unsigned>, mlir::Type>> &leaves)
    {
        auto vtableId = MLIRHelper::TupleFieldName(VTABLE_NAME, builder.getContext());
        for (auto [index, field] : llvm::enumerate(storage.getFields()))
        {
            if (isa<mlir_ts::OpaqueType>(field.type) && field.id == vtableId)
                continue;
            path.push_back(index);
            if (auto base = dyn_cast<mlir_ts::ClassStorageType>(field.type))
                gpuClassLeaves(base, path, leaves);
            else
                leaves.push_back({path, field.type});
            path.pop_back();
        }
    }

    mlir_ts::TupleType MLIRGenImpl::gpuClassFieldsTuple(mlir_ts::ClassType classType)
    {
        SmallVector<unsigned> path;
        SmallVector<std::pair<SmallVector<unsigned>, mlir::Type>> leaves;
        gpuClassLeaves(mlir::cast<mlir_ts::ClassStorageType>(classType.getStorageType()), path, leaves);
        SmallVector<mlir_ts::FieldInfo> fields;
        for (auto &leaf : leaves)
            fields.push_back({mlir::Attribute(), leaf.second, false, mlir_ts::AccessLevel::Public});
        return mlir_ts::TupleType::get(builder.getContext(), fields);
    }

    // a reference to the field at `path` of a class object
    mlir::Value MLIRGenImpl::gpuClassFieldRef(mlir::Location location, mlir::Value object,
                                              mlir_ts::ClassStorageType storage, ArrayRef<unsigned> path)
    {
        mlir::Value reference = object;
        mlir::Type type = storage;
        for (auto index : path)
        {
            type = mlir::cast<mlir_ts::ClassStorageType>(type).getFields()[index].type;
            reference = builder.create<mlir_ts::PropertyRefOp>(location, mlir_ts::RefType::get(type), reference,
                                                               builder.getI32IntegerAttr(index));
        }
        return reference;
    }

    // An object type's fields as the GPU holds them, by value (object-literal references stage 5): its tuple, an
    // object type in a field its tuple too (`{ pos: { x: number }, mass: number }` is `[pos: [x: number], mass:
    // number]`). Any other type is itself.
    mlir::Type MLIRGenImpl::gpuValueTupleOf(mlir::Type type)
    {
        mlir_ts::TupleType tuple;
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            if (auto constTuple = dyn_cast<mlir_ts::ConstTupleType>(objectType.getStorageType()))
                tuple = mlir_ts::TupleType::get(builder.getContext(), constTuple.getFields());
            else
                tuple = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType());
            if (!tuple)
                return type;
        }
        else if (!(tuple = dyn_cast<mlir_ts::TupleType>(type)))
        {
            return type;
        }

        SmallVector<mlir_ts::FieldInfo> fields;
        for (auto field : tuple.getFields())
        {
            field.type = gpuValueTupleOf(field.type);
            fields.push_back(field);
        }

        return mlir_ts::TupleType::get(builder.getContext(), fields);
    }

    // The functions that copy an array of an object type into an array of its fields' tuples for a launch
    // (`.gpu_pack_<n>`) and back into the same objects after it (`.gpu_unpack_<n>`): made from source once per
    // element type, named by the type's text. An object type in a field is copied field by field the same way.
    mlir::FailureOr<std::pair<mlir_ts::FuncOp, mlir_ts::FuncOp>> MLIRGenImpl::gpuObjectArrayCopiers(
        mlir::Location location, mlir_ts::ObjectType element)
    {
        auto printType = [&](mlir::Type type) {
            SmallString<64> text;
            raw_svector_ostream out(text);
            MLIRPrinter printer{};
            printer.objectTypesAreReferences = true;
            printer.printType<raw_svector_ostream>(out, type);
            return std::string(text);
        };

        auto objectText = printType(element);
        auto tupleType = gpuValueTupleOf(element);
        auto tupleText = printType(tupleType);
        auto name = std::to_string(llvm::hash_value(objectText));
        auto packName = ".gpu_pack_" + name;
        auto unpackName = ".gpu_unpack_" + name;
        auto pack = theModule.lookupSymbol<mlir_ts::FuncOp>(packName);
        auto unpack = theModule.lookupSymbol<mlir_ts::FuncOp>(unpackName);
        if (pack && unpack)
            return std::make_pair(pack, unpack);

        // the tuple made of an object (`[__o.pos.x, __o.mass]`), the stores of a tuple's fields back into it
        // (`__o.pos.x = __t[0][0];`), and the object made of a tuple where the array has none (`{ pos: { x: __t[0][0]
        // }, mass: __t[1] }`: gpuMap's results, made on the GPU into an array with no objects yet)
        std::string assigns;
        std::string objectLiteral;
        std::function<std::string(mlir::Type, const std::string &, const std::string &)> literalOf =
            [&](mlir::Type type, const std::string &path, const std::string &tuplePath) -> std::string {
            auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
            auto tuple = objectType ? dyn_cast<mlir_ts::TupleType>(gpuValueTupleOf(objectType)) : mlir_ts::TupleType();
            if (!tuple)
            {
                assigns += "            " + path + " = " + tuplePath + ";\n";
                objectLiteral += tuplePath;
                return path;
            }

            std::string literal = "[";
            objectLiteral += "{ ";
            auto storage = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType());
            auto constStorage = dyn_cast<mlir_ts::ConstTupleType>(objectType.getStorageType());
            auto fields = storage ? storage.getFields() : constStorage.getFields();
            for (auto [index, field] : llvm::enumerate(fields))
            {
                auto fieldName = dyn_cast_or_null<mlir::StringAttr>(field.id);
                if (!fieldName)
                {
                    return std::string();
                }

                if (index)
                {
                    literal += ", ";
                    objectLiteral += ", ";
                }

                objectLiteral += fieldName.getValue().str() + ": ";
                auto inner = literalOf(field.type, path + "." + fieldName.getValue().str(),
                                       tuplePath + "[" + std::to_string(index) + "]");
                if (inner.empty())
                    return std::string();
                literal += inner;
            }

            objectLiteral += " }";
            return literal + "]";
        };

        auto literal = literalOf(element, "__o", "__t");
        if (literal.empty())
        {
            emitError(location) << TSLANG_CODE(20289) << "a @kernel takes an array of an object type whose fields are named: '" << objectText << "[]'";
            return mlir::failure();
        }

        auto source = "function __gpu_pack_" + name + "(__a: " + objectText + "[]): " + tupleText + "[] {\n"
                      "    const __p: " + tupleText + "[] = [];\n"
                      "    __p.length = __a.length;\n"
                      "    for (let __i = 0; __i < __a.length; __i++) {\n"
                      "        const __o = __a[__i];\n"
                      "        if (__o) {\n"
                      "            const __e: " + tupleText + " = " + literal + ";\n"
                      "            __p[__i] = __e;\n"
                      "        }\n"
                      "    }\n"
                      "    return __p;\n"
                      "}\n"
                      "function __gpu_unpack_" + name + "(__a: " + objectText + "[], __p: " + tupleText + "[]) {\n"
                      "    for (let __i = 0; __i < __a.length; __i++) {\n"
                      "        const __o = __a[__i];\n"
                      "        const __t = __p[__i];\n"
                      "        if (__o) {\n" + assigns +
                      "        } else {\n"
                      "            const __made: " + objectText + " = " + objectLiteral + ";\n"
                      "            __a[__i] = __made;\n"
                      "        }\n"
                      "    }\n"
                      "}\n";
        {
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(source))))
                return mlir::failure();
        }

        pack = theModule.lookupSymbol<mlir_ts::FuncOp>(packName);
        unpack = theModule.lookupSymbol<mlir_ts::FuncOp>(unpackName);
        if (!pack || !unpack)
        {
            emitError(location) << TSLANG_CODE(20290) << "gpuLaunch: the copies of '" << objectText << "[]' were not made";
            return mlir::failure();
        }

        // the copy back frees nothing: it writes fields into the objects the array holds, and stores a made object
        // only where the array holds none - so under -mm=own a borrow of an element, or of an object in its fields,
        // stays good across the launch (gpu_object_types.ts's `first`, `pos3`)
        unpack->setAttr(OWN_DECLARED_NO_DROPS_ATTR_NAME, mlir::UnitAttr::get(builder.getContext()));
        return std::make_pair(pack, unpack);
    }

    // What a warp's threads share (docs/gpu.md): the GPU runs a block's threads in warps (NVIDIA's 32, AMD's
    // wavefronts, Intel's sub-groups), whose lanes run together and can see each other's values. gpuLaneIndex() (the
    // thread's lane), gpuWarpSize(), gpuShuffle(v, lane) (v of the warp's lane `lane`), gpuShuffleDown(v, d) (of the
    // lane d above, a thread's own past the warp's end), gpuShuffleUp(v, d) (of the lane d below, a thread's own
    // below lane 0), gpuShuffleXor(v, m) (of lane ^ m), gpuBallot(p) (an int, a
    // bit per lane p is true for), gpuAll(p) and gpuAny(p). Each is a call of a declared stub,
    // `__tslang_gpu_warp_<what>`, as gpuBarrier's (tslang/gpu.cpp lowers them per GPU); a shuffle's is
    // `__tslang_gpu_warp_shuffle.<idx|down|xor>.<the value's type>`, so that each type has a stub of its own.
    ValueOrLogicalResult MLIRGenImpl::mlirGenGpuWarpBuiltin(mlir::Location location, StringRef functionName,
                                                            SmallVector<mlir::Value, 4> &operands,
                                                            const GenContext &genContext)
    {
        auto call = [&](StringRef name, mlir::Type result, mlir::ValueRange args) -> ValueOrLogicalResult {
            auto funcOp = theModule.lookupSymbol<mlir_ts::FuncOp>(name);
            if (!funcOp)
            {
                SmallVector<mlir::Type> inputs;
                for (auto arg : args)
                {
                    inputs.push_back(arg.getType());
                }

                auto funcType = mlir_ts::FunctionType::get(builder.getContext(), inputs, {result}, false);
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(theModule.getBody());
                funcOp = mlir_ts::FuncOp::create(stripMetadata(location), name, funcType);
                funcOp.setPrivate();
                pushFunction(funcOp);
            }

            auto callOp = builder.create<mlir_ts::CallOp>(location, funcOp, args);
            return V(callOp.getResult(0));
        };

        auto intType = builder.getIntegerType(32, true);
        if (functionName == "gpuLaneIndex" || functionName == "gpuWarpSize")
        {
            if (!operands.empty())
            {
                emitError(location) << TSLANG_CODE(20282) << functionName << "() takes no arguments";
                return mlir::failure();
            }

            return call(functionName == "gpuLaneIndex" ? "__tslang_gpu_warp_lane" : "__tslang_gpu_warp_size", intType,
                        {});
        }

        if (functionName == "gpuBallot" || functionName == "gpuAll" || functionName == "gpuAny")
        {
            if (operands.size() != 1)
            {
                emitError(location) << TSLANG_CODE(20291) << functionName << "(p) takes one argument, whether it is true for the thread";
                return mlir::failure();
            }

            CAST_A(predicate, location, getBooleanType(), operands[0], genContext);
            auto name = functionName == "gpuBallot" ? "__tslang_gpu_warp_ballot"
                        : functionName == "gpuAll"  ? "__tslang_gpu_warp_all"
                                                    : "__tslang_gpu_warp_any";
            mlir::Type result = functionName == "gpuBallot" ? mlir::Type(intType) : mlir::Type(getBooleanType());
            return call(name, result, {predicate});
        }

        // gpuShuffle(v, lane), gpuShuffleDown(v, delta), gpuShuffleXor(v, mask): v a number of 4 or 8 bytes
        if (operands.size() != 2)
        {
            emitError(location) << TSLANG_CODE(20292) << functionName << "(v, "
                                << (functionName == "gpuShuffle" ? "lane" : functionName == "gpuShuffleXor" ? "mask" : "delta")
                                << ") takes the value and an int";
            return mlir::failure();
        }

        auto valueType = mth.wideStorageType(mth.stripLiteralType(operands[0].getType()));
        std::string typeName;
        if (isa<mlir_ts::NumberType>(valueType))
            typeName = "number";
        else if (auto floatType = dyn_cast<mlir::FloatType>(valueType); floatType && (floatType.getWidth() == 32 || floatType.getWidth() == 64))
            typeName = "f" + std::to_string(floatType.getWidth());
        else if (auto integerType = dyn_cast<mlir::IntegerType>(valueType); integerType && (integerType.getWidth() == 32 || integerType.getWidth() == 64))
            typeName = (integerType.isUnsigned() ? "u" : integerType.isSigned() ? "s" : "i") + std::to_string(integerType.getWidth());
        if (typeName.empty())
        {
            emitError(location) << TSLANG_CODE(20293) << functionName << "'s value is a number of 4 or 8 bytes (number, float, int, ...), not '"
                                << to_print(operands[0].getType()) << "'";
            return mlir::failure();
        }

        CAST_A(value, location, valueType, operands[0], genContext);
        CAST_A(lane, location, intType, operands[1], genContext);
        auto mode = functionName == "gpuShuffle"       ? "idx"
                    : functionName == "gpuShuffleDown" ? "down"
                    : functionName == "gpuShuffleUp"   ? "up"
                                                       : "xor";
        return call((llvm::Twine("__tslang_gpu_warp_shuffle.") + mode + "." + typeName).str(), valueType, {value, lane});
    }

    // Math.min, Math.max and Math.hypot of numbers (number, an integer, float), any number of them, or of a spread
    // number[] (`Math.max(...a)`), compiled as they are: the default library's take their arguments as an array,
    // made on the heap for each call, which a GPU kernel cannot make (docs/gpu.md), and which is slow on the CPU
    // too. More than two min or max arguments are folded pairwise (min(min(a, b), c)); hypot of more than three is a
    // helper made for that many (mathHypotSource), and of an array one that loops: each sums the squares in one
    // go, as hypot3 does, rather than squaring a rounded hypot again. Their results are JavaScript's: a NaN makes min
    // and max NaN, -0 is below +0; hypot is +Infinity if any argument is infinite, else NaN for a NaN, and is scaled
    // where squares would overflow or underflow. Floats are compared as floats (exactly: the result is one of
    // them), so a float kernel stays in floats. Success with no value when the call is not one of these.
    static const char *MATH_MIN_MAX_HELPERS_SOURCE =
        "// llvm.minimum / llvm.maximum are JavaScript's: a NaN gives a NaN, -0 is below 0. One operation, in any order -\n"
        "// a loop that carries one is a reduction the vectorizer takes (#2523).\n"
        "function __math_min2<TMathMin>(__a: number, __b: number): number {\n"
        "    return call_intrinsic<number>(\"llvm.minimum\", __a, __b);\n"
        "}\n"
        "function __math_max2<TMathMax>(__a: number, __b: number): number {\n"
        "    return call_intrinsic<number>(\"llvm.maximum\", __a, __b);\n"
        "}\n"
        "function __math_min2f<TMathMinF>(__a: float, __b: float): float {\n"
        "    return call_intrinsic<float>(\"llvm.minimum\", __a, __b);\n"
        "}\n"
        "function __math_max2f<TMathMaxF>(__a: float, __b: float): float {\n"
        "    return call_intrinsic<float>(\"llvm.maximum\", __a, __b);\n"
        "}\n"
        "function __math_hypot3<TMathHypot>(__x: number, __y: number, __z: number): number {\n"
        "    const __ax = __x < 0.0 ? -__x : __x;\n"
        "    const __ay = __y < 0.0 ? -__y : __y;\n"
        "    const __az = __z < 0.0 ? -__z : __z;\n"
        "    const __inf = 1.0 / 0.0;\n"
        "    if (__ax == __inf || __ay == __inf || __az == __inf) return __inf;\n"
        "    if (__ax != __ax || __ay != __ay || __az != __az) return __ax + __ay + __az;\n"
        "    let __m = __ax > __ay ? __ax : __ay;\n"
        "    if (__az > __m) __m = __az;\n"
        "    if (__m == 0.0) return 0.0;\n"
        "    // squares that neither overflow nor lose all their digits: summed as they are\n"
        "    if (__m < 1e150 && __m > 1e-150) return call_intrinsic<number>(\"llvm.sqrt\", __ax * __ax + __ay * __ay + __az * __az);\n"
        "    const __p = __ax / __m;\n"
        "    const __q = __ay / __m;\n"
        "    const __r = __az / __m;\n"
        "    return __m * call_intrinsic<number>(\"llvm.sqrt\", __p * __p + __q * __q + __r * __r);\n"
        "}\n"
        "function __math_min_array<TMathMinArray>(__a: number[]): number {\n"
        "    let __m = 1.0 / 0.0;\n"
        "    for (let __i = 0; __i < __a.length; __i++) __m = __math_min2(__m, __a[__i]);\n"
        "    return __m;\n"
        "}\n"
        "function __math_max_array<TMathMaxArray>(__a: number[]): number {\n"
        "    let __m = -1.0 / 0.0;\n"
        "    for (let __i = 0; __i < __a.length; __i++) __m = __math_max2(__m, __a[__i]);\n"
        "    return __m;\n"
        "}\n"
        "function __math_hypot_array<TMathHypotArray>(__a: number[]): number {\n"
        "    const __inf = 1.0 / 0.0;\n"
        "    let __nan = false;\n"
        "    let __m = 0.0;\n"
        "    for (let __i = 0; __i < __a.length; __i++) {\n"
        "        const __v = __a[__i] < 0.0 ? -__a[__i] : __a[__i];\n"
        "        if (__v == __inf) return __inf;\n"
        "        if (__v != __v) __nan = true;\n"
        "        else if (__v > __m) __m = __v;\n"
        "    }\n"
        "    if (__nan) return 0.0 / 0.0;\n"
        "    if (__m == 0.0) return 0.0;\n"
        "    // squares that neither overflow (however many) nor lose all their digits: summed as they are\n"
        "    const __direct = __m < 1e150 && __m > 1e-150 && __a.length < 1000;\n"
        "    let __sum = 0.0;\n"
        "    for (let __i = 0; __i < __a.length; __i++) {\n"
        "        const __v = __direct ? __a[__i] : __a[__i] / __m;\n"
        "        __sum += __v * __v;\n"
        "    }\n"
        "    return __direct ? call_intrinsic<number>(\"llvm.sqrt\", __sum) : __m * call_intrinsic<number>(\"llvm.sqrt\", __sum);\n"
        "}\n";

    // Math.hypot of n numbers (more than three), as hypot3 is: Infinity if one is, NaN if one is, the squares summed
    // in one go (scaled by the largest where they would overflow or underflow)
    static std::string mathHypotSource(size_t count)
    {
        auto list = [&](const char *each, const char *separator) {
            std::string text;
            for (size_t i = 0; i < count; i++)
            {
                if (i)
                    text += separator;
                std::string item = each;
                for (size_t at; (at = item.find('#')) != std::string::npos;)
                    item.replace(at, 1, std::to_string(i));
                text += item;
            }

            return text;
        };

        auto n = std::to_string(count);
        return "function __math_hypot_n" + n + "<TMathHypotN" + n + ">(" + list("__a#: number", ", ") +
               "): number {\n" + list("    const __b# = __a# < 0.0 ? -__a# : __a#;\n", "") +
               "    const __inf = 1.0 / 0.0;\n" + "    if (" + list("__b# == __inf", " || ") +
               ") return __inf;\n" + "    if (" + list("__b# != __b#", " || ") + ") return " +
               list("__b#", " + ") + ";\n" + "    let __m = __b0;\n" + list("    if (__b# > __m) __m = __b#;\n", "") +
               "    if (__m == 0.0) return 0.0;\n" +
               "    if (__m < 1e150 && __m > 1e-150) return call_intrinsic<number>(\"llvm.sqrt\", " +
               list("__b# * __b#", " + ") + ");\n" + list("    const __c# = __b# / __m;\n", "") +
               "    return __m * call_intrinsic<number>(\"llvm.sqrt\", " + list("__c# * __c#", " + ") + ");\n}\n";
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenMathMinMaxHypot(mlir::Location location, CallExpression callExpression,
                                                             StringRef name, const GenContext &genContext)
    {
        auto arguments = callExpression->arguments;
        auto numberType = getNumberType();
        auto call = [&](StringRef helper, ArrayRef<mlir::Value> operands) -> ValueOrLogicalResult {
            auto funcRef = ensureSourceHelper(location, helper, MATH_MIN_MAX_HELPERS_SOURCE, genContext);
            if (!funcRef)
            {
                return mlir::failure();
            }

            SmallVector<mlir::Value, 4> callOperands(operands.begin(), operands.end());
            return mlirGenCallExpression(location, funcRef, {}, callOperands, genContext);
        };

        // of a spread number[] alone: a loop over it
        if (arguments.size() == 1 && arguments[0] == SyntaxKind::SpreadElement)
        {
            auto spread = arguments[0].as<SpreadElement>()->expression;
            auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(evaluate(spread, genContext));
            if (!arrayType || !isa<mlir_ts::NumberType>(arrayType.getElementType()))
            {
                return mlir::success();
            }

            auto array = mlirGen(spread, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(array)
            return call(name == "min" ? "math_min_array" : name == "max" ? "math_max_array" : "math_hypot_array",
                        {V(array)});
        }

        if (llvm::any_of(arguments, [](auto argument) { return argument == SyntaxKind::SpreadElement; }))
        {
            return mlir::success();
        }

        // of none: Infinity, -Infinity, 0
        if (arguments.empty())
        {
            auto infinity = std::numeric_limits<double>::infinity();
            return V(builder.create<mlir_ts::ConstantOp>(
                location, numberType,
                builder.getF64FloatAttr(name == "min" ? infinity : name == "max" ? -infinity : 0.0)));
        }

        // numbers only: anything else goes to the library, which makes it a number as JavaScript does
        auto allFloats = true;
        for (auto argument : arguments)
        {
            auto type = evaluate(argument, genContext);
            type = type ? mth.wideStorageType(mth.stripLiteralType(type)) : type;
            if (!type || !(isa<mlir_ts::NumberType>(type) || isa<mlir::IntegerType>(type) || isa<mlir::FloatType>(type)))
            {
                return mlir::success();
            }

            auto floatType = dyn_cast<mlir::FloatType>(type);
            allFloats = allFloats && floatType && floatType.getWidth() == 32;
        }

        SmallVector<mlir::Value, 4> values;
        for (auto argument : arguments)
        {
            auto value = mlirGen(argument, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(value)
            values.push_back(V(value));
        }

        if (name == "hypot")
        {
            SmallVector<mlir::Value, 4> operands;
            for (auto value : values)
            {
                operands.push_back(value.getType() == numberType ? value
                                                                 : V(cast(location, numberType, value, genContext)));
            }

            if (operands.size() > 3)
            {
                auto helperName = "math_hypot_n" + std::to_string(operands.size());
                auto funcRef =
                    ensureSourceHelper(location, helperName, mathHypotSource(operands.size()), genContext);
                if (!funcRef)
                {
                    return mlir::failure();
                }

                return mlirGenCallExpression(location, funcRef, {}, operands, genContext);
            }

            // fewer than three: padded with 0
            while (operands.size() < 3)
            {
                operands.push_back(builder.create<mlir_ts::ConstantOp>(location, numberType, builder.getF64FloatAttr(0.0)));
            }

            return call("math_hypot3", operands);
        }

        // of one: the value, a number (Math.min(x) is +x)
        auto helper = (name == "min" ? std::string("math_min2") : std::string("math_max2")) + (allFloats ? "f" : "");
        if (values.size() == 1)
        {
            return V(cast(location, numberType, values[0], genContext));
        }

        // min/max of more: of the first two, then of that and the next
        auto result = call(helper, {values[0], values[1]});
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        for (size_t i = 2; i < values.size(); i++)
        {
            result = call(helper, {V(result), values[i]});
            EXIT_IF_FAILED_OR_NO_VALUE(result)
        }

        // a number, as JavaScript's is (a float min is exact as a float)
        return allFloats ? cast(location, numberType, V(result), genContext) : result;
    }

    // `Atomics.<op>(array, index, ...)` on a plain array (see mlirGen(CallExpression)): one sequentially consistent
    // atomic instruction on `array[index]`, which returns the value the element had before, as JavaScript's Atomics do
    // (store returns the value stored). The index is not checked: it must be one of the array's. Success with no value
    // when this is not such a call, a TypedArray's say, which the default library's Atomics takes.
    ValueOrLogicalResult MLIRGenImpl::mlirGenAtomicsOnArray(mlir::Location location, CallExpression callExpression,
                                                            StringRef op, const GenContext &genContext)
    {
        // LLVM's atomicrmw op codes for an element that is a signed integer, an unsigned one and a float; -1: none
        struct AtomicsOperation
        {
            const char *name;
            size_t arguments;
            int signedCode;
            int unsignedCode;
            int floatCode;
        };
        static const AtomicsOperation operations[] = {
            {"add", 3, 1, 1, 11},     {"sub", 3, 2, 2, 12},      {"and", 3, 3, 3, -1},  {"or", 3, 5, 5, -1},
            {"xor", 3, 6, 6, -1},     {"exchange", 3, 0, 0, 0},  {"max", 3, 7, 9, 13},  {"min", 3, 8, 10, 14},
            {"compareExchange", 4, -1, -1, -1}, {"load", 2, -1, -1, -1}, {"store", 3, -1, -1, -1}};
        auto operation = llvm::find_if(operations, [&](const AtomicsOperation &o) { return op == o.name; });
        if (operation == std::end(operations))
        {
            return mlir::success();
        }

        auto arguments = callExpression->arguments;

        // a kernel's Uint8ClampedArray (a u8[] there): JavaScript's Atomics do not take one
        if (!arguments.empty() && arguments.front() == SyntaxKind::Identifier && genContext.funcOp)
        {
            auto funcOp = genContext.funcOp;
            auto found = gpuClampedParams.find(funcOp.getName().str());
            if (found != gpuClampedParams.end() &&
                found->second.count(MLIRHelper::getName(arguments.front().as<Identifier>())))
            {
                emitError(location) << TSLANG_CODE(20294) << "Atomics." << op << " does not take a Uint8ClampedArray (JavaScript's does not "
                                    "either): use a Uint8Array";
                return mlir::failure();
            }
        }

        auto firstType = evaluate(arguments.front(), genContext);
        auto arrayType = firstType ? dyn_cast<mlir_ts::ArrayType>(mth.wideStorageType(mth.stripLiteralType(firstType)))
                                   : mlir_ts::ArrayType();
        if (!arrayType)
        {
            return mlir::success();
        }

        auto elementType = arrayType.getElementType();
        auto isFloat = isa<mlir_ts::NumberType>(elementType) || isa<mlir::FloatType>(elementType);
        auto integerType = dyn_cast<mlir::IntegerType>(elementType);
        if (!isFloat && !integerType)
        {
            emitError(location) << TSLANG_CODE(20295) << "Atomics." << op << " on an array takes an array of numbers or of integers, not of '"
                                << to_print(elementType) << "'";
            return mlir::failure();
        }

        if (arguments.size() != operation->arguments)
        {
            emitError(location) << TSLANG_CODE(20296) << "Atomics." << op << " takes " << operation->arguments << " arguments: "
                                << (operation->arguments == 2   ? "(array, index)"
                                    : operation->arguments == 3 ? "(array, index, value)"
                                                                : "(array, index, expectedValue, replacementValue)");
            return mlir::failure();
        }

        auto isRmw = operation->signedCode >= 0;
        if (isFloat && ((isRmw && operation->floatCode < 0) || op == "compareExchange"))
        {
            emitError(location) << TSLANG_CODE(20297) << "Atomics." << op << " takes an array of integers, not of '" << to_print(elementType)
                                << "'";
            return mlir::failure();
        }

        // the element itself
        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Expression> referenceArguments;
        referenceArguments.push_back(nf.createElementAccessExpression(arguments[0], arguments[1]));
        auto referenceCall = nf.createCallExpression(nf.createIdentifier(S("ReferenceOf")), undefined, referenceArguments);
        referenceCall->pos = callExpression->pos;
        referenceCall->_end = callExpression->_end;
        auto reference = mlirGen(referenceCall.as<Expression>(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(reference)

        SmallVector<mlir::Value, 4> values;
        for (size_t argument = 2; argument < arguments.size(); argument++)
        {
            auto value = mlirGen(arguments[argument], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(value)
            values.push_back(V(value));
        }

        auto constant = [&](int value) -> mlir::Value {
            return builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(), builder.getI32IntegerAttr(value));
        };
        const int seqCst = 7;
        auto castFn = [this](mlir::Location location, mlir::Type type, mlir::Value value, const GenContext &genContext,
                             bool disableStrictNullCheck) {
            return cast(location, type, value, genContext, disableStrictNullCheck);
        };

        MLIRCustomMethods cm(builder, location, compileOptions);
        if (isRmw)
        {
            auto code = isFloat ? operation->floatCode : integerType.isUnsigned() ? operation->unsignedCode : operation->signedCode;
            return cm.callMethod("atomicrmw", {}, {constant(code), V(reference), values[0], constant(seqCst)}, castFn, genContext);
        }

        if (op == "load")
        {
            return cm.callMethod("atomicload", {}, {V(reference), constant(seqCst)}, castFn, genContext);
        }

        if (op == "store")
        {
            auto stored = cast(location, elementType, values[0], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(stored)
            auto result = cm.callMethod("atomicstore", {}, {V(reference), V(stored), constant(seqCst)}, castFn, genContext);
            if (result.failed())
            {
                return mlir::failure();
            }

            return stored;
        }

        // compareExchange: the value that was there; the replacement is written only when that was the expected one
        auto exchanged = cm.callMethod("cmpxchg", {}, {V(reference), values[0], values[1], constant(seqCst), constant(seqCst)},
                                       castFn, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(exchanged)
        return V(builder.create<mlir_ts::ExtractPropertyOp>(location, elementType, V(exchanged),
                                                            builder.getDenseI64ArrayAttr({0})));
    }

    // `a.push(...xs)`, `a.unshift(...xs)`, `a.splice(start, count, ...xs)`. The builtins take one
    // operand per item, and a spread, whose length is known only at run time, has none to give:
    // it reached ArrayPush as the array itself and failed to verify. Every item argument, spread
    // or not, goes into one array literal instead (a literal spreads at run time), and its elements
    // go in one at a time through the same builtin with no spread, so the casts and the retains
    // stay the builtin's.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenArrayInsertWithSpread(
        mlir::Location location, mlir::Value funcResult, NodeArray<Expression> arguments, const GenContext &genContext)
    {
        auto thisSymbolRefOp = funcResult.getDefiningOp<mlir_ts::ThisSymbolRefOp>();
        if (!thisSymbolRefOp || !mth.isBuiltinFunctionType(funcResult)
            || llvm::none_of(arguments, [](auto argument) { return argument == SyntaxKind::SpreadElement; }))
        {
            return std::nullopt;
        }

        auto calleeName = thisSymbolRefOp->getAttrOfType<mlir::FlatSymbolRefAttr>(StringRef(IDENTIFIER_ATTR_NAME));
        auto functionName = calleeName ? calleeName.getValue() : StringRef();
        auto isPush = functionName == "__array_push";
        auto isSplice = functionName == "__array_splice";
        if (!isPush && !isSplice && functionName != "__array_unshift")
        {
            return std::nullopt;
        }

        auto thisValue = thisSymbolRefOp.getThisVal();
        auto arrayType = dyn_cast<mlir_ts::ArrayType>(thisValue.getType());
        if (!arrayType)
        {
            return std::nullopt;
        }

        mlir::Value removed;
        auto generate = [&]() -> ValueOrLogicalResult {
            MLIRCodeLogic mcl(builder, compileOptions);
            auto arrayRef = mcl.GetReferenceFromValue(location, thisValue);
            if (!arrayRef && !thisValue.getDefiningOp<mlir_ts::ConstantOp>())
            {
                // an array a call made (`Object.keys(o).push("z")`): it has no place of its own, so it is
                // given one for the call; the array grows there and the call's result is the same
                arrayRef = builder.create<mlir_ts::VariableOp>(location, mlir_ts::RefType::get(arrayType), thisValue,
                                                               builder.getBoolAttr(false), builder.getIndexAttr(0));
            }

            if (!arrayRef)
            {
                emitError(location) << TSLANG_CODE(20020) << "Can't get reference of the array, ensure const array is not used";
                return mlir::failure();
            }

            // splice's start and delete count are positions, not items, and come first
            auto itemsFrom = isSplice ? 2 : 0;
            SmallVector<mlir::Value, 2> positions;
            for (auto index = 0; index < itemsFrom; index++)
            {
                if (index >= (int)arguments.size() || arguments[index] == SyntaxKind::SpreadElement)
                {
                    emitError(location) << TSLANG_CODE(20298) << "splice with spread items needs its start and delete count as arguments of their own";
                    return mlir::failure();
                }

                auto result = mlirGen(arguments[index], genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                auto value = V(result);
                CAST(value, location, getNumberType(), value, genContext);
                positions.push_back(value);
            }

            NodeFactory nf(NodeFactoryFlags::None);

            NodeArray<Expression> itemArguments;
            for (auto index = itemsFrom; index < (int)arguments.size(); index++)
            {
                itemArguments.push_back(arguments[index]);
            }

            GenContext itemsGenContext(genContext);
            itemsGenContext.clearReceiverTypes();
            itemsGenContext.receiverType = arrayType;
            // (what the items' literal is made of here: `[...xs]` of one spread may be `xs` itself - a `const` of an
            // array literal folded to its value - which is not new, and must not be given back after the copy)
            auto *itemsBlock = builder.getInsertionBlock();
            auto itemsAt = builder.getInsertionPoint();
            mlir::Operation *beforeItems = itemsAt == itemsBlock->begin() ? nullptr : &*std::prev(itemsAt);
            auto itemsResult = mlirGen(nf.createArrayLiteralExpression(itemArguments), itemsGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(itemsResult)
            auto items = V(itemsResult);
            auto *itemsOp = items.getDefiningOp();
            auto itemsMadeHere = itemsOp && itemsOp->getBlock() == itemsBlock && (!beforeItems || beforeItems->isBeforeInBlock(itemsOp));
            if (items.getType() != arrayType)
            {
                CAST(items, location, arrayType, items, genContext);
            }

            if (isPush)
            {
                if (mlir::failed(mlirGenAppendArrayByEachElement(location, arrayRef, items, genContext)))
                {
                    return mlir::failure();
                }
            }
            else
            {
                SymbolTableScopeT varScope(symbolTable);

                auto dstArrayVarDecl = std::make_shared<VariableDeclarationDOM>(".dst_array", arrayType, location);
                dstArrayVarDecl->setReadWriteAccess(true);
                DECLARE(dstArrayVarDecl, arrayRef);

                auto itemsVarDecl = std::make_shared<VariableDeclarationDOM>(".items", arrayType, location);
                DECLARE(itemsVarDecl, items);

                auto _dst_array = nf.createIdentifier(S(".dst_array"));
                auto _items = nf.createIdentifier(S(".items"));
                auto _at = nf.createIdentifier(S(".at"));
                auto _i = nf.createIdentifier(S(".i"));
                auto _length = [&](Identifier array) {
                    return nf.createPropertyAccessExpression(array, nf.createIdentifier(S(LENGTH_FIELD_NAME)));
                };
                auto _splice = [&](Expression start, Expression count, Expression item) {
                    NodeArray<Expression> spliceArguments;
                    spliceArguments.push_back(start);
                    spliceArguments.push_back(count);
                    if (item)
                    {
                        spliceArguments.push_back(item);
                    }

                    return nf.createExpressionStatement(nf.createCallExpression(
                        nf.createPropertyAccessExpression(_dst_array, nf.createIdentifier(S("splice"))), undefined, spliceArguments));
                };
                auto _assign = [&](Expression value) {
                    return nf.createExpressionStatement(nf.createBinaryExpression(_at, nf.createToken(SyntaxKind::EqualsToken), value));
                };
                auto _zero = [&]() { return nf.createNumericLiteral(S("0")); };

                // let .at = 0 (unshift), or splice's start where JavaScript puts it: a negative one
                // counts from the end and stops at 0, one past the end is the end
                NodeArray<VariableDeclaration> atDeclarations;
                if (isSplice)
                {
                    auto startVarDecl = std::make_shared<VariableDeclarationDOM>(".start", getNumberType(), location);
                    DECLARE(startVarDecl, positions[0]);
                    auto countVarDecl = std::make_shared<VariableDeclarationDOM>(".count", getNumberType(), location);
                    DECLARE(countVarDecl, positions[1]);

                    auto _start = nf.createIdentifier(S(".start"));
                    atDeclarations.push_back(nf.createVariableDeclaration(_at, undefined, undefined, _start));
                    if (mlir::failed(mlirGen(nf.createVariableStatement(undefined, nf.createVariableDeclarationList(atDeclarations, NodeFlags::Let)), genContext)))
                    {
                        return mlir::failure();
                    }

                    // if (.at < 0) { .at = .at + .dst_array.length; if (.at < 0) .at = 0; }
                    // else if (.at > .dst_array.length) .at = .dst_array.length;
                    NodeArray<Statement> fromEnd;
                    fromEnd.push_back(_assign(nf.createBinaryExpression(_at, nf.createToken(SyntaxKind::PlusToken), _length(_dst_array))));
                    fromEnd.push_back(nf.createIfStatement(
                        nf.createBinaryExpression(_at, nf.createToken(SyntaxKind::LessThanToken), _zero()), _assign(_zero())));
                    auto normalize = nf.createIfStatement(
                        nf.createBinaryExpression(_at, nf.createToken(SyntaxKind::LessThanToken), _zero()),
                        nf.createBlock(fromEnd),
                        nf.createIfStatement(
                            nf.createBinaryExpression(_at, nf.createToken(SyntaxKind::GreaterThanToken), _length(_dst_array)),
                            _assign(_length(_dst_array))));
                    if (mlir::failed(mlirGen(normalize, genContext)))
                    {
                        return mlir::failure();
                    }

                    // the delete runs first; everything before .at stays where it is. What it removes is
                    // splice's result.
                    NodeArray<Expression> deleteArguments;
                    deleteArguments.push_back(_start);
                    deleteArguments.push_back(nf.createIdentifier(S(".count")));
                    auto deleted = mlirGen(nf.createCallExpression(
                        nf.createPropertyAccessExpression(_dst_array, nf.createIdentifier(S("splice"))), undefined, deleteArguments), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(deleted)
                    removed = V(deleted);
                }
                else
                {
                    atDeclarations.push_back(nf.createVariableDeclaration(_at, undefined, undefined, _zero()));
                    if (mlir::failed(mlirGen(nf.createVariableStatement(undefined, nf.createVariableDeclarationList(atDeclarations, NodeFlags::Let)), genContext)))
                    {
                        return mlir::failure();
                    }
                }

                // for (let .i = 0; .i < .items.length; ++.i) .dst_array.splice(.at + .i, 0, .items[.i]);
                NodeArray<VariableDeclaration> declarations;
                declarations.push_back(nf.createVariableDeclaration(_i, undefined, undefined, _zero()));
                auto initVars = nf.createVariableDeclarationList(declarations, NodeFlags::Let);
                auto cond = nf.createBinaryExpression(_i, nf.createToken(SyntaxKind::LessThanToken), _length(_items));
                auto incr = nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::PlusPlusToken), _i);
                auto insert = _splice(
                    nf.createBinaryExpression(_at, nf.createToken(SyntaxKind::PlusToken), _i), _zero(), nf.createElementAccessExpression(_items, _i));
                if (mlir::failed(mlirGen(nf.createForStatement(initVars, cond, incr, insert), genContext)))
                {
                    return mlir::failure();
                }
            }

            if (itemsMadeHere)
            {
                markCopiedOutArrayOwned(location, items);
            }

            // splice gives back what it removed; push and unshift the new length
            if (removed)
            {
                return removed;
            }

            auto loadedArray = builder.create<mlir_ts::LoadOp>(location, arrayType, arrayRef);
            return V(builder.create<mlir_ts::LengthOfOp>(location, builder.getIndexType(), loadedArray));
        };

        return generate();
    }

    mlir::Type MLIRGenImpl::instantiateErasedGenericResultType(mlir::Location location, SignatureDeclarationBase signature,
                                                               mlir::Type thisType, NodeArray<TypeNode> typeArguments,
                                                               SmallVector<mlir::Value, 4> &operands,
                                                               const GenContext &genContext)
    {
        llvm::SmallVector<TypeParameterDOM::TypePtr> typeParams;
        if (mlir::failed(processTypeParameters(signature->typeParameters, typeParams, genContext)))
        {
            return mlir::Type();
        }

        GenContext signatureGenContext(genContext);
        signatureGenContext.clearScopeVars();
        signatureGenContext.thisType = thisType;
        signatureGenContext.typeParamsWithArgs.clear();
        if (typeArguments.size() > 0)
        {
            auto [result, isGeneric] = zipTypeParametersWithArguments(location, typeParams, typeArguments,
                                                                      signatureGenContext.typeParamsWithArgs, genContext);
            if (mlir::failed(result) || isGeneric == IsGeneric::True)
            {
                return mlir::Type();
            }
        }
        else
        {
            // each type parameter from the arguments, matched with the parameters it types
            GenContext templateGenContext(signatureGenContext);
            for (auto &typeParam : typeParams)
            {
                templateGenContext.typeParamsWithArgs[typeParam->getName()] =
                    std::make_pair(typeParam, getNamedGenericType(typeParam->getName()));
            }

            auto [proto, templateType, results] = mlirGenFunctionSignaturePrototype(signature, true, templateGenContext);
            if (!templateType || templateType.getNumInputs() < operands.size())
            {
                return mlir::Type();
            }

            StringMap<mlir::Type> inferred;
            auto offset = templateType.getNumInputs() - operands.size();
            for (auto [index, operand] : llvm::enumerate(operands))
            {
                inferType(location, templateType.getInput(offset + index), operand.getType(), inferred, genContext);
            }

            for (auto &typeParam : typeParams)
            {
                auto found = inferred.find(typeParam->getName());
                if (found == inferred.end() || !found->getValue() || mth.isGenericType(found->getValue()))
                {
                    return mlir::Type();
                }

                signatureGenContext.typeParamsWithArgs[typeParam->getName()] =
                    std::make_pair(typeParam, mth.wideStorageType(found->getValue()));
            }
        }

        auto [proto, funcType, results] = mlirGenFunctionSignaturePrototype(signature, true, signatureGenContext);
        if (!funcType || funcType.getNumResults() != 1 || mth.isGenericType(funcType.getResult(0)))
        {
            return mlir::Type();
        }

        return funcType.getResult(0);
    }

    // A class named as the argument of a generic function's parameter declared as a bare type parameter
    // (`function Mixin<T extends Ctor>(Base: T)` called as `Mixin(A)`): T is inferred as the class, and the
    // specialization uses it at compile time only. Any other parameter typed by a class keeps the class name
    // as it is (no run-time value: an error).
    SmallVector<unsigned> MLIRGenImpl::classNamesGivenToTypeParameters(mlir::Value funcResult,
                                                                       ArrayRef<mlir::Value> operands)
    {
        SmallVector<unsigned> indexes;
        auto symbolOp = funcResult ? funcResult.getDefiningOp<mlir_ts::SymbolRefOp>() : mlir_ts::SymbolRefOp();
        if (!symbolOp || !symbolOp->hasAttrOfType<mlir::BoolAttr>(GENERIC_ATTR_NAME)
            || llvm::none_of(operands, [](mlir::Value operand) { return operand && operand.getDefiningOp<mlir_ts::ClassRefOp>(); }))
        {
            return indexes;
        }

        auto functionGenericTypeInfo = getGenericFunctionInfoByFullName(symbolOp.getIdentifierAttr().getValue());
        if (!functionGenericTypeInfo || !functionGenericTypeInfo->functionDeclaration)
        {
            return indexes;
        }

        auto declarationParams = functionGenericTypeInfo->functionDeclaration->parameters;
        for (auto [index, operand] : enumerate(operands))
        {
            if (index >= declarationParams.size() || declarationParams[index]->dotDotDotToken)
            {
                break;
            }

            if (!operand || !operand.getDefiningOp<mlir_ts::ClassRefOp>())
            {
                continue;
            }

            auto paramTypeNode = declarationParams[index]->type;
            if (!paramTypeNode || paramTypeNode != SyntaxKind::TypeReference)
            {
                continue;
            }

            auto typeReference = paramTypeNode.as<TypeReferenceNode>();
            if (typeReference->typeArguments.size() > 0)
            {
                continue;
            }

            auto typeName = MLIRHelper::getName(typeReference->typeName);
            if (llvm::any_of(functionGenericTypeInfo->typeParams,
                             [&](auto &typeParam) { return typeParam->getName() == typeName; }))
            {
                indexes.push_back(index);
            }
        }

        return indexes;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenCallExpression(mlir::Location location, mlir::Value funcResult,
                                               NodeArray<TypeNode> typeArguments, SmallVector<mlir::Value, 4> &operands,
                                               const GenContext &genContext)
    {
        // a generic interface method, erased to `any`: called as it is, and its result unboxed to the
        // type its type arguments give it - the checked cast `<T>anyValue` is
        if (auto *calleeOp = funcResult ? funcResult.getDefiningOp() : nullptr)
        {
            auto erased = erasedGenericCallees.find(calleeOp);
            if (erased != erasedGenericCallees.end())
            {
                auto signature = erased->second;
                erasedGenericCallees.erase(erased);

                auto thisType = calleeOp->getOperand(0).getType();
                auto resultType =
                    instantiateErasedGenericResultType(location, signature, thisType, typeArguments, operands, genContext);
                auto callResult = mlirGenCallExpression(location, funcResult, {}, operands, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(callResult)
                auto callValue = V(callResult);
                if (!resultType || resultType == callValue.getType() || mth.isNoneType(resultType) ||
                    resultType == getVoidType())
                {
                    return callValue;
                }

                CAST_A(unboxed, location, resultType, callValue, genContext);
                return unboxed;
            }
        }

        GenContext specGenContext(genContext);
        specGenContext.callOperands = operands;

        auto classNameOperands = classNamesGivenToTypeParameters(funcResult, operands);

        // get function ref.
        auto result = mlirGenSpecialized(location, funcResult, typeArguments, operands, specGenContext);
        EXIT_IF_FAILED(result)
        auto actualFuncRefValue = V(result);

        // the specialization knows the class by its type (`T` is the class: `class extends Base`, `new Base()`
        // name it at compile time), so the argument itself is never read: a class name has no run-time value
        // of the instance type it was inferred as. Give the parameter a null of that type
        for (auto index : classNameOperands)
        {
            auto classType = operands[index].getType();
            // a cast of its own: the checked one (strict null) refuses null for a class type
            mlir::Value nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
            operands[index] = builder.create<mlir_ts::CastOp>(location, classType, nullValue);
        }

        if (!result.value && genContext.allowPartialResolve)
        {
            return mlir::success();
        }

        if (auto symbolRefOp = actualFuncRefValue.getDefiningOp<mlir_ts::SymbolRefOp>())
        {
            // The collector's own API - lib.native.d.ts declares GC_gcollect and the weak-link
            // functions WeakRef is built on - exists only in a `gc` program: no other model links
            // the collector, so a call to it was an unresolved symbol at link time instead
            if (!compileOptions.needsGCRuntime() && symbolRefOp.getIdentifier().starts_with("GC_"))
            {
                emitError(location) << TSLANG_CODE(20299) << "" << "'" << symbolRefOp.getIdentifier()
                                         << "' is part of the garbage collector, which -mm="
                                         << memoryModelName(compileOptions.memoryModel)
                                         << " does not have; it needs -mm=gc, as does WeakRef, which is built on it";
                return mlir::failure();
            }

            // special case when TypePredicateType is used in generic function and failed constraints
            if (symbolRefOp.getIdentifier() == "")
            {
                if (auto funcType = mlir::dyn_cast<mlir_ts::FunctionType>(symbolRefOp.getType()))
                {
                    if (funcType.getNumInputs() == 0 && funcType.getNumResults() == 1)
                    {
                        if (auto litType = dyn_cast<mlir_ts::LiteralType>(funcType.getResult(0)))
                        {
                            return V(builder.create<mlir_ts::ConstantOp>(location, litType, litType.getValue()));                            
                        }
                    }
                }
            }
        }

        if (mth.isBuiltinFunctionType(actualFuncRefValue))
        {
            return mlirGenCallBuiltInFunction(location, 
                actualFuncRefValue, typeArguments, operands, genContext);
        }

        if (auto optFuncRef = dyn_cast<mlir_ts::OptionalType>(actualFuncRefValue.getType());
            optFuncRef && plainCallOfOptional && mth.isAnyFunctionType(optFuncRef.getElementType()))
        {
            plainCallOfOptional = false;
            if (mlir::failed(mlirGenFunctionValuePresent(location, actualFuncRefValue, genContext)))
            {
                return mlir::failure();
            }

            mlir::Value innerFuncRef =
                builder.create<mlir_ts::ValueOp>(location, optFuncRef.getElementType(), actualFuncRefValue);
            innerFuncRef = cppMethodAccessAgain(location, actualFuncRefValue, innerFuncRef, genContext);
            if (!innerFuncRef)
            {
                return mlir::failure();
            }

            return mlirGenCallExpression(location, innerFuncRef, typeArguments, operands, genContext);
        }

        if (auto optFuncRef = dyn_cast<mlir_ts::OptionalType>(actualFuncRefValue.getType()))
        {
            CAST_A(condValue, location, getBooleanType(), actualFuncRefValue, genContext);

            auto resultType = mth.getReturnTypeFromFuncRef(optFuncRef.getElementType());

            LLVM_DEBUG(llvm::dbgs() << "\n!! Conditional call, return type: " << resultType << "\n";);

            auto hasReturn = !mth.isNoneType(resultType) && resultType != getVoidType();
            auto ifOp = hasReturn
                            ? builder.create<mlir_ts::IfOp>(location, getOptionalType(resultType), condValue, true)
                            : builder.create<mlir_ts::IfOp>(location, condValue, false);

            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());

            // value if true

            mlir::Value innerFuncRef =
                builder.create<mlir_ts::ValueOp>(location, optFuncRef.getElementType(), actualFuncRefValue);
            innerFuncRef = cppMethodAccessAgain(location, actualFuncRefValue, innerFuncRef, genContext);
            if (!innerFuncRef)
            {
                // after it, not before it: a position before an op that is then erased is a dangling iterator
                builder.setInsertionPointAfter(ifOp);
                ifOp.erase();
                return mlir::failure();
            }

            auto result = mlirGenCallExpression(location, innerFuncRef, typeArguments, operands, genContext);
            // a failed call (e.g. too few arguments) must fail the expression, not leave an
            // empty branch behind - for a void callee that silently dropped the call. Nor may the
            // half-built if stay in the IR for a caller that carries on (as in conditionalValue)
            if (mlir::failed(result))
            {
                builder.setInsertionPointAfter(ifOp);
                ifOp.erase();
                return mlir::failure();
            }
            auto value = V(result);
            if (value)
            {
                auto optValue =
                    mlirGenOptionalValueOf(location, value);
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{optValue});

                // else
                builder.setInsertionPointToStart(&ifOp.getElseRegion().front());

                auto optUndefValue = builder.create<mlir_ts::OptionalUndefOp>(location, getOptionalType(resultType));
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{optUndefValue});
            }

            builder.setInsertionPointAfter(ifOp);

            if (hasReturn)
            {
                return ifOp.getResults().front();
            }

            return mlir::success();
        }

        // in a partial resolve too: the first overload's parameters can't take another's arguments
        actualFuncRefValue = resolveCppOverload(location, actualFuncRefValue, operands, genContext);
        if (!actualFuncRefValue)
        {
            return mlir::failure();
        }

        return mlirGenCall(location, actualFuncRefValue, operands, genContext);
    }

    // How well an argument fits a parameter of an overload (resolveCppOverload,
    // resolveConstructorOverload): 3 its type, 2 an integer for an integer or a float for a float, or
    // a derived class for a base class, 1 any other conversion, 0 none
    int MLIRGenImpl::overloadArgumentFit(mlir::Location location, mlir::Type argType, mlir::Type paramType)
    {
        // whether derivedClass is baseClass or derives from it
        std::function<bool(mlir_ts::ClassType, mlir_ts::ClassType)> isOrDerivesFrom =
            [&](mlir_ts::ClassType derivedClass, mlir_ts::ClassType baseClass) {
                if (derivedClass == baseClass)
                {
                    return true;
                }

                auto derivedInfo = getClassInfoByFullName(derivedClass.getName().getValue());
                return derivedInfo && llvm::any_of(derivedInfo->baseClasses, [&](ClassInfo::TypePtr base) {
                           return isOrDerivesFrom(base->classType, baseClass);
                       });
            };

        if (argType == paramType)
        {
            return 3;
        }

        // an optional parameter (`count: int = 0`) takes what it holds as well as that: scored as
        // optional<si32>, an int fitted only by conversion, and `new Array<int>(10)` went to
        // `(...args: T[])` declared after `(count: int)`
        paramType = mth.stripOptionalType(paramType);

        auto literalType = dyn_cast<mlir_ts::LiteralType>(argType);
        auto baseType = literalType ? literalType.getElementType() : argType;
        // `number` is a C `double`, as f64 is
        auto isDouble = [](mlir::Type type) { return isa<mlir_ts::NumberType>(type) || type.isF64(); };
        if (baseType == paramType || (isDouble(baseType) && isDouble(paramType)))
        {
            return 3;
        }

        // a class is a C++ pointer, and `T | null` the same pointer: a `T` fits it as `T` does,
        // and a class derived from T as a derived-to-base conversion
        if (auto argClass = dyn_cast<mlir_ts::ClassType>(baseType))
        {
            auto classFit = [&](mlir::Type type) {
                auto paramClass = dyn_cast<mlir_ts::ClassType>(type);
                return !paramClass ? 0 : argClass == paramClass ? 3 : isOrDerivesFrom(argClass, paramClass) ? 2 : 0;
            };

            auto classBest = classFit(paramType);
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(paramType))
            {
                for (auto member : unionType.getTypes())
                {
                    classBest = std::max(classBest, classFit(member));
                }
            }

            if (classBest)
            {
                return classBest;
            }
        }

        // an integer for an integer, a float for a float, before a conversion between the two
        // (C++ ranks a promotion or an integral conversion above a floating-integral one)
        auto isFloat = [&](mlir::Type type) { return isDouble(type) || isa<mlir::FloatType>(type); };
        if ((isa<mlir::IntegerType>(baseType) && isa<mlir::IntegerType>(paramType)) || (isFloat(baseType) && isFloat(paramType)))
        {
            return 2;
        }

        if ((isPromotableNumeric(baseType) && isPromotableNumeric(paramType)) || mth.canCastFromTo(location, baseType, paramType))
        {
            return 1;
        }

        // a union fits as the member that fits worst: `const n = c ? 1 : 4096` is `1 | 4096`, an int either way,
        // and `new Uint8Array(n)` found no constructor for it (#2511)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(baseType))
        {
            auto worst = unionType.getTypes().empty() ? 0 : 3;
            for (auto member : unionType.getTypes())
            {
                worst = std::min(worst, overloadArgumentFit(location, member, paramType));
            }

            return worst;
        }

        return 0;
    }

    // Of overloads (a class's constructors, a method's: resolveConstructorOverload, resolveMethodOverload), the index of
    // the one the arguments fit best, by their types before they are generated - an argument is generated for its
    // parameter's type (an array literal for T[]), so the parameters have to be known first. A tie goes to the overload
    // declared first; -1 when none fits; `unknown` when an argument's type can't be known here (a function, a spread).
    // withThis: input 0 of each is `this`.
    int MLIRGenImpl::pickOverloadByArguments(mlir::Location location, ArrayRef<mlir_ts::FunctionType> funcTypes, bool withThis,
                                             NodeArray<Expression> arguments, bool &unknown, const GenContext &genContext)
    {
        unknown = false;
        // a function argument is typed by its parameter, and a spread has no count: neither tells
        SmallVector<mlir::Type> argumentTypes;
        for (auto argument : arguments)
        {
            if (argument == SyntaxKind::SpreadElement || argument == SyntaxKind::ArrowFunction
                || argument == SyntaxKind::FunctionExpression)
            {
                unknown = true;
                return -1;
            }

            auto type = evaluate(argument, genContext);
            if (!type)
            {
                unknown = true;
                return -1;
            }

            argumentTypes.push_back(type);
        }

        // an array literal is generated for its parameter's type: `[250]` evaluates s32[], and fits
        // `data: u8[]` as its elements fit u8 (`new TypedArray<u8>([250])` of a class with a second
        // constructor found none that took s32[]); an empty one fits any array
        auto argumentFit = [&](size_t index, mlir::Type param) {
            auto fit = overloadArgumentFit(location, argumentTypes[index], param);
            auto arrayParam = dyn_cast<mlir_ts::ArrayType>(mth.stripOptionalType(param));
            if (fit > 0 || !arrayParam || arguments[index] != SyntaxKind::ArrayLiteralExpression)
            {
                return fit;
            }

            auto elementsFit = 3;
            for (auto element : arguments[index].as<ArrayLiteralExpression>()->elements)
            {
                auto elementType = element == SyntaxKind::SpreadElement ? mlir::Type() : evaluate(element, genContext);
                if (!elementType)
                {
                    return 0;
                }

                elementsFit = std::min(elementsFit, overloadArgumentFit(location, elementType, arrayParam.getElementType()));
            }

            return elementsFit;
        };

        auto bestScore = -1;
        auto best = -1;
        for (auto [candidate, funcType] : llvm::enumerate(funcTypes))
        {
            auto params = withThis ? funcType.getInputs().drop_front() : funcType.getInputs();
            auto isVarArg = funcType.isVarArg() && !params.empty();
            auto fixedParams = isVarArg ? params.drop_back() : params;
            if (!isVarArg && argumentTypes.size() > params.size())
            {
                continue;
            }

            auto score = 0;
            auto fits = true;
            for (auto [index, param] : llvm::enumerate(fixedParams))
            {
                if (index >= argumentTypes.size())
                {
                    // a parameter left out has to take `undefined`
                    fits &= isa<mlir_ts::OptionalType, mlir_ts::UndefinedType>(param);
                    continue;
                }

                auto argFit = argumentFit(index, param);
                fits &= argFit > 0;
                score += argFit;
            }

            if (isVarArg)
            {
                auto restType = params.back();
                if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(restType))
                {
                    restType = arrayType.getElementType();
                }

                for (auto index = fixedParams.size(); index < argumentTypes.size(); index++)
                {
                    auto argFit = argumentFit(index, restType);
                    fits &= argFit > 0;
                    score += argFit;
                }
            }

            // the first declared wins a tie
            if (fits && score > bestScore)
            {
                bestScore = score;
                best = static_cast<int>(candidate);
            }
        }

        return best;
    }

    // `new C(...)` of a class with constructor overloads (mlirGenClassConstructorOverloadNames): the
    // name of the one the arguments fit best (pickOverloadByArguments). An empty name, with an error,
    // when none fits. CONSTRUCTOR_NAME for a class with one constructor, or when an argument's type
    // can't be known here.
    std::string MLIRGenImpl::resolveConstructorOverload(mlir::Location location, ClassInfo::TypePtr classInfo,
                                                        NodeArray<Expression> arguments, const GenContext &genContext)
    {
        SmallVector<int> candidates;
        for (auto [index, method] : llvm::enumerate(classInfo->methods))
        {
            if (!method.isStatic && cppOverloadedName(method.name) == CONSTRUCTOR_NAME)
            {
                candidates.push_back(static_cast<int>(index));
            }
        }

        if (candidates.size() < 2)
        {
            return CONSTRUCTOR_NAME;
        }

        // the declaration order: `constructor`, `constructor#1`, ...
        auto overloadIndex = [&](int methodIndex) {
            auto suffix = StringRef(classInfo->methods[methodIndex].name).split(CPP_OVERLOAD_SEPARATOR).second;
            auto value = 0;
            return suffix.getAsInteger(10, value) ? 0 : value;
        };

        llvm::sort(candidates, [&](int left, int right) { return overloadIndex(left) < overloadIndex(right); });

        SmallVector<mlir_ts::FunctionType> funcTypes;
        for (auto candidate : candidates)
        {
            auto &method = classInfo->methods[candidate];
            funcTypes.push_back(method.declaredFuncType ? method.declaredFuncType : method.funcType);
        }

        auto unknown = false;
        auto picked = pickOverloadByArguments(location, funcTypes, true, arguments, unknown, genContext);
        if (unknown)
        {
            return CONSTRUCTOR_NAME;
        }

        auto best = picked < 0 ? -1 : candidates[picked];
        if (best < 0)
        {
            // a partial resolve may not know the arguments' types yet: the full one reports it
            if (genContext.allowPartialResolve)
            {
                return CONSTRUCTOR_NAME;
            }

            SmallVector<mlir::Type> argumentTypes;
            for (auto argument : arguments)
            {
                argumentTypes.push_back(evaluate(argument, genContext));
            }

            auto diagnostic = emitError(location) << TSLANG_CODE(20300);
            diagnostic << "no constructor of '" << classInfo->name << "' takes these arguments (";
            for (auto [index, type] : llvm::enumerate(argumentTypes))
            {
                if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
                {
                    type = literalType.getElementType();
                }

                diagnostic << (index ? ", " : "") << to_print(type);
            }

            diagnostic << "); it has:";
            for (auto candidate : candidates)
            {
                auto &method = classInfo->methods[candidate];
                auto funcType = method.declaredFuncType ? method.declaredFuncType : method.funcType;
                diagnostic << "\n  constructor(";
                for (auto [index, param] : llvm::enumerate(funcType.getInputs().drop_front()))
                {
                    diagnostic << (index ? ", " : "") << to_print(param);
                }

                diagnostic << ")";
            }

            return std::string();
        }

        return classInfo->methods[best].name;
    }

    // `o.m(...)` of a method a class implements more than once (mlirGenClassMethodOverloadNames): the call of the overload
    // the arguments fit best (pickOverloadByArguments), `o.m#N(...)`, from the class of `o` and its bases - an override
    // hides the overload it overrides. `C.m(...)` of the class's name is a static method's. undefined when the call is
    // left as it is (one overload, an argument whose type can't be known here); `failed`, with an error, when none fits.
    Expression MLIRGenImpl::resolveMethodOverload(CallExpression callExpression, bool &failed, const GenContext &genContext)
    {
        failed = false;
        if (overloadedMethodNames.empty())
        {
            return undefined;
        }

        auto callee = stripParentheses(callExpression->expression);
        if (callee != SyntaxKind::PropertyAccessExpression || callee.as<PropertyAccessExpression>()->name != SyntaxKind::Identifier)
        {
            return undefined;
        }

        auto access = callee.as<PropertyAccessExpression>();
        auto name = MLIRHelper::getName(access->name);
        if (!overloadedMethodNames.contains(name))
        {
            return undefined;
        }

        auto object = access->expression;
        auto objectType = evaluate(object, genContext);
        if (objectType)
        {
            objectType = mth.stripOptionalType(objectType);
        }

        auto classType = objectType ? dyn_cast<mlir_ts::ClassType>(objectType) : mlir_ts::ClassType();
        if (!classType)
        {
            return undefined;
        }

        auto location = loc(callExpression);
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        if (!classInfo)
        {
            return undefined;
        }

        auto isStatic = object == SyntaxKind::Identifier && MLIRHelper::getName(object.as<Identifier>()) == classInfo->name;

        struct Candidate
        {
            ClassInfo::TypePtr owner;
            int methodIndex;
        };

        SmallVector<Candidate> candidates;
        llvm::StringSet<> names;
        std::function<void(ClassInfo::TypePtr)> collect = [&](ClassInfo::TypePtr owner) {
            for (auto [index, method] : llvm::enumerate(owner->methods))
            {
                if (method.isStatic != isStatic || !method.funcType || cppOverloadedName(method.name) != name
                    || !names.insert(method.name).second)
                {
                    continue;
                }

                candidates.push_back({owner, static_cast<int>(index)});
            }

            for (auto &base : owner->baseClasses)
            {
                collect(base);
            }
        };
        collect(classInfo);

        if (candidates.size() < 2)
        {
            return undefined;
        }

        // an instance method's input 0 is `this`; a static method has none
        SmallVector<mlir_ts::FunctionType> funcTypes;
        for (auto &candidate : candidates)
        {
            funcTypes.push_back(candidate.owner->methods[candidate.methodIndex].funcType);
        }

        auto unknown = false;
        auto picked = pickOverloadByArguments(location, funcTypes, !isStatic, callExpression->arguments, unknown, genContext);
        if (unknown)
        {
            return undefined;
        }

        if (picked < 0)
        {
            // a partial resolve may not know the arguments' types yet: the full one reports it
            if (genContext.allowPartialResolve)
            {
                return undefined;
            }

            auto diagnostic = emitError(location) << TSLANG_CODE(20301);
            diagnostic << "no overload of '" << name << "' takes these arguments (";
            for (auto [index, argument] : llvm::enumerate(callExpression->arguments))
            {
                auto type = evaluate(argument, genContext);
                if (auto literalType = type ? dyn_cast<mlir_ts::LiteralType>(type) : mlir_ts::LiteralType())
                {
                    type = literalType.getElementType();
                }

                diagnostic << (index ? ", " : "") << (type ? to_print(type) : std::string("?"));
            }

            diagnostic << "); it has:";
            for (auto funcType : funcTypes)
            {
                diagnostic << "\n  " << name << "(";
                for (auto [index, param] : llvm::enumerate(isStatic ? funcType.getInputs() : funcType.getInputs().drop_front()))
                {
                    diagnostic << (index ? ", " : "") << to_print(param);
                }

                diagnostic << ")";
            }

            failed = true;
            return undefined;
        }

        auto &chosen = candidates[picked].owner->methods[candidates[picked].methodIndex];
        if (chosen.name == name)
        {
            return undefined;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto memberName = nf.createIdentifier(stows(chosen.name));
        memberName->pos = access->name->pos;
        memberName->_end = access->name->_end;
        PropertyAccessExpression newAccess = access->questionDotToken
                             ? PropertyAccessExpression(nf.createPropertyAccessChain(object, access->questionDotToken, memberName))
                             : nf.createPropertyAccessExpression(object, memberName);
        newAccess->pos = access->pos;
        newAccess->_end = access->_end;
        newAccess->parent = access->parent;
        CallExpression newCall = callExpression->questionDotToken
                           ? (CallExpression)nf.createCallChain(newAccess, callExpression->questionDotToken, callExpression->typeArguments,
                                                callExpression->arguments)
                           : nf.createCallExpression(newAccess, callExpression->typeArguments, callExpression->arguments);
        newCall->pos = callExpression->pos;
        newCall->_end = callExpression->_end;
        newCall->parent = callExpression->parent;
        return newCall;
    }

    // A call of a C++ overloaded method of a @cpp class (mlirGenClassCppOverloadNames): the member
    // access found the first method of that name; this picks the one the arguments fit best, from
    // the class and its bases, as C++ would at compile time. funcRefValue itself for any other
    // callee; null, with an error, when no overload fits or two fit as well.
    mlir::Value MLIRGenImpl::resolveCppOverload(mlir::Location location, mlir::Value funcRefValue,
                                                mlir::ArrayRef<mlir::Value> operands, const GenContext &genContext)
    {
        mlir::Value thisValue;
        StringRef identifier;
        if (auto virtualRef = funcRefValue.getDefiningOp<mlir_ts::ThisVirtualSymbolRefOp>())
        {
            thisValue = virtualRef.getThisVal();
            identifier = virtualRef.getIdentifier();
        }
        else if (auto symbolRef = funcRefValue.getDefiningOp<mlir_ts::ThisSymbolRefOp>())
        {
            thisValue = symbolRef.getThisVal();
            identifier = symbolRef.getIdentifier();
        }

        if (!thisValue || !isCppVTableMethod(funcRefValue))
        {
            return funcRefValue;
        }

        // a method found in a base class is called on the object cast to it: the overloads are those
        // of the object's own class
        if (auto castOp = thisValue.getDefiningOp<mlir_ts::CastOp>())
        {
            if (isa<mlir_ts::ClassType>(castOp.getIn().getType()))
            {
                thisValue = castOp.getIn();
            }
        }

        auto classType = dyn_cast<mlir_ts::ClassType>(thisValue.getType());
        if (!classType)
        {
            return funcRefValue;
        }

        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        if (!classInfo)
        {
            return funcRefValue;
        }

        auto name = cppOverloadedName(identifier.rsplit('.').second);

        // the methods of that name, the most derived class first; an override (the same slot) hides
        // the method it overrides
        struct Candidate
        {
            ClassInfo::TypePtr owner;
            int methodIndex;
        };

        SmallVector<Candidate> candidates;
        llvm::SmallDenseSet<int> slots;
        llvm::StringSet<> names;
        std::function<void(ClassInfo::TypePtr)> collect = [&](ClassInfo::TypePtr owner) {
            for (auto [index, method] : llvm::enumerate(owner->methods))
            {
                if (method.isStatic || cppOverloadedName(method.name) != name)
                {
                    continue;
                }

                // an override has the name of the method it overrides (mlirGenClassCppOverloadNames),
                // or its slot
                auto hidden = !names.insert(method.name).second;
                hidden |= method.cppSlot >= 0 && !slots.insert(method.cppSlot).second;
                if (hidden)
                {
                    continue;
                }

                candidates.push_back({owner, static_cast<int>(index)});
            }

            for (auto &base : owner->baseClasses)
            {
                collect(base);
            }
        };
        collect(classInfo);

        if (candidates.size() < 2)
        {
            return funcRefValue;
        }

        auto fit = [&](mlir::Type argType, mlir::Type paramType) { return overloadArgumentFit(location, argType, paramType); };

        auto bestScore = -1;
        SmallVector<Candidate> best;
        for (auto &candidate : candidates)
        {
            auto &method = candidate.owner->methods[candidate.methodIndex];
            auto funcType = method.declaredFuncType ? method.declaredFuncType : method.funcType;
            // input 0 is `this`
            auto params = funcType.getInputs().drop_front();
            if (operands.size() > params.size())
            {
                continue;
            }

            auto score = 0;
            auto fits = true;
            for (auto [index, param] : llvm::enumerate(params))
            {
                if (index >= operands.size())
                {
                    // a parameter left out has to take `undefined`
                    fits &= isa<mlir_ts::OptionalType, mlir_ts::UndefinedType>(param);
                    continue;
                }

                auto argFit = fit(operands[index].getType(), param);
                fits &= argFit > 0;
                score += argFit;
            }

            if (!fits)
            {
                continue;
            }

            if (score > bestScore)
            {
                bestScore = score;
                best.clear();
            }

            if (score == bestScore)
            {
                best.push_back(candidate);
            }
        }

        auto describe = [&](auto &diagnostic) {
            for (auto &candidate : candidates)
            {
                auto &method = candidate.owner->methods[candidate.methodIndex];
                auto funcType = method.declaredFuncType ? method.declaredFuncType : method.funcType;
                diagnostic << "\n  " << name << "(";
                for (auto [index, param] : llvm::enumerate(funcType.getInputs().drop_front()))
                {
                    diagnostic << (index ? ", " : "") << to_print(param);
                }

                diagnostic << ")";
            }
        };

        if (best.empty() || best.size() > 1)
        {
            // a partial resolve may not know the arguments' types yet: the full one reports it
            if (genContext.allowPartialResolve)
            {
                return funcRefValue;
            }

            auto diagnostic = emitError(location) << TSLANG_CODE(20301);
            diagnostic << (best.empty() ? "no overload of '" : "the call of '") << name
                       << (best.empty() ? "' takes these arguments (" : "' is ambiguous: its arguments (");
            for (auto [index, operand] : llvm::enumerate(operands))
            {
                auto type = operand.getType();
                if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
                {
                    type = literalType.getElementType();
                }

                diagnostic << (index ? ", " : "") << to_print(type);
            }

            diagnostic << (best.empty() ? "); it has:" : ") fit more than one of:");
            describe(diagnostic);
            return mlir::Value();
        }

        auto chosen = best.front();
        auto &chosenMethod = chosen.owner->methods[chosen.methodIndex];
        if (chosenMethod.funcName == identifier)
        {
            return funcRefValue;
        }

        // a base class's method takes the object cast to that class, as the member access does
        auto resolved = ClassMethodAccess(chosen.owner, location, thisValue, chosen.methodIndex, chosen.owner != classInfo,
                                          chosenMethod.accessLevel, genContext, classInfo->isFinal);
        if (resolved && funcRefValue.use_empty())
        {
            funcRefValue.getDefiningOp()->erase();
        }

        return resolved;
    }

    // `obj?.method(...)`: the member access is made in a conditional of its own, and its callee comes
    // to the call as the value of that conditional's optional result, which no longer says which
    // method it is - resolveCppOverload kept the first overload (`mix(a, b)` took `mix(1, 2, 3)`), and
    // the call wasn't a C++ call. A @cpp method is accessed again here, from the object the callee is
    // bound to, so the call sees the member access itself. funcRefValue for any other callee; null,
    // with an error, when the access fails.
    mlir::Value MLIRGenImpl::cppMethodAccessAgain(mlir::Location location, mlir::Value optFuncRefValue,
                                                  mlir::Value funcRefValue, const GenContext &genContext)
    {
        auto ifOp = optFuncRefValue.getDefiningOp<mlir_ts::IfOp>();
        if (!ifOp || ifOp.getThenRegion().empty())
        {
            return funcRefValue;
        }

        auto resultOp = dyn_cast<mlir_ts::ResultOp>(ifOp.getThenRegion().front().getTerminator());
        if (!resultOp)
        {
            return funcRefValue;
        }

        auto optionalValueOp = resultOp.getOperand(mlir::cast<mlir::OpResult>(optFuncRefValue).getResultNumber())
                                   .getDefiningOp<mlir_ts::OptionalValueOp>();
        if (!optionalValueOp || !isCppVTableMethod(optionalValueOp.getIn()))
        {
            return funcRefValue;
        }

        mlir::Value thisValue;
        StringRef identifier;
        if (auto virtualRef = optionalValueOp.getIn().getDefiningOp<mlir_ts::ThisVirtualSymbolRefOp>())
        {
            thisValue = virtualRef.getThisVal();
            identifier = virtualRef.getIdentifier();
        }
        else if (auto symbolRef = optionalValueOp.getIn().getDefiningOp<mlir_ts::ThisSymbolRefOp>())
        {
            thisValue = symbolRef.getThisVal();
            identifier = symbolRef.getIdentifier();
        }

        // the object's own class, of which a method found in a base class took the object cast to
        // that class: the overloads are those of the object's class (resolveCppOverload)
        auto thisType = thisValue.getType();
        if (auto castOp = thisValue.getDefiningOp<mlir_ts::CastOp>())
        {
            if (isa<mlir_ts::ClassType>(castOp.getIn().getType()))
            {
                thisType = castOp.getIn().getType();
            }
        }

        auto objectValue = builder.create<mlir_ts::GetThisOp>(location, thisType, funcRefValue);
        auto result = mlirGenPropertyAccessExpression(location, objectValue, cppOverloadedName(identifier.rsplit('.').second),
                                                      genContext);
        if (result.failed_or_no_value())
        {
            return mlir::Value();
        }

        return V(result);
    }

    ValueOrLogicalResult MLIRGenImpl::NewClassInstance(mlir::Location location, mlir_ts::ClassType classType,
                                     SmallVector<mlir::Value, 4> &operands, const GenContext &genContext)
    {
        // `C(...)` and `new C(...)` are one thing: where the object lives is the stack promotion
        // pass's decision, not the spelling's (docs/superpowers/specs/2026-10-18-stack-promotion-design.md)
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        if (classInfo && classInfo->isValue)
        {
            return NewValueClassInstance(location, classInfo, operands, genContext);
        }

        auto newOp = ValueOrLogicalResult(NewClassInstanceAsMethodCallOp(location, classInfo, true, genContext));
        EXIT_IF_FAILED_OR_NO_VALUE(newOp)
        if (mlir::failed(mlirGenCallConstructor(location, classInfo, V(newOp), operands, false, genContext)))
        {
            return mlir::failure();
        }

        markAtomicInstanceShared(location, classInfo, V(newOp));
        return V(newOp);
    }

    // An @atomic class's new object, its constructor done: marked shared with everything its fields
    // hold by then (ts.MarkShared). What its constructor stored went through the field barrier
    // (markStoreIntoAtomicField) already; this catches what reached a field any other way. Under
    // -mm=rc, which counts every block, and -mm=own, where a block may hold extra owners
    // (--own-fallback=count, in any module: own rc fallback design, section 6). Under gc and none it
    // would only keep the object off the stack.
    void MLIRGenImpl::markAtomicInstanceShared(mlir::Location location, ClassInfo::TypePtr classInfo, mlir::Value instance)
    {
        if (compileOptions.tracksOwnership() && classInfo && classInfo->isAtomicClass() && instance)
        {
            builder.create<mlir_ts::MarkSharedOp>(location, instance);
        }
    }

    // `new V(...)` of a @value class: a stack slot for its storage tuple, the constructor run with
    // `this` pointing at the slot, and the value loaded from it. Nothing is allocated, and nothing
    // keeps the slot: what `new` gives is a copy.
    ValueOrLogicalResult MLIRGenImpl::NewValueClassInstance(mlir::Location location, ClassInfo::TypePtr classInfo,
                                                            NodeArray<Expression> arguments, const GenContext &genContext)
    {
        auto constructorIndex = classInfo->getMethodIndex(CONSTRUCTOR_NAME);
        if (genContext.dummyRun || constructorIndex < 0)
        {
            // discovery (or a constructor not declared yet): the arguments are walked for what they
            // capture, as NewClassInstance does, and the value is all the type that is wanted
            walkConstructorArguments(classInfo, arguments, genContext);

            SmallVector<mlir::Value, 4> noOperands;
            return NewValueClassInstance(location, classInfo, noOperands, genContext);
        }

        auto funcType = classInfo->methods[constructorIndex].funcType;
        SmallVector<mlir::Value, 4> operands;
        if (mlir::failed(mlirGenOperands(arguments, operands, funcType, genContext, 1/*this params shift*/)))
        {
            emitError(location) << TSLANG_CODE(20302) << "Call constructor: can't resolve values of all parameters";
            return mlir::failure();
        }

        return NewValueClassInstance(location, classInfo, operands, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::NewValueClassInstance(mlir::Location location, ClassInfo::TypePtr classInfo,
                                                            SmallVector<mlir::Value, 4> &operands, const GenContext &genContext)
    {
        auto valueType = getValueTypeOfClass(classInfo);
        auto storageType = valueType.getStorageType();

        // zeroed, as a new object is: a field the constructor does not set reads as nothing, and a
        // store into one has no old value to give back
        auto zero = builder.create<mlir_ts::CastOp>(location, valueType, builder.create<mlir_ts::DefaultOp>(location, storageType));
        auto slot = builder.create<mlir_ts::VariableOp>(location, mlir_ts::RefType::get(valueType), zero,
                                                        builder.getBoolAttr(false), builder.getIndexAttr(0));

        // discovery wants the type only; the value is still a load, not a constant: a static field
        // initialized with `new V()` is set by the static constructor, not folded (isConstValue)
        if (!genContext.dummyRun && classInfo->getHasConstructor())
        {
            auto constructorIndex = classInfo->getMethodIndex(CONSTRUCTOR_NAME);
            if (constructorIndex < 0)
            {
                if (!genContext.allowPartialResolve)
                {
                    emitError(location) << TSLANG_CODE(20303) << "Call Constructor: can't find constructor";
                }

                return mlir::failure();
            }

            auto &constructorInfo = classInfo->methods[constructorIndex];
            if (detectAccessLevel(classInfo->classType, genContext) < classInfo->constructorAccessLevel)
            {
                emitError(location) << TSLANG_CODE(20304) << "Class constructor is not accessible";
                return mlir::failure();
            }

            auto constructorRef = valueClassFunctionRef(location, classInfo, constructorInfo, genContext);
            if (!constructorRef)
            {
                return mlir::failure();
            }

            auto callResult = mlirGenCallFunction(location, constructorInfo.funcType, constructorRef, slot, operands, genContext);
            EXIT_IF_FAILED(callResult)
        }

        // The constructor stored into the slot's fields as into an owned local's
        // (isValueConstructorSlot): a reference in one is counted for the slot, and the slot is left
        // behind. The value arrives owned, as a new instance does: its receiver takes those counts
        // over, and where nothing does they are given back at the end of the block (§9.30).
        auto value = builder.create<mlir_ts::LoadOp>(location, valueType, slot);
        if (mth.ownsHeapMemory(location, valueType))
        {
            value->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        }

        return V(value);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenCall(mlir::Location location, mlir::Value funcRefValue,
                                     SmallVector<mlir::Value, 4> &operands, const GenContext &genContext)
    {
        // -mm=own: a call of a function that throws an object out of itself is a throw of it (mlirGen(ThrowStatement)):
        // through a finally block that yields it is the clear error that throw is (it stopped at run time), and the
        // caller throws it out of itself too where no catch clause of its own is around the call
        // (a function by its name, `f()`, or a method of a class by its own, `w.boom()` - ts.ThisSymbolRef - and
        // through its virtual table: the method of the class the call names)
        auto *calleeOp = funcRefValue.getDefiningOp();
        auto calleeName = calleeOp ? calleeOp->getAttrOfType<mlir::FlatSymbolRefAttr>("identifier") : mlir::FlatSymbolRefAttr();

        ValueOrLogicalResult value(mlir::failure());
        mlir::TypeSwitch<mlir::Type>(funcRefValue.getType())
            .Case<mlir_ts::FunctionType>([&](auto calledFuncType) {
                value = mlirGenCallFunction(location, calledFuncType, funcRefValue, operands, genContext);
            })
            .Case<mlir_ts::HybridFunctionType>([&](auto calledFuncType) {
                value = mlirGenCallFunction(location, calledFuncType, funcRefValue, operands, genContext);
            })
            .Case<mlir_ts::BoundFunctionType>([&](auto calledBoundFuncType) {
                // MSVC's destructor slot is the deleting destructor, taking flags; the Itanium ABI's
                // first one destroys without freeing: one call can't mean the same under both
                if (isCppDestructorMethod(funcRefValue))
                {
                    emitError(location) << TSLANG_CODE(20305) << "a C++ destructor (@" CPP_DESTRUCTOR ") can't be called: release the object the way "
                                        << "the C++ library does";
                    return;
                }

                auto calledFuncType =
                    getFunctionType(calledBoundFuncType.getInputs(), calledBoundFuncType.getResults(), calledBoundFuncType.isVarArg());
                auto thisValue = builder.create<mlir_ts::GetThisOp>(location, calledFuncType.getInput(0), funcRefValue);
                auto unboundFuncRefValue = builder.create<mlir_ts::GetMethodOp>(location, calledFuncType, funcRefValue);

                // a C++ method's narrow integer arguments are extended as C++ callers extend them
                // (LowerToLLVM)
                SmallVector<mlir::NamedAttribute> callAttrs;
                if (isCppVTableMethod(funcRefValue))
                {
                    callAttrs.push_back(builder.getNamedAttr(CPP_CALL_ATTR_NAME, builder.getUnitAttr()));
                }

                // a @cpp method returning a record (mlirGenClassCppVTableHiddenReturn): it
                // writes it to a local, passed after `this`, which is the call's value
                if (auto resultType = cppVTableHiddenReturnType(funcRefValue))
                {
                    auto resultSlot = builder.create<mlir_ts::VariableOp>(location, mlir_ts::RefType::get(resultType),
                                                                         mlir::Value(), builder.getBoolAttr(false),
                                                                         builder.getIndexAttr(0));
                    SmallVector<mlir::Value, 4> slotOperands;
                    slotOperands.push_back(resultSlot);
                    ValueOrLogicalResult callResult(mlir::failure());
                    if (cppVTableHiddenReturnBeforeThis(funcRefValue))
                    {
                        // the Itanium ABI: the slot is called as (Ref<T>, this, args...), the pointer
                        // `sret`, which the target passes where the ABI does - RDI on x86-64, as the
                        // first argument would be, but X8 on AArch64
                        SmallVector<mlir::Type> inputs;
                        inputs.push_back(calledFuncType.getInput(1));
                        inputs.push_back(calledFuncType.getInput(0));
                        inputs.append(calledFuncType.getInputs().begin() + 2, calledFuncType.getInputs().end());
                        auto swappedFuncType = getFunctionType(inputs, calledFuncType.getResults(), calledFuncType.isVarArg());
                        auto swappedFuncRefValue = builder.create<mlir_ts::GetMethodOp>(location, swappedFuncType, funcRefValue);
                        slotOperands.push_back(thisValue);
                        slotOperands.append(operands.begin(), operands.end());
                        callAttrs.push_back(builder.getNamedAttr(SRET_ARG_ATTR_NAME, builder.getI32IntegerAttr(0)));
                        callResult = mlirGenCallFunction(location, swappedFuncType, swappedFuncRefValue, slotOperands, genContext,
                                                         callAttrs, /*hiddenOperandsCount=*/2);
                    }
                    else
                    {
                        slotOperands.append(operands.begin(), operands.end());
                        callResult = mlirGenCallFunction(location, calledFuncType, unboundFuncRefValue, thisValue, slotOperands, genContext,
                                                         callAttrs, /*hiddenOperandsCount=*/1);
                    }

                    if (mlir::failed(callResult))
                    {
                        value = mlir::failure();
                        return;
                    }

                    value = V(builder.create<mlir_ts::LoadOp>(location, resultType, resultSlot));
                    return;
                }

                value = mlirGenCallFunction(location, calledFuncType, unboundFuncRefValue, thisValue, operands, genContext, callAttrs);
                if (value.value)
                {
                    value = thisResultAsReceiverClass(location, funcRefValue, V(value));
                }

                // -mm=own: an iterator's `next()` or `throw()` called through an interface's function-typed field (a
                // Generator's `next`, called by hand) gives a `{ value, done }` its caller owns - OwnershipSignaturePass
                // takes it for fresh, as a for-of's is (isIteratorNext) - so it is given back where nothing keeps it:
                // what a generator of strings yielded was never freed (TSLANG 188)
                if (compileOptions.memoryModel == MemoryModelOwn && value.value)
                {
                    auto boundOp = funcRefValue.getDefiningOp<mlir_ts::CreateBoundFunctionOp>();
                    auto func = boundOp ? boundOp.getFunc() : mlir::Value();
                    if (auto valueOp = func ? func.getDefiningOp<mlir_ts::ValueOp>() : mlir_ts::ValueOp())
                    {
                        func = valueOp.getIn();
                    }

                    // ...or through the generator object's own field (`const g = gen(); g.next()`, the object typed
                    // by its shape): what it yielded was never freed either (TSLANG 191)
                    auto loadOp = func ? func.getDefiningOp<mlir_ts::LoadOp>()
                                       : funcRefValue.getDefiningOp<mlir_ts::LoadOp>();
                    auto refOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::InterfaceSymbolRefOp>()
                                        : mlir_ts::InterfaceSymbolRefOp();
                    auto identifier = refOp ? dyn_cast<mlir::StringAttr>(refOp.getIdentifier()) : mlir::StringAttr();
                    if (auto propertyRefOp = !refOp && loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                                              : mlir_ts::PropertyRefOp())
                    {
                        auto objectType = dyn_cast<mlir_ts::ObjectType>(propertyRefOp.getObjectRef().getType());
                        auto storageTuple = objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
                        if (!storageTuple && objectType)
                        {
                            if (auto storageType = dyn_cast<mlir_ts::ObjectStorageType>(objectType.getStorageType()))
                            {
                                storageTuple = mlir_ts::TupleType::get(builder.getContext(), storageType.getFields());
                            }
                        }

                        if (storageTuple && propertyRefOp.getPosition() < storageTuple.getFields().size())
                        {
                            identifier = dyn_cast_or_null<mlir::StringAttr>(storageTuple.getFields()[propertyRefOp.getPosition()].id);
                        }
                    }
                    auto tupleType = dyn_cast<mlir_ts::TupleType>(V(value).getType());
                    auto fieldName = [&](int index) {
                        auto id = dyn_cast_or_null<mlir::StringAttr>(tupleType.getFields()[index].id);
                        return id ? id.getValue() : StringRef();
                    };
                    if (identifier && (identifier.getValue() == "next" || identifier.getValue() == "throw") && tupleType &&
                        tupleType.getFields().size() == 2 && fieldName(0) == "value" && fieldName(1) == "done" &&
                        mth.ownsHeapMemory(location, tupleType) && V(value).getDefiningOp())
                    {
                        V(value).getDefiningOp()->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                    }
                }
            })
            .Case<mlir_ts::ExtensionFunctionType>([&](auto calledExtentFuncType) {
                auto calledFuncType =
                    getFunctionType(calledExtentFuncType.getInputs(), calledExtentFuncType.getResults(), calledExtentFuncType.isVarArg());
                if (auto createExtensionFunctionOp = funcRefValue.getDefiningOp<mlir_ts::CreateExtensionFunctionOp>())
                {
                    auto thisValue = createExtensionFunctionOp.getThisVal();
                    auto funcRefValue = createExtensionFunctionOp.getFunc();
                    value = mlirGenCallFunction(location, calledFuncType, funcRefValue, thisValue, operands, genContext);
                }
                else
                {
                    emitError(location) << TSLANG_CODE(20306) << "calling an extension function given as a value is not supported: call it on its object";
                    value = mlir::Value();
                }
            })
            .Case<mlir_ts::ClassType>([&](auto classType) {
                // `Number(x)`, `BigInt(x)`, `String(x)` and `Boolean(x)` called without `new` convert `x` to the
                // primitive, as in JavaScript: made the class's object, `BigInt(42) + 1n` was an invalid cast
                // of the bigint to the class
                if (operands.size() == 1)
                {
                    auto name = classType.getName().getValue();
                    mlir::Type primitiveType = name == "Number"    ? mlir::Type(getNumberType())
                                               : name == "BigInt"  ? mlir::Type(getBigIntType())
                                               : name == "String"  ? mlir::Type(getStringType())
                                               : name == "Boolean" ? mlir::Type(getBooleanType())
                                                                   : mlir::Type();
                    // (a null among a union's members is its text too, #2153)
                    MLIRValueGuard<bool> textGuard(inTextConversion, inTextConversion || name == "String");

                    // `String(null)`: the text, which is no null cast to a string (#1549)
                    if (name == "String" && isa<mlir_ts::NullType>(operands.front().getType()))
                    {
                        value = V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr("null")));
                        return;
                    }

                    // `Number(null)` is 0 and `Number(undefined)` NaN: neither is a number to cast (#1684)
                    if (name == "Number" && isa<mlir_ts::NullType, mlir_ts::UndefinedType>(operands.front().getType()))
                    {
                        auto isNull = isa<mlir_ts::NullType>(operands.front().getType());
                        auto number = isNull ? llvm::APFloat(0.0) : llvm::APFloat::getNaN(llvm::APFloat::IEEEdouble());
                        value = V(builder.create<mlir_ts::ConstantOp>(location, getNumberType(),
                                                                      builder.getFloatAttr(builder.getF64Type(), number)));
                        return;
                    }

                    if (name == "Number" && isOptionalNumber(operands.front().getType()))
                    {
                        value = numberOfOptional(location, operands.front(), genContext);
                        return;
                    }

                    // `Number([5])`: its text read as a number, as JavaScript converts an array (`[]` is 0, `["7"]` 7, `[1, 2]`
                    // NaN). The array's address was the number (#1878)
                    if (name == "Number" && isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(operands.front().getType()))
                    {
                        auto text = cast(location, getStringType(), operands.front(), genContext);
                        if (text.failed_or_no_value())
                        {
                            value = mlir::failure();
                            return;
                        }

                        value = cast(location, getNumberType(), V(text), genContext);
                        return;
                    }

                    // -mm=own: `String(s)` of a string is a new string, as `"" + s` is: given back as it was, a function
                    // `(m, i) => String(i)` returned its parameter, a borrow (#2024)
                    if (name == "String" && compileOptions.memoryModel == MemoryModelOwn &&
                        isa<mlir_ts::StringType>(operands.front().getType()) && !own_facts::isConstantData(operands.front()))
                    {
                        auto copy = builder.create<mlir_ts::StringCopyOp>(location, getStringType(), operands.front());
                        copy->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                        value = V(copy);
                        return;
                    }

                    // `Number(s[i])`: a character is a string of one, read as a number (its code was the number, #2300)
                    if ((name == "Number" || name == "BigInt") && isa<mlir_ts::CharType>(operands.front().getType()))
                    {
                        auto text = cast(location, getStringType(), operands.front(), genContext);
                        value = text.failed_or_no_value() ? ValueOrLogicalResult(mlir::failure()) : cast(location, primitiveType, V(text), genContext);
                        return;
                    }

                    if (primitiveType)
                    {
                        value = operands.front().getType() == primitiveType
                                    ? ValueOrLogicalResult(operands.front())
                                    : cast(location, primitiveType, operands.front(), genContext);
                        return;
                    }
                }

                value = NewClassInstance(location, classType, operands, genContext);
            })
            .Case<mlir_ts::ClassStorageType>([&](auto classStorageType) {
                MLIRCodeLogic mcl(builder, compileOptions);
                auto refValue = mcl.GetReferenceFromValue(location, funcRefValue);
                if (refValue)
                {
                    // seems we are calling type constructor for super()
                    auto classInfo = getClassInfoByFullName(classStorageType.getName().getValue());
                    // to track result call
                    value = mlirGenCallConstructor(location, classInfo, refValue, operands, true, genContext);
                }
                else
                {
                    // mirrors the sibling .Default case below: GetReferenceFromValue
                    // couldn't produce a reference for this super()-call target, so
                    // there's nothing sensible to construct a call from - fail cleanly
                    // instead of crashing.
                    emitError(location) << TSLANG_CODE(20307) << "not supported function type";
                    value = mlir::Value();
                }
            })
            .Default([&](auto type) {
                emitError(location) << TSLANG_CODE(20307) << "not supported function type";
                value = mlir::Value();
            });

        return value;
    }

    ValueOrLogicalResult MLIRGenImpl::callIteratorNext(mlir::Location location, mlir::Value nextProperty, 
        OperandsProcessingInfo* operandsProcessingInfo, const GenContext &genContext) 
    {
        // call nextProperty
        SmallVector<mlir::Value, 4> callOperands;
        auto callResult = mlirGenCall(location, nextProperty, callOperands, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(callResult)

        auto doneProperty = mlirGenPropertyAccessExpression(location, callResult, "done", false, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(doneProperty)

        lastIteratorDone = V(doneProperty);
        lastIteratorResult = V(callResult);

        auto doneInvValue =  V(builder.create<mlir_ts::ArithmeticUnaryOp>(location, getBooleanType(),
            builder.getI32IntegerAttr((int)SyntaxKind::ExclamationToken), doneProperty));

        // conditional expr: done ? undefined : value - a conditional whose branch reads "value", as `r.done ?
        // undefined : r.value` is, not a ts.Optional of a value read either way: -mm=own follows a field of the
        // owned result of next() to its receiver through the one (an optional's value, a conditional's
        // branch) and not the other, and refused `const [a, b] = new Set([...])` once next() was known to
        // return owned (the release of 2026-11-26)
        return optionalValueOrUndefined(location, doneInvValue,
            [&](const GenContext &genContext) -> ValueOrLogicalResult {
                auto valueProperty = mlirGenPropertyAccessExpression(location, callResult, "value", false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(valueProperty)

                auto valueProp = V(valueProperty);
                if (operandsProcessingInfo != nullptr)
                {
                    if (auto receiverType = operandsProcessingInfo->isCastNeededWithOptionalUnwrap(valueProp.getType()))
                    {
                        CAST(valueProp, location, receiverType, valueProp, genContext);
                    }
                }

                return valueProp;
            }, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::processOperandSpreadElement(mlir::Location location, mlir::Value source, OperandsProcessingInfo &operandsProcessingInfo, const GenContext &genContext)
    {
        // one that may be missing, where it is not (`if (last) f(...last)` of a `last: A | undefined`, #2383)
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(source.getType());
            optionalType && isa<mlir_ts::TupleType, mlir_ts::ArrayType>(optionalType.getElementType()))
        {
            source = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), source);
        }

        auto count = operandsProcessingInfo.restCount();

        // an array spread as the last argument into a generic rest parameter (`a.concat(...parts)` of
        // `concat<T>(this: T[], ...other: T[][])`): the array is the rest parameter. Taken as a plain parameter, only the
        // array's first element was passed (#1948)
        if (operandsProcessingInfo.genericVarArg && operandsProcessingInfo.lastArgument && count == 1
            && isa<mlir_ts::ArrayType>(source.getType()) && source.getDefiningOp())
        {
            source.getDefiningOp()->setAttr(SPREAD_REST_ATTR, builder.getUnitAttr());
            operandsProcessingInfo.addOperandAndMoveToNextParameter(source);
            return mlir::success();
        }

        // a tuple spread into a rest parameter typed as a tuple (`fn(...t)` of `fn(...args: [string, number])`): the
        // tuple itself is the parameter (TSLANG 133)
        if (operandsProcessingInfo.hasType && count == 1 && operandsProcessingInfo.lastArgIndex >= 0 &&
            isa<mlir_ts::TupleType>(operandsProcessingInfo.parameters.back().type) && isa<mlir_ts::TupleType>(source.getType()))
        {
            operandsProcessingInfo.addOperandAndMoveToNextParameter(source);
            return mlir::success();
        }

        // a tuple gives as many as it has, the parameters after them (an optional one, or one an argument after the
        // spread is for) left to what follows (`fmt(...t)` of `fmt(a, b, c?)` and a pair t, #1814)
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(mth.stripValueType(source.getType())))
        {
            count = std::min<int>(count, tupleType.size());
        }
        else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(source.getType()))
        {
            count = std::min<int>(count, constTupleType.size());
        }

        if (hasIterator(location, source, genContext))
        {
            // treat it as <???>.next().value structure
            // property
            auto nextProperty = mlirGenPropertyAccessExpression(
                location, source, ITERATOR_NEXT, false, genContext);

            for (auto spreadIndex = 0; spreadIndex < count; spreadIndex++)
            {
                auto result = callIteratorNext(location, nextProperty, &operandsProcessingInfo, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                operandsProcessingInfo.addOperandAndMoveToNextParameter(V(result));
            }

            return mlir::success();    
        }                                        

        if (isArrayLike(location, source, genContext))
        {
            // treat it as <???>[index] structure
            auto lengthValue = mlirGenPropertyAccessExpression(location, source, LENGTH_FIELD_NAME, false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(lengthValue)
            CAST(lengthValue, location, builder.getIndexType(), lengthValue, genContext);

            auto elementType = evaluateElementAccess(location, source, false, genContext);
            // an object with a length and no elements to read (`f(...{ length: 0 })`, Reflect.apply given one): no
            // array, as tsc's TS2488 has it (the compiler crashed, #1921)
            if (!elementType)
            {
                emitError(location) << TSLANG_CODE(20876) << "a value spread into a call must be an array, a tuple or an iterable: this one has a length "
                                       "but no elements to read";
                return mlir::failure();
            }

            if (genContext.receiverType && genContext.receiverType != elementType)
            {
                elementType = genContext.receiverType;
            }

            auto valueFactory =
            (isa<mlir_ts::AnyType>(elementType))
                ? &MLIRGenImpl::anyOrUndefined
                : &MLIRGenImpl::optionalValueOrUndefined;

            for (auto spreadIndex = 0;  spreadIndex < count; spreadIndex++)
            {
                auto indexVal = builder.create<mlir_ts::ConstantOp>(location, mth.getIndexType(),
                                                    mth.getIndexAttrValue(spreadIndex));

                // conditional expr: length > "spreadIndex" ? value[index] : undefined
                auto inBoundsValue = V(builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                    builder.getI32IntegerAttr((int)SyntaxKind::GreaterThanToken), 
                    lengthValue,
                    indexVal));

                auto spreadValue = (this->*valueFactory)(location, inBoundsValue,
                    [&](auto genContext) {
                        auto result = mlirGenElementAccess(location, source, indexVal, false, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(result)
                        auto value = V(result);

                        if (auto receiverType = operandsProcessingInfo.isCastNeeded(value.getType()))
                        {
                            CAST(value, location, receiverType, value, genContext);
                        }

                        return ValueOrLogicalResult(value);
                    }, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(spreadValue)

                operandsProcessingInfo.addOperandAndMoveToNextParameter(spreadValue);
            }

            return mlir::success();
        }

        // this is defualt behavior for tuple
        // treat it as <???>[index] structure
        for (auto spreadIndex = 0;  spreadIndex < count; spreadIndex++)
        {
            auto indexVal = builder.create<mlir_ts::ConstantOp>(location, mth.getStructIndexType(),
                                                mth.getStructIndexAttrValue(spreadIndex));

            auto result = mlirGenElementAccess(location, source, indexVal, false, genContext); 
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto value = V(result);

            operandsProcessingInfo.addOperandAndMoveToNextParameter(value);
        }

        return mlir::success();        
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenCallConstructor(mlir::Location location, ClassInfo::TypePtr classInfo,
                                               mlir::Value thisValue, SmallVector<mlir::Value, 4> &operands,
                                               bool castThisValueToClass, const GenContext &genContext,
                                               const std::string &constructorName)
    {
        assert(classInfo);

        auto virtualTable = classInfo->getHasVirtualTable();
        auto hasConstructor = classInfo->getHasConstructor();
        if (!hasConstructor && !virtualTable)
        {
            return mlir::success();
        }

        auto effectiveThisValue = thisValue;
        if (castThisValueToClass)
        {
            CAST(effectiveThisValue, location, classInfo->classType, thisValue, genContext);
        }

        if (classInfo->getHasConstructor())
        {
            auto accessingFromLevel = detectAccessLevel(mlir::cast<mlir_ts::ClassType>(effectiveThisValue.getType()), genContext);
            if (accessingFromLevel < classInfo->constructorAccessLevel) {
                emitError(location) << TSLANG_CODE(20304) << "Class constructor is not accessible";
                return mlir::failure();
            }

            auto propAccess =
                mlirGenPropertyAccessExpression(location, effectiveThisValue, constructorName, false, genContext);

            if (!propAccess && !genContext.allowPartialResolve)
            {
                emitError(location) << TSLANG_CODE(20303) << "Call Constructor: can't find constructor";
            }

            EXIT_IF_FAILED_OR_NO_VALUE(propAccess)
            return mlirGenCall(location, propAccess, operands, genContext);
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::NewClassInstance(mlir::Location location, mlir::Value value, NodeArray<Expression> arguments,
                                          NodeArray<TypeNode> typeArguments, bool suppressConstructorCall, 
                                          const GenContext &genContext)
    {

        // `new c(args)` with `c: typeof A`: whichever class `c` holds
        if (isa<mlir_ts::ClassValueType>(value.getType()) && !suppressConstructorCall)
        {
            return NewClassInstanceFromClassValue(location, value, arguments, genContext);
        }

        // `new c(args)` with `c: new (s: number) => Shape`: the function the class given for it was made into
        // (mlirGenConstructorFactory, #1195)
        if (auto constructType = dyn_cast<mlir_ts::ConstructFunctionType>(value.getType()); constructType && !suppressConstructorCall)
        {
            auto funcType = getFunctionType(constructType.getInputs(), constructType.getResults(), constructType.isVarArg());
            auto factory = builder.create<mlir_ts::CastOp>(location, funcType, value);
            SmallVector<mlir::Value, 4> operands;
            if (mlir::failed(mlirGenOperands(arguments, operands, funcType, genContext)))
            {
                emitError(location) << TSLANG_CODE(20302) << "Call constructor: can't resolve values of all parameters";
                return mlir::failure();
            }

            return mlirGenCallFunction(location, funcType, factory, operands, genContext);
        }

        // `new c(args)` with `c: typeof A | typeof B`: whichever class the union holds. With `| null` or
        // `| undefined` too, a run-time check that a class is there (NewClassInstanceFromClassValueUnion)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(value.getType()); unionType && !suppressConstructorCall
            && llvm::any_of(unionType.getTypes(), [](auto type) { return isa<mlir_ts::ClassValueType>(type); })
            && llvm::all_of(unionType.getTypes(), [](auto type) {
                   return isa<mlir_ts::ClassValueType, mlir_ts::NullType, mlir_ts::UndefinedType>(type);
               }))
        {
            return NewClassInstanceFromClassValueUnion(location, value, arguments, genContext);
        }

        // `c: typeof A | undefined` laid out as an optional: the class it holds, checked to be there
        if (auto optType = dyn_cast<mlir_ts::OptionalType>(value.getType()); optType && !suppressConstructorCall)
        {
            auto elementType = optType.getElementType();
            auto elementUnion = dyn_cast<mlir_ts::UnionType>(elementType);
            // (or a constructor type, what a dictionary of them gives, `new m[k](2)`)
            if (isa<mlir_ts::ClassValueType, mlir_ts::ConstructFunctionType>(elementType)
                || (elementUnion && llvm::all_of(elementUnion.getTypes(), [](auto type) { return isa<mlir_ts::ClassValueType>(type); })))
            {
                if (mlir::failed(mlirGenClassValuePresent(location, value, genContext)))
                {
                    return mlir::failure();
                }

                auto present = builder.create<mlir_ts::ValueOp>(location, elementType, value);
                return NewClassInstance(location, present, arguments, typeArguments, suppressConstructorCall, genContext);
            }
        }

        auto type = value.getType();
        type = mth.convertConstTupleTypeToTupleType(type);

        assert(type);

        auto resultType = type;
        // a tuple made by `new` is boxed on the heap; a @value value never is
        if (mth.isValueType(type) && !isa<mlir_ts::ValueType>(type))
        {
            resultType = getValueRefType(type);
        }

        // true: allocate as `new C()` does (NewClassInstanceAsMethodCallOp - in place for a class
        // defined here, else a call of its `C..new`), then call the constructor; false: only the
        // bare allocation, which is the body of `C..new` itself
        auto methodCallWay = !suppressConstructorCall;

        mlir::Value newOp;
        if (auto classType = dyn_cast<mlir_ts::ClassType>(resultType))
        {
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            if (!classInfo)
            {
                auto genericClassInfo = getGenericClassInfoByFullName(classType.getName().getValue());
                if (genericClassInfo)
                {
                    emitError(location) << TSLANG_CODE(20308) << "Generic class '"<< to_print(classType) << "' is missing type arguments ";
                    return mlir::failure(); 
                }

                emitError(location) << TSLANG_CODE(20309) << "Can't find class " << to_print(classType);
                return mlir::failure();
            }

            // a @value class: a value made on the stack, never a heap object (no `..new` either)
            if (classInfo->isValue)
            {
                return NewValueClassInstance(location, classInfo, arguments, genContext);
            }

            if (genContext.dummyRun)
            {
                // The discovery pass doesn't resolve the constructor - that is the "cut a lot of
                // calls" shortcut below - but it still has to WALK the constructor arguments.
                // Discovery is what registers a lambda's outer variables (see
                // resolveIdentifierAsVariable, which fills passResult->outerVariables), so an
                // expression it never visits contributes no captures. A variable read only inside
                // `new C(...)`'s arguments was therefore missed, and the real pass then emitted the
                // read against the enclosing function's own value from inside the lambda's body -
                // "'ts.Load' op using value defined outside the region", since ts.Func is
                // IsolatedFromAbove. Errors here are the shortcut's own (no constructor);
                // discovery is best-effort, so ignore them and keep the ops that
                // the walk produced - they land in the throwaway dummy function.
                walkConstructorArguments(classInfo, arguments, genContext);

                // (nor `this`, whose locals the new one is given)
                if (methodCallWay && classInfo->holdsCaptures())
                {
                    auto holder = classCapturesHolder(location, classInfo, value, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(holder)
                }

                newOp = builder.create<mlir_ts::NewOp>(location, classInfo->classType, builder.getBoolAttr(false));
                return newOp;
            }

            // the locals its members read (#2364): of the instance standing for the class
            mlir::Value capturesHolder;
            if (methodCallWay && classInfo->holdsCaptures())
            {
                auto holder = classCapturesHolder(location, classInfo, value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(holder)
                capturesHolder = V(holder);
            }

            auto newOp = NewClassInstanceAsMethodCallOp(location, classInfo, methodCallWay, genContext);
            if (!newOp)
            {
                return mlir::failure();
            }

            if (capturesHolder && mlir::failed(copyClassCaptures(location, classInfo, capturesHolder, newOp, genContext)))
            {
                return mlir::failure();
            }

            if (methodCallWay)
            {
                // evaluate constructor
                mlir::Type tupleParamsType;

                // we need context with correct thisType to get access to contructor
                GenContext thisTypeGenContext(genContext);
                thisTypeGenContext.thisType = mlir::cast<mlir_ts::ClassType>(newOp.getType());

                // with constructor overloads, the one the arguments pick: they are generated for its
                // parameters
                auto constructorName = resolveConstructorOverload(location, classInfo, arguments, genContext);
                if (constructorName.empty())
                {
                    return mlir::failure();
                }

                // (a constructor that can't be reached from here was not called, with nothing said, #1760)
                if (classInfo->getHasConstructor() && detectAccessLevel(classInfo->classType, genContext) < classInfo->constructorAccessLevel)
                {
                    auto isPrivate = classInfo->constructorAccessLevel == mlir_ts::AccessLevel::Private;
                    emitError(location) << TSLANG_CODE(20871) << "Constructor of class '" << classInfo->fullName << "' is " << (isPrivate ? "private" : "protected")
                                        << " and only accessible within the class declaration";
                    return mlir::failure();
                }

                auto funcValueRef = evaluateProperty(location, newOp, constructorName, thisTypeGenContext);
                if (funcValueRef)
                {
                    SmallVector<mlir::Value, 4> operands;
                    if (mlir::failed(mlirGenOperands(arguments, operands, funcValueRef, genContext, 1/*this params shift*/)))
                    {
                        emitError(location) << TSLANG_CODE(20302) << "Call constructor: can't resolve values of all parameters";
                        return mlir::failure();
                    }

                    assert(newOp);
                    auto result  = mlirGenCallConstructor(location, classInfo, newOp, operands, false, genContext, constructorName);
                    EXIT_IF_FAILED(result)
                }

                markAtomicInstanceShared(location, classInfo, newOp);
            }

            return newOp;
        }

        return NewClassInstanceLogicAsOp(location, resultType, false, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::NewClassInstanceLogicAsOp(mlir::Location location, mlir::Type typeOfInstance, bool stackAlloc,
                                                   const GenContext &genContext)
    {
        if (auto classType = dyn_cast<mlir_ts::ClassType>(typeOfInstance))
        {
            // set virtual table
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            if (!classInfo)
            {
                auto genericClassInfo = getGenericClassInfoByFullName(classType.getName().getValue());
                if (genericClassInfo)
                {
                    emitError(location) << TSLANG_CODE(20308) << "Generic class '"<< to_print(classType) << "' is missing type arguments ";
                    return mlir::failure(); 
                }

                emitError(location) << TSLANG_CODE(20309) << "Can't find class " << to_print(classType);
                return mlir::Value(); 
            }

            return NewClassInstanceLogicAsOp(location, classInfo, stackAlloc, genContext);
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! new op (no method): " << typeOfInstance << "\n";);

        // only a class or a boxed value can be made here: `new x()` of an `any`, a namespace or
        // `undefined` failed 'ts.New' verification ("result #0 must be ...")
        if (!isa<mlir_ts::ValueRefType>(typeOfInstance))
        {
            if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(typeOfInstance))
            {
                emitError(location) << TSLANG_CODE(20310) << "'new' on a value of type '" << to_print(typeOfInstance)
                                    << "' is not supported: its class is known at run time only; give it a class type ('typeof C')";
            }
            else if (auto namespaceType = dyn_cast<mlir_ts::NamespaceType>(typeOfInstance))
            {
                if (namespaceType.getName().getValue() == "Promise")
                {
                    emitError(location) << TSLANG_CODE(20311) << "'new Promise(executor)' is not supported: a promise is the value it settles with. Write an "
                                           "async function that returns the value, or throws";
                }
                else
                {
                    emitError(location) << TSLANG_CODE(20312) << "'" << namespaceType.getName().getValue() << "' is a namespace, not a class: 'new' needs a class";
                }
            }
            else
            {
                emitError(location) << TSLANG_CODE(20313) << "'new' on a value of type '" << to_print(typeOfInstance) << "' is not supported: it is not a class";
            }

            return mlir::failure();
        }

        auto newOp = builder.create<mlir_ts::NewOp>(location, typeOfInstance, builder.getBoolAttr(stackAlloc));
        return V(newOp);
    }

    mlir::Value MLIRGenImpl::NewClassInstanceLogicAsOp(mlir::Location location, ClassInfo::TypePtr classInfo, bool stackAlloc,
                                          const GenContext &genContext)
    {
        mlir::Value newOp;
#if ENABLE_TYPED_GC
        auto enabledGC = compileOptions.needsGCRuntime();
        if (enabledGC && !stackAlloc)
        {
            // target-width: this value is a Boehm GC_descr, a typedef of GC_word - the unsigned integer
            // the size of `void *` - so it is pointer-wide, not a fixed 64 bits.
            auto typeDescrType = builder.getIntegerType(compileOptions.sizeBits());
            auto typeDescGlobalName = getTypeDescriptorFieldName(classInfo);
            auto typeDescRef = resolveFullNameIdentifier(location, typeDescGlobalName, true, genContext);
            auto typeDescCurrentValue = builder.create<mlir_ts::LoadOp>(location, typeDescrType, typeDescRef);

            CAST_A(condVal, location, getBooleanType(), typeDescCurrentValue, genContext);

            auto ifOp = builder.create<mlir_ts::IfOp>(
                location, mlir::TypeRange{typeDescrType}, condVal,
                [&](mlir::OpBuilder &opBuilder, mlir::Location loc) {
                    builder.create<mlir_ts::ResultOp>(loc, mlir::ValueRange{typeDescCurrentValue});
                },
                [&](mlir::OpBuilder &opBuilder, mlir::Location loc) {
                    // call typr bitmap
                    auto fullClassStaticFieldName = getTypeBitmapMethodName(classInfo);

                    auto funcType = getFunctionType({}, {typeDescrType}, false);

                    auto funcSymbolOp = builder.create<mlir_ts::SymbolRefOp>(
                        location, funcType,
                        mlir::FlatSymbolRefAttr::get(builder.getContext(), fullClassStaticFieldName));

                    auto callIndirectOp =
                        builder.create<mlir_ts::CallIndirectOp>(
                            MLIRHelper::getCallSiteLocation(funcSymbolOp->getLoc(), location),
                            funcSymbolOp, mlir::ValueRange{});
                    auto typeDescr = callIndirectOp.getResult(0);

                    // save value
                    builder.create<mlir_ts::StoreOp>(location, typeDescr, typeDescRef);

                    builder.create<mlir_ts::ResultOp>(loc, mlir::ValueRange{typeDescr});
                });

            auto typeDescrValue = ifOp.getResult(0);

            assert(!stackAlloc);
            newOp = builder.create<mlir_ts::GCNewExplicitlyTypedOp>(location, classInfo->classType, typeDescrValue);
        }
        else
        {
            newOp = builder.create<mlir_ts::NewOp>(location, classInfo->classType, builder.getBoolAttr(stackAlloc));
        }
#else
        newOp = builder.create<mlir_ts::NewOp>(location, classInfo->classType, builder.getBoolAttr(stackAlloc));
#endif
        mlirGenSetVTableToInstance(location, classInfo, newOp, genContext);
        return newOp;
    }

    mlir::Value MLIRGenImpl::NewClassInstanceAsMethodCallOp(mlir::Location location, ClassInfo::TypePtr classInfo, bool asMethodCall,
                                             const GenContext &genContext)
    {
#ifdef USE_NEW_AS_METHOD
        // A class defined in this module allocates in place, with the body `C..new` would run:
        // the `ts.New` and the vtable store. The instance arrives owned, as from the call, whose
        // return retained it (§9.24): the `ts.New` carries the mark, and the block it makes starts
        // with that one reference (NewOpLowering) rather than gaining it through a `ts.Retain`
        // the ownership passes would have to account for in the caller. `C..new` is still
        // generated, for the vtable's `.new` slot and for other modules. A class from elsewhere -
        // a declaration, an import, a dynamic import - goes through its `C..new`, which allocates
        // in the module that knows its layout and vtable. A @cpp class keeps the call as well.
        if (asMethodCall && !classInfo->isDeclaration && !classInfo->isImport && !classInfo->isDynamicImport &&
            !classInfo->isCppVTable)
        {
            auto newOp = NewClassInstanceLogicAsOp(location, classInfo, false, genContext);
            newOp.getDefiningOp()->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
            return newOp;
        }

        if (asMethodCall)
        {
            auto classRefVal = builder.create<mlir_ts::ClassRefOp>(
                location, classInfo->classType,
                mlir::FlatSymbolRefAttr::get(builder.getContext(), classInfo->classType.getName().getValue()));

            // call <Class>..new to create new instance
            auto result = mlirGenPropertyAccessExpression(location, classRefVal, NEW_METHOD_NAME, false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto newFuncRef = V(result);

            assert(newFuncRef);

            SmallVector<mlir::Value, 4> emptyOperands;
            auto resultCall = mlirGenCallExpression(location, newFuncRef, {}, emptyOperands, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(resultCall)
            auto newOp = V(resultCall);

            // `C..new` is generated by this compiler, so it goes through the return path that
            // retains its result (§9.24) and the instance arrives already owned. Say so here,
            // where the callee is known, rather than letting anything downstream guess from the
            // shape of the call - a runtime helper or an imported function returns a heap value
            // with no retain at all, and mistaking one for this would free live memory.
            if (auto *definingOp = newOp.getDefiningOp())
            {
                definingOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
            }

            return newOp;
        }
#endif

        return NewClassInstanceLogicAsOp(location, classInfo, false, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::NewClassInstanceByCallingNewCtor(mlir::Location location, mlir::Value value, NodeArray<Expression> arguments,
            NodeArray<TypeNode> typeArguments, const GenContext &genContext)
    {
        auto result = mlirGenPropertyAccessExpression(location, value, NEW_CTOR_METHOD_NAME, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto newCtorMethod = V(result);        

        SmallVector<mlir::Value, 4> operands;
        // an interface's construct signature is a method of the object that backs it, bound to it: its first
        // parameter is that `this`, no argument of the call's. Read from 0, a rest parameter took the first
        // argument for a fixed one and made the array of the others, and the call made its own array of both
        // (`new c(1.5, "x")` of `{ new (...args: any[]): T }` gave the constructor [1.5, ["x"]])
        auto offsetArgs = isa<mlir_ts::BoundFunctionType>(newCtorMethod.getType()) ? 1 : 0;
        if (mlir::failed(mlirGenOperands(arguments, operands, newCtorMethod.getType(), genContext, offsetArgs)))
        {
            emitError(location) << TSLANG_CODE(20314) << "Call new instance: can't resolve values of all parameters";
            return mlir::failure();
        }

        return mlirGenCallExpression(location, newCtorMethod, typeArguments, operands, genContext);        
    }

    // ---- a string index signature's value: ObjectDictionary<T> (OBJECT_DICTIONARY_CLASS_NAME) ----
    //
    // `{ [key: string]: T }` is a dictionary of T whose keys are known at run time, a class of the default
    // library marked @dictionary. Outside its own methods `d.name`, `d["name"]` and `d[k]` are its
    // entries - read as `T | undefined`, written as T - and never its members. An object literal
    // with a key known only at run time (`{ [m]: i }`), or one given where a dictionary is wanted,
    // makes one.

    ClassInfo::TypePtr MLIRGenImpl::dictionaryClassInfoOf(mlir::Type type, const GenContext &genContext)
    {
        auto classType = dyn_cast_or_null<mlir_ts::ClassType>(type);
        if (!classType)
        {
            return ClassInfo::TypePtr();
        }

        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        return classInfo && classInfo->isDictionary ? classInfo : ClassInfo::TypePtr();
    }

    mlir::Type MLIRGenImpl::dictionaryValueTypeOf(mlir::Type type, const GenContext &genContext)
    {
        auto classInfo = dictionaryClassInfoOf(mth.stripOptionalType(type), genContext);
        if (!classInfo || classInfo->typeParamsWithArgs.size() != 1)
        {
            return mlir::Type();
        }

        return classInfo->typeParamsWithArgs.begin()->getValue().second;
    }

    mlir::Type MLIRGenImpl::getObjectDictionaryType(mlir::Location location, mlir::Type valueType, const GenContext &genContext)
    {
        auto genericClassInfo = getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME);
        if (!genericClassInfo || !valueType)
        {
            return mlir::Type();
        }

        // a value type still generic (`{ [key: string]: T }` while a generic function's T is not known yet - the pass
        // that types an untyped arrow given to it): no class is made of it. Made with T itself, its methods were
        // generated over a T nothing binds, and the module did not verify ("'ts.Call' op result type mismatch" in
        // the default library's `delete`)
        if (mth.isGenericType(valueType))
        {
            return mlir::Type();
        }

        // nor of `never` (`{ [x: string]: never }`): it has no entry, and the class's methods can't be made of it
        if (isa<mlir_ts::NeverType>(valueType))
        {
            return mlir::Type();
        }

        // (`Record<string, unknown>` is the `Record<string, any>` JSON.parse and an object given as one make: held alike, but of
        // another class, and the cast threw "Can't cast from any type")
        if (isa<mlir_ts::UnknownType>(valueType))
        {
            valueType = getAnyType();
        }

        SmallVector<mlir::Type> typeArguments{valueType};
        auto [result, specializedType] =
            instantiateSpecializedClassType(location, genericClassInfo->classType, typeArguments, genContext, true);
        if (mlir::failed(result))
        {
            return mlir::Type();
        }

        return specializedType;
    }

    // The dictionary type `type`, instantiated again here. A type given from elsewhere - the receiver of a
    // `return`, the function's result type found in an earlier pass - may have been instantiated only where
    // nothing was kept (an evaluation, a discovery pass), and then its members are generated nowhere ("'ts.Call'
    // op 'ObjectDictionary<si32>.constructor' does not reference a valid function"). `new C<T>()` always
    // resolves its type here; a dictionary made for an object literal must too.
    mlir::Type MLIRGenImpl::instantiatedDictionaryType(mlir::Location location, mlir::Type type, const GenContext &genContext)
    {
        auto classInfo = dictionaryClassInfoOf(type, genContext);
        auto genericClassInfo = classInfo ? getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME) : GenericClassInfo::TypePtr();
        if (!genericClassInfo || genericClassInfo->typeParams.size() != 1)
        {
            return type;
        }

        // its value type, by the name of the class's type parameter: one instantiated inside a generic alias
        // (`Record<string, T>`, the mapped type `{ [P in K]: T }`) carries the alias's type arguments as well
        auto found = classInfo->typeParamsWithArgs.find(genericClassInfo->typeParams.front()->getName());
        if (found == classInfo->typeParamsWithArgs.end())
        {
            return type;
        }

        auto valueType = std::get<1>(found->getValue());
        auto instantiated = getObjectDictionaryType(location, valueType, genContext);
        return instantiated ? instantiated : type;
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenDictionaryEntry(mlir::Location location, mlir::Value objectValue,
        mlir::Value key, bool isConditional, const GenContext &genContext)
    {
        // inside its own methods, `this.name` is the member
        // (`d.a` of `d: Record<string, Record<string, T>>` may be undefined: `d.a.b`, #1716)
        auto objectType = mth.stripOptionalType(objectValue.getType());
        if (!dictionaryClassInfoOf(objectType, genContext) ||
            (genContext.thisType && genContext.thisType == objectType))
        {
            return std::nullopt;
        }

        if (!isa<mlir_ts::StringType>(key.getType()))
        {
            auto stringKey = cast(location, getStringType(), key, genContext);
            if (stringKey.failed_or_no_value())
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            key = V(stringKey);
        }

        if (objectValue.getType() != objectType)
        {
            // `d.b?.z`: undefined where there is no `b`
            if (isConditional)
            {
                auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), objectValue);
                return optionalValueOrUndefined(location, hasValue,
                    [&](const GenContext &genContext) -> ValueOrLogicalResult {
                        auto dictionary = builder.create<mlir_ts::ValueOp>(location, objectType, objectValue);
                        return *mlirGenDictionaryEntry(location, dictionary, key, false, genContext);
                    },
                    genContext);
            }

            objectValue = builder.create<mlir_ts::ValueOp>(location, objectType, objectValue);
        }

        // one a declaration file's function or getter gives back, made nowhere in this program: its members are generated
        // here, as for a call of one ("failed to legalize operation 'ts.SymbolCallInternal'" of `mk()["a"]`, #1654)
        instantiatedDictionaryType(location, objectType, genContext);

        auto indexAccessor = builder.getStringAttr(INDEX_ACCESS_FIELD_NAME);
        return mlirGenPropertyAccessExpression(location, objectValue, indexAccessor, isConditional, key, genContext);
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenDictionaryEntry(mlir::Location location, mlir::Value objectValue,
        StringRef name, bool isConditional, const GenContext &genContext)
    {
        // (`d.a` of `d: Record<string, Record<string, T>>` may be undefined: `d.a.b`, #1716)
        auto objectType = mth.stripOptionalType(objectValue.getType());
        if (!dictionaryClassInfoOf(objectType, genContext) ||
            (genContext.thisType && genContext.thisType == objectType))
        {
            return std::nullopt;
        }

        auto key = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(name));
        return mlirGenDictionaryEntry(location, objectValue, key, isConditional, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenDictionarySet(mlir::Location location, mlir::Value dictionary, mlir::Value key,
        mlir::Value value, const GenContext &genContext)
    {
        if (!isa<mlir_ts::StringType>(key.getType()))
        {
            auto stringKey = cast(location, getStringType(), key, genContext);
            if (stringKey.failed_or_no_value())
            {
                return mlir::failure();
            }

            key = V(stringKey);
        }

        SmallVector<mlir::Value, 4> operands{key, value};
        auto result = mlirGenDictionaryCall(location, dictionary, INDEX_ACCESS_SET_FIELD_NAME, operands, genContext);
        return mlir::failed(result.result) ? mlir::failure() : mlir::success();
    }

    // a member of the dictionary itself (`has`, `keys`, `delete`, `set`): what a dictionary's name access, an
    // entry, would not give
    ValueOrLogicalResult MLIRGenImpl::mlirGenDictionaryCall(mlir::Location location, mlir::Value dictionary, StringRef method,
        SmallVector<mlir::Value, 4> &operands, const GenContext &genContext)
    {
        // a dictionary whose type was found in an earlier pass (`f(): Record<string, T>`: the alias is read once) may
        // have had its members generated nowhere: instantiated here, as for an entry read ("'ts.Call' op
        // 'ObjectDictionary<!ts.number>.keys' does not reference a valid function" of `Object.keys(f())`)
        instantiatedDictionaryType(location, dictionary.getType(), genContext);

        auto methodResult = mlirGenPropertyAccessExpression(location, dictionary, method, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(methodResult)
        return mlirGenCall(location, V(methodResult), operands, genContext);
    }

    // `delete d[k]` and `delete d.name` of a dictionary: its entry is deleted (not the object freed)
    std::optional<mlir::LogicalResult> MLIRGenImpl::mlirGenDictionaryDelete(mlir::Location location, Expression operand,
        const GenContext &genContext)
    {
        Expression objectExpression;
        if (operand == SyntaxKind::ElementAccessExpression)
        {
            objectExpression = operand.as<ElementAccessExpression>()->expression;
        }
        else if (operand == SyntaxKind::PropertyAccessExpression)
        {
            objectExpression = operand.as<PropertyAccessExpression>()->expression;
        }
        else
        {
            return std::nullopt;
        }

        auto objectType = evaluate(objectExpression, genContext);
        if (!objectType || !dictionaryClassInfoOf(mth.stripOptionalType(objectType), genContext))
        {
            return std::nullopt;
        }

        auto objectResult = mlirGen(objectExpression, genContext);
        if (objectResult.failed_or_no_value())
        {
            return mlir::failure();
        }

        // (`delete d.a.b` of a dictionary in a dictionary, #1716)
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(V(objectResult).getType()))
        {
            objectResult = V(builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), V(objectResult)));
        }

        mlir::Value key;
        if (operand == SyntaxKind::ElementAccessExpression)
        {
            auto keyResult = mlirGen(operand.as<ElementAccessExpression>()->argumentExpression, genContext);
            if (keyResult.failed_or_no_value())
            {
                return mlir::failure();
            }

            key = V(keyResult);
            if (!isa<mlir_ts::StringType>(key.getType()))
            {
                auto stringKey = cast(location, getStringType(), key, genContext);
                if (stringKey.failed_or_no_value())
                {
                    return mlir::failure();
                }

                key = V(stringKey);
            }
        }
        else
        {
            auto name = MLIRHelper::getName(operand.as<PropertyAccessExpression>()->name, stringAllocator);
            key = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(name));
        }

        SmallVector<mlir::Value, 4> operands{key};
        auto result = mlirGenDictionaryCall(location, V(objectResult), "delete", operands, genContext);
        return mlir::failed(result.result) ? mlir::failure() : mlir::success();
    }

    // `delete x[k]` and `delete x.name` of `x: any`: the key deleted at run time (ANY_KEYS_OP_DELETE) - a dictionary's
    // entry; the keys of any other value are fixed when it is made, a TypeError. Not the value read freed.
    std::optional<mlir::LogicalResult> MLIRGenImpl::mlirGenAnyDelete(mlir::Location location, Expression operand,
        const GenContext &genContext)
    {
        Expression objectExpression;
        if (operand == SyntaxKind::ElementAccessExpression)
        {
            objectExpression = operand.as<ElementAccessExpression>()->expression;
        }
        else if (operand == SyntaxKind::PropertyAccessExpression)
        {
            objectExpression = operand.as<PropertyAccessExpression>()->expression;
        }
        else
        {
            return std::nullopt;
        }

        auto objectType = evaluate(objectExpression, genContext);
        if (!objectType || !isa<mlir_ts::AnyType>(objectType))
        {
            return std::nullopt;
        }

        auto objectResult = mlirGen(objectExpression, genContext);
        if (objectResult.failed_or_no_value())
        {
            return mlir::failure();
        }

        mlir::Value key;
        if (operand == SyntaxKind::ElementAccessExpression)
        {
            auto keyResult = mlirGen(operand.as<ElementAccessExpression>()->argumentExpression, genContext);
            if (keyResult.failed_or_no_value())
            {
                return mlir::failure();
            }

            key = V(keyResult);
        }
        else
        {
            auto name = MLIRHelper::getName(operand.as<PropertyAccessExpression>()->name, stringAllocator);
            key = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(name));
        }

        auto deleted = mlirGenAnyKey(location, V(objectResult), key, ANY_KEYS_OP_DELETE, genContext);
        return mlir::failed(deleted.result) ? mlir::failure() : mlir::success();
    }

    // `...s` into `dictionary`, a spread in an object literal that makes one, and a source of Object.assign: a record's
    // fields, known here, each set; a dictionary's entries, copied by the default library's objectDictionaryAssign (a
    // generic function: made only where it is used)
    mlir::LogicalResult MLIRGenImpl::mlirGenSpreadIntoDictionary(mlir::Location spreadLocation, mlir::Value dictionary,
        mlir::Value spreadValue, const GenContext &genContext)
    {
        // an `any`: each key it has at run time (#2237)
        if (isa<mlir_ts::AnyType>(spreadValue.getType()))
        {
            auto assignAny = ensureSourceHelper(spreadLocation, "dictionary_assign_any",
                std::string("function __dictionary_assign_any<T, S>(target: ") + OBJECT_DICTIONARY_CLASS_NAME +
                "<T>, source: S) {\nfor (const k in source) target[k] = <T>source[k];\n}\n", genContext);
            if (!assignAny)
            {
                return mlir::failure();
            }

            SmallVector<mlir::Value, 4> operands{dictionary, spreadValue};
            return mlir::failed(mlirGenCallExpression(spreadLocation, assignAny, {}, operands, genContext).result)
                ? mlir::failure() : mlir::success();
        }

        if (dictionaryClassInfoOf(spreadValue.getType(), genContext))
        {
            // of values of another type (`{ ...counts }` of numbers into a dictionary of `number | string`): a
            // function made here from source once a module, each value cast to the dictionary's - the library's
            // objectDictionaryAssign takes two of one type. A call, as that one's: under -mm=own the dictionary
            // made here is lent to it (in place, the loop's second name for it was a second reference)
            if (spreadValue.getType() != dictionary.getType())
            {
                // ("_" in front of "__", as the scanner puts it)
                auto convertName = ".dictionary_assign_values";
                auto convert = resolveIdentifier(spreadLocation, convertName, genContext);
                if (!convert)
                {
                    std::string src = std::string("function __dictionary_assign_values<T, S>(target: ") +
                                      OBJECT_DICTIONARY_CLASS_NAME + "<T>, source: " + OBJECT_DICTIONARY_CLASS_NAME +
                                      "<S>) {\nfor (const k in source) { const v = source[k]; if (v !== undefined) target[k] = v; }\n}\n";
                    MLIRLocationGuard vgLoc(overwriteLoc);
                    overwriteLoc = spreadLocation;
                    if (mlir::failed(parsePartialStatements(stows(src))))
                    {
                        return mlir::failure();
                    }

                    convert = resolveIdentifier(spreadLocation, convertName, genContext);
                    if (!convert)
                    {
                        return mlir::failure();
                    }
                }

                SmallVector<mlir::Value, 4> operands{dictionary, spreadValue};
                auto converted = mlirGenCallExpression(spreadLocation, convert, {}, operands, genContext);
                if (mlir::failed(converted.result))
                {
                    return mlir::failure();
                }

                return mlir::success();
            }

            auto assign = resolveIdentifier(spreadLocation, OBJECT_DICTIONARY_ASSIGN_NAME, genContext);
            if (!assign)
            {
                emitError(spreadLocation) << TSLANG_CODE(20315) << "a spread of a dictionary needs the default library's '"
                                          << OBJECT_DICTIONARY_ASSIGN_NAME << "', which is not there";
                return mlir::failure();
            }

            SmallVector<mlir::Value, 4> operands{dictionary, spreadValue};
            auto assigned = mlirGenCallExpression(spreadLocation, assign, {}, operands, genContext);
            if (mlir::failed(assigned.result))
            {
                return mlir::failure();
            }

            return mlir::success();
        }

        llvm::SmallVector<mlir_ts::FieldInfo> fields;
        if (mlir::failed(mth.getFields(spreadValue.getType(), fields)))
        {
            emitError(spreadLocation) << TSLANG_CODE(20316) << "a spread into a dictionary of a value of type '"
                                      << to_print(spreadValue.getType()) << "' is not supported";
            return mlir::failure();
        }

        for (auto &field : fields)
        {
            auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
            if (!name)
            {
                emitError(spreadLocation) << TSLANG_CODE(20317) << "a field of '" << to_print(spreadValue.getType())
                                          << "' has no name a dictionary can hold";
                return mlir::failure();
            }

            auto fieldResult = mlirGenPropertyAccessExpression(spreadLocation, spreadValue, field.id, genContext);
            if (fieldResult.failed_or_no_value())
            {
                return mlir::failure();
            }

            // under -mm=own a string read out of the record is copied (strings are values): the dictionary keeps what it is
            // given, and the record still holds its own - stored, the read was "a value that borrows a field" (TSLANG 152)
            auto fieldValue = V(fieldResult);
            if (compileOptions.memoryModel == MemoryModelOwn && isa<mlir_ts::StringType>(fieldValue.getType())
                && isa_and_nonnull<mlir_ts::LoadOp, mlir_ts::ExtractPropertyOp>(fieldValue.getDefiningOp()))
            {
                auto copy = builder.create<mlir_ts::StringCopyOp>(spreadLocation, fieldValue.getType(), fieldValue);
                copy->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                fieldValue = copy;
            }

            auto fieldKey = builder.create<mlir_ts::ConstantOp>(spreadLocation, getStringType(), name);
            if (mlir::failed(mlirGenDictionarySet(spreadLocation, dictionary, fieldKey, fieldValue, genContext)))
            {
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::castTupleToDictionary(mlir::Location location, mlir::Value value, mlir_ts::TupleType srcTupleType,
        mlir_ts::ClassType classType, const GenContext &genContext)
    {
        SmallVector<mlir::Value, 4> noOperands;
        auto newResult = NewClassInstance(location, mlir::cast<mlir_ts::ClassType>(instantiatedDictionaryType(location, classType, genContext)),
                                          noOperands, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(newResult)
        auto dictionary = V(newResult);

        // the type of its values
        auto classInfo = dictionaryClassInfoOf(dictionary.getType(), genContext);
        auto genericClassInfo = getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME);
        mlir::Type entryType;
        if (classInfo && genericClassInfo && genericClassInfo->typeParams.size() == 1)
        {
            auto found = classInfo->typeParamsWithArgs.find(genericClassInfo->typeParams.front()->getName());
            entryType = found != classInfo->typeParamsWithArgs.end() ? std::get<1>(found->getValue()) : mlir::Type();
        }

        for (auto &field : srcTupleType.getFields())
        {
            auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
            if (!name)
            {
                emitError(location) << TSLANG_CODE(20317) << "a field of '" << to_print(srcTupleType) << "' has no name a dictionary can hold";
                return mlir::failure();
            }

            auto fieldResult = mlirGenPropertyAccessExpression(location, value, field.id, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(fieldResult)
            auto key = builder.create<mlir_ts::ConstantOp>(location, getStringType(), name);
            // (`{ start: "running" } as const` as a `Record<string, "idle" | "running">`: its field is a string here, not the
            // literal it was written as, #2331)
            auto fieldValue = V(fieldResult);
            if (entryType && isa<mlir_ts::StringType>(fieldValue.getType()) && isStringLiteralMismatch(fieldValue.getType(), entryType))
            {
                CAST(fieldValue, location, entryType, fieldValue, genContext);
            }

            if (mlir::failed(mlirGenDictionarySet(location, dictionary, key, fieldValue, genContext)))
            {
                return mlir::failure();
            }
        }

        return dictionary;
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenObjectLiteralAsDictionary(mlir::Location location,
        ObjectLiteralExpression objectLiteral, const GenContext &genContext)
    {
        auto receiverType = genContext.receiverType ? mth.stripOptionalType(genContext.receiverType) : mlir::Type();

        // `const r: any = {}`, to be filled by key: a dictionary, whose keys are not fixed. Made as the object of no fields it
        // is, `r[k] = v` threw (#2322). Not under -mm=own, which writes no `any` by key
        if (isa_and_nonnull<mlir_ts::AnyType>(receiverType) && objectLiteral->properties.empty()
            && compileOptions.memoryModel != MemoryModelOwn && !isInHelperSource(location, genContext))
        {
            if (auto anyDictionaryType = getObjectDictionaryType(location, getAnyType(), genContext))
            {
                GenContext dictionaryGenContext(genContext);
                dictionaryGenContext.clearReceiverTypes();
                dictionaryGenContext.receiverType = anyDictionaryType;
                auto dictionary = mlirGenObjectLiteralAsDictionary(location, objectLiteral, dictionaryGenContext);
                if (dictionary && !dictionary->failed_or_no_value())
                {
                    return cast(location, receiverType, V(*dictionary), genContext);
                }
            }
        }

        // a union's one dictionary (`string | { [k: string]: T }`), when no other member takes an object literal
        if (auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(receiverType))
        {
            mlir::Type dictionaryMember;
            auto takesObject = 0;
            for (auto member : unionType.getTypes())
            {
                if (dictionaryClassInfoOf(member, genContext))
                {
                    dictionaryMember = member;
                    takesObject++;
                }
                else if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType, mlir_ts::InterfaceType,
                             mlir_ts::ClassType, mlir_ts::AnyType, mlir_ts::UnknownType>(member))
                {
                    takesObject++;
                }
            }

            if (dictionaryMember && takesObject == 1)
            {
                receiverType = dictionaryMember;
            }
        }

        auto dictionaryType = dictionaryClassInfoOf(receiverType, genContext) ? receiverType : mlir::Type();

        auto nameOf = [](Node property) -> Node {
            if (property == SyntaxKind::PropertyAssignment)
            {
                return property.as<PropertyAssignment>()->name;
            }

            if (property == SyntaxKind::MethodDeclaration)
            {
                return property.as<MethodDeclaration>()->name;
            }

            if (property == SyntaxKind::GetAccessor)
            {
                return property.as<GetAccessorDeclaration>()->name;
            }

            if (property == SyntaxKind::SetAccessor)
            {
                return property.as<SetAccessorDeclaration>()->name;
            }

            return Node();
        };

        // (`object` names no field: its keys are those of the `any` it is, #3064. Nor does `{}`, an `unknown`)
        auto isObjectOfUnknownFields = [](mlir::Type type) {
            auto objectType = dyn_cast_or_null<mlir_ts::ObjectType>(type);
            return isa_and_nonnull<mlir_ts::UnknownType>(type) || (objectType && isa<mlir_ts::AnyType>(objectType.getStorageType()));
        };

        // A spread of a dictionary makes one too (`{ ...m }` of `m: { [k: string]: T }`), and so does a spread of an `any`,
        // whose keys are known at run time only: a dictionary of `any`, given as an `any`, which is its type in TypeScript
        // (#2237). Not under -mm=own, which reads no `any` by key
        auto spreadsDictionary = false;
        auto spreadsAny = false;
        for (auto property : objectLiteral->properties)
        {
            if (property != SyntaxKind::SpreadAssignment)
            {
                continue;
            }

            auto spreadType = evaluate(property.as<SpreadAssignment>()->expression, genContext);
            if (dictionaryClassInfoOf(spreadType, genContext))
            {
                spreadsDictionary = true;
            }
            else if (compileOptions.memoryModel != MemoryModelOwn && (isa_and_nonnull<mlir_ts::AnyType>(spreadType) || isObjectOfUnknownFields(spreadType)))
            {
                spreadsDictionary = true;
                spreadsAny = true;
            }
        }

        if (spreadsAny && !dictionaryType)
        {
            dictionaryType = getObjectDictionaryType(location, getAnyType(), genContext);
            if (!dictionaryType)
            {
                emitError(location) << TSLANG_CODE(20319) << "a key known only at run time makes a dictionary, the default library's '"
                                    << OBJECT_DICTIONARY_CLASS_NAME << "', which is not there";
                return ValueOrLogicalResult(mlir::failure());
            }
        }
        else
        {
            spreadsAny = false;
        }

        // A computed name whose key is known only at run time: a string or a number with no constant to it,
        // as getNameFromComputedPropertyName finds one (its value's, or its literal type's). The keys are
        // made here, in order, and kept for the dictionary: a constant one left unused is only a constant.
        auto runTimeKey = false;
        SmallVector<mlir::Value> computedKeys(objectLiteral->properties.size());
        auto anyComputed = llvm::any_of(objectLiteral->properties, [&](Node property) {
            auto name = nameOf(property);
            return name && name == SyntaxKind::ComputedPropertyName;
        });
        // `{ [k()]: v(), [k()]: w() }`: JavaScript makes a key, then its value, then the next key. A key that does something,
        // after a property that does, is made here only to see that it is no constant, and again in its place (#2260)
        auto doesSomething = [](Node node) {
            auto found = node == SyntaxKind::CallExpression || node == SyntaxKind::NewExpression;
            FilterVisitorAST<Node> callVisitor(SyntaxKind::CallExpression, [&](auto) { found = true; });
            FilterVisitorAST<Node> newVisitor(SyntaxKind::NewExpression, [&](auto) { found = true; });
            FilterVisitorAST<Node> postfixVisitor(SyntaxKind::PostfixUnaryExpression, [&](auto) { found = true; });
            FilterVisitorAST<Node> prefixVisitor(SyntaxKind::PrefixUnaryExpression, [&](auto) { found = true; });
            callVisitor.visit(node);
            newVisitor.visit(node);
            postfixVisitor.visit(node);
            prefixVisitor.visit(node);
            return found;
        };
        auto afterEffect = false;
        if (anyComputed)
        {
            for (auto [index, property] : llvm::enumerate(objectLiteral->properties))
            {
                auto isAfterEffect = afterEffect;
                afterEffect = afterEffect || doesSomething(property);
                auto name = nameOf(property);
                if (!name || name != SyntaxKind::ComputedPropertyName)
                {
                    continue;
                }

                auto expression = name.as<ComputedPropertyName>()->expression;
                if (!wellKnownSymbolName(expression).empty())
                {
                    continue;
                }

                // only a key whose type is a string or a number, not a literal, is made here; any other (one
                // that does not resolve yet, a symbol) is the record's, as before
                auto keyType = evaluate(expression, genContext);
                if (!isRunTimeKeyType(keyType, true))
                {
                    continue;
                }

                auto madeAgain = isAfterEffect && doesSomething(expression);
                auto *keyBlock = builder.getInsertionBlock();
                auto before = builder.getInsertionPoint();
                auto *lastBefore = before == keyBlock->begin() ? nullptr : &*std::prev(before);
                auto keyResult = mlirGen(expression, genContext);
                if (keyResult.failed_or_no_value())
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                auto value = V(keyResult);

                computedKeys[index] = value;
                auto constantOf = [&](mlir::Value keyValue) -> mlir::Attribute {
                    MLIRCodeLogic mcl(builder, compileOptions);
                    if (auto attr = mcl.ExtractAttr(keyValue))
                    {
                        return attr;
                    }

                    if (auto folded = foldableConstant(keyValue))
                    {
                        return folded.getValue();
                    }

                    auto literalType = dyn_cast<mlir_ts::LiteralType>(keyValue.getType());
                    return literalType ? literalType.getValue() : mlir::Attribute();
                };
                auto constant = constantOf(value);
                // `[`${k}2`]` of a `const k = "a"`: the key "a2" (it made a dictionary, whose method was an entry, #2335)
                if (!constant && expression == SyntaxKind::TemplateExpression)
                {
                    auto templateExpression = expression.as<TemplateExpression>();
                    auto text = convertWideToUTF8(templateExpression->head->text);
                    auto isConstant = true;
                    for (auto span : templateExpression->templateSpans)
                    {
                        auto part = span->expression == SyntaxKind::Identifier ? mlirGen(span->expression, genContext)
                                                                               : ValueOrLogicalResult(mlir::failure());
                        auto partText = !part.failed_or_no_value() ? dyn_cast_or_null<mlir::StringAttr>(constantOf(V(part)))
                                                                   : mlir::StringAttr();
                        if (!partText)
                        {
                            isConstant = false;
                            break;
                        }

                        text += partText.getValue().str() + convertWideToUTF8(span->literal->text);
                    }

                    if (isConstant)
                    {
                        constant = builder.getStringAttr(text);
                    }
                }

                if (constant)
                {
                    computedNameConstants[name.as<ComputedPropertyName>().operator->()] = constant;
                }
                else
                {
                    runTimeKey = true;
                    if (madeAgain && builder.getInsertionBlock() == keyBlock)
                    {
                        while (builder.getInsertionPoint() != keyBlock->begin())
                        {
                            auto *made = &*std::prev(builder.getInsertionPoint());
                            if (made == lastBefore || !made->use_empty())
                            {
                                break;
                            }

                            made->erase();
                        }

                        computedKeys[index] = mlir::Value();
                    }
                }
            }
        }

        if (!runTimeKey && !dictionaryType && !spreadsDictionary)
        {
            return std::nullopt;
        }

        // a method of a dictionary made here (`{ [fieldName]() { return 1; } }`): an entry holding the function, a
        // property whose value is the function expression (it was "can hold only properties and spreads", TSLANG 191)
        if (runTimeKey || spreadsDictionary)
        {
            NodeFactory nf(NodeFactoryFlags::None);
            for (auto &property : objectLiteral->properties)
            {
                if (property != SyntaxKind::MethodDeclaration)
                {
                    continue;
                }

                auto method = property.as<MethodDeclaration>();
                if (!method->body)
                {
                    continue;
                }

                ModifiersArray modifiers;
                auto function = nf.createFunctionExpression(modifiers, method->asteriskToken, undefined, method->typeParameters,
                                                            method->parameters, method->type, method->body);
                function->pos = method->pos;
                function->_end = method->_end;
                auto assignment = nf.createPropertyAssignment(method->name, function);
                assignment->pos = method->pos;
                assignment->_end = method->_end;
                assignment->parent = objectLiteral;
                property = assignment;
            }
        }

        for (auto property : objectLiteral->properties)
        {
            if (property != SyntaxKind::PropertyAssignment && property != SyntaxKind::ShorthandPropertyAssignment &&
                property != SyntaxKind::SpreadAssignment)
            {
                // a dictionary wanted, but a method here: made as a record and cast, as before
                if (!runTimeKey && !spreadsDictionary)
                {
                    return std::nullopt;
                }

                emitError(loc(property)) << TSLANG_CODE(20318) << "an object literal that makes a dictionary (a key known only at run time, or a "
                                            "dictionary spread into it) can hold only properties and spreads";
                return ValueOrLogicalResult(mlir::failure());
            }
        }

        auto valueExpressionOf = [](Node property) -> Expression {
            if (property == SyntaxKind::PropertyAssignment)
            {
                return property.as<PropertyAssignment>()->initializer;
            }

            return property.as<ShorthandPropertyAssignment>()->name.as<Expression>();
        };

        if (!dictionaryType)
        {
            SmallVector<mlir::Type> valueTypes;
            for (auto property : objectLiteral->properties)
            {
                if (property == SyntaxKind::SpreadAssignment)
                {
                    auto spreadType = evaluate(property.as<SpreadAssignment>()->expression, genContext);
                    // (a `Record<string, T>` carries the alias's own type arguments too, and was read as its members, #1599)
                    if (dictionaryClassInfoOf(spreadType, genContext))
                    {
                        if (auto entryType = indexSignatureValueType(spreadType, getStringType(), genContext))
                        {
                            valueTypes.push_back(entryType);
                            continue;
                        }
                    }

                    llvm::SmallVector<mlir_ts::FieldInfo> fields;
                    if (!spreadType || mlir::failed(mth.getFields(spreadType, fields)))
                    {
                        emitError(loc(property)) << TSLANG_CODE(20316) << "a spread into a dictionary of a value of type '" << to_print(spreadType)
                                                 << "' is not supported";
                        return ValueOrLogicalResult(mlir::failure());
                    }

                    for (auto &field : fields)
                    {
                        valueTypes.push_back(mth.wideStorageType(mth.stripLiteralType(field.type)));
                    }

                    continue;
                }

                auto valueType = evaluate(valueExpressionOf(property), genContext);
                if (!valueType)
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                valueTypes.push_back(mth.wideStorageType(mth.stripLiteralType(valueType)));
            }

            auto valueType = valueTypes.empty() ? mlir::Type(getAnyType()) : mth.getUnionTypeWithMerge(location, valueTypes);
            dictionaryType = getObjectDictionaryType(location, valueType, genContext);
            if (!dictionaryType)
            {
                emitError(location) << TSLANG_CODE(20319) << "a key known only at run time makes a dictionary, the default library's '"
                                    << OBJECT_DICTIONARY_CLASS_NAME << "', which is not there";
                return ValueOrLogicalResult(mlir::failure());
            }
        }

        SmallVector<mlir::Value, 4> noOperands;
        dictionaryType = instantiatedDictionaryType(location, dictionaryType, genContext);
        auto newResult = NewClassInstance(location, mlir::cast<mlir_ts::ClassType>(dictionaryType), noOperands, genContext);
        if (newResult.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        auto dictionary = V(newResult);

        GenContext valueGenContext(genContext);
        // a literal in it is of the dictionary's value type: `{ A: ["B", 1] }` of `Record<string, [string, number]>` is a
        // tuple, not an array (#1713), and a value of a recursive alias, `{ [k: string]: Json }` in Json, is Json's
        auto dictionaryValueType = indexSignatureValueType(dictionary.getType(), getStringType(), genContext);
        valueGenContext.receiverType = dictionaryValueType && !isa<mlir_ts::AnyType, mlir_ts::UnknownType>(dictionaryValueType)
            ? dictionaryValueType : mlir::Type();
        // (an arrow's parameters and result are the value type's: `(w, h) => ({ ... })` of `(...a: number[]) => Shape`, #2316)
        valueGenContext.receiverFuncType = dictionaryValueType && mth.isAnyFunctionType(mth.stripOptionalType(dictionaryValueType))
            ? mth.stripOptionalType(dictionaryValueType) : mlir::Type();
        for (auto [index, property] : llvm::enumerate(objectLiteral->properties))
        {
            // `...s`: a record's fields, known here, each set; a dictionary's entries, copied by the default
            // library's objectDictionaryAssign (a generic function: made only where it is used)
            if (property == SyntaxKind::SpreadAssignment)
            {
                auto spreadLocation = loc(property);
                auto spreadResult = mlirGen(property.as<SpreadAssignment>()->expression, genContext);
                if (spreadResult.failed_or_no_value())
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                auto spreadValue = V(spreadResult);
                if (isObjectOfUnknownFields(spreadValue.getType()))
                {
                    CAST(spreadValue, spreadLocation, getAnyType(), spreadValue, genContext);
                }

                if (mlir::failed(mlirGenSpreadIntoDictionary(spreadLocation, dictionary, spreadValue, genContext)))
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                continue;
            }

            mlir::Value key = computedKeys[index];
            Node name = property == SyntaxKind::PropertyAssignment ? property.as<PropertyAssignment>()->name
                                                                   : property.as<ShorthandPropertyAssignment>()->name.as<Node>();
            if (!key && name == SyntaxKind::ComputedPropertyName)
            {
                auto keyResult = mlirGen(name.as<ComputedPropertyName>()->expression, genContext);
                if (keyResult.failed_or_no_value())
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                key = V(keyResult);
            }
            else if (!key && name == SyntaxKind::NumericLiteral)
            {
                // `{ 1: "a" }`: the number, made a key as `d[1]` makes it one
                auto keyResult = mlirGen(name.as<Expression>(), genContext);
                if (keyResult.failed_or_no_value())
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                key = V(keyResult);
            }
            else if (!key)
            {
                auto nameAttr = dyn_cast_or_null<mlir::StringAttr>(TupleFieldName(name, genContext));
                if (!nameAttr)
                {
                    emitError(loc(property)) << TSLANG_CODE(20320) << "a key a dictionary can't hold";
                    return ValueOrLogicalResult(mlir::failure());
                }

                key = builder.create<mlir_ts::ConstantOp>(loc(property), getStringType(), nameAttr);
            }

            auto valueResult = mlirGen(valueExpressionOf(property), valueGenContext);
            if (valueResult.failed_or_no_value())
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            if (mlir::failed(mlirGenDictionarySet(loc(property), dictionary, key, V(valueResult), genContext)))
            {
                return ValueOrLogicalResult(mlir::failure());
            }
        }

        return spreadsAny ? cast(location, getAnyType(), dictionary, genContext) : ValueOrLogicalResult(dictionary);
    }

} // namespace mlirgen
} // namespace typescript
