// Interface and enum declaration code generation methods of MLIRGenImpl (see MLIRGenImpl.h).

#include "MLIRGenImpl.h"

namespace typescript
{
namespace mlirgen
{

    mlir::LogicalResult MLIRGenImpl::mlirGen(EnumDeclaration enumDeclarationAST, const GenContext &genContext)
    {
        auto namePtr = MLIRHelper::getName(enumDeclarationAST->name, stringAllocator);
        if (namePtr.empty())
        {
            return mlir::failure();
        }

        SymbolTableScopeT varScope(symbolTable);

        SmallVector<mlir::Type> enumLiteralTypes;
        StringMap<mlir::Attribute> enumValues;

        auto appending = false;
        if (getEnumsMap().contains(namePtr))
        {
            auto dict = getEnumsMap().lookup(namePtr).second;
            for (auto key : dict)
            {
                enumValues[key.getName()] = key.getValue();

                // a member of another declaration of the enum is a name here too (`enum E { a } enum E { c = a }`),
                // as one of this declaration is once declared: "can't resolve name: a"
                if (auto typedAttr = dyn_cast<mlir::TypedAttr>(key.getValue()))
                {
                    auto location = loc(enumDeclarationAST);
                    auto literalType = mlir_ts::LiteralType::get(typedAttr, typedAttr.getType());
                    auto memberValue = builder.create<mlir_ts::ConstantOp>(location, literalType, typedAttr);
                    auto varDecl = std::make_shared<VariableDeclarationDOM>(
                        StringRef(key.getName().getValue()).copy(stringAllocator), literalType, location);
                    DECLARE(varDecl, memberValue);
                }
            }

            appending = true;
        }
        else
        {
            getEnumsMap().insert(
                { namePtr, { getEnumType().getElementType(), mlir::DictionaryAttr::get(builder.getContext(), {}) } });
        }

        auto &enumInfo = getEnumsMap()[namePtr];

        auto activeBits = 32;
        mlir::IntegerType::SignednessSemantics currentEnumValueSigedness = mlir::IntegerType::SignednessSemantics::Signless;
        llvm::APInt currentEnumValue(32, 0);
        // a member after a string member has no value to count on from
        auto previousIsString = false;

        // The enum's members so far, as the dictionary an initializer naming an earlier member
        // reads them from. It is made again only where it can be read - before an initializer that
        // is not a literal, and once all members are in: making it after every member took a time
        // that grew with the square of their number.
        auto membersListed = true;
        auto listMembers = [&]() {
            if (membersListed)
            {
                return;
            }

            SmallVector<mlir::NamedAttribute> namedEnumValues;
            for (auto &key : enumValues)
            {
                namedEnumValues.push_back({builder.getStringAttr(key.first()), key.second});
            }

            enumInfo.second = mlir::DictionaryAttr::get(builder.getContext(), namedEnumValues /*adjustedEnumValues*/);
            membersListed = true;
        };

        // also where a member fails: the declaration is tried again, against what is listed
        struct ListMembersOnExit
        {
            std::function<void()> list;
            ~ListMembersOnExit()
            {
                list();
            }
        } listMembersOnExit{listMembers};

        for (auto enumMember : enumDeclarationAST->members)
        {
            auto location = loc(enumMember);

            auto memberNamePtr = MLIRHelper::getName(enumMember->name, stringAllocator);
            if (memberNamePtr.empty())
            {
                // (a numeric name, `enum E { 1.0 }`, or a computed one, `[foo] = 1`, failed without an error)
                emitError(loc(enumMember->name)) << TSLANG_CODE(20655)
                    << (enumMember->name == SyntaxKind::NumericLiteral ? "an enum member can't have a numeric name"
                                                                         : "an enum member's name must be an identifier or a string literal");
                return mlir::failure();
            }

            mlir::Attribute enumValueAttr;
            if (enumMember->initializer)
            {
                if (enumMember->initializer != SyntaxKind::NumericLiteral && enumMember->initializer != SyntaxKind::StringLiteral)
                {
                    listMembers();
                }

                GenContext enumValueGenContext(genContext);
                enumValueGenContext.allowConstEval = true;
                auto result = mlirGen(enumMember->initializer, enumValueGenContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                auto enumValue = V(result);

                LLVM_DEBUG(llvm::dbgs() << "\n!! enum member: [ " << memberNamePtr << " ] = [ " << enumValue << " ]\n");

                if (auto constOp = dyn_cast<mlir_ts::ConstantOp>(enumValue.getDefiningOp()))
                {
                    enumValueAttr = constOp.getValueAttr();
                    if (auto intAttr = dyn_cast<mlir::IntegerAttr>(enumValueAttr))
                    {
                        if (intAttr.getType().isSignlessInteger())
                        {
                            currentEnumValueSigedness = mlir::IntegerType::SignednessSemantics::Signless;
                        }
                        else if (intAttr.getType().isSignedInteger())
                        {
                            currentEnumValueSigedness = mlir::IntegerType::SignednessSemantics::Signed;
                        }
                        else if (intAttr.getType().isUnsignedInteger())
                        {
                            currentEnumValueSigedness = mlir::IntegerType::SignednessSemantics::Unsigned;
                        }

                        currentEnumValue = intAttr.getValue();
                        auto currentActiveBits = (int)intAttr.getValue().getActiveBits();
                        if (currentActiveBits > activeBits)
                        {
                            activeBits = currentActiveBits;
                        }
                    }
                }
                else
                {
                    emitError(loc(enumMember->initializer)) << TSLANG_CODE(20656)
                        << "enum member '" << memberNamePtr << "' must be constant";
                    return mlir::failure();
                }

                enumLiteralTypes.push_back(enumValue.getType());
                
                auto varDecl = std::make_shared<VariableDeclarationDOM>(memberNamePtr, enumValue.getType(), location);
                DECLARE(varDecl, enumValue);

            }
            else
            {
                if (previousIsString)
                {
                    emitError(loc(enumMember)) << TSLANG_CODE(20657) << "Enum member '" << memberNamePtr << "' must have initializer";
                    return mlir::failure();
                }

                if (appending && currentEnumValue == 0 && stage == Stages::Discovering && !enumValues.contains(memberNamePtr))
                {
                    emitError(loc(enumMember)) << TSLANG_CODE(20658)
                        << "In an enum with multiple declarations, only one declaration can omit an initializer for its first enum element";                    
                    return mlir::failure();
                }

                auto typeInt = mlir::IntegerType::get(builder.getContext(), activeBits, currentEnumValueSigedness);
                enumValueAttr = builder.getIntegerAttr(typeInt, currentEnumValue);
                auto indexType = mlir_ts::LiteralType::get(enumValueAttr, typeInt);
                enumLiteralTypes.push_back(indexType);

                LLVM_DEBUG(llvm::dbgs() << "\n!! enum member: " << memberNamePtr << " <- " << indexType << "\n");

                auto varDecl = std::make_shared<VariableDeclarationDOM>(memberNamePtr, indexType, location);
                auto enumVal = builder.create<mlir_ts::ConstantOp>(location, indexType, enumValueAttr);
                DECLARE(varDecl, enumVal);
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! enum: " << namePtr << " value attr: " << enumValueAttr << "\n");

            enumValues[memberNamePtr] = enumValueAttr;
            previousIsString = isa<mlir::StringAttr>(enumValueAttr);

            // update enum to support req. access
            membersListed = false;

            currentEnumValue++;
        }

        listMembers();

        auto location = loc(enumDeclarationAST);
        auto storeType = mth.getUnionTypeWithMerge(location, enumLiteralTypes);

        LLVM_DEBUG(llvm::dbgs() << "\n!! enum: " << namePtr << " storage type: " << storeType << "\n");

        // update enum to support req. access
        enumInfo.first = storeType;

        // register fullName for enum
        auto fullNamePtr = getFullNamespaceName(namePtr); 

        auto enumType = getEnumType(
                    mlir::FlatSymbolRefAttr::get(builder.getContext(), fullNamePtr), 
                    enumInfo.first, 
                    enumInfo.second);

        EnumInfo::TypePtr newEnumPtr;
        if (fullNameEnumsMap.count(fullNamePtr))
        {
            newEnumPtr = fullNameEnumsMap.lookup(fullNamePtr);
            newEnumPtr->enumType = enumType;      
        }
        else
        {
            // register class
            newEnumPtr = std::make_shared<EnumInfo>();
            newEnumPtr->name = namePtr;
            newEnumPtr->fullName = fullNamePtr;
            newEnumPtr->elementNamespace = currentNamespace;      
            newEnumPtr->enumType = enumType;      
            fullNameEnumsMap.insert(fullNamePtr, newEnumPtr);        
        }

        auto &membersInOrder = enumMembersInOrder[fullNamePtr];
        for (auto enumMember : enumDeclarationAST->members)
        {
            auto memberName = MLIRHelper::getName(enumMember->name);
            if (!llvm::is_contained(membersInOrder, memberName))
            {
                membersInOrder.push_back(memberName);
            }
        }

        if (getExportModifier(enumDeclarationAST))
        {
            addEnumDeclarationToExport(namePtr, currentNamespace, enumType);
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenCreateInterfaceVTableForObject(mlir::Location location, mlir::Value in, 
            mlir_ts::ObjectType objectType, InterfaceInfo::TypePtr newInterfacePtr, const GenContext &genContext)
    {
        auto fullObjectInterfaceVTableFieldName = interfaceVTableNameForObject(objectType, newInterfacePtr);
        auto existValue = resolveFullNameIdentifier(location, fullObjectInterfaceVTableFieldName, true, genContext);
        if (existValue)
        {
            return existValue;
        }

        // made in this module by a generic's instantiation inside a dry run, whose scope of fullNameGlobalsMap is gone: the
        // global is here, so is its name again ("redefinition of symbol named 'Options.<hash>..vtbl'", #2913)
        auto kept = objectVTableDeclarations.find(fullObjectInterfaceVTableFieldName);
        auto isKept = kept != objectVTableDeclarations.end()
            && lookupModuleSymbol<mlir_ts::GlobalOp>(fullObjectInterfaceVTableFieldName);
        if (isKept)
        {
            fullNameGlobalsMap.insert(kept->getKey(), kept->getValue());
        }

        if (isKept || mlir::succeeded(
                mlirGenObjectVirtualTableDefinitionForInterface(location, objectType, newInterfacePtr, genContext)))
        {
            if (auto declaration = fullNameGlobalsMap.lookup(fullObjectInterfaceVTableFieldName); declaration && !isKept)
            {
                objectVTableDeclarations[fullObjectInterfaceVTableFieldName] = declaration;
            }

            auto globalVTableRefValue = resolveFullNameIdentifier(location, fullObjectInterfaceVTableFieldName, true, genContext);

            // we need to update methods references in VTable with functions from object;
            // includes methods inherited via `extends`, not just this interface's own -
            // an inherited method's vtable slot needs patching (or at least visiting) the
            // same as an own one; only checking newInterfacePtr->methods here left every
            // inherited method's slot holding its initial offset-placeholder value
            // (never a real function pointer), crashing on the first call through it.
            // Paired with each method's actual combined-vtable slot
            // (method.virtualIndex + vtableOffset): virtualIndex alone is only correct
            // standalone, same caveat as InterfaceInfo::findField's doc comment
            // (MLIRGenStore.h) - a method inherited from a SECOND OR LATER `extends`
            // target (diamond `extends A, B`) has virtualIndex relative to its OWN
            // declaring interface, which collides with the FIRST target's slots unless
            // offset by where that target's own block starts in the combined vtable.
            llvm::SmallVector<std::pair<InterfaceMethodInfo *, int>> allMethods;
            newInterfacePtr->getAllMethodsWithVTableOffset(allMethods);
            if (allMethods.size() > 0) {

                mlir_ts::TupleType storeType;
                if (auto objectStoreType = dyn_cast<mlir_ts::ObjectStorageType>(objectType.getStorageType()))
                {
                    storeType = mlir_ts::TupleType::get(builder.getContext(), objectStoreType.getFields());
                }
                else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()))
                {
                    storeType = tupleType;
                }
                else
                {
                    return mlir::failure();
                }

                // methods this literal's own funcName is known for were already baked into
                // globalVTableRefValue as constant SymbolRefOps by
                // mlirGenObjectVirtualTableDefinitionForInterface (see there, and
                // docs/interface-vtable-simplification-design.md §3) - only the rest (an
                // imported object type reconstructed from a @dllimport declaration, with no
                // local funcOp to name) still need their function pointer read out of the
                // actual object `in` at cast time.
                llvm::SmallVector<std::pair<InterfaceMethodInfo *, int>> methodsNeedingPatch;
                for (auto& [methodPtr, vtableOffset] : allMethods)
                {
                    auto& method = *methodPtr;
                    auto fieldId = builder.getStringAttr(method.name);
                    auto index = mth.getFieldIndexByFieldName(storeType, fieldId);
                    if (index == -1)
                    {
                        // (none that is read: its slot needs no mark)
                        if (unreadMissing.contains(&method.isConditional))
                        {
                            continue;
                        }

                        // Failed here, the cast failed with nothing said ("failed statement"). An optional method
                        // (`b?(): number`) the object hasn't got has no absent mark in its slot yet - a test of it
                        // reads as present - while an optional property of a function type has one.
                        if (method.isConditional)
                        {
                            emitError(location) << TSLANG_CODE(20659) << "the object has no method '" << method.name << "', an optional method of interface '"
                                                << newInterfacePtr->fullName << "': an absent optional method is not supported yet. "
                                                << "Declare it as an optional property ('" << method.name
                                                << "?: (...) => ...'), or give the object one";
                            return mlir::failure();
                        }

                        emitError(location) << TSLANG_CODE(20660) << "method '" << method.name << "' of interface '" << newInterfacePtr->fullName
                                            << "' can't be found in the object";
                        return mlir::failure();
                    }

                    // a field the interface calls through a thunk has the thunk in its slot already
                    auto fieldInfo = mth.getFieldInfoByIndex(storeType, index);
                    if (lookupObjectLiteralMethodSymbol(fieldInfo.type, fieldId).empty()
                        && !mth.isObjectFieldFunctionWithoutThis(fieldInfo.type)
                        && !mth.isArityAdaptableObjectMethod(location, fieldInfo.type, method.funcType))
                    {
                        methodsNeedingPatch.push_back({methodPtr, vtableOffset});
                    }
                }

                if (methodsNeedingPatch.empty())
                {
                    // every method slot is already a compile-time constant - no per-cast
                    // heap allocation needed, same footing as a method-less interface.
                    return globalVTableRefValue;
                }

                // match VTable
                // 1) clone vtable onto the GC heap (NOT a stack VariableOp): this per-object
                // patched vtable is pointed at by the resulting interface value, and that
                // interface can be stored into a global whose initializer lowers to a
                // __cctor function -- a stack alloca would dangle once the __cctor returns,
                // crashing on the first field/method access through the interface. Heap
                // allocation puts the vtable on the same footing as the object itself
                // (already `NewOp`-allocated). See docs/object-literal-boxing-design.md.
                auto vtableType = mlir::cast<mlir_ts::TupleType>(mlir::cast<mlir_ts::RefType>(globalVTableRefValue.getType()).getElementType());
                auto valueVTable = builder.create<mlir_ts::LoadOp>(location, vtableType, globalVTableRefValue);
                auto heapVTable = builder.create<mlir_ts::NewOp>(location, mlir_ts::ValueRefType::get(vtableType), builder.getBoolAttr(false));
                builder.create<mlir_ts::StoreOp>(location, valueVTable, heapVTable);
                auto varVTable = builder.create<mlir_ts::CastOp>(location, globalVTableRefValue.getType(), heapVTable);

                for (auto& [methodPtr, vtableOffset] : methodsNeedingPatch)
                {
                    auto& method = *methodPtr;
                    auto index = mth.getFieldIndexByFieldName(storeType, builder.getStringAttr(method.name));
                    if (index == -1)
                    {
                        return mlir::failure();
                    }

                    auto fieldInfo = mth.getFieldInfoByIndex(storeType, index);

                    auto methodRef = builder.create<mlir_ts::PropertyRefOp>(location, mlir_ts::RefType::get(fieldInfo.type), in, index);

                    LLVM_DEBUG(llvm::dbgs() << "\n!!\n\t vtable method: " << method.name
                                            << "\n\t object method ref: " << V(methodRef) << "\n\n";);

                    // where to save; the vtable starts with `.instanceOf` (INTERFACE_VTABLE_HEADER_SLOTS)
                    auto combinedVirtualIndex = method.virtualIndex + vtableOffset + INTERFACE_VTABLE_HEADER_SLOTS;
                    auto fieldInfoVT = mth.getFieldInfoByIndex(vtableType, combinedVirtualIndex);
                    auto methodRefVT = builder.create<mlir_ts::PropertyRefOp>(location, fieldInfoVT.type, varVTable, combinedVirtualIndex);

                    LLVM_DEBUG(llvm::dbgs() << "\n!!\n\t vtable method: " << method.name
                                            << "\n\t vtable method ref: " << V(methodRefVT) << "\n\n";);

                    builder.create<mlir_ts::LoadSaveOp>(location, methodRefVT, methodRef);
                }

                // patched VTable
                return V(varVTable);
            }

            return globalVTableRefValue;
        }

        return mlir::failure();
    }

    // {field index in the object, slot index in the vtable} of each `?` member the object holds as optional<T>: {T, flag},
    // value first. Such a slot is the field's offset plus INTERFACE_OPTIONAL_STORAGE_TAG, as a class's `v?: T` is, so a read
    // through the interface reads the flag and a write sets or clears it. (It was set to absent in a copy of the vtable made
    // at the cast, which saw no value given later, and an `undefined` written read as 0: #1649)
    SmallVector<std::pair<int, int>> MLIRGenImpl::getOptionalFieldSlots(mlir_ts::TupleType storeType, InterfaceInfo::TypePtr newInterfacePtr)
    {
        SmallVector<std::pair<int, int>> optionalSlots;
        for (auto [index, fieldInfo] : llvm::enumerate(storeType.getFields()))
        {
            auto optionalType = dyn_cast<mlir_ts::OptionalType>(fieldInfo.type);
            if (!optionalType)
            {
                continue;
            }

            auto vtableOffset = 0;
            auto interfaceField = newInterfacePtr->findField(fieldInfo.id, vtableOffset);
            if (!interfaceField || !interfaceField->isConditional
                || mth.stripLiteralType(interfaceField->type) != mth.stripLiteralType(optionalType.getElementType()))
            {
                continue;
            }

            optionalSlots.push_back({(int)index, interfaceField->virtualIndex + vtableOffset + INTERFACE_VTABLE_HEADER_SLOTS});
        }

        return optionalSlots;
    }

    // The `.instanceOf` of an object literal cast to an interface: it is an instance of no class.
    // One per module, private, with the same signature as a class's `.instanceOf` reached through
    // a vtable (`this`, the asked class's rtti) - see INTERFACE_VTABLE_HEADER_SLOTS.
    MethodInfo MLIRGenImpl::mlirGenNoInstanceOfFunction(mlir::Location location)
    {
        MethodInfo methodInfo;
        methodInfo.name = INSTANCEOF_NAME;
        methodInfo.funcName = INSTANCEOF_NONE_NAME;
        methodInfo.funcType = getFunctionType({getOpaqueType(), getStringType()}, {getBooleanType()}, false);
        methodInfo.isStatic = false;
        methodInfo.isVirtual = true;
        methodInfo.isAbstract = false;
        methodInfo.virtualIndex = INTERFACE_VTABLE_INSTANCEOF_SLOT;
        methodInfo.orderWeight = 0;
        methodInfo.accessLevel = mlir_ts::AccessLevel::Public;

        if (lookupModuleSymbol(INSTANCEOF_NONE_NAME))
        {
            return methodInfo;
        }

        mlir::OpBuilder::InsertionGuard guard(builder);

        // compiler glue with no source to step through: no location, so no debug scope to get
        // wrong (the caller's location is inside whatever function the cast is in)
        auto noLocation = mlir::UnknownLoc::get(builder.getContext());
        auto funcOp = mlir_ts::FuncOp::create(noLocation, INSTANCEOF_NONE_NAME, methodInfo.funcType);
        funcOp.setPrivate();
        funcOp->setAttr("internal_linkage", builder.getUnitAttr());

        auto &entryBlock = *funcOp.addEntryBlock();
        builder.setInsertionPointToStart(&entryBlock);
        auto entryOp = builder.create<mlir_ts::EntryOp>(noLocation, mlir_ts::RefType::get(getBooleanType()));
        auto falseValue = builder.create<mlir_ts::ConstantOp>(noLocation, getBooleanType(), builder.getBoolAttr(false));
        builder.create<mlir_ts::ReturnValOp>(noLocation, falseValue, entryOp.getReference());
        builder.create<mlir_ts::ExitOp>(noLocation, entryOp.getReference());

        pushFunction(funcOp);
        return methodInfo;
    }

    // The header slot of an interface vtable holding the runtime type tag (INTERFACE_VTABLE_TYPE_SLOT),
    // as the vtable's tuple names it: an opaque pointer, not a field's offset.
    VirtualMethodOrFieldInfo MLIRGenImpl::interfaceVTableTypeSlot()
    {
        return VirtualMethodOrFieldInfo(mlir_ts::FieldInfo{
            MLIRHelper::TupleFieldName(INTERFACE_VTABLE_TYPE_NAME, builder.getContext()), getOpaqueType(), false,
            mlir_ts::AccessLevel::Public});
    }

    bool MLIRGenImpl::isInterfaceVTableTypeSlot(const VirtualMethodOrFieldInfo &methodOrField)
    {
        auto name = methodOrField.isField ? dyn_cast_or_null<mlir::StringAttr>(methodOrField.fieldInfo.id) : mlir::StringAttr();
        return name && name.getValue() == INTERFACE_VTABLE_TYPE_NAME;
    }

    // What the type tag slot of an interface vtable made for `implementerType` holds: the type's
    // descriptor, through which an interface value over it is released and retained. Null when the
    // type owns no heap memory - nothing to release - or has no `typeof` name to key a descriptor on,
    // and in an interface's null vtable (no `implementerType`).
    mlir::Value MLIRGenImpl::mlirGenInterfaceVTableTypeTag(mlir::Location location, mlir::Type implementerType,
                                                           InterfaceInfo::TypePtr interfaceInfo)
    {
        if (implementerType && mth.ownsHeapMemory(location, implementerType))
        {
            TypeOfOpHelper toh(builder);
            if (auto tag = toh.typeDescriptorValue(location, implementerType))
            {
                interfaceImplementers.insert(implementerType);
                if (interfaceInfo)
                {
                    heldObjectTypes.push_back({interfaceInfo, implementerType});
                }

                return builder.create<mlir_ts::CastOp>(location, getOpaqueType(), tag);
            }
        }

        return builder.create<mlir_ts::CastOp>(location, getOpaqueType(), builder.create<mlir_ts::NullOp>(location, getNullType()));
    }

    // `<stubName>(this, ...) { throw new Error("method is abstract"); }`, typed as the interface's
    // method (`this` opaque): what a null interface's vtable holds for each method
    // (mlirGenNullInterfaceVTable), and what a read of a missing @value value calls
    // (mlirGenPresentValue), with its own message. Without the default library there is no `Error`,
    // and the message itself is thrown.
    mlir::LogicalResult MLIRGenImpl::mlirGenThrowingMethodStub(mlir::Location location, StringRef name, StringRef stubName,
                                                               mlir_ts::FunctionType funcType, const GenContext &genContext,
                                                               StringRef message)
    {
        if (auto existing = lookupModuleSymbol<mlir_ts::FuncOp>(stubName))
        {
            // one a discovery run left without its body (GenContext::clean) is made again
            if (!existing.isDeclaration())
            {
                return mlir::success();
            }

            forgetModuleSymbol(existing);
            existing->erase();
        }

        mlir::OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(theModule.getBody());

        // a function of its own, made wherever the first null interface is: the throw's walk outwards
        // (mlirGenReleaseOwnedOnUnwind) must not reach the scopes of the function that asked for it
        GenContext funcGenContext(genContext);
        funcGenContext.clearScopeVars();
        funcGenContext.disableSpreadParams = true;
        funcGenContext.parentBlockContext = nullptr;
        funcGenContext.finallyGuardScope = nullptr;
        funcGenContext.finallyEscapingJumps = nullptr;
        funcGenContext.isLoop = false;
        funcGenContext.isLoopBodyScope = false;
        funcGenContext.isSwitchScope = false;
        funcGenContext.loopLabel.clear();
        funcGenContext.loopBodyLabel.clear();
        funcGenContext.labelledScopeLabel.clear();

        auto result = mlirGenFunctionBody(
            location, name, stubName, funcType,
            [&](mlir::Location location, const GenContext &genContext) -> mlir::LogicalResult {
                NodeFactory nf(NodeFactoryFlags::None);
                Expression thrown = nf.createStringLiteral(stows(message.str()));
                if (getClassInfoByFullName("Error"))
                {
                    NodeArray<Expression> argumentsArray;
                    argumentsArray.push_back(thrown);
                    thrown = nf.createNewExpression(nf.createIdentifier(S("Error")), undefined, argumentsArray);
                }

                return mlirGen(nf.createThrowStatement(thrown), genContext);
            },
            funcGenContext, 1/*to skip This*/);

        // it returns nothing at all: what the ownership passes conclude about the functions that do
        // (OwnedReturnConsumptionPass) does not wait on it
        if (auto stubOp = lookupModuleSymbol<mlir_ts::FuncOp>(stubName))
        {
            stubOp->setAttr(NULL_INTERFACE_VTABLE_ATTR_NAME, builder.getUnitAttr());
            // each module makes its own (`BindingSet..missing` of an imported @value class, `.function_value.missing`),
            // so it is the module's alone: two modules defining it failed to link with LNK2005 (TSLANG 243)
            stubOp->setAttr("internal_linkage", builder.getUnitAttr());
        }

        return result;
    }

    // The vtable a null interface is seen through: `I | null` holding null, a null class object seen
    // through `I` (castToInterfaceSpecialCases). Its `this` is null, and `this` is what an interface
    // is tested for null by. Each method is a stub that throws, as a call of an abstract method would;
    // a field's slot is offset 0, so a read of one reads through the null `this`, as a null class
    // object's field does; an optional member is absent (-1), as one a class does not implement.
    // One per interface and module.
    ValueOrLogicalResult MLIRGenImpl::mlirGenNullInterfaceVTable(mlir::Location location, InterfaceInfo::TypePtr newInterfacePtr,
                                                                 const GenContext &genContext)
    {
        auto vtableName = nullInterfaceVTableName(newInterfacePtr);
        if (auto existValue = resolveFullNameIdentifier(location, vtableName, true, genContext))
        {
            return existValue;
        }

        MethodInfo emptyMethod;
        mlir_ts::FieldInfo emptyFieldInfo;
        // the slots' MethodInfo are handed out by reference (getVirtualTable)
        std::deque<MethodInfo> stubs;
        llvm::SmallVector<VirtualMethodOrFieldInfo, 1> virtualTable;
        auto result = newInterfacePtr->getVirtualTable(
            virtualTable,
            [&](mlir::Attribute id, mlir::Type fieldType, bool isConditional) -> std::pair<mlir_ts::FieldInfo, mlir::LogicalResult> {
                if (isConditional)
                {
                    return {emptyFieldInfo, mlir::success()};
                }

                return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
            },
            [&](std::string name, mlir_ts::FunctionType funcType, bool isConditional, int) -> std::pair<MethodInfo &, mlir::LogicalResult> {
                if (isConditional)
                {
                    return {emptyMethod, mlir::success()};
                }

                auto stubName = concat(newInterfacePtr->fullName, "null", name);
                if (mlir::failed(mlirGenThrowingMethodStub(location, name, stubName, funcType, genContext)))
                {
                    return {emptyMethod, mlir::failure()};
                }

                auto &stub = stubs.emplace_back();
                stub.name = name;
                stub.funcName = stubName.str();
                stub.funcType = funcType;
                stub.virtualIndex = -1;
                stub.accessLevel = mlir_ts::AccessLevel::Public;
                return {stub, mlir::success()};
            });
        if (mlir::failed(result))
        {
            return mlir::failure();
        }

        // the header (INTERFACE_VTABLE_HEADER_SLOTS): null has no type to release through, and is an
        // instance of nothing
        auto noInstanceOf = mlirGenNoInstanceOfFunction(location);
        if (!noInstanceOf.funcType)
        {
            return mlir::failure();
        }

        virtualTable.insert(virtualTable.begin(), VirtualMethodOrFieldInfo(noInstanceOf));
        virtualTable.insert(virtualTable.begin(), interfaceVTableTypeSlot());

        auto registeredType = registerVariable(
            location, vtableName, true, VariableType::Var,
            [&](mlir::Location location, const GenContext &genContext) {
                auto virtTuple = getVirtualTableType(virtualTable);
                auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());

                mlir::Value vtableValue = builder.create<mlir_ts::UndefOp>(location, virtTuple);
                for (auto [fieldIndex, methodOrField] : llvm::enumerate(virtualTable))
                {
                    mlir::Value slotValue;
                    if (isInterfaceVTableTypeSlot(methodOrField))
                    {
                        slotValue = mlirGenInterfaceVTableTypeTag(location, mlir::Type());
                    }
                    else if (methodOrField.isMissing)
                    {
                        // the -1 sentinel of an absent member, as in mlirGenClassVirtualTableDefinitionForInterface
                        auto negative1 = builder.create<mlir_ts::ConstantOp>(location, ptrIntType,
                                                                             builder.getIntegerAttr(ptrIntType, -1));
                        auto slotType = methodOrField.isField ? methodOrField.fieldInfo.type : methodOrField.methodInfo.funcType;
                        auto castedPtr = cast(location, mlir_ts::RefType::get(slotType), negative1, genContext);
                        if (castedPtr.failed_or_no_value())
                        {
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                        }

                        slotValue = V(castedPtr);
                    }
                    else if (methodOrField.isField)
                    {
                        // offset 0: the field is read at the null `this`
                        auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                        slotValue = builder.create<mlir_ts::CastOp>(location, mlir_ts::RefType::get(methodOrField.fieldInfo.type), nullValue);
                    }
                    else
                    {
                        slotValue = builder.create<mlir_ts::SymbolRefOp>(
                            location, methodOrField.methodInfo.funcType,
                            mlir::FlatSymbolRefAttr::get(builder.getContext(), methodOrField.methodInfo.funcName));
                    }

                    vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                        location, virtTuple, slotValue, vtableValue, MLIRHelper::getStructIndex(builder, fieldIndex));
                }

                return TypeValueInitType{virtTuple, vtableValue, TypeProvided::Yes};
            },
            genContext);
        if (!registeredType)
        {
            return mlir::failure();
        }

        if (auto globalOp = lookupModuleSymbol<mlir_ts::GlobalOp>(vtableName))
        {
            globalOp->setAttr(NULL_INTERFACE_VTABLE_ATTR_NAME, builder.getUnitAttr());
            if (newInterfacePtr->isFinal)
            {
                globalOp->setAttr(FINAL_INTERFACE_ATTR_NAME, builder.getStringAttr(newInterfacePtr->fullName));
            }
        }

        return resolveFullNameIdentifier(location, vtableName, true, genContext);
    }

    // null (`value`, or a new one) cast to `type` - the interface, or its vtable for a null class
    // object (castToInterfaceSpecialCases) - naming the interface's null vtable, which the lowering
    // puts in (CastLogicHelper::nullInterfaceVTable). The ownership passes see a cast of null, which
    // holds nothing, as they always have.
    ValueOrLogicalResult MLIRGenImpl::mlirGenNullInterfaceVTableCast(mlir::Location location, mlir::Type type,
                                                                     InterfaceInfo::TypePtr newInterfacePtr,
                                                                     const GenContext &genContext, mlir::Value value)
    {
        if (!value)
        {
            value = builder.create<mlir_ts::NullOp>(location, getNullType());
        }

        // a discovery run's IR is thrown away, and with it whatever it made: the run that keeps its IR
        // makes the vtable
        if (genContext.dummyRun || genContext.allowPartialResolve)
        {
            return V(builder.create<mlir_ts::CastOp>(location, type, value));
        }

        auto nullVTable = mlirGenNullInterfaceVTable(location, newInterfacePtr, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(nullVTable)
        if (auto addressOfOp = V(nullVTable).getDefiningOp<mlir_ts::AddressOfOp>(); addressOfOp && addressOfOp->use_empty())
        {
            addressOfOp->erase();
        }

        auto castOp = builder.create<mlir_ts::CastOp>(location, type, value);
        castOp->setAttr(NULL_INTERFACE_VTABLE_ATTR_NAME,
                        mlir::FlatSymbolRefAttr::get(builder.getContext(), nullInterfaceVTableName(newInterfacePtr)));
        return V(castOp);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenObjectVirtualTableDefinitionForInterface(mlir::Location location,
                                                                        mlir_ts::ObjectType objectType,
                                                                        InterfaceInfo::TypePtr newInterfacePtr,
                                                                        const GenContext &genContext)
    {

        MLIRCodeLogic mcl(builder, compileOptions);

        auto storeType = objectType.getStorageType();

        // TODO: should object accept only ObjectStorageType?
        if (auto objectStoreType = dyn_cast<mlir_ts::ObjectStorageType>(storeType))
        {
            storeType = mlir_ts::TupleType::get(builder.getContext(), objectStoreType.getFields());
        }

        // an object with no fields known (`<Foo> new Object()`) has none to give an interface: one with no members
        // takes it, and any other is told what it misses
        auto tupleStorageType = dyn_cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(storeType));
        if (!tupleStorageType)
        {
            tupleStorageType = mlir_ts::TupleType::get(builder.getContext(), ArrayRef<mlir_ts::FieldInfo>{});
        }

        SmallVector<VirtualMethodOrFieldInfo, 1> virtualTable;
        auto result = getInterfaceVirtualTableForObject(location, tupleStorageType, newInterfacePtr, virtualTable);
        if (mlir::failed(result))
        {
            return result;
        }

        // the header (INTERFACE_VTABLE_HEADER_SLOTS): the object's type tag, and an object literal is an
        // instance of no class
        auto noInstanceOf = mlirGenNoInstanceOfFunction(location);
        if (!noInstanceOf.funcType)
        {
            return mlir::failure();
        }

        virtualTable.insert(virtualTable.begin(), VirtualMethodOrFieldInfo(noInstanceOf));
        virtualTable.insert(virtualTable.begin(), interfaceVTableTypeSlot());

        auto fullClassInterfaceVTableFieldName = interfaceVTableNameForObject(objectType, newInterfacePtr);

        // a field holding a function the interface can't call with the object as its `this` - a closure, whose
        // `this` is its captures (MLIRTypeHelper::isObjectFieldFunctionWithoutThis) - is called through a thunk
        // reading the field, `<vtable>.<field>.thunk(this, ...) { return this.<field>(...) }`. A method's slot holds
        // the thunk; a function-typed field's slot the address of a cell holding it, tagged with
        // INTERFACE_METHOD_CELL_TAG, as for a class (mlirGenClassVirtualTableDefinitionForInterface)
        auto methodCellName = [&](mlir::Attribute id) {
            return concat(fullClassInterfaceVTableFieldName, mlir::cast<mlir::StringAttr>(id).getValue(), "method");
        };

        llvm::SmallVector<std::pair<mlir::Attribute, StringRef>> thunksForFields;
        for (auto &methodOrField : virtualTable)
        {
            if (!methodOrField.isField || methodOrField.isMissing)
            {
                continue;
            }

            auto id = methodOrField.fieldInfo.id;
            auto funcType = dyn_cast<mlir_ts::FunctionType>(methodOrField.fieldInfo.type);
            auto fieldName = dyn_cast<mlir::StringAttr>(id);
            auto storageIndex = tupleStorageType.getIndex(id);
            if (!funcType || !fieldName || storageIndex < 0)
            {
                continue;
            }

            // (`f?: () => void` with a place of its own: a function and its flag)
            auto heldType = tupleStorageType.getFieldInfo(storageIndex).type;
            auto storedAsOptional = isa<mlir_ts::OptionalType>(heldType);
            auto storageFieldType = mth.stripOptionalType(heldType);
            // a method of another arity (isArityAdaptableObjectMethod) is given as many arguments as it takes
            auto arityAdapted = mth.isArityAdaptableObjectMethod(location, storageFieldType, funcType);
            if (storageFieldType == funcType || !mth.isObjectFieldFunctionWithoutThis(storageFieldType) && !arityAdapted)
            {
                continue;
            }

            // a field reached twice through a diamond `extends` has two slots and one thunk
            if (llvm::any_of(thunksForFields, [&](auto &thunkForField) { return thunkForField.first == id; }))
            {
                continue;
            }

            auto thunkName = concat(fullClassInterfaceVTableFieldName, fieldName.getValue(), "thunk");
            auto maxArguments = arityAdapted && !mlir::cast<mlir_ts::FunctionType>(storageFieldType).isVarArg() ? mlir::cast<mlir_ts::FunctionType>(storageFieldType).getNumInputs() - 1 : ~0u;
            if (mlir::failed(generateSynthMethodToCallField(location, objectType, fieldName.getValue(), thunkName,
                                                             funcType, genContext, maxArguments,
                                                             arityAdapted ? mlir::cast<mlir_ts::FunctionType>(storageFieldType)
                                                                          : mlir_ts::FunctionType())))
            {
                return mlir::failure();
            }

            thunksForFields.push_back({id, thunkName});

            if (newInterfacePtr->findMethod(fieldName.getValue()))
            {
                continue;
            }

            auto cellType = registerVariable(
                location, methodCellName(id), true, VariableType::Var,
                [&](mlir::Location location, const GenContext &genContext) {
                    auto thunkValue = builder.create<mlir_ts::SymbolRefOp>(
                        location, funcType, mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));

                    // the cell is {method, flag offset, field offset}, as a class's: the field holds a function,
                    // so the flag offset is -1, always present. The field offset is where a write through the interface stores
                    // (#2954), or -1: a field of another type is not written through
                    auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());
                    auto negative1 =
                        builder.create<mlir_ts::ConstantOp>(location, ptrIntType, builder.getIntegerAttr(ptrIntType, -1));
                    mlir::SmallVector<mlir_ts::FieldInfo> cellFields{
                        {MLIRHelper::TupleFieldName("method", builder.getContext()), funcType, false,
                         mlir_ts::AccessLevel::Public},
                        {MLIRHelper::TupleFieldName("flagOffset", builder.getContext()), ptrIntType, false,
                         mlir_ts::AccessLevel::Public},
                        {MLIRHelper::TupleFieldName("fieldOffset", builder.getContext()), ptrIntType, false,
                         mlir_ts::AccessLevel::Public}};
                    mlir::Value fieldOffset = negative1;
                    mlir::Value flagOffset = negative1;
                    if (storedAsOptional || mth.isInterfaceFieldFunctionPlace(storageFieldType, funcType))
                    {
                        // &(null)->field
                        auto nullObj = builder.create<mlir_ts::NullOp>(location, getNullType());
                        auto objectNull = cast(location, objectType, nullObj, genContext, true);
                        auto fieldValue = objectNull ? mlirGenPropertyAccessExpression(location, objectNull, id, genContext)
                                                     : ValueOrLogicalResult(mlir::failure());
                        auto fieldRef = fieldValue ? mcl.GetReferenceFromValue(location, slotOfFieldRead(V(fieldValue))) : mlir::Value();
                        if (!fieldRef)
                        {
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                        }

                        fieldOffset = builder.create<mlir_ts::CastOp>(location, ptrIntType, fieldRef);
                        if (storedAsOptional)
                        {
                            auto valueSize = builder.create<mlir_ts::SizeOfOp>(location, mth.getIndexType(), storageFieldType);
                            flagOffset = builder.create<mlir_ts::ArithmeticBinaryOp>(
                                location, ptrIntType, builder.getI32IntegerAttr((int)SyntaxKind::PlusToken), fieldOffset,
                                builder.create<mlir_ts::CastOp>(location, ptrIntType, valueSize));
                            if (!mth.isInterfaceFieldFunctionPlace(storageFieldType, funcType))
                            {
                                fieldOffset = negative1;
                            }
                        }
                    }

                    auto cellTupleType = getTupleType(cellFields);
                    mlir::Value cellValue = builder.create<mlir_ts::UndefOp>(location, cellTupleType);
                    cellValue = builder.create<mlir_ts::InsertPropertyOp>(location, cellTupleType, thunkValue, cellValue,
                                                                          MLIRHelper::getStructIndex(builder, 0));
                    cellValue = builder.create<mlir_ts::InsertPropertyOp>(location, cellTupleType, flagOffset,
                                                                          cellValue, MLIRHelper::getStructIndex(builder, 1));
                    cellValue = builder.create<mlir_ts::InsertPropertyOp>(location, cellTupleType, fieldOffset,
                                                                          cellValue, MLIRHelper::getStructIndex(builder, 2));
                    return TypeValueInitType{cellTupleType, cellValue, TypeProvided::Yes};
                },
                genContext);
            if (!cellType)
            {
                return mlir::failure();
            }
        }

        // a field the object fills with accessors (#1884): the slot is the address of a cell {getter, setter} plus
        // INTERFACE_ACCESSOR_CELL_TAG, as a class's (mlirGenClassVirtualTableDefinitionForInterface), so a load or a store
        // through it calls them with the object as `this`
        auto accessorCellName = [&](mlir::Attribute id) {
            return concat(fullClassInterfaceVTableFieldName, mlir::cast<mlir::StringAttr>(id).getValue(), "accessor");
        };

        llvm::SmallVector<mlir::Attribute> accessorFields;
        llvm::SmallVector<mlir::Attribute> optionalAccessorFields;
        for (auto &methodOrField : virtualTable)
        {
            if (!methodOrField.isField || methodOrField.isMissing || isInterfaceVTableTypeSlot(methodOrField))
            {
                continue;
            }

            auto id = methodOrField.fieldInfo.id;
            auto accessors = mth.objectAccessorsForField(tupleStorageType, id);
            if ((accessors.first < 0 && accessors.second < 0) || llvm::is_contained(accessorFields, id))
            {
                continue;
            }

            // the accessors' functions, known by name: one of an object made in another module is not
            auto symbolOf = [&](int index) -> std::string {
                if (index < 0)
                {
                    return std::string();
                }

                auto fieldInfo = tupleStorageType.getFieldInfo(index);
                return lookupObjectLiteralMethodSymbol(fieldInfo.type, fieldInfo.id);
            };

            auto getterName = symbolOf(accessors.first);
            auto setterName = symbolOf(accessors.second);
            if ((accessors.first >= 0 && getterName.empty()) || (accessors.second >= 0 && setterName.empty()))
            {
                emitError(location) << TSLANG_CODE(20878) << "the object's accessors of '" << id
                                    << "' are not known here: a field of interface '" << newInterfacePtr->fullName
                                    << "' can be filled by the accessors of an object literal of this module only";
                return mlir::failure();
            }

            // (of another type than the slot's - an optional field's gives and takes an optional<T> - ones made for it that call
            // the object's, #3025)
            auto fieldName = mlir::cast<mlir::StringAttr>(id).getValue();
            auto *interfaceField = newInterfacePtr->findField(id);
            auto isOptionalField = interfaceField && interfaceField->isConditional;
            auto slotFieldType = methodOrField.fieldInfo.type;
            auto slotType = isOptionalField && !isa<mlir_ts::OptionalType>(slotFieldType) ? getOptionalType(slotFieldType) : slotFieldType;
            mlir_ts::FunctionType madeGetterType;
            mlir_ts::FunctionType madeSetterType;
            auto makeAccessor = [&](int index, bool setter, std::string &symbolName, mlir_ts::FunctionType &madeType) {
                auto funcType = index >= 0 ? mlir::cast<mlir_ts::FunctionType>(tupleStorageType.getFieldInfo(index).type) : mlir_ts::FunctionType();
                auto accessorType = !funcType ? mlir::Type() : setter ? funcType.getInputs().back() : funcType.getResult(0);
                if (!accessorType || mth.stripLiteralType(accessorType) == mth.stripLiteralType(slotType))
                {
                    return true;
                }

                auto madeName = concat(fullClassInterfaceVTableFieldName, fieldName, setter ? "set" : "get");
                madeType = generateSynthFieldAccessor(location, objectType, fieldName, madeName, slotType, setter, genContext);
                symbolName = madeName.str();
                return !!madeType;
            };
            if (!makeAccessor(accessors.first, false, getterName, madeGetterType)
                || !makeAccessor(accessors.second, true, setterName, madeSetterType))
            {
                return mlir::failure();
            }

            accessorFields.push_back(id);
            if (isOptionalField)
            {
                optionalAccessorFields.push_back(id);
            }

            auto cellType = registerVariable(
                location, accessorCellName(id), true, VariableType::Var,
                [&](mlir::Location location, const GenContext &genContext) {
                    auto accessorValue = [&](int index, StringRef name, mlir_ts::FunctionType madeType) -> mlir::Value {
                        if (index < 0)
                        {
                            auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                            return cast(location, getOpaqueType(), nullValue, genContext, true);
                        }

                        auto funcType = madeType ? madeType : mlir::cast<mlir_ts::FunctionType>(tupleStorageType.getFieldInfo(index).type);
                        auto symbolValue = builder.create<mlir_ts::SymbolRefOp>(
                            location, funcType, mlir::FlatSymbolRefAttr::get(builder.getContext(), name));
                        return functionAddressForItself(location, symbolValue);
                    };

                    auto getterValue = accessorValue(accessors.first, getterName, madeGetterType);
                    auto setterValue = accessorValue(accessors.second, setterName, madeSetterType);
                    if (!getterValue || !setterValue)
                    {
                        return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                    }

                    mlir::SmallVector<mlir_ts::FieldInfo> cellFields{
                        {MLIRHelper::TupleFieldName("get", builder.getContext()), getOpaqueType(), false,
                         mlir_ts::AccessLevel::Public},
                        {MLIRHelper::TupleFieldName("set", builder.getContext()), getOpaqueType(), false,
                         mlir_ts::AccessLevel::Public}};
                    auto cellTupleType = getTupleType(cellFields);
                    mlir::Value cellValue = builder.create<mlir_ts::UndefOp>(location, cellTupleType);
                    cellValue = builder.create<mlir_ts::InsertPropertyOp>(location, cellTupleType, getterValue, cellValue,
                                                                          MLIRHelper::getStructIndex(builder, 0));
                    cellValue = builder.create<mlir_ts::InsertPropertyOp>(location, cellTupleType, setterValue, cellValue,
                                                                          MLIRHelper::getStructIndex(builder, 1));
                    return TypeValueInitType{cellTupleType, cellValue, TypeProvided::Yes};
                },
                genContext);
            if (!cellType)
            {
                return mlir::failure();
            }
        }

        auto thunkFor = [&](mlir::Attribute id) -> StringRef {
            auto found = llvm::find_if(thunksForFields, [&](auto &thunkForField) { return thunkForField.first == id; });
            return found != thunksForFields.end() ? found->second : StringRef();
        };

        SmallVector<int> optionalSlotIndexes;
        for (auto [storageIndex, slotIndex] : getOptionalFieldSlots(tupleStorageType, newInterfacePtr))
        {
            optionalSlotIndexes.push_back(slotIndex);
        }

        // register global
        registerVariable(
            location, fullClassInterfaceVTableFieldName, true, VariableType::Var,
            [&](mlir::Location location, const GenContext &genContext) {
                // build vtable from names of methods

                auto virtTuple = getVirtualTableType(virtualTable);

                mlir::Value vtableValue = builder.create<mlir_ts::UndefOp>(location, virtTuple);
                auto fieldIndex = 0;
                for (auto methodOrField : virtualTable)
                {
                    if (isInterfaceVTableTypeSlot(methodOrField))
                    {
                        auto typeTag = mlirGenInterfaceVTableTypeTag(location, objectType, newInterfacePtr);
                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, typeTag, vtableValue, MLIRHelper::getStructIndex(builder, fieldIndex));
                    }
                    else if (methodOrField.isField)
                    {
                        // an object-literal method is resolved via the FIELD path too
                        // (methodsAsFields=true, getInterfaceVirtualTableForObject) since it's
                        // literally stored as a func-typed field on the object - but if it's
                        // capture-free-or-not-relevant (its funcName is compile-time constant
                        // regardless of captures, see addObjectFuncFieldInfo), we already know
                        // exactly which function it is and don't need to derive an object-relative
                        // offset for it at all: emit the function symbol directly, same as the
                        // class vtable path (mlirGenClassVirtualTableDefinitionForInterface) does
                        // for its own (isField=false) methods. This makes the slot a genuine
                        // compile-time constant, skipping mlirGenCreateInterfaceVTableForObject's
                        // per-cast heap-clone-and-patch entirely for such methods (see there).
                        // See docs/interface-vtable-simplification-design.md §3.
                        //
                        // Gate on the INTERFACE's own categorization, not merely "is this
                        // vtable entry func-typed": `methodsAsFields=true` makes every entry
                        // here isField=true regardless of whether the interface declared it as
                        // a MethodSignature (`inc(): void`) or a PropertySignature with a
                        // function type (`toString: () => string`) - only the former is read
                        // through InterfaceMethodAccess (BoundFunctionType access, raw funcptr
                        // slot semantics) at the access site; the latter goes through
                        // InterfaceFieldAccess, which computes thisVal + slotValue expecting an
                        // OFFSET. Substituting a raw function pointer into a
                        // PropertySignature-with-function-type's slot corrupts that
                        // computation (crashes on the resulting garbage address).
                        std::string methodFuncName;
                        auto thunkName = methodOrField.isMissing ? StringRef() : thunkFor(methodOrField.fieldInfo.id);
                        auto isMethod = false;
                        if (!methodOrField.isMissing)
                        {
                            auto fieldNameAttr = dyn_cast<mlir::StringAttr>(methodOrField.fieldInfo.id);
                            isMethod = fieldNameAttr && newInterfacePtr->findMethod(fieldNameAttr.getValue());
                            if (isMethod)
                            {
                                methodFuncName = !thunkName.empty()
                                    ? thunkName.str()
                                    : lookupObjectLiteralMethodSymbol(methodOrField.fieldInfo.type, methodOrField.fieldInfo.id);
                            }
                        }

                        if (!methodOrField.isMissing && llvm::is_contained(accessorFields, methodOrField.fieldInfo.id))
                        {
                            auto cellRef = resolveFullNameIdentifier(location, accessorCellName(methodOrField.fieldInfo.id), true, genContext);
                            if (!cellRef)
                            {
                                return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::Yes};
                            }

                            auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());
                            auto cellAddress = builder.create<mlir_ts::CastOp>(location, ptrIntType, cellRef);
                            auto tagValue = builder.create<mlir_ts::ConstantOp>(
                                location, ptrIntType,
                                builder.getIntegerAttr(ptrIntType, llvm::APInt(compileOptions.sizeBits(),
                                    llvm::is_contained(optionalAccessorFields, methodOrField.fieldInfo.id)
                                        ? INTERFACE_OPTIONAL_ACCESSOR_CELL_TAG(compileOptions.sizeBits(), compileOptions.isWasm)
                                        : INTERFACE_ACCESSOR_CELL_TAG(compileOptions.sizeBits(), compileOptions.isWasm))));
                            auto taggedValue = builder.create<mlir_ts::ArithmeticBinaryOp>(
                                location, ptrIntType, builder.getI32IntegerAttr((int)SyntaxKind::PlusToken), cellAddress, tagValue);
                            auto slotValue = builder.create<mlir_ts::CastOp>(
                                location, mlir_ts::RefType::get(methodOrField.fieldInfo.type), taggedValue);

                            vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                                location, virtTuple, slotValue, vtableValue,
                                MLIRHelper::getStructIndex(builder, fieldIndex));
                        }
                        else if (!thunkName.empty() && !isMethod)
                        {
                            // the slot is the address of the thunk's cell plus INTERFACE_METHOD_CELL_TAG, so an access
                            // reads the cell instead of `this` + offset (InterfaceSymbolRefOpLowering)
                            auto cellRef = resolveFullNameIdentifier(location, methodCellName(methodOrField.fieldInfo.id), true, genContext);
                            if (!cellRef)
                            {
                                return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::Yes};
                            }

                            auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());
                            auto cellAddress = builder.create<mlir_ts::CastOp>(location, ptrIntType, cellRef);
                            auto tagValue = builder.create<mlir_ts::ConstantOp>(
                                location, ptrIntType, builder.getIntegerAttr(ptrIntType, INTERFACE_METHOD_CELL_TAG));
                            auto taggedValue = builder.create<mlir_ts::ArithmeticBinaryOp>(
                                location, ptrIntType, builder.getI32IntegerAttr((int)SyntaxKind::PlusToken), cellAddress,
                                tagValue);
                            auto slotValue = builder.create<mlir_ts::CastOp>(
                                location, mlir_ts::RefType::get(methodOrField.fieldInfo.type), taggedValue);

                            vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                                location, virtTuple, slotValue, vtableValue,
                                MLIRHelper::getStructIndex(builder, fieldIndex));
                        }
                        else if (!methodFuncName.empty())
                        {
                            auto methodConstName = builder.create<mlir_ts::SymbolRefOp>(
                                location, mlir::cast<mlir_ts::FunctionType>(methodOrField.fieldInfo.type),
                                mlir::FlatSymbolRefAttr::get(builder.getContext(), methodFuncName));
                            auto methodConstNameRef = cast(location, mlir_ts::RefType::get(methodOrField.fieldInfo.type),
                                                           methodConstName, genContext);

                            vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                                location, virtTuple, methodConstNameRef, vtableValue,
                                MLIRHelper::getStructIndex(builder, fieldIndex));
                        }
                        else if (!methodOrField.isMissing)
                        {
                            auto nullObj = builder.create<mlir_ts::NullOp>(location, getNullType());

                            // TODO: test cast result
                            auto objectNull = cast(location, objectType, nullObj, genContext, true);
                            if (!objectNull)
                            {
                                return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::Yes};
                            }

                            auto fieldValue = mlirGenPropertyAccessExpression(location, objectNull,
                                                                              methodOrField.fieldInfo.id, genContext);
                            assert(fieldValue);
                            if (!fieldValue)
                            {
                                return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::Yes};
                            }

                            auto fieldRef = mcl.GetReferenceFromValue(location, fieldValue);

                            LLVM_DEBUG(llvm::dbgs() << "\n!!\n\t vtable field: " << methodOrField.fieldInfo.id
                                                    << "\n\t type: " << methodOrField.fieldInfo.type
                                                    << "\n\t provided data: " << fieldRef << "\n\n";);

                            if (isa<mlir_ts::BoundRefType>(fieldRef.getType()))
                            {
                                fieldRef = cast(location, mlir_ts::RefType::get(methodOrField.fieldInfo.type), fieldRef,
                                                genContext);
                            }
                            else
                            {
                                assert(mlir::cast<mlir_ts::RefType>(fieldRef.getType()).getElementType() ==
                                       methodOrField.fieldInfo.type);
                            }

                            if (llvm::is_contained(optionalSlotIndexes, fieldIndex))
                            {
                                auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());
                                auto offsetValue = builder.create<mlir_ts::CastOp>(location, ptrIntType, fieldRef);
                                auto tagValue = builder.create<mlir_ts::ConstantOp>(
                                    location, ptrIntType,
                                    builder.getIntegerAttr(ptrIntType, INTERFACE_OPTIONAL_STORAGE_TAG(compileOptions.sizeBits())));
                                auto taggedValue = builder.create<mlir_ts::ArithmeticBinaryOp>(
                                    location, ptrIntType, builder.getI32IntegerAttr((int)SyntaxKind::PlusToken), offsetValue,
                                    tagValue);
                                fieldRef = builder.create<mlir_ts::CastOp>(location, fieldRef.getType(), taggedValue);
                            }

                            // insert &(null)->field
                            vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                                location, virtTuple, fieldRef, vtableValue,
                                MLIRHelper::getStructIndex(builder, fieldIndex));
                        }
                        else
                        {
                            // null value, as missing field/method
                            // auto nullObj = builder.create<mlir_ts::NullOp>(location, getNullType());
                            // target-width: a -1 pointer sentinel, cast straight to the field's ref type
                            // below. InterfaceSymbolRefOpLowering (LowerToLLVM.cpp) compares against a -1
                            // built at compileOptions.sizeBits(), so this must be the same width.
                            auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());
                            auto negative1 = builder.create<mlir_ts::ConstantOp>(location, ptrIntType,
                                                                                 builder.getIntegerAttr(ptrIntType, -1));
                            auto castedPtr = cast(location, mlir_ts::RefType::get(methodOrField.fieldInfo.type),
                                                   negative1, genContext);
                            vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                                location, virtTuple, castedPtr, vtableValue,
                                MLIRHelper::getStructIndex(builder, fieldIndex));
                        }
                    }
                    else if (methodOrField.isMissing)
                    {
                        // an optional (`?`) interface METHOD the object literal doesn't
                        // provide - same "null value, as missing field/method" placeholder
                        // as the isField branch above (getStructIndex + -1 sentinel), just
                        // cast to the method's function-pointer-ref type instead of a field
                        // type. Reachable via extends (see 00interface_optional_method_extends.ts):
                        // a required method is always compile-time-resolvable through
                        // lookupObjectLiteralMethodSymbol/findMethod above and never reaches
                        // isMissing here; only a genuinely-absent optional method does.
                        // target-width: a -1 pointer sentinel, cast straight to the method's
                        // func-pointer ref type below - same convention and same width as the field
                        // case above and as InterfaceSymbolRefOpLowering's compileOptions.sizeBits() -1.
                        auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());
                        auto negative1 = builder.create<mlir_ts::ConstantOp>(location, ptrIntType,
                                                                             builder.getIntegerAttr(ptrIntType, -1));
                        auto castedPtr = cast(location, mlir_ts::RefType::get(methodOrField.methodInfo.funcType),
                                              negative1, genContext);
                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, castedPtr, vtableValue,
                            MLIRHelper::getStructIndex(builder, fieldIndex));
                    }
                    else if (!methodOrField.methodInfo.funcName.empty())
                    {
                        // the `.instanceOf` header slot this function puts in. Every other entry is
                        // a field: getInterfaceVirtualTableForObject hardcodes methodsAsFields.
                        auto methodValueRef = builder.create<mlir_ts::SymbolRefOp>(
                            location, methodOrField.methodInfo.funcType,
                            mlir::FlatSymbolRefAttr::get(builder.getContext(), methodOrField.methodInfo.funcName));
                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, methodValueRef, vtableValue,
                            MLIRHelper::getStructIndex(builder, fieldIndex));
                    }
                    else
                    {
                        // unreachable: see above. Fail gracefully rather than crash in case that
                        // invariant is ever violated by a future caller.
                        emitError(location) << TSLANG_CODE(20661) << "interface method could not be resolved for this object";
                        return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::Yes};
                    }

                    fieldIndex++;
                }

                return TypeValueInitType{virtTuple, vtableValue, TypeProvided::Yes};
            },
            genContext);

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::registerGenericInterface(InterfaceDeclaration interfaceDeclarationAST,
                                                 const GenContext &genContext)
    {
        auto name = MLIRHelper::getName(interfaceDeclarationAST->name);
        if (!name.empty())
        {
            auto namePtr = StringRef(name).copy(stringAllocator);
            auto fullNamePtr = getFullNamespaceName(namePtr);
            if (fullNameGenericInterfacesMap.count(fullNamePtr))
            {
                // already registered - but the registration itself typically happens during
                // Stages::Discovering (before addGenericInterfaceDeclarationToExport's
                // isAddedToExport gate, which only actually emits once stage ==
                // Stages::SourceGeneration, will do anything) - retry the export step alone
                // using the existing GenericInterfaceInfo rather than skipping it entirely.
                // Mirrors registerGenericClass's identical gotcha-3 fix.
                if (getExportModifier(interfaceDeclarationAST))
                {
                    addGenericInterfaceDeclarationToExport(fullNameGenericInterfacesMap.lookup(fullNamePtr));
                }

                return mlir::success();
            }

            llvm::SmallVector<TypeParameterDOM::TypePtr> typeParameters;
            if (mlir::failed(
                    processTypeParameters(interfaceDeclarationAST->typeParameters, typeParameters, genContext)))
            {
                return mlir::failure();
            }

            GenericInterfaceInfo::TypePtr newGenericInterfacePtr = std::make_shared<GenericInterfaceInfo>();
            newGenericInterfacePtr->name = namePtr;
            newGenericInterfacePtr->fullName = fullNamePtr;
            newGenericInterfacePtr->elementNamespace = currentNamespace;
            newGenericInterfacePtr->typeParams = typeParameters;
            newGenericInterfacePtr->interfaceDeclaration = interfaceDeclarationAST;
            newGenericInterfacePtr->sourceFile = sourceFile;
            newGenericInterfacePtr->fileName = mainSourceFileName;

            mlirGenInterfaceType(newGenericInterfacePtr, genContext);

            getGenericInterfacesMap().insert({namePtr, newGenericInterfacePtr});
            fullNameGenericInterfacesMap.insert(fullNamePtr, newGenericInterfacePtr);

            // support dynamic loading: a generic interface is never instantiated in this
            // module if nothing here uses it concretely, so mlirGen(InterfaceDeclaration)'s
            // own addInterfaceDeclarationToExport call never runs for the bare template (it
            // only fires for a SPECIALIZED instantiation) - the bare template needs to be
            // exported here instead, the one place every generic interface declaration
            // passes through regardless of whether it is ever instantiated locally. Mirrors
            // registerGenericClass.
            if (getExportModifier(interfaceDeclarationAST))
            {
                addGenericInterfaceDeclarationToExport(newGenericInterfacePtr);
            }

            return mlir::success();
        }

        return mlir::failure();
    }

    InterfaceInfo::TypePtr MLIRGenImpl::mlirGenInterfaceInfo(InterfaceDeclaration interfaceDeclarationAST, bool &declareInterface,
                                                const GenContext &genContext)
    {
        auto name = getNameWithArguments(interfaceDeclarationAST, genContext);
        auto newInterfacePtr = mlirGenInterfaceInfo(name, declareInterface, genContext);
        // an instantiation's arguments are its own type parameters': one made inside a generic function's call kept that
        // function's too, a still generic `U` making `Iterable<number>` "generic" for good - `for (const x of it)` of
        // `mapAll<T, U>(it: Iterable<T>, f: (x: T) => U)` given a generator was "'.b' is referencing generic type" (#2052)
        if (newInterfacePtr && declareInterface && interfaceDeclarationAST->typeParameters.size() > 0)
        {
            llvm::StringSet<> own;
            for (auto typeParameter : interfaceDeclarationAST->typeParameters)
            {
                own.insert(MLIRHelper::getName(typeParameter->name));
            }

            llvm::SmallVector<StringRef> others;
            for (auto &typeParamWithArg : newInterfacePtr->typeParamsWithArgs)
            {
                if (!own.contains(typeParamWithArg.getKey()) && mth.isGenericType(std::get<1>(typeParamWithArg.getValue())))
                {
                    others.push_back(typeParamWithArg.getKey());
                }
            }

            for (auto other : others)
            {
                newInterfacePtr->typeParamsWithArgs.erase(other);
            }
        }

        if (newInterfacePtr)
        {
            // `declare interface` too: the declaration is what an importer reads
            iterateDecorators(interfaceDeclarationAST, genContext, [&](StringRef decoratorName, SmallVector<StringRef> args) {
                if (decoratorName == VALUE_DECORATOR)
                {
                    newInterfacePtr->isValue = true;
                }

                if (decoratorName == FINAL_DECORATOR)
                {
                    newInterfacePtr->isFinal = true;
                }
            });
        }

        return newInterfacePtr;
    }

    InterfaceInfo::TypePtr MLIRGenImpl::mlirGenInterfaceInfo(const std::string &name, bool &declareInterface,
                                                const GenContext &genContext)
    {
        declareInterface = false;

        auto namePtr = StringRef(name).copy(stringAllocator);
        auto fullNamePtr = getFullNamespaceName(namePtr);

        InterfaceInfo::TypePtr newInterfacePtr;
        if (fullNameInterfacesMap.count(fullNamePtr))
        {
            newInterfacePtr = fullNameInterfacesMap.lookup(fullNamePtr);
            getInterfacesMap().insert({namePtr, newInterfacePtr});
            declareInterface = !newInterfacePtr->interfaceType;
        }
        else
        {
            // register class
            newInterfacePtr = std::make_shared<InterfaceInfo>();
            newInterfacePtr->name = namePtr;
            newInterfacePtr->fullName = fullNamePtr;
            newInterfacePtr->elementNamespace = currentNamespace;

            getInterfacesMap().insert({namePtr, newInterfacePtr});
            fullNameInterfacesMap.insert(fullNamePtr, newInterfacePtr);
            declareInterface = true;
        }

        if (declareInterface && mlir::succeeded(mlirGenInterfaceType(newInterfacePtr, genContext)))
        {
            newInterfacePtr->typeParamsWithArgs = genContext.typeParamsWithArgs;
        }

        return newInterfacePtr;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenInterfaceHeritageClauseExtends(InterfaceDeclaration interfaceDeclarationAST,
                                                              InterfaceInfo::TypePtr newInterfacePtr,
                                                              HeritageClause heritageClause, int &orderWeight, bool declareClass,
                                                              const GenContext &genContext)
    {
        if (heritageClause->token != SyntaxKind::ExtendsKeyword)
        {
            return mlir::success();
        }

        for (auto &extendsType : heritageClause->types)
        {
            // `interface Server extends Object {}`, `interface Cb extends Function {}`: the built-in types, which no
            // declaration of the program names, give the interface no member of their own - every object is an
            // `Object` - and are left out ("'Object' is a type here, not a value")
            if (extendsType->expression == SyntaxKind::Identifier && !extendsType->typeArguments.size())
            {
                auto baseName = MLIRHelper::getName(extendsType->expression.as<Identifier>());
                if ((baseName == "Object" || baseName == "Function") && isEmbededType(baseName)
                    && !getInterfaceInfoByFullName(baseName))
                {
                    continue;
                }
            }

            // `interface Col<T> extends Iterable<T> { readonly size: number }`: what has `[Symbol.iterator]`, which is given
            // where an Iterable is wanted and is iterated there. (The library's Iterable is an iterator, an object with
            // `next`, and a class that is an Iterable as TypeScript has it was none of Col's, #3024)
            if (extendsType->expression == SyntaxKind::Identifier && extendsType->typeArguments.size() == 1
                && interfaceDeclarationAST->members.size() > 0
                && MLIRHelper::getName(extendsType->expression.as<Identifier>()) == "Iterable")
            {
                auto iterableInfo = getGenericInterfaceInfoByFullName("Iterable");
                if (iterableInfo && !isLocationInDefaultLib(loc(interfaceDeclarationAST))
                    && isLocationInDefaultLib(mlir::FileLineColLoc::get(builder.getContext(), iterableInfo->fileName, 1, 1)))
                {
                    auto hasIterator = [&]() {
                        for (auto &member : interfaceDeclarationAST->members)
                        {
                            if (member == SyntaxKind::MethodSignature && member.as<MethodSignature>()->name
                                && MLIRHelper::getName(member.as<MethodSignature>()->name) == SYMBOL_ITERATOR)
                            {
                                return true;
                            }
                        }

                        return false;
                    };
                    if (!hasIterator())
                    {
                        NodeFactory nf(NodeFactoryFlags::None);
                        auto placed = [&](auto node) {
                            node->pos = extendsType->pos;
                            node->_end = extendsType->_end;
                            return node;
                        };
                        auto iteratorType = placed(nf.createTypeReferenceNode(placed(nf.createIdentifier(S("Iterator"))), extendsType->typeArguments));
                        auto method = placed(nf.createMethodSignature(undefined, placed(nf.createIdentifier(S(SYMBOL_ITERATOR))), undefined,
                                                                      undefined, NodeArray<ParameterDeclaration>(), iteratorType));
                        method->parent = interfaceDeclarationAST;
                        interfaceDeclarationAST->members.push_back(method);
                    }

                    continue;
                }
            }

            // `extends Partial<P>`, `extends Record<"a" | "b", number>`: a type of the language's own, no value to be made of
            // its name (#2359)
            mlir::Value ifaceType;
            if (extendsType->expression == SyntaxKind::Identifier && extendsType->typeArguments.size())
            {
                auto baseName = MLIRHelper::getName(extendsType->expression.as<Identifier>());
                static const llvm::StringSet<> utilityTypes{"Record", "Partial", "Required", "Readonly", "Pick", "Omit"};
                if (utilityTypes.contains(baseName) && !getInterfaceInfoByFullName(baseName) && !getGenericInterfaceInfoByFullName(baseName))
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    auto typeReference = nf.createTypeReferenceNode(extendsType->expression.as<Identifier>(), extendsType->typeArguments);
                    typeReference->pos = extendsType->pos;
                    typeReference->_end = extendsType->_end;
                    auto baseType = getType(typeReference, genContext);
                    if (!baseType)
                    {
                        return mlir::failure();
                    }

                    ifaceType = builder.create<mlir_ts::TypeRefOp>(loc(extendsType), baseType);
                }
            }

            if (!ifaceType)
            {
                auto result = mlirGen(extendsType, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result);
                ifaceType = V(result);
            }

            // ...and where the function, given the type arguments, is a function value (`function Tag<T>(x: T): T`):
            // the base is still the type of that name, when it has one ("interface cannot extend type: (p0: K) => K",
            // TSLANG 175)
            if (ifaceType && mth.isAnyFunctionType(ifaceType.getType())
                && (extendsType->expression == SyntaxKind::Identifier || extendsType->expression == SyntaxKind::PropertyAccessExpression))
            {
                auto savedErrorMessagesCount = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
                NodeFactory nf(NodeFactoryFlags::None);
                Node typeName = extendsType->expression;
                if (extendsType->expression == SyntaxKind::PropertyAccessExpression)
                {
                    auto access = extendsType->expression.as<PropertyAccessExpression>();
                    typeName = nf.createQualifiedName(access->expression.as<Node>(), access->name.as<Identifier>());
                }

                auto typeReference = nf.createTypeReferenceNode(typeName, extendsType->typeArguments);
                typeReference->pos = extendsType->pos;
                typeReference->_end = extendsType->_end;
                auto baseTypeByName = getType(typeReference, genContext);
                if (genContext.postponedMessages)
                {
                    rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
                }

                if (baseTypeByName && !mth.isAnyFunctionType(baseTypeByName))
                {
                    ifaceType = builder.create<mlir_ts::TypeRefOp>(loc(extendsType), baseTypeByName);
                }
            }

            // ...and an interface of one call signature, which as a type is that signature's function type
            // (callSignatureOnlyType): what extends it extends the interface, its members ("interface cannot extend
            // type: () => void", TSLANG 191)
            if (ifaceType && mth.isAnyFunctionType(ifaceType.getType()) && extendsType->expression == SyntaxKind::Identifier)
            {
                auto baseName = MLIRHelper::getName(extendsType->expression.as<Identifier>());
                if (getInterfacesMap().count(baseName))
                {
                    auto baseInfo = getInterfacesMap().lookup(baseName);
                    if (baseInfo->interfaceType && !baseInfo->isValue)
                    {
                        ifaceType = builder.create<mlir_ts::TypeRefOp>(loc(extendsType), baseInfo->interfaceType);
                    }
                }
            }

            // `interface TagClass extends Tag<Self, Type>` where a generic function is named `Tag` too: the name
            // as a value is the function, which gives no value here; the base is the type of that name. A null
            // value's type was read (a crash).
            if (!ifaceType)
            {
                auto baseTypeByName = getType(extendsType.as<TypeNode>(), genContext);
                if (!baseTypeByName)
                {
                    emitError(loc(extendsType)) << TSLANG_CODE(20662) << "interface '" << newInterfacePtr->name << "' can't extend '"
                                                << MLIRHelper::getName(extendsType->expression.as<ts::Node>()) << "'";
                    return mlir::failure();
                }

                ifaceType = builder.create<mlir_ts::TypeRefOp>(loc(extendsType), baseTypeByName);
            }

            // a @value interface (its type is a ValueType) or an ordinary one
            auto baseInterfaceInfo = InterfaceInfo::TypePtr();
            if (auto valueType = dyn_cast<mlir_ts::ValueType>(ifaceType.getType()))
            {
                baseInterfaceInfo = getInterfaceInfoByFullName(valueType.getName().getValue());
            }
            else if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(ifaceType.getType()))
            {
                baseInterfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
            }

            // a value of the extending interface would be a value of the @final one, with a vtable
            // made for the extending one
            if (baseInterfaceInfo && baseInterfaceInfo->isFinal)
            {
                emitError(loc(extendsType)) << TSLANG_CODE(20663) << "interface '" << newInterfacePtr->name << "' cannot extend '"
                                            << baseInterfaceInfo->name << "': it is @" FINAL_DECORATOR;
                return mlir::failure();
            }

            // a value has no base layout to widen, and an interface that is not a value is seen
            // through a vtable: a @value interface extends only another @value interface's fields
            if (newInterfacePtr->isValue && !(baseInterfaceInfo && baseInterfaceInfo->isValue))
            {
                auto baseName = baseInterfaceInfo ? baseInterfaceInfo->name.str()
                                                  : MLIRHelper::getName(extendsType->expression.as<ts::Node>());
                emitError(loc(extendsType)) << TSLANG_CODE(20664) << "@" VALUE_DECORATOR " interface '" << newInterfacePtr->name << "' cannot extend '"
                                            << baseName << "': it is not @" VALUE_DECORATOR;
                return mlir::failure();
            }

            auto success = false;
            auto baseType = baseInterfaceInfo ? mlir::Type(baseInterfaceInfo->interfaceType) : ifaceType.getType();
            mlir::TypeSwitch<mlir::Type>(baseType)
                .template Case<mlir_ts::InterfaceType>([&](auto interfaceType) {
                    auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                    // `interface I extends I`, or `I extends J` where J already extends I (TS2310)
                    if (interfaceInfo && interfaceInfo->isOrExtends(newInterfacePtr.get()))
                    {
                        emitError(loc(extendsType)) << TSLANG_CODE(20665) << "type '" << newInterfacePtr->name
                                                    << "' recursively references itself as a base type";
                        return;
                    }

                    if (interfaceInfo)
                    {
                        // mlirGen(InterfaceDeclaration) can run more than once for the same
                        // already-declared interface (e.g. re-visited from another module or a
                        // discovery pass) - mlirGenInterfaceAddFieldMember/addInterfaceMethod are
                        // idempotent (they check getFieldIndex/getMethodIndex before pushing), but
                        // this push_back had no equivalent guard, so a diamond `extends A, B` got
                        // BOTH targets appended again on every re-run, multiplying the combined
                        // vtable's slot count (and every findField/findMethod/getVirtualTable
                        // offset derived from it) without bound. Skip targets already present.
                        auto alreadyExtends = llvm::any_of(newInterfacePtr->extends, [&](auto &extent) {
                            return std::get<1>(extent)->fullName == interfaceInfo->fullName;
                        });

                        if (!alreadyExtends)
                        {
                            newInterfacePtr->extends.push_back({-1, interfaceInfo});
                        }

                        success = true;
                    }
                })
                .template Case<mlir_ts::TupleType>([&](auto tupleType) {
                    llvm::SmallVector<mlir_ts::FieldInfo> destTupleFields;
                    if (mlir::succeeded(mth.getFields(tupleType, destTupleFields)))
                    {
                        orderWeight++;
                        success = true;
                        for (auto field : destTupleFields)
                            success &= mlir::succeeded(
                                mlirGenInterfaceAddFieldMember(newInterfacePtr, field.id, field.type, field.isConditional, orderWeight));
                    }
                })
                .Default([&](auto type) {
                    // e.g. `interface X extends SomeClass {}` (a real TS pattern - extending
                    // an interface from a class's instance shape) or any other fields-bearing
                    // type the two Cases above don't special-case (ConstTupleType, ObjectType,
                    // ...): mth.getFields already knows how to pull fields out of all of these,
                    // reuse it instead of hand-rolling another per-type Case.
                    llvm::SmallVector<mlir_ts::FieldInfo> destTupleFields;
                    if (mlir::succeeded(mth.getFields(type, destTupleFields)))
                    {
                        orderWeight++;
                        success = true;
                        for (auto field : destTupleFields)
                            success &= mlir::succeeded(
                                mlirGenInterfaceAddFieldMember(newInterfacePtr, field.id, field.type, field.isConditional, orderWeight));
                    }
                    else
                    {
                        emitError(loc(extendsType)) << TSLANG_CODE(20666) << "interface cannot extend type: " << to_print(type);
                    }
                });

            if (!success)
            {
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    // `interface D<T> { [k: string]: T }`: a string index signature and nothing else, nothing extended, no
    // decorator - the dictionary the same type literal is (getTupleType(TypeLiteralNode)), so it is
    // `type D<T> = { [k: string]: T }`. As an interface it was a record of `get`/`set` functions nothing could
    // fill.
    bool MLIRGenImpl::isStringIndexSignatureOnly(InterfaceDeclaration interfaceDeclarationAST, const GenContext &genContext)
    {
        // without the default library's dictionary, the interface it was (an object given as it is a clear error)
        if (!getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME))
        {
            return false;
        }

        if (interfaceDeclarationAST->members.size() != 1 || interfaceDeclarationAST->heritageClauses.size() > 0)
        {
            return false;
        }

        auto member = interfaceDeclarationAST->members.front();
        if (member != SyntaxKind::IndexSignature)
        {
            return false;
        }

        auto indexSignature = member.as<IndexSignatureDeclaration>();
        if (indexSignature->parameters.size() != 1 || !indexSignature->type ||
            !indexSignature->parameters.front()->type ||
            (indexSignature->parameters.front()->type != SyntaxKind::StringKeyword &&
             // (a generic one of number keys stays an interface: others extend it, `interface C extends B, A<string>`)
             (indexSignature->parameters.front()->type != SyntaxKind::NumberKeyword ||
              interfaceDeclarationAST->typeParameters.size() > 0)))
        {
            return false;
        }

        auto decorated = false;
        iterateDecorators(interfaceDeclarationAST, genContext, [&](StringRef, SmallVector<StringRef>) { decorated = true; });
        return !decorated;
    }

    // Do two types say the same in the same words? (`number` and `number`, `Item[]` and `Item[]`)
    bool MLIRGenImpl::isSameTypeNode(Node left, Node right)
    {
        if (!left || !right || (SyntaxKind)left != (SyntaxKind)right)
        {
            return false;
        }

        switch ((SyntaxKind)left)
        {
        case SyntaxKind::NumberKeyword:
        case SyntaxKind::StringKeyword:
        case SyntaxKind::BooleanKeyword:
        case SyntaxKind::BigIntKeyword:
            return true;
        case SyntaxKind::ArrayType:
            return isSameTypeNode(left.as<ArrayTypeNode>()->elementType, right.as<ArrayTypeNode>()->elementType);
        case SyntaxKind::TypeReference:
        {
            auto leftReference = left.as<TypeReferenceNode>();
            auto rightReference = right.as<TypeReferenceNode>();
            return leftReference->typeName == SyntaxKind::Identifier && rightReference->typeName == SyntaxKind::Identifier
                && leftReference->typeArguments.size() == 0 && rightReference->typeArguments.size() == 0
                && MLIRHelper::getName(leftReference->typeName.as<Identifier>()) == MLIRHelper::getName(rightReference->typeName.as<Identifier>());
        }
        default:
            return false;
        }
    }

    // `type P = Record<string, number>`: is the alias one of a dictionary? (its type may be made only where it is asked for)
    bool MLIRGenImpl::isDictionaryAlias(StringRef name, const GenContext &genContext)
    {
        auto [type, typeNode] = getTypeAliasMap().lookup(name);
        auto aliasedType = type ? type : typeNode ? getType(typeNode, genContext) : mlir::Type();
        return aliasedType && dictionaryClassInfoOf(aliasedType, genContext);
    }

    // `interface E extends Record<string, T> { a: T }`, `interface E { a: T; [k: string]: T }`: a dictionary, its named members
    // keys of it (#2359), as the type literal of the same members is. The type of what it holds: T where each member's is T
    // too, else `any`, which a member's own type is read from at run time. No type for any other interface.
    TypeNode MLIRGenImpl::dictionaryValueOfInterface(InterfaceDeclaration interfaceDeclarationAST, const GenContext &genContext)
    {
        if (!getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME) || interfaceDeclarationAST->heritageClauses.size() > 1)
        {
            return undefined;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        TypeNode valueType;
        if (interfaceDeclarationAST->heritageClauses.size() == 1)
        {
            auto heritageClause = interfaceDeclarationAST->heritageClauses.front();
            if (heritageClause->token != SyntaxKind::ExtendsKeyword || heritageClause->types.size() != 1)
            {
                return undefined;
            }

            auto extended = heritageClause->types.front();
            if (extended->expression != SyntaxKind::Identifier)
            {
                return undefined;
            }

            auto baseName = MLIRHelper::getName(extended->expression.as<Identifier>());
            if (baseName == "Record" && extended->typeArguments.size() == 2 && extended->typeArguments.front() == SyntaxKind::StringKeyword
                && !getInterfaceInfoByFullName(baseName) && !getGenericInterfaceInfoByFullName(baseName))
            {
                valueType = extended->typeArguments[1];
            }
            // (`type P = Record<string, number>; interface E extends P { ... }`, and a dictionary interface)
            else if (extended->typeArguments.size() == 0
                     && (dictionaryInterfaces.contains(baseName)
                         || (getTypeAliasMap().count(baseName) && isDictionaryAlias(baseName, genContext))))
            {
                valueType = nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>();
            }
            else
            {
                return undefined;
            }
        }

        SmallVector<TypeNode> memberTypes;
        auto onlyData = true;
        for (auto &member : interfaceDeclarationAST->members)
        {
            if (member == SyntaxKind::IndexSignature)
            {
                auto indexSignature = member.as<IndexSignatureDeclaration>();
                if (indexSignature->parameters.size() != 1 || !indexSignature->type || !indexSignature->parameters.front()->type
                    || indexSignature->parameters.front()->type != SyntaxKind::StringKeyword)
                {
                    return undefined;
                }

                valueType = valueType ? valueType : indexSignature->type;
            }
            else if (member == SyntaxKind::PropertySignature && member.as<PropertySignature>()->type)
            {
                memberTypes.push_back(member.as<PropertySignature>()->type);
            }
            else if (member == SyntaxKind::MethodSignature)
            {
                onlyData = false;
            }
            else
            {
                return undefined;
            }
        }

        auto decorated = false;
        iterateDecorators(interfaceDeclarationAST, genContext, [&](StringRef, SmallVector<StringRef>) { decorated = true; });
        if (!valueType || decorated)
        {
            return undefined;
        }

        if (!onlyData || llvm::any_of(memberTypes, [&](TypeNode memberType) { return !isSameTypeNode(memberType, valueType); }))
        {
            return nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>();
        }

        return valueType;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(InterfaceDeclaration interfaceDeclarationAST, const GenContext &genContext)
    {
        MLIRValueGuard<bool> namingClassesGuard(namingClassesOnly);
        namingClassesOnly = namingClassesOnly || isLocationInDefaultLib(loc(interfaceDeclarationAST));

        // `interface I2 extends D {}` of a dictionary interface D, adding nothing: that dictionary, `type I2 = D`
        // (it was an interface extending a class: "indexer is not declared" at an index of it)
        if (interfaceDeclarationAST->members.size() == 0 && interfaceDeclarationAST->heritageClauses.size() == 1)
        {
            auto heritageClause = interfaceDeclarationAST->heritageClauses.front();
            if (heritageClause->token == SyntaxKind::ExtendsKeyword && heritageClause->types.size() == 1)
            {
                auto extended = heritageClause->types.front();
                if (extended->expression == SyntaxKind::Identifier &&
                    dictionaryInterfaces.contains(MLIRHelper::getName(extended->expression.as<Identifier>())))
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    auto typeReference = nf.createTypeReferenceNode(extended->expression.as<Identifier>(), extended->typeArguments);
                    typeReference->pos = extended->pos;
                    typeReference->_end = extended->_end;
                    auto typeAlias = nf.createTypeAliasDeclaration(interfaceDeclarationAST->modifiers, interfaceDeclarationAST->name,
                                                                   interfaceDeclarationAST->typeParameters, typeReference);
                    typeAlias->pos = interfaceDeclarationAST->pos;
                    typeAlias->_end = interfaceDeclarationAST->_end;
                    typeAlias->parent = interfaceDeclarationAST->parent;
                    return mlirGen(typeAlias, genContext);
                }
            }
        }

        if (auto valueType = isStringIndexSignatureOnly(interfaceDeclarationAST, genContext)
                ? TypeNode() : dictionaryValueOfInterface(interfaceDeclarationAST, genContext))
        {
            dictionaryInterfaces.insert(MLIRHelper::getName(interfaceDeclarationAST->name));
            NodeFactory nf(NodeFactoryFlags::None);
            auto placed = [&](auto node) {
                node->pos = interfaceDeclarationAST->pos;
                node->_end = interfaceDeclarationAST->_end;
                return node;
            };
            NodeArray<TypeNode> typeArguments;
            typeArguments.push_back(placed(nf.createToken(SyntaxKind::StringKeyword)).as<TypeNode>());
            typeArguments.push_back(valueType->pos.pos > 0 ? valueType : placed(valueType));
            auto typeAlias = placed(nf.createTypeAliasDeclaration(
                interfaceDeclarationAST->modifiers, interfaceDeclarationAST->name, interfaceDeclarationAST->typeParameters,
                placed(nf.createTypeReferenceNode(placed(nf.createIdentifier(S("Record"))), typeArguments))));
            typeAlias->parent = interfaceDeclarationAST->parent;
            return mlirGen(typeAlias, genContext);
        }

        if (isStringIndexSignatureOnly(interfaceDeclarationAST, genContext))
        {
            dictionaryInterfaces.insert(MLIRHelper::getName(interfaceDeclarationAST->name));
            NodeFactory nf(NodeFactoryFlags::None);
            auto typeLiteral = nf.createTypeLiteralNode(interfaceDeclarationAST->members);
            typeLiteral->pos = interfaceDeclarationAST->pos;
            typeLiteral->_end = interfaceDeclarationAST->_end;
            auto typeAlias = nf.createTypeAliasDeclaration(interfaceDeclarationAST->modifiers, interfaceDeclarationAST->name,
                                                           interfaceDeclarationAST->typeParameters, typeLiteral);
            typeAlias->pos = interfaceDeclarationAST->pos;
            typeAlias->_end = interfaceDeclarationAST->_end;
            typeAlias->parent = interfaceDeclarationAST->parent;
            return mlirGen(typeAlias, genContext);
        }

        // do not proceed for Generic Interfaces for declaration
        if (interfaceDeclarationAST->typeParameters.size() > 0 && genContext.typeParamsWithArgs.size() == 0)
        {
            // a value is one layout: each instantiation would be another type to copy
            auto isValueInterface = false;
            iterateDecorators(interfaceDeclarationAST, genContext, [&](StringRef name, SmallVector<StringRef> args) {
                isValueInterface = isValueInterface || name == VALUE_DECORATOR;
            });
            if (isValueInterface)
            {
                emitError(loc(interfaceDeclarationAST)) << TSLANG_CODE(20667) << "@" VALUE_DECORATOR " interface '"
                                                        << MLIRHelper::getName(interfaceDeclarationAST->name)
                                                        << "' cannot have type parameters";
                return mlir::failure();
            }

            return registerGenericInterface(interfaceDeclarationAST, genContext);
        }

        auto declareInterface = false;
        auto newInterfacePtr = mlirGenInterfaceInfo(interfaceDeclarationAST, declareInterface, genContext);
        if (!newInterfacePtr)
        {
            return mlir::failure();
        }

        // do not process specialized interface second time; but one a member of which names a class declared further down
        // (`interface V<R> { c(s: C): R }`, `class P implements V<number>`, `class C`) is made again once it is known: it stayed
        // without that member (#3040)
        if (!declareInterface && interfaceDeclarationAST->typeParameters.size() > 0 &&
            genContext.typeParamsWithArgs.size() > 0
            && (newInterfacePtr->membersResolved || interfacesBeingMade.contains(newInterfacePtr.get())))
        {
            return mlir::success();
        }

        auto isFirst = interfacesBeingMade.insert(newInterfacePtr.get()).second;
        auto made = llvm::make_scope_exit([&]() {
            if (isFirst)
            {
                interfacesBeingMade.erase(newInterfacePtr.get());
            }
        });

        auto location = loc(interfaceDeclarationAST);

        auto ifaceGenContext = GenContext(genContext);
        ifaceGenContext.thisType = newInterfacePtr->interfaceType;

        auto orderWeight = 0;
        for (auto &heritageClause : interfaceDeclarationAST->heritageClauses)
        {
            if (mlir::failed(mlirGenInterfaceHeritageClauseExtends(interfaceDeclarationAST, newInterfacePtr,
                                                                   heritageClause, orderWeight, declareInterface, genContext)))
            {
                return mlir::failure();
            }
        }

        newInterfacePtr->recalcOffsets();

        // clear all flags
        for (auto &interfaceMember : interfaceDeclarationAST->members)
        {
            interfaceMember->processed = false;
        }

        // add methods when we have classType
        auto notResolved = 0;
        do
        {
            auto lastTimeNotResolved = notResolved;
            notResolved = 0;

            for (auto &interfaceMember : interfaceDeclarationAST->members)
            {
                orderWeight++;
                if (mlir::failed(mlirGenInterfaceMethodMember(
                        interfaceDeclarationAST, newInterfacePtr, interfaceMember, orderWeight, declareInterface, ifaceGenContext)))
                {
                    notResolved++;
                }
            }

            // repeat if not all resolved
            if (lastTimeNotResolved > 0 && lastTimeNotResolved == notResolved)
            {
                // interface can depend on other interface declarations
                // theModule.emitError("can't resolve dependencies in intrerface: ") << newInterfacePtr->name;
                return mlir::failure();
            }

        } while (notResolved > 0);

        // a @value interface is laid out in its declaration order, the order its fields are listed in
        // whichever pass resolved each: `thing: Thing` resolved a pass after `d` (Thing declared
        // later) would come after it here, and before it in a module that saw Thing first
        if (newInterfacePtr->isValue)
        {
            llvm::SmallVector<mlir::Attribute> declared;
            for (auto &interfaceMember : interfaceDeclarationAST->members)
            {
                if ((SyntaxKind)interfaceMember == SyntaxKind::PropertySignature)
                {
                    declared.push_back(TupleFieldName(interfaceMember.as<PropertySignature>()->name, ifaceGenContext));
                }
            }

            auto position = [&](const InterfaceFieldInfo &field) {
                return std::distance(declared.begin(), llvm::find(declared, field.id));
            };
            std::stable_sort(newInterfacePtr->fields.begin(), newInterfacePtr->fields.end(),
                             [&](const InterfaceFieldInfo &a, const InterfaceFieldInfo &b) { return position(a) < position(b); });
        }

        // fix up vtable slot numbers to the canonical methods-then-fields order now that
        // all members are known - see assignCanonicalVirtualIndexes() for why this can't
        // be left to getVirtualTable()'s per-cast assignment alone.
        newInterfacePtr->assignCanonicalVirtualIndexes();

        newInterfacePtr->membersResolved = true;

        // @final says every implementer is in this module: another module can be told nothing by
        // a declaration, and a @value interface has no vtable to name an implementer
        if (newInterfacePtr->isFinal)
        {
            StringRef reason = newInterfacePtr->isValue ? "@" VALUE_DECORATOR
                               : getExportModifier(interfaceDeclarationAST) ? "exported"
                               : declarationMode || hasModifier(interfaceDeclarationAST, SyntaxKind::DeclareKeyword) ? "a declaration"
                               : "";
            if (!reason.empty())
            {
                emitError(location) << TSLANG_CODE(20668) << "@" FINAL_DECORATOR " interface '" << newInterfacePtr->name << "' cannot be " << reason;
                return mlir::failure();
            }
        }

        // add to export if any
        if (auto hasExport = getExportModifier(interfaceDeclarationAST))
        {
            // a generic method prints as its slot, erased to `any`: the importer would call it without
            // unboxing, so the interface goes as its source, as a generic interface does
            if (llvm::any_of(newInterfacePtr->methods, [](auto &method) { return !!method.genericSignature; }))
            {
                addInterfaceSourceToExport(newInterfacePtr, interfaceDeclarationAST);
            }
            else
            {
                addInterfaceDeclarationToExport(newInterfacePtr);
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenInterfaceAddFieldMember(InterfaceInfo::TypePtr newInterfacePtr, mlir::Attribute fieldId, mlir::Type typeIn, bool isConditional, int orderWeight, bool declareInterface)
    {
        auto &fieldInfos = newInterfacePtr->fields;
        auto type = typeIn;

        // fix type for fields with FuncType
        if (auto hybridFuncType = dyn_cast<mlir_ts::HybridFunctionType>(type))
        {

            auto funcType = getFunctionType(hybridFuncType.getInputs(), hybridFuncType.getResults(), hybridFuncType.isVarArg());
            type = mth.getFunctionTypeAddingFirstArgType(funcType, getOpaqueType());
        }
        else if (auto funcType = dyn_cast<mlir_ts::FunctionType>(type))
        {

            type = mth.getFunctionTypeAddingFirstArgType(funcType, getOpaqueType());
        }

        if (mth.isNoneType(type))
        {
            LLVM_DEBUG(dbgs() << "\n!! interface field: " << fieldId << " FAILED\n");
            return mlir::failure();
        }

        // `f?: T` of a @value type is read as the one optional every missing T is
        // (MLIRTypeHelper::getMissingValueType), which is how a class's or a literal's `f?: T` stores it:
        // the slot is that field, read as it is, null and undefined apart
        if (isConditional && isa<mlir_ts::ValueType>(type))
        {
            type = getOptionalType(type);
        }

        // an inherited field declared again as one member of its union, which is stored as the union
        mlir::Type narrowedType;
        for (auto &extent : newInterfacePtr->extends)
        {
            int offset;
            auto inherited = !isConditional && std::get<1>(extent) ? std::get<1>(extent)->findField(fieldId, offset) : nullptr;
            auto unionType = inherited && !inherited->isConditional ? dyn_cast_if_present<mlir_ts::UnionType>(inherited->type)
                                                                    : mlir_ts::UnionType();
            mlir::Type baseType;
            if (unionType && unionType != type && mth.isUnionTypeNeedsTag(mlir::UnknownLoc::get(builder.getContext()), unionType, baseType)
                && llvm::is_contained(unionType.getTypes(), type))
            {
                narrowedType = type;
                type = unionType;
                break;
            }
        }

        auto fieldIndex = newInterfacePtr->getFieldIndex(fieldId);
        if (fieldIndex == -1)
        {
            fieldInfos.push_back({fieldId, type, isConditional, orderWeight, newInterfacePtr->getNextVTableMemberIndex(), narrowedType});
        }
        else
        {
            // update
            fieldInfos[fieldIndex].type = type;
            fieldInfos[fieldIndex].isConditional = isConditional;
            fieldInfos[fieldIndex].narrowedType = narrowedType;
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenInterfaceMethodMember(InterfaceDeclaration interfaceDeclarationAST,
                                                     InterfaceInfo::TypePtr newInterfacePtr,
                                                     TypeElement interfaceMember, int orderWeight, bool declareInterface,
                                                     const GenContext &genContext)
    {
        if (interfaceMember->processed)
        {
            return mlir::success();
        }

        auto location = loc(interfaceMember);

        auto &methodInfos = newInterfacePtr->methods;

        mlir::Value initValue;
        mlir::Attribute fieldId;
        mlir::Type type;
        StringRef memberNamePtr;

        MLIRCodeLogic mcl(builder, compileOptions);

        SyntaxKind kind = interfaceMember;

        // `run?(x: number): number` is `run?: (x: number) => number`: a member that may be absent, which a method's slot has
        // no mark for (#1615)
        if (kind == SyntaxKind::MethodSignature && !!interfaceMember.as<MethodSignature>()->questionToken
            && interfaceMember.as<MethodSignature>()->typeParameters.size() == 0 && !newInterfacePtr->isValue)
        {
            auto method = interfaceMember.as<MethodSignature>();
            NodeFactory nf(NodeFactoryFlags::None);
            auto functionType = nf.createFunctionTypeNode(undefined, method->parameters,
                                                          method->type ? method->type : nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>());
            functionType->pos = method->pos;
            functionType->_end = method->_end;
            auto property = nf.createPropertySignature(undefined, method->name, method->questionToken, functionType);
            property->pos = method->pos;
            property->_end = method->_end;
            property->parent = interfaceMember->parent;
            interfaceMember = property;
            kind = interfaceMember;
        }

        // a @value interface is a value of its fields, with no vtable: a method, an accessor or a
        // signature would have nothing to be called through
        if (newInterfacePtr->isValue && kind != SyntaxKind::PropertySignature)
        {
            emitError(location) << TSLANG_CODE(20669) << "@" VALUE_DECORATOR " interface '" << newInterfacePtr->name << "' can only have fields";
            return mlir::failure();
        }

        if (kind == SyntaxKind::PropertySignature)
        {
            // property declaration
            auto propertySignature = interfaceMember.as<PropertySignature>();
            auto isConditional = !!propertySignature->questionToken;

            fieldId = TupleFieldName(propertySignature->name, genContext);
            // `[k]: T` of a `k` that is not a constant (said by TupleFieldName): a field with no name was
            // registered, and printing the interface for export read the missing name
            if (!fieldId)
            {
                return mlir::failure();
            }

            // a field a @value value could change would make its copies differ
            if (newInterfacePtr->isValue && !hasModifier(propertySignature, SyntaxKind::ReadonlyKeyword))
            {
                emitError(location) << TSLANG_CODE(20670) << "field '" << MLIRHelper::getName(propertySignature->name) << "' of @" VALUE_DECORATOR
                                    << " interface '" << newInterfacePtr->name << "' must be readonly";
                return mlir::failure();
            }

            // ...and a field it could leave out has no slot in it
            if (newInterfacePtr->isValue && isConditional)
            {
                emitError(location) << TSLANG_CODE(20671) << "field '" << MLIRHelper::getName(propertySignature->name) << "' of @" VALUE_DECORATOR
                                    << " interface '" << newInterfacePtr->name << "' cannot be optional";
                return mlir::failure();
            }

            auto layoutField = valueLayoutField(newInterfacePtr->isValue, newInterfacePtr->fullName, newInterfacePtr->name,
                                                location, MLIRHelper::getName(propertySignature->name));
            auto [type, init, typeProvided] = getTypeAndInit(propertySignature, genContext);
            if (!type)
            {
                return mlir::failure();
            }

            if (isConditional)
            {
                declareOptionalField(fieldId, type);
            }

            if (mlir::failed(mlirGenInterfaceAddFieldMember(newInterfacePtr, fieldId, type, isConditional, orderWeight, declareInterface)))
            {
                return mlir::failure();
            }
        }
        else if (kind == SyntaxKind::MethodSignature 
                || kind == SyntaxKind::ConstructSignature || kind == SyntaxKind::CallSignature 
                || kind == SyntaxKind::GetAccessor || kind == SyntaxKind::SetAccessor)
        {
            // (called as a function that asks the object's class, dispatchGenericMethods: no slot is for it)
            if (dispatchedMethods.contains(Node(interfaceMember).operator->()))
            {
                interfaceMember->processed = true;
                return mlir::success();
            }

            auto methodSignature = interfaceMember.as<MethodSignature>();
            auto isConditional = !!methodSignature->questionToken;

            newInterfacePtr->hasNew |= kind == SyntaxKind::ConstructSignature;
            // we need this code to add "THIS" param to declaration
            interfaceMember->parent = interfaceDeclarationAST;

            std::string methodName;
            std::string propertyName;
            mlir_ts::FunctionType funcType;
            if (mlir::failed(getInterfaceMethodNameAndType(location, newInterfacePtr->interfaceType, methodSignature, 
                    methodName, propertyName, funcType, genContext)))
            {
                return mlir::failure();
            }

            if (mlir::failed(addInterfaceMethod(location, newInterfacePtr, methodInfos, 
                methodName, funcType, isConditional, orderWeight, declarationMode, genContext,
                methodSignature->typeParameters.size() > 0 ? SignatureDeclarationBase(methodSignature) : SignatureDeclarationBase()))) 
            {
                return mlir::failure();
            }

            // add info about property
            if (kind == SyntaxKind::GetAccessor || kind == SyntaxKind::SetAccessor)
            {
                auto accessor = newInterfacePtr->findAccessor(propertyName);
                
                auto &accessors = newInterfacePtr->accessors;
                if (accessor == nullptr)
                {
                    if (kind == SyntaxKind::GetAccessor)
                    {
                        accessors.push_back({funcType.getResult(0), propertyName, methodName, ""});
                    }
                    else
                    {
                        accessors.push_back({funcType.getInputs().back(), propertyName, "", methodName});
                    }
                }
                else
                {
                    if (kind == SyntaxKind::GetAccessor)
                    {
                        accessor->getMethod = methodName;
                    }
                    else
                    {
                        accessor->setMethod = methodName;
                    }                    
                }
            }

            methodSignature->processed = true;
        }
        else if (kind == SyntaxKind::IndexSignature)
        {
            if (mlir::failed(checkIndexSignatureParameter(interfaceMember.as<IndexSignatureDeclaration>())))
            {
                return mlir::failure();
            }

            // a key of `boolean` or of literals (`[u: "foo" | "bar"]`, which TypeScript has a mapped type for) failed
            // without an error
            auto keyTypeNode = interfaceMember.as<IndexSignatureDeclaration>()->parameters.front()->type;
            if (auto keyType = keyTypeNode ? getType(keyTypeNode, genContext) : mlir::Type())
            {
                auto isInvalidKey = [](mlir::Type type) {
                    return isa<mlir_ts::BooleanType, mlir_ts::LiteralType>(type);
                };
                auto unionType = dyn_cast<mlir_ts::UnionType>(keyType);
                if (isInvalidKey(keyType) || (unionType && llvm::any_of(unionType.getTypes(), isInvalidKey)))
                {
                    emitError(loc(keyTypeNode)) << TSLANG_CODE(20672) << "an index signature parameter can't be of type '" << to_print(keyType)
                                                << "': give it 'string', 'number' or 'symbol' (for a set of keys, use "
                                                   "a mapped type, `{ [K in Keys]: T }`)";
                    return mlir::failure();
                }
            }

            auto methodSignature = interfaceMember.as<MethodSignature>();
            // we need this code to add "THIS" param to declaration
            interfaceMember->parent = interfaceDeclarationAST;

            std::string methodName;
            std::string propertyName;
            mlir_ts::FunctionType funcType;
            if (mlir::failed(getInterfaceMethodNameAndType(
                location, newInterfacePtr->interfaceType, methodSignature, methodName, propertyName, funcType, genContext)))
            {
                return mlir::failure();
            }

            // a type that is not resolved yet (`[name: string]: NotYetDeclared`) gives no function type
            if (!funcType)
            {
                return mlir::failure();
            }

            // add get method
            if (mlir::failed(addInterfaceMethod(location, newInterfacePtr, methodInfos, 
                INDEX_ACCESS_GET_FIELD_NAME, mth.getIndexGetFunctionType(funcType), true, orderWeight, declarationMode, genContext))) 
            {
                return mlir::failure();
            }

            if (mlir::failed(addInterfaceMethod(location, newInterfacePtr, methodInfos, 
                INDEX_ACCESS_SET_FIELD_NAME, mth.getIndexSetFunctionType(funcType), true, orderWeight, declarationMode, genContext))) 
            {
                return mlir::failure();
            }

            auto found = llvm::find_if(newInterfacePtr->indexes, [&] (auto indexInfo) {
                return indexInfo.indexSignature == funcType;
            });        

            if (found == newInterfacePtr->indexes.end())
            {
                newInterfacePtr->indexes.push_back({funcType, INDEX_ACCESS_GET_FIELD_NAME, INDEX_ACCESS_SET_FIELD_NAME});
            }   

            methodSignature->processed = true;            
        }
        else
        {
            // every interface-member SyntaxKind TypeScript's grammar allows
            // (PropertySignature, MethodSignature, ConstructSignature,
            // CallSignature, GetAccessor, SetAccessor, IndexSignature) is
            // handled above; fail gracefully rather than crash if some other
            // kind is ever produced here.
            emitError(location) << TSLANG_CODE(20673) << "unsupported interface member";
            return mlir::failure();
        }

        return mlir::success();
    }

    std::tuple<std::string, bool> MLIRGenImpl::getNameForMethod(SignatureDeclarationBase methodSignature, const GenContext &genContext)
    {
        auto [attr, result] = getNameFromComputedPropertyName(methodSignature->name, genContext);
        if (mlir::failed(result))
        {
            return {"", false};
        }

        if (attr)
        {
            if (auto strAttr = dyn_cast<mlir::StringAttr>(attr))
            {
                return {strAttr.getValue().str(), true};
            }
            else
            {
                emitError(loc(methodSignature->name)) << TSLANG_CODE(20674) << "computed method/property name must be a string";
                return {"", false};
            }
        }

        // a numeric name (`static 1() {}`) is the number's text, as `C[1]` and `C["1"]` read it (it was a method of
        // no name: "can't resolve property/field/base '.index'")
        if (methodSignature->name == SyntaxKind::NumericLiteral)
        {
            auto text = convertWideToUTF8(methodSignature->name.as<NumericLiteral>()->text);
            auto number = std::strtod(text.c_str(), nullptr);
            if (number == (double)(int64_t)number)
            {
                return {std::to_string((int64_t)number), true};
            }

            return {text, true};
        }

        return {MLIRHelper::getName(methodSignature->name), true};
    }

    mlir::LogicalResult MLIRGenImpl::getMethodNameOrPropertyName(bool isStaticClass, SignatureDeclarationBase methodSignature, std::string &methodName,
                                                    std::string &propertyName, const GenContext &genContext)
    {
        SyntaxKind kind = methodSignature;
        if (kind == SyntaxKind::Constructor)
        {
            auto isStatic = isStaticClass || hasModifier(methodSignature, SyntaxKind::StaticKeyword);
            if (isStatic)
            {
                methodName = std::string(STATIC_CONSTRUCTOR_NAME);
            }
            else
            {
                // a constructor overload after the first is `constructor#N` (mlirGenClassConstructorOverloadNames)
                methodName = methodSignature->name ? MLIRHelper::getName(methodSignature->name) : std::string(CONSTRUCTOR_NAME);
            }
        }
        else if (kind == SyntaxKind::ConstructSignature)
        {
            methodName = std::string(NEW_CTOR_METHOD_NAME);
        }
        else if (kind == SyntaxKind::IndexSignature)
        {
            methodName = std::string(INDEX_ACCESS_FIELD_NAME);
        }
        else if (kind == SyntaxKind::CallSignature)
        {
            methodName = std::string(CALL_FIELD_NAME);
        }
        else if (kind == SyntaxKind::GetAccessor)
        {
            auto [name, result] = getNameForMethod(methodSignature, genContext);
            if (!result)
            {
                return mlir::failure();
            }

            propertyName = name;
            methodName = std::string("get_") + propertyName;
        }
        else if (kind == SyntaxKind::SetAccessor)
        {
            auto [name, result] = getNameForMethod(methodSignature, genContext);
            if (!result)
            {
                return mlir::failure();
            }

            propertyName = name;
            methodName = std::string("set_") + propertyName;
        }
        else
        {
            auto [name, result] = getNameForMethod(methodSignature, genContext);
            if (!result)
            {
                return mlir::failure();
            }            

            methodName = name;
        }

        return mlir::success();
    }

} // namespace mlirgen
} // namespace typescript
