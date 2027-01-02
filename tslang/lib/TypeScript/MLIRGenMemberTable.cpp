// A class's member table (MEMBERS_NAME in Defines.h): what reads a class's members by name sees. Its address
// is the class vtable's slot after `.instanceOf` (CLASS_VTABLE_MEMBERS_SLOT), so an object's table is its
// actual class's.
//
// Every class with a vtable has one, as its vtable - made with the class - names it before the module knows
// whether anything reads the class by name. A class something reads by name (requestMemberTable: boxed into
// `any`, read with a key known only at run time), and every class of the module extending one, has its members
// and its keys adapter in it; an exported class has its members (for an importer's layout check) and no
// adapter; any other has an empty one, which keeps nothing alive.

#include "MLIRGenImpl.h"

#include "TypeScript/MLIRLogic/TypeOfOpHelper.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "mlir"

namespace typescript
{
namespace mlirgen
{

    // The type a field's entry hashes: what it is stored as, so the library's (from its source) and an importer's
    // (from the declarations it reads) agree - an enum is its values' type (the importer's enum is the one the
    // declarations print), a literal its base type.
    static mlir::Type memberHashType(mlir::Type type)
    {
        if (auto enumType = dyn_cast<mlir_ts::EnumType>(type))
        {
            return memberHashType(enumType.getElementType());
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            return memberHashType(literalType.getElementType());
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            return mlir_ts::OptionalType::get(memberHashType(optionalType.getElementType()));
        }

        // an integer by its width: an enum's values are i32 in its module, si32 as declarations print it
        if (auto integerType = dyn_cast<mlir::IntegerType>(type))
        {
            return mlir::IntegerType::get(type.getContext(), integerType.getWidth());
        }

        return type;
    }

    void MLIRGenImpl::requestMemberTable(mlir::Type type)
    {
        if (auto classType = dyn_cast_or_null<mlir_ts::ClassType>(type))
        {
            memberTableRequests.insert(classType.getName().getValue());
        }
    }

    // the entries of a table: of an exported class, as an importer checks its layout against them, and of a class
    // read by name. Not under --export=none, where no class is exported. Only a class read by name gets a keys
    // adapter (makeMemberTables).
    bool MLIRGenImpl::isMemberTableRequested(ClassInfo::TypePtr classInfo)
    {
        return classInfo->isExport || isReadByName(classInfo);
    }

    // read by a key known at run time here (or a subclass of one)
    bool MLIRGenImpl::isReadByName(ClassInfo::TypePtr classInfo)
    {
        if (memberTableRequests.contains(classInfo->fullName))
        {
            return true;
        }

        // a subclass: an object of it may be read through its base
        return llvm::any_of(classInfo->baseClasses, [&](auto &base) { return isReadByName(base); });
    }

    // The entries of a class's table, sorted by name: its public and protected fields, accessors and methods,
    // and its bases'. Never a private one, a static one, nor the compiler's own (`.vtbl`, a base's storage).
    void MLIRGenImpl::collectMemberTableEntries(ClassInfo::TypePtr classInfo, SmallVector<MemberTableEntry> &entries)
    {
        llvm::StringSet<> seen;
        auto add = [&](StringRef name, int kind, mlir_ts::AccessLevel access, bool readOnly, mlir::Type type) {
            if (name.empty() || name.starts_with(".") || name.starts_with("#") || name == CONSTRUCTOR_NAME ||
                access == mlir_ts::AccessLevel::Private || !seen.insert(name).second)
            {
                return;
            }

            entries.push_back({name.str(), kind,
                               access == mlir_ts::AccessLevel::Protected ? MEMBER_ACCESS_PROTECTED : MEMBER_ACCESS_PUBLIC,
                               readOnly, type});
        };

        // the class's own members first: an override hides its base's
        std::function<void(ClassInfo::TypePtr)> walk = [&](ClassInfo::TypePtr info) {
            auto storageType = mlir::cast<mlir_ts::ClassStorageType>(info->classType.getStorageType());
            for (auto &field : keyOrderFields(storageType))
            {
                auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                if (!name || llvm::any_of(info->baseClasses, [&](auto &base) { return base->fullName == name.getValue(); }))
                {
                    continue;
                }

                add(name.getValue(), MEMBER_KIND_FIELD, field.accessLevel, false, field.type);
            }

            for (auto &accessor : info->accessors)
            {
                if (!accessor.isStatic && accessor.get)
                {
                    add(accessor.name, MEMBER_KIND_ACCESSOR, accessor.getAccessLevel,
                        !(accessor.set && accessor.setAccessLevel == accessor.getAccessLevel), mlir::Type());
                }
            }

            for (auto &method : info->methods)
            {
                // an accessor's functions (`get_g`) are the accessor's entry, not methods of their own
                auto isAccessorFunction = llvm::any_of(info->accessors, [&](auto &accessor) {
                    return (accessor.get && accessor.get.name == method.funcName) ||
                           (accessor.set && accessor.set.name == method.funcName);
                });
                if (!method.isStatic && !isAccessorFunction)
                {
                    add(method.name, MEMBER_KIND_METHOD, method.accessLevel, true, method.funcType);
                }
            }

            for (auto &base : info->baseClasses)
            {
                walk(base);
            }
        };

        walk(classInfo);
        llvm::sort(entries, [](auto &a, auto &b) { return a.name < b.name; });
    }

    mlir_ts::TupleType MLIRGenImpl::getMemberTableHeaderType()
    {
        auto i32Type = builder.getI32Type();
        SmallVector<mlir_ts::FieldInfo> headerFields{
            {MLIRHelper::TupleFieldName("count", builder.getContext()), i32Type, false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("flags", builder.getContext()), i32Type, false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("keys", builder.getContext()), getOpaqueType(), false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("entries", builder.getContext()), getOpaqueType(), false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("rtti", builder.getContext()), getStringType(), false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("name", builder.getContext()), getStringType(), false, mlir_ts::AccessLevel::Public},
            // MEMBERS_HEADER_CLASS_VALUE (#1974)
            {MLIRHelper::TupleFieldName("classValue", builder.getContext()), MLIRTypeHelper::getClassValueStorageType(builder.getContext()),
             false, mlir_ts::AccessLevel::Public},
            // MEMBERS_HEADER_NUMBER (#2617)
            {MLIRHelper::TupleFieldName("number", builder.getContext()), getOpaqueType(), false, mlir_ts::AccessLevel::Public}};
        return mlir::cast<mlir_ts::TupleType>(getTupleType(headerFields));
    }

    // a class as `x.constructor` tells it from others: by its whole name, an instance of a generic (`Set<number>`) by
    // the generic's, as JavaScript has the one class
    std::string MLIRGenImpl::constructorNameOf(StringRef fullName)
    {
        auto genericName = genericClassNameOfInstance(fullName);
        return genericName.empty() ? fullName.str() : genericName;
    }

    // `Box` of `shapes.Box`
    std::string MLIRGenImpl::ownClassName(StringRef wholeName)
    {
        auto name = wholeName.take_until([](char c) { return c == '<'; });
        return name.substr(name.rfind('.') + 1).str();
    }

    // Each `new.target` of a function's body, in its arrows too, says that function for its parent: nodes don't in general
    void MLIRGenImpl::markNewTargets(FunctionLikeDeclarationBase function)
    {
        if (function == SyntaxKind::ArrowFunction || !function->body)
        {
            return;
        }

        FilterVisitorSkipOwnThisAST<Node> newTargets(SyntaxKind::MetaProperty, [&](Node node) { node->parent = function; });
        newTargets.visit(function->body);
    }

    bool MLIRGenImpl::isNewTargetOfFunction(Expression expression)
    {
        return expression == SyntaxKind::MetaProperty && expression.as<MetaProperty>()->keywordToken == SyntaxKind::NewKeyword
            && expression->parent && expression->parent != SyntaxKind::Constructor;
    }

    // `x` of `x.constructor`, x an object of a class with no member of that name; undefined for anything else
    Expression MLIRGenImpl::objectOfConstructor(Expression expression, const GenContext &genContext)
    {
        auto access = stripParentheses(expression);
        // `new.target` in a constructor (an arrow in one too): `this.constructor` (#2217)
        if (access == SyntaxKind::MetaProperty && access.as<MetaProperty>()->keywordToken == SyntaxKind::NewKeyword)
        {
            if (!access->parent || access->parent != SyntaxKind::Constructor)
            {
                return undefined;
            }

            NodeFactory nf(NodeFactoryFlags::None);
            Expression thisObject = nf.createToken(SyntaxKind::ThisKeyword);
            thisObject->pos = access->pos;
            thisObject->_end = access->_end;
            return isa_and_nonnull<mlir_ts::ClassType>(evaluate(thisObject, genContext)) ? thisObject : Expression(undefined);
        }

        if (access != SyntaxKind::PropertyAccessExpression)
        {
            return undefined;
        }

        auto property = access.as<PropertyAccessExpression>();
        if (property->questionDotToken || MLIRHelper::getName(property->name) != CONSTRUCTOR_NAME)
        {
            return undefined;
        }

        auto object = property->expression.as<Expression>();
        return object != SyntaxKind::SuperKeyword && isa_and_nonnull<mlir_ts::ClassType>(evaluate(object, genContext))
            ? object : Expression(undefined);
    }

    // the text of an object's actual class (ts.ActualClassText)
    ValueOrLogicalResult MLIRGenImpl::mlirGenActualClassText(mlir::Location location, Expression object, int field,
                                                             const GenContext &genContext)
    {
        auto result = mlirGen(object, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto value = V(result);
        auto classType = dyn_cast<mlir_ts::ClassType>(value.getType());
        auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
        if (!classInfo)
        {
            if (!genContext.allowPartialResolve)
            {
                emitError(location) << TSLANG_CODE(20680) << "the class of '" << to_print(value.getType()) << "' is not declared";
            }

            return mlir::failure();
        }

        // no table to ask: a class no other extends (@value), a C++ one, or the class itself (`B.constructor`)
        if (!classInfo->getHasVirtualTable() || classInfo->isCppVTable || classInfo->isValue
            || value.getDefiningOp<mlir_ts::ClassRefOp>())
        {
            auto wholeName = constructorNameOf(classInfo->fullName);
            return V(builder.create<mlir_ts::ConstantOp>(
                location, getStringType(), getStringAttr(field == MEMBERS_HEADER_NAME ? ownClassName(wholeName) : wholeName)));
        }

        return V(builder.create<mlir_ts::ActualClassTextOp>(location, getStringType(), value, builder.getI32IntegerAttr(field)));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenActualClassValue(mlir::Location location, Expression object,
                                                              const GenContext &genContext)
    {
        auto result = mlirGen(object, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto value = V(result);
        auto classType = dyn_cast<mlir_ts::ClassType>(value.getType());
        auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
        if (!classInfo)
        {
            if (!genContext.allowPartialResolve)
            {
                emitError(location) << TSLANG_CODE(20680) << "the class of '" << to_print(value.getType()) << "' is not declared";
            }

            return mlir::failure();
        }

        // no table to ask: a class no other extends (@value), a C++ one: the class itself (mlirGenClassValue says what
        // can't be a value)
        if (!classInfo->getHasVirtualTable() || classInfo->isCppVTable || classInfo->isValue)
        {
            return mlirGenClassValue(location, classType, genContext);
        }

        constructorValueClasses.insert(classInfo->fullName);
        return V(builder.create<mlir_ts::ActualClassValueOp>(location, mlir_ts::ClassValueType::get(classType), value));
    }

    // `x` of `x.constructor`, x an `any` (`catch (e) { e.constructor.name }`); undefined for anything else
    Expression MLIRGenImpl::anyOfConstructor(Expression expression, const GenContext &genContext)
    {
        auto access = stripParentheses(expression);
        if (access != SyntaxKind::PropertyAccessExpression || access.as<PropertyAccessExpression>()->questionDotToken
            || MLIRHelper::getName(access.as<PropertyAccessExpression>()->name) != CONSTRUCTOR_NAME
            // (which reads no `any` by key)
            || compileOptions.memoryModel == MemoryModelOwn)
        {
            return undefined;
        }

        auto object = access.as<PropertyAccessExpression>()->expression.as<Expression>();
        return object != SyntaxKind::SuperKeyword && isa_and_nonnull<mlir_ts::AnyType>(evaluate(object, genContext))
            ? object : Expression(undefined);
    }

    // the text of the class of what an `any` holds (ts.ActualClassText): of a class object the class's, of anything else what
    // JavaScript makes it with
    ValueOrLogicalResult MLIRGenImpl::mlirGenClassTextOfAny(mlir::Location location, Expression object, int field, const GenContext &genContext)
    {
        auto result = mlirGen(object, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto anyValue = V(result);
        auto typeOfValue = builder.create<mlir_ts::TypeOfAnyOp>(location, getStringType(), anyValue);
        auto classTag = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr("class"));
        auto isClass = builder.create<mlir_ts::StringCompareOp>(location, getBooleanType(), typeOfValue, classTag,
                                                                builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken));
        return conditionalValue(location, isClass,
            [&]() -> ValueOrLogicalResult {
                auto instance = cast(location, getOpaqueType(), anyValue, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(instance)
                return V(builder.create<mlir_ts::ActualClassTextOp>(location, getStringType(), V(instance), builder.getI32IntegerAttr(field)));
            },
            [&](mlir::Type) -> ValueOrLogicalResult {
                return callInspectHelper(location, "any_kind_class",
                    "function __any_kind_class<TAnyKind>(__v: TAnyKind): string {\n"
                    "    const __k = typeof __v;\n"
                    "    if (__v == undefined) " + throwTypeErrorSource("a key of null or undefined can't be read or written") + "\n"
                    "    if (__k == 'string') return 'String';\n"
                    "    if (__k == 'boolean') return 'Boolean';\n"
                    "    if (__k == 'array') return 'Array';\n"
                    "    if (__k == 'function') return 'Function';\n"
                    "    if (__is_number_tag(__k)) return 'Number';\n"
                    "    return 'Object';\n"
                    "}\n", {anyValue}, genContext);
            });
    }

    // `x.constructor === B`, `a.constructor !== b.constructor`: whether the actual classes are the same (#1691). None for any
    // other comparison
    std::optional<ValueOrLogicalResult> MLIRGenImpl::constructorCompare(BinaryExpression binaryExpressionAST, const GenContext &genContext)
    {
        auto opCode = (SyntaxKind)binaryExpressionAST->operatorToken;
        auto isEquals = opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::EqualsEqualsEqualsToken;
        auto isNotEquals = opCode == SyntaxKind::ExclamationEqualsToken || opCode == SyntaxKind::ExclamationEqualsEqualsToken;
        if (!isEquals && !isNotEquals)
        {
            return std::nullopt;
        }

        auto leftObject = objectOfConstructor(binaryExpressionAST->left, genContext);
        auto rightObject = objectOfConstructor(binaryExpressionAST->right, genContext);
        // (of an `any` where the other is a class, or an object's)
        auto leftAny = leftObject ? Expression(undefined) : anyOfConstructor(binaryExpressionAST->left, genContext);
        auto rightAny = rightObject ? Expression(undefined) : anyOfConstructor(binaryExpressionAST->right, genContext);
        if (!!leftAny || !!rightAny)
        {
            auto isClass = [&](Expression expression, Expression object) {
                auto named = false;
                evaluate(expression, [&](mlir::Value value) { named = !!value.getDefiningOp<mlir_ts::ClassRefOp>(); }, genContext);
                return named || !!object;
            };
            if ((!leftAny && !isClass(binaryExpressionAST->left, leftObject)) || (!rightAny && !isClass(binaryExpressionAST->right, rightObject)))
            {
                return std::nullopt;
            }
        }
        else if (!leftObject && !rightObject)
        {
            return std::nullopt;
        }

        auto location = loc(binaryExpressionAST);
        auto nameOf = [&](Expression expression, Expression object, Expression any) -> ValueOrLogicalResult {
            if (any)
            {
                return mlirGenClassTextOfAny(location, any, MEMBERS_HEADER_RTTI, genContext);
            }

            if (object)
            {
                return mlirGenActualClassText(location, object, MEMBERS_HEADER_RTTI, genContext);
            }

            auto result = mlirGen(expression, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto classType = dyn_cast<mlir_ts::ClassType>(V(result).getType());
            if (!classType || !V(result).getDefiningOp<mlir_ts::ClassRefOp>())
            {
                emitError(location) << TSLANG_CODE(20681) << "'constructor' is compared with the name of a class only";
                return mlir::failure();
            }

            return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(),
                                                         getStringAttr(constructorNameOf(classType.getName().getValue()))));
        };
        auto left = nameOf(binaryExpressionAST->left, leftObject, leftAny);
        EXIT_IF_FAILED_OR_NO_VALUE(left)
        auto right = nameOf(binaryExpressionAST->right, rightObject, rightAny);
        EXIT_IF_FAILED_OR_NO_VALUE(right)
        return V(builder.create<mlir_ts::StringCompareOp>(
            location, getBooleanType(), V(left), V(right),
            builder.getI32IntegerAttr((int)(isEquals ? SyntaxKind::EqualsEqualsToken : SyntaxKind::ExclamationEqualsToken))));
    }

    void MLIRGenImpl::makeMemberTables(const GenContext &genContext)
    {
        // an imported module read as declarations makes no functions: the tables are made at the end of the
        // module that imports it
        if (declarationMode)
        {
            return;
        }

        // what another module of the program reads by name through a base, as the driver found (#2624)
        for (auto &className : compileOptions.classesReadByName)
        {
            memberTableRequests.insert(className);
        }

        // ...and what an object file given to the build may, which nobody looks into: every class it may hold an object of
        // by a base it can name (#2639)
        if (compileOptions.readByObjectFiles)
        {
            for (auto &[location, classInfo] : membersTableClasses)
            {
                std::function<bool(ClassInfo::TypePtr)> hasBaseOthersName = [&](ClassInfo::TypePtr info) {
                    return llvm::any_of(info->baseClasses, [&](auto &base) {
                        return base->isExport || base->isDeclaration || base->isImport || base->isDynamicImport
                            || defaultLibClassNames.contains(base->fullName.split('<').first) || hasBaseOthersName(base); });
                };
                if (hasBaseOthersName(classInfo))
                {
                    memberTableRequests.insert(classInfo->fullName);
                }
            }
        }

        // the keys adapters of the classes read by name here: a table names its class's (TYPE_DESCR_KEYS). Making
        // one can box another class (a field's), which asks for its table: again until none is new. Not of a class
        // only exported: its adapter would keep all its methods linked (a library's DLL grew by a third to a half)
        // for an importer reading an object of it held as a base by key, which reads it by the base's keys instead
        // (the table's keys are null). In a program built from its sources the driver sees that importer, and has this
        // module generated again with the class in classesReadByName; a library's is read by what is built later
        llvm::SmallPtrSet<ClassInfo *, 8> ensured;
        for (auto changed = true; changed;)
        {
            changed = false;
            for (auto &[location, classInfo] : membersTableClasses)
            {
                if (isReadByName(classInfo) && ensured.insert(classInfo.get()).second)
                {
                    ensureAnyKeysAdapter(location, classInfo->classType, genContext);
                    changed = true;
                }
            }

            makePendingAnyKeysAdapters(genContext);
        }

        // (before the tables, which are made with the insertion point and the symbols' index of their own)
        llvm::DenseMap<ClassInfo *, std::string> numberFunctions;
        for (auto &[location, classInfo] : membersTableClasses)
        {
            if (auto name = makeClassNumberFunction(location, classInfo, genContext); !name.empty())
            {
                numberFunctions[classInfo.get()] = name;
            }
        }

        // the module's symbols by name, looked up once for all the classes: theModule.lookupSymbol walks the module, and
        // asked for each class it made the module's generation grow with the square of its classes (#1846)
        llvm::DenseMap<mlir::StringAttr, mlir::Operation *> symbols;
        indexModuleSymbols(symbols);
        moduleSymbolsIndex = &symbols;
        for (auto &[location, classInfo] : membersTableClasses)
        {
            makeMemberTable(location, classInfo, genContext, false, numberFunctions.lookup(classInfo.get()));
        }

        moduleSymbolsIndex = nullptr;

        recordVirtualSlotFacts();

        membersTableClasses.clear();
    }

    // What a program build needs to make null the vtable slot of a method no virtual call of the program names (#1339,
    // ProgramClassFacts.h): an object kept in an array, a Map or a global keeps its class's vtable, and the vtable
    // named every method, so every method of the class - and all it calls - stayed linked. Only the driver of a
    // program build sees every module, so each records here what it knows, and the driver makes the slots null
    // (planUnreadVirtualSlotsOfProgram, carried out after -mm=own's passes) or drops the facts (dropVirtualSlotFacts):
    // - on the module, the slots its virtual calls read (the receiver's class and the method's name, #1451), and the
    //   classes it reads by name (`any`:
    //   their member tables name the methods);
    // - on the vtable of each class it defines (not a C++ binding, not a shared library's), the class, its bases and
    //   the slots of its methods: the compiler's own (`.instanceOf`, `.new`, `.rtti`, the member table), an
    //   interface's vtable, a static field and an accessor's or index signature's function are no such slot.
    mlir::ArrayAttr MLIRGenImpl::getVirtualSlotReadsAttr()
    {
        auto context = builder.getContext();
        SmallVector<mlir::Attribute> attrs;
        for (auto &[className, methodName] : virtualSlotReads)
        {
            attrs.push_back(mlir::ArrayAttr::get(
                context, {mlir::StringAttr::get(context, className), mlir::StringAttr::get(context, methodName)}));
        }

        return mlir::ArrayAttr::get(context, attrs);
    }

    void MLIRGenImpl::indexModuleSymbols(llvm::DenseMap<mlir::StringAttr, mlir::Operation *> &symbols)
    {
        for (auto &op : *theModule.getBody())
        {
            if (auto name = op.getAttrOfType<mlir::StringAttr>(mlir::SymbolTable::getSymbolAttrName()))
            {
                // (the first of a name, as lookupSymbol finds)
                symbols.try_emplace(name, &op);
            }
        }
    }

    void MLIRGenImpl::recordVirtualSlotFacts()
    {
        auto context = builder.getContext();
        llvm::DenseMap<mlir::StringAttr, mlir::Operation *> symbols;
        indexModuleSymbols(symbols);
        auto lookup = [&](mlir::StringAttr name) {
            auto found = symbols.find(name);
            return found != symbols.end() ? found->second : nullptr;
        };
        auto sortedNames = [&](const llvm::StringSet<> &set) {
            SmallVector<StringRef> names;
            for (auto &entry : set)
            {
                names.push_back(entry.getKey());
            }

            llvm::sort(names);
            SmallVector<mlir::Attribute> attrs;
            for (auto name : names)
            {
                attrs.push_back(mlir::StringAttr::get(context, name));
            }

            return mlir::ArrayAttr::get(context, attrs);
        };

        theModule->setAttr(VIRTUAL_SLOT_READS_ATTR_NAME, getVirtualSlotReadsAttr());
        theModule->setAttr(VIRTUAL_SLOT_READ_BY_NAME_ATTR_NAME, sortedNames(memberTableRequests));

        for (auto &[location, classInfo] : membersTableClasses)
        {
            // (nor a class given `@dllexport`: exported though not `export`ed, what calls it is outside the program)
            if (classInfo->isDeclaration || classInfo->isImport || classInfo->isDynamicImport || classInfo->isCppVTable ||
                classInfo->isCppVTableImplementation || (classInfo->isExport && !classInfo->isPublic))
            {
                continue;
            }

            auto globalOp =
                dyn_cast_or_null<mlir_ts::GlobalOp>(lookup(mlir::StringAttr::get(context, concat(classInfo->fullName, VTABLE_NAME))));
            if (!globalOp)
            {
                continue;
            }

            // an accessor's slot is read as a method's (`get_x`, `set_x`, ClassAccessorAccess) and goes like one
            // (#1451); an index signature's functions are kept
            llvm::StringSet<> keptFuncs;
            std::function<void(ClassInfo::TypePtr)> keep = [&](ClassInfo::TypePtr info) {
                for (auto &index : info->indexes)
                {
                    for (auto *entry : {&index.get, &index.set})
                    {
                        if (*entry)
                        {
                            keptFuncs.insert(entry->name);
                        }
                    }
                }

                for (auto &base : info->baseClasses)
                {
                    keep(base);
                }
            };
            keep(classInfo);

            SmallVector<mlir::Attribute> slots;
            globalOp.walk([&](mlir_ts::InsertPropertyOp insertOp) {
                auto tupleType = dyn_cast<mlir_ts::TupleType>(insertOp.getRes().getType());
                auto position = insertOp.getPosition();
                if (!tupleType || position.size() != 1 || position[0] < 0 ||
                    position[0] >= static_cast<int64_t>(tupleType.getFields().size()))
                {
                    return;
                }

                auto fieldName = dyn_cast_or_null<mlir::StringAttr>(tupleType.getFields()[position[0]].id);
                if (!fieldName || fieldName.getValue().empty() || fieldName.getValue().starts_with("."))
                {
                    return;
                }

                auto symbolRefOp = insertOp.getValue().getDefiningOp<mlir_ts::SymbolRefOp>();
                if (!symbolRefOp || keptFuncs.contains(symbolRefOp.getIdentifier()) ||
                    !isa_and_nonnull<mlir_ts::FuncOp>(lookup(symbolRefOp.getIdentifierAttr().getAttr())))
                {
                    return;
                }

                // a slot of another arity than the one it overrides, or another result (`get.args1`, `get.args1.result5`,
                // ClassInfo::getVirtualTable) is read by the method's name
                auto slotName = fieldName.getValue();
                for (auto suffix : {".result", ".args"})
                {
                    auto [head, tail] = slotName.rsplit(suffix);
                    if (!tail.empty() && llvm::all_of(tail, llvm::isDigit))
                    {
                        slotName = head;
                    }
                }

                slots.push_back(mlir::ArrayAttr::get(
                    context, {builder.getI64IntegerAttr(position[0]), mlir::StringAttr::get(context, slotName)}));
            });

            SmallVector<mlir::Attribute> bases;
            for (auto &base : classInfo->baseClasses)
            {
                bases.push_back(mlir::StringAttr::get(context, base->fullName));
            }

            // (the library's among them have no table here to say theirs: `Own extends URIError`, read as an Error, #2640)
            llvm::SetVector<mlir::Attribute> ancestors;
            std::function<void(ClassInfo::TypePtr)> addAncestors = [&](ClassInfo::TypePtr info) {
                for (auto &base : info->baseClasses)
                {
                    ancestors.insert(mlir::StringAttr::get(context, base->fullName));
                    addAncestors(base);
                }
            };
            addAncestors(classInfo);

            globalOp->setAttr(CLASS_ANCESTORS_ATTR_NAME, mlir::ArrayAttr::get(context, ancestors.getArrayRef()));
            globalOp->setAttr(VIRTUAL_SLOT_CLASS_ATTR_NAME, mlir::StringAttr::get(context, classInfo->fullName));
            globalOp->setAttr(VIRTUAL_SLOT_BASES_ATTR_NAME, mlir::ArrayAttr::get(context, bases));
            globalOp->setAttr(VIRTUAL_SLOT_METHODS_ATTR_NAME, mlir::ArrayAttr::get(context, slots));
        }
    }

    // `expected`: the table of a class of a library this module imports, as this module lays it out
    // (<class>.members_expected), to check against the library's own when it loads (mlirGenImportSharedLib)
    // MEMBERS_HEADER_NUMBER of a class: what makes an object of it a number, where its [Symbol.toPrimitive], or its
    // valueOf when it has none, gives one (#1837, #1902, #2174). The function's name, or nothing for any other class
    std::string MLIRGenImpl::makeClassNumberFunction(mlir::Location location, ClassInfo::TypePtr classInfo, const GenContext &genContext)
    {
        if (!classInfo->classType || classInfo->isAbstract || classInfo->isStatic || classInfo->isValue || classInfo->isCppVTable)
        {
            return {};
        }

        auto givesNumber = [&](mlir::Type given) {
            return isa<mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType>(mth.stripLiteralType(given));
        };
        auto *toPrimitive = classInfo->findMethod(SYMBOL_TO_PRIMITIVE);
        auto *method = toPrimitive ? toPrimitive : classInfo->findMethod("valueOf");
        if (!method || method->isStatic || !method->funcType || method->funcType.getNumResults() != 1
            || (!toPrimitive && method->funcType.getNumInputs() != 1))
        {
            return {};
        }

        // (a number of any kind: `valueOf() { return 3; }` gives an s32; a [Symbol.toPrimitive] often gives a union with one)
        auto given = method->funcType.getResult(0);
        auto unionType = toPrimitive ? dyn_cast<mlir_ts::UnionType>(given) : mlir_ts::UnionType();
        if (unionType ? llvm::none_of(unionType.getTypes(), givesNumber) : !givesNumber(given))
        {
            return {};
        }

        // inside the class: a protected valueOf is called as its own code calls it
        GenContext numberGenContext(genContext);
        numberGenContext.thisClassType = classInfo->classType;
        numberGenContext.typeAliasMap.insert_or_assign(".CLASS_NUMBER_T", classInfo->classType);

        mlir::OpBuilder::InsertionGuard insertionGuard(builder);
        auto funcRef = ensureSourceHelper(location, "number_of_class",
            "function __number_of_class<TNumberOfClass>(o: TNumberOfClass): number {\n    return <number>o;\n}\n", numberGenContext);
        if (!funcRef)
        {
            return {};
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<TypeNode> typeArguments;
        typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".CLASS_NUMBER_T")).as<Node>()));
        SmallVector<mlir::Value, 4> noOperands;
        auto instance = mlirGenSpecialized(location, funcRef, typeArguments, noOperands, numberGenContext);
        auto symbolRefOp = instance.failed_or_no_value() ? mlir_ts::SymbolRefOp() : V(instance).getDefiningOp<mlir_ts::SymbolRefOp>();
        return symbolRefOp ? symbolRefOp.getIdentifierAttr().getValue().str() : std::string();
    }

    void MLIRGenImpl::makeMemberTable(mlir::Location location, ClassInfo::TypePtr classInfo, const GenContext &genContext,
                                      bool expected, StringRef numberFunction)
    {
        auto tableName = concat(classInfo->fullName, expected ? MEMBERS_EXPECTED_NAME : MEMBERS_NAME);
        auto entriesTableName = concat(classInfo->fullName, expected ? MEMBERS_EXPECTED_ENTRIES_NAME : MEMBERS_ENTRIES_NAME);
        auto tableNameAttr = mlir::StringAttr::get(builder.getContext(), tableName);
        if (moduleSymbolsIndex ? moduleSymbolsIndex->count(tableNameAttr) > 0 : !!theModule.lookupSymbol(tableName))
        {
            return;
        }

        if (moduleSymbolsIndex)
        {
            moduleSymbolsIndex->try_emplace(tableNameAttr, nullptr);
        }

        mlir::OpBuilder::InsertionGuard insertionGuard(builder);
        builder.setInsertionPointToEnd(theModule.getBody());

        SmallVector<MemberTableEntry> entries;
        if (expected || isMemberTableRequested(classInfo))
        {
            collectMemberTableEntries(classInfo, entries);
        }

        // inside the class: its protected members are read as its own code reads them
        GenContext tableGenContext(genContext);
        tableGenContext.thisClassType = classInfo->classType;

        auto i32Type = builder.getI32Type();
        auto i64Type = builder.getI64Type();
        auto indexType = builder.getIntegerType(compileOptions.sizeBits());
        auto i32 = [&](int value) -> mlir::Value {
            return builder.create<mlir_ts::ConstantOp>(location, i32Type, builder.getI32IntegerAttr(value));
        };
        auto nullOpaque = [&]() -> mlir::Value {
            auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
            return builder.create<mlir_ts::CastOp>(location, getOpaqueType(), nullValue);
        };

        SmallVector<mlir_ts::FieldInfo> entryTypeFields{
            {MLIRHelper::TupleFieldName("name", builder.getContext()), getStringType(), false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("kind", builder.getContext()), i32Type, false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("access", builder.getContext()), i32Type, false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("readonly", builder.getContext()), i32Type, false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("offset", builder.getContext()), indexType, false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("size", builder.getContext()), indexType, false, mlir_ts::AccessLevel::Public},
            {MLIRHelper::TupleFieldName("hash", builder.getContext()), i64Type, false, mlir_ts::AccessLevel::Public}};
        auto entryType = getTupleType(entryTypeFields);

        VariableClass varClass = VariableType::Var;
        varClass.isExport = classInfo->isExport && !expected;
        varClass.isPublic = classInfo->isPublic && !expected;

        // the entries
        mlir::Type entriesType;
        if (!entries.empty())
        {
            SmallVector<mlir_ts::FieldInfo> entryFields;
            for (auto [index, entry] : llvm::enumerate(entries))
            {
                entryFields.push_back({MLIRHelper::TupleFieldName(std::to_string(index), builder.getContext()), entryType,
                                       false, mlir_ts::AccessLevel::Public});
            }

            entriesType = getTupleType(entryFields);
            // only the header is looked up from another module
            VariableClass entriesVarClass = VariableType::Var;
            registerVariable(
                location, entriesTableName, true, entriesVarClass,
                [&](mlir::Location location, const GenContext &) {
                    MLIRCodeLogic mcl(builder, compileOptions);
                    mlir::Value entriesValue = builder.create<mlir_ts::UndefOp>(location, entriesType);
                    for (auto [index, entry] : llvm::enumerate(entries))
                    {
                        // a field's offset, &(null)->field, as an interface's vtable has it; -1 for the rest
                        mlir::Value offset = builder.create<mlir_ts::ConstantOp>(
                            location, indexType, builder.getIntegerAttr(indexType, -1));
                        mlir::Value size = builder.create<mlir_ts::ConstantOp>(
                            location, indexType, builder.getIntegerAttr(indexType, 0));
                        if (entry.kind == MEMBER_KIND_FIELD)
                        {
                            auto nullObj = builder.create<mlir_ts::NullOp>(location, getNullType());
                            auto classNull = cast(location, classInfo->classType, nullObj, tableGenContext, true);
                            auto fieldValue = mlirGenPropertyAccessExpression(location, classNull, getStringAttr(entry.name),
                                                                              tableGenContext);
                            if (!fieldValue.failed_or_no_value())
                            {
                                if (auto fieldRef = mcl.GetReferenceFromValue(location, slotOfFieldRead(V(fieldValue))))
                                {
                                    offset = builder.create<mlir_ts::CastOp>(location, indexType, fieldRef);
                                }
                            }

                            auto sizeOf = builder.create<mlir_ts::SizeOfOp>(location, builder.getIndexType(), entry.type);
                            size = builder.create<mlir_ts::CastOp>(location, indexType, sizeOf);
                        }

                        auto hash = entry.type ? MLIRHelper::hashOfType(memberHashType(entry.type)) : 0;
                        mlir::Value entryValue = builder.create<mlir_ts::UndefOp>(location, entryType);
                        SmallVector<mlir::Value> values{
                            V(mlirGenStringValue(location, entry.name, true)), i32(entry.kind), i32(entry.access),
                            i32(entry.readOnly ? 1 : 0), offset, size,
                            builder.create<mlir_ts::ConstantOp>(location, i64Type, builder.getI64IntegerAttr((int64_t)hash))};
                        for (auto [fieldIndex, value] : llvm::enumerate(values))
                        {
                            entryValue = builder.create<mlir_ts::InsertPropertyOp>(
                                location, entryType, value, entryValue, MLIRHelper::getStructIndex(builder, fieldIndex));
                        }

                        entriesValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, entriesType, entryValue, entriesValue, MLIRHelper::getStructIndex(builder, index));
                    }

                    return TypeValueInitType{entriesType, entriesValue, TypeProvided::Yes};
                },
                tableGenContext);
        }

        // the header
        auto headerType = getMemberTableHeaderType();

        registerVariable(
            location, tableName, true, varClass,
            [&](mlir::Location location, const GenContext &) {
                // the class's keys adapter, when one was made (makeAnyKeysAdapter)
                mlir::Value keys = nullOpaque();
                if (!entries.empty() && !expected)
                {
                    auto hash = MLIRHelper::hashOfType(TypeOfOpHelper::typeOfBaseType(classInfo->classType));
                    if (auto adapters = theModule->getAttrOfType<mlir::DictionaryAttr>(ANY_KEYS_ADAPTERS_ATTR_NAME))
                    {
                        if (auto adapterName = dyn_cast_or_null<mlir::StringAttr>(adapters.get(std::to_string(hash))))
                        {
                            if (auto adapterOp = theModule.lookupSymbol<mlir_ts::FuncOp>(adapterName.getValue()))
                            {
                                auto symbolRefOp = builder.create<mlir_ts::SymbolRefOp>(
                                    location, adapterOp.getFunctionType(),
                                    mlir::FlatSymbolRefAttr::get(builder.getContext(), adapterName.getValue()));
                                keys = builder.create<mlir_ts::CastOp>(location, getOpaqueType(), symbolRefOp);
                            }
                        }
                    }
                }

                mlir::Value entriesValue = nullOpaque();
                if (!entries.empty())
                {
                    auto entriesAddress = builder.create<mlir_ts::AddressOfOp>(
                        location, mlir_ts::RefType::get(entriesType), entriesTableName,
                        ::mlir::IntegerAttr());
                    entriesValue = builder.create<mlir_ts::CastOp>(location, getOpaqueType(), entriesAddress);
                }

                mlir::Value headerValue = builder.create<mlir_ts::UndefOp>(location, headerType);
                auto wholeName = constructorNameOf(classInfo->fullName);
                auto ownName = ownClassName(wholeName);
                // the class as a value (MEMBERS_HEADER_CLASS_VALUE): of a class objects are made of; nulls for one
                // none are (no table of theirs is asked for it)
                auto classValueStorageType = MLIRTypeHelper::getClassValueStorageType(builder.getContext());
                // (inserted one by one into an undef, as the header is: a constant of the module, not one made when
                // it starts)
                SmallVector<mlir::Value, 4> classValueParts{nullOpaque(), nullOpaque(), nullOpaque(), nullOpaque()};
                std::function<bool(ClassInfo::TypePtr)> constructorRead = [&](ClassInfo::TypePtr info) {
                    return constructorValueClasses.contains(info->fullName) ||
                           llvm::any_of(info->baseClasses, [&](ClassInfo::TypePtr base) { return constructorRead(base); });
                };
                if (!expected && constructorRead(classInfo) && !classInfo->isAbstract && !classInfo->isStatic && !classInfo->isValue && !classInfo->isDynamicImport &&
                    !(classInfo->isCppVTable && !classInfo->isCppVTableImplementation))
                {
                    auto made = mlirGenClassValue(location, classInfo->classType, tableGenContext);
                    auto castOp = mlir::succeeded(made) && V(made) ? V(made).getDefiningOp<mlir_ts::CastOp>() : mlir_ts::CastOp();
                    auto createTupleOp = castOp ? castOp.getIn().getDefiningOp<mlir_ts::CreateTupleOp>() : mlir_ts::CreateTupleOp();
                    if (createTupleOp && createTupleOp->getNumOperands() == 4)
                    {
                        for (auto index = 0; index < 4; index++)
                        {
                            classValueParts[index] = createTupleOp->getOperand(index);
                        }

                        // (the tuple itself unused: left there, the initializer is no constant)
                        if (castOp->use_empty())
                        {
                            castOp->erase();
                        }

                        if (createTupleOp->use_empty())
                        {
                            createTupleOp->erase();
                        }
                    }
                }

                mlir::Value classValue = builder.create<mlir_ts::UndefOp>(location, classValueStorageType);
                for (auto [partIndex, part] : llvm::enumerate(classValueParts))
                {
                    classValue = builder.create<mlir_ts::InsertPropertyOp>(
                        location, classValueStorageType, part, classValue, MLIRHelper::getStructIndex(builder, partIndex));
                }

                mlir::Value number = nullOpaque();
                if (!numberFunction.empty())
                {
                    if (auto numberOp = theModule.lookupSymbol<mlir_ts::FuncOp>(numberFunction))
                    {
                        auto symbolRefOp = builder.create<mlir_ts::SymbolRefOp>(
                            location, numberOp.getFunctionType(),
                            mlir::FlatSymbolRefAttr::get(builder.getContext(), numberFunction));
                        number = builder.create<mlir_ts::CastOp>(location, getOpaqueType(), symbolRefOp);
                    }
                }

                SmallVector<mlir::Value> values{i32((int)entries.size()), i32(0), keys, entriesValue,
                                                V(mlirGenStringValue(location, wholeName, true)),
                                                V(mlirGenStringValue(location, ownName, true)), classValue, number};
                for (auto [fieldIndex, value] : llvm::enumerate(values))
                {
                    headerValue = builder.create<mlir_ts::InsertPropertyOp>(
                        location, headerType, value, headerValue, MLIRHelper::getStructIndex(builder, fieldIndex));
                }

                return TypeValueInitType{headerType, headerValue, TypeProvided::Yes};
            },
            tableGenContext);
    }

    // a key's text, as JavaScript names the property (`{ [E.A]: 1 }` of a numeric enum has the property "0")
    std::string MLIRGenImpl::fieldNameOfKey(mlir::Attribute key)
    {
        if (auto text = dyn_cast<mlir::StringAttr>(key))
        {
            return text.getValue().str();
        }

        if (auto intAttr = dyn_cast<mlir::IntegerAttr>(key))
        {
            return llvm::toString(intAttr.getValue(), 10, !intAttr.getType().isUnsignedInteger());
        }

        auto floatAttr = dyn_cast<mlir::FloatAttr>(key);
        return floatAttr ? numberToJSString(floatAttr.getValueAsDouble()) : std::string();
    }

    // the id of the field an object has for the name: a number's, where the field is named by one (`{ 7: "x" }`), of
    // whichever integer type it was written in
    mlir::Attribute MLIRGenImpl::objectFieldId(mlir::Type objectType, StringRef name)
    {
        SmallVector<mlir_ts::FieldInfo> fields;
        if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType>(objectType)
            && mlir::succeeded(mth.getFields(objectType, fields)))
        {
            for (auto &field : fields)
            {
                if (field.id && !isa<mlir::StringAttr>(field.id) && fieldNameOfKey(field.id) == name)
                {
                    return field.id;
                }
            }
        }

        return getStringAttr(name);
    }

    mlir::Type MLIRGenImpl::objectFieldType(mlir::Value object, StringRef name, const GenContext &genContext)
    {
        auto id = objectFieldId(object.getType(), name);
        if (isa<mlir::StringAttr>(id))
        {
            return evaluateProperty(object.getLoc(), object, name.str(), genContext);
        }

        SmallVector<mlir_ts::FieldInfo> fields;
        if (mlir::succeeded(mth.getFields(object.getType(), fields)))
        {
            for (auto &field : fields)
            {
                if (field.id == id)
                {
                    return field.type;
                }
            }
        }

        return mlir::Type();
    }

    // an enum's values, each once, in the order its members are declared
    SmallVector<mlir::Attribute> MLIRGenImpl::enumValuesInOrder(mlir_ts::EnumType enumType)
    {
        SmallVector<mlir::Attribute> values;
        for (auto &name : enumMembersInOrder.lookup(enumType.getName().getValue()))
        {
            auto value = enumType.getValues().get(name);
            if (value && !llvm::is_contained(values, value))
            {
                values.push_back(value);
            }
        }

        return values;
    }

    // `c[k]` with `k` a union of string literals (`keyof C`, `"a" | "b"`) known only at run time: the names
    // it may be, each a member of the class
    bool MLIRGenImpl::classKeyNames(mlir::Value object, mlir::Type keyType, SmallVector<std::string> &names,
                                    const GenContext &genContext)
    {
        // a value of an enum (`m[e]` of a `Record<E, T>`): its members' values, the names of the fields
        if (auto enumType = dyn_cast<mlir_ts::EnumType>(keyType))
        {
            for (auto value : enumValuesInOrder(enumType))
            {
                auto name = fieldNameOfKey(value);
                if (!objectFieldType(object, name, genContext))
                {
                    return false;
                }

                names.push_back(name);
            }

            return !names.empty();
        }

        SmallVector<mlir::Type> literals;
        if (!stringLiteralsOf(keyType, literals))
        {
            return false;
        }

        for (auto literal : literals)
        {
            auto name = mlir::cast<mlir::StringAttr>(mlir::cast<mlir_ts::LiteralType>(literal).getValue()).getValue();
            if (!evaluateProperty(object.getLoc(), object, name.str(), genContext))
            {
                return false;
            }

            names.push_back(name.str());
        }

        return !names.empty();
    }

    // `o[k]` of an object literal or a tuple of named fields, with `k` a union of its field names (`next[s]` of a
    // `Record<S, S>`): the switch a class's is (mlirGenClassKeyRead), #1554. None where k is not one
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenObjectKeyRead(mlir::Location location, mlir::Value object,
                                                                          mlir::Value key, const GenContext &genContext)
    {
        SmallVector<std::string> names;
        if (key.getDefiningOp<mlir_ts::ConstantOp>())
        {
            return std::nullopt;
        }

        // `({ "&": "&amp;", "<": "&lt;" })[c]` of any string (#2096): the field it names, or undefined
        if (isa<mlir_ts::StringType, mlir_ts::CharType>(key.getType()))
        {
            SmallVector<std::string> methods;
            anyKeysOfType(object.getType(), names, methods);
            if (names.empty() || !methods.empty()
                || llvm::any_of(names, [&](auto &name) { return !objectFieldType(object, name, genContext); }))
            {
                return std::nullopt;
            }

            return mlirGenClassKeyRead(location, object, key, names, genContext, /*mayMiss=*/true);
        }

        if (!classKeyNames(object, key.getType(), names, genContext))
        {
            return std::nullopt;
        }

        return mlirGenClassKeyRead(location, object, key, names, genContext);
    }

    // A switch over the names the key may be: `k == "a" ? c.a : k == "b" ? c.b : ...`, each read as `c.name`
    // reads it (a method bound to the object, its override through the vtable), the result the union of their
    // types. The read is remembered (classKeyReads): a write to it is the same switch of stores.
    ValueOrLogicalResult MLIRGenImpl::mlirGenClassKeyRead(mlir::Location location, mlir::Value object, mlir::Value key,
                                                          ArrayRef<std::string> names, const GenContext &genContext, bool mayMiss)
    {
        // under own a method read off its object takes the object with it (a bound method moves it)
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            SmallVector<std::string> values;
            SmallVector<std::string> methods;
            anyKeysOfType(object.getType(), values, methods);
            for (auto &name : names)
            {
                if (llvm::is_contained(methods, name))
                {
                    emitError(location) << TSLANG_CODE(20682) << "reading a method through a key moves the object under -mm=own; the key set includes '"
                                        << name << "'";
                    return mlir::failure();
                }
            }
        }

        SmallVector<mlir::Type> types;
        for (auto &name : names)
        {
            types.push_back(objectFieldType(object, name, genContext));
        }

        // (fields of one type give it as it is: merged, a `"a" | "b"` was a string)
        auto resultType = llvm::all_equal(types) ? types.front()
                          : mayMiss ? mth.getUnionTypeWithMerge(location, types) : unionOfFieldTypes(location, types);
        if (mayMiss && !isa<mlir_ts::OptionalType, mlir_ts::AnyType>(resultType))
        {
            resultType = mlir_ts::OptionalType::get(mth.stripLiteralType(resultType));
        }

        CAST_A(keyString, location, getStringType(), key, genContext);

        auto readOf = [&](StringRef name) -> ValueOrLogicalResult {
            auto value = mlirGenPropertyAccessExpression(location, object, objectFieldId(object.getType(), name), false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(value)
            if (V(value).getType() == resultType)
            {
                return value;
            }

            return cast(location, resultType, V(value), genContext);
        };

        std::function<ValueOrLogicalResult(size_t)> readFrom = [&](size_t index) -> ValueOrLogicalResult {
            if (index == names.size())
            {
                return cast(location, resultType, V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType())), genContext);
            }

            if (!mayMiss && index + 1 == names.size())
            {
                return readOf(names[index]);
            }

            auto nameValue = V(mlirGenStringValue(location, names[index], true));
            auto isName = builder.create<mlir_ts::LogicalBinaryOp>(
                location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken), keyString, nameValue);
            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{resultType}, isName, true);

            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            auto thenValue = readOf(names[index]);
            EXIT_IF_FAILED_OR_NO_VALUE(thenValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(thenValue)});

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto elseValue = readFrom(index + 1);
            EXIT_IF_FAILED_OR_NO_VALUE(elseValue)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});

            builder.setInsertionPointAfter(ifOp);
            return V(ifOp.getResults().front());
        };

        auto result = readFrom(0);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        if (auto definingOp = V(result).getDefiningOp())
        {
            definingOp->setAttr(CLASS_KEY_READ_ATTR_NAME, builder.getUnitAttr());
            classKeyReads[V(result)] = {object, keyString, SmallVector<std::string>(names.begin(), names.end()), mayMiss};
        }

        return result;
    }

    // `c[k] = v` of a read mlirGenClassKeyRead made: the same switch, of stores. The value must be one every
    // named field can hold (tsc: the intersection of their types), and no name a method.
    ValueOrLogicalResult MLIRGenImpl::mlirGenClassKeyWrite(mlir::Location location, mlir::Value object, mlir::Value keyString,
                                                           ArrayRef<std::string> names, mlir::Value value,
                                                           const GenContext &genContext, mlir::Value readObject)
    {
        SmallVector<std::string> values;
        SmallVector<std::string> methods;
        anyKeysOfType(object.getType(), values, methods);
        for (auto &name : names)
        {
            if (llvm::is_contained(methods, name))
            {
                emitError(location) << TSLANG_CODE(20683) << "a method can't be written through a key: the key set includes '" << name << "'";
                return mlir::failure();
            }

            auto fieldType = objectFieldType(object, name, genContext);
            if (mlir::failed(checkStringNumberAssignment(location, readObject ? objectFieldType(readObject, name, genContext) : value.getType(),
                                                         fieldType, genContext)))
            {
                return mlir::failure();
            }
        }

        // The branches are exclusive, so each store may take over the reference the value arrives with, as the one
        // store of `c.name = v` does. The first branch's store marked it consumed and every later one retained it
        // again: what was written through any key but the first leaked (rc), `h[k] = new Item(i)`.
        auto *valueOp = value.getDefiningOp();
        auto owned = valueOp && producesOwnedReference(value);
        auto consumedAny = false;
        auto storeTo = [&](StringRef name) -> mlir::LogicalResult {
            if (owned)
            {
                valueOp->removeAttr(OWNED_RESULT_CONSUMED_ATTR_NAME);
            }

            auto place = mlirGenPropertyAccessExpression(location, object, objectFieldId(object.getType(), name), false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(place)
            // (`r[k] = o[k]`: in the branch of a name, the value read is that field's of the other object, #2334)
            auto fieldValue = value;
            if (auto readType = readObject ? objectFieldType(readObject, name, genContext) : mlir::Type(); readType && readType != value.getType())
            {
                auto unionType = dyn_cast<mlir_ts::UnionType>(value.getType());
                if (unionType && llvm::is_contained(unionType.getTypes(), readType))
                {
                    fieldValue = builder.create<mlir_ts::GetValueFromUnionOp>(location, readType, value);
                }
            }

            auto stored = mlirGenSaveLogicOneItem(location, V(place), fieldValue, genContext);
            EXIT_IF_FAILED(stored)
            consumedAny = consumedAny || (owned && valueOp->hasAttr(OWNED_RESULT_CONSUMED_ATTR_NAME));
            return mlir::success();
        };

        std::function<mlir::LogicalResult(size_t)> storeFrom = [&](size_t index) -> mlir::LogicalResult {
            if (index + 1 == names.size())
            {
                return storeTo(names[index]);
            }

            auto nameValue = V(mlirGenStringValue(location, names[index], true));
            auto isName = builder.create<mlir_ts::LogicalBinaryOp>(
                location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken), keyString, nameValue);
            auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{}, isName, true);

            // the branches have their terminators already: the stores go before them
            builder.setInsertionPoint(ifOp.getThenRegion().front().getTerminator());
            if (mlir::failed(storeTo(names[index])))
            {
                return mlir::failure();
            }

            builder.setInsertionPoint(ifOp.getElseRegion().front().getTerminator());
            if (mlir::failed(storeFrom(index + 1)))
            {
                return mlir::failure();
            }

            builder.setInsertionPointAfter(ifOp);
            return mlir::success();
        };

        if (mlir::failed(storeFrom(0)))
        {
            return mlir::failure();
        }

        if (consumedAny)
        {
            valueOp->setAttr(OWNED_RESULT_CONSUMED_ATTR_NAME, builder.getUnitAttr());
        }

        return value;
    }

} // namespace mlirgen
} // namespace typescript
