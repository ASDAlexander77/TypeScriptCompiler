// Class declaration/member/vtable code generation methods of MLIRGenImpl (see MLIRGenImpl.h).

#include <deque>
#include "MLIRGenImpl.h"

namespace typescript
{
namespace mlirgen
{

    // A class field named by a number (`1 = 2`, `0.0 = 1`, `static 0 = 1`) is named by the string of its
    // digits, as a property key is: `this["1"]` and `C["0"]` reach it. Any other name is kept.
    static mlir::Attribute numericFieldNameAsString(mlir::Attribute fieldId, mlir::OpBuilder &builder)
    {
        if (auto intAttr = dyn_cast_or_null<mlir::IntegerAttr>(fieldId))
        {
            return builder.getStringAttr(std::to_string(intAttr.getValue().getSExtValue()));
        }

        if (auto floatAttr = dyn_cast_or_null<mlir::FloatAttr>(fieldId))
        {
            auto value = floatAttr.getValueAsDouble();
            if (value == static_cast<double>(static_cast<int64_t>(value)))
            {
                return builder.getStringAttr(std::to_string(static_cast<int64_t>(value)));
            }
        }

        return fieldId;
    }

    mlir::LogicalResult MLIRGenImpl::registerGenericClass(ClassLikeDeclaration classDeclarationAST, const GenContext &genContext)
    {
        auto name = className(classDeclarationAST, genContext);
        if (!name.empty())
        {
            auto namePtr = StringRef(name).copy(stringAllocator);
            auto fullNamePtr = getFullNamespaceName(namePtr);
            if (fullNameGenericClassesMap.count(fullNamePtr))
            {
                // already registered - but the registration itself typically happens during
                // Stages::Discovering (before addGenericClassDeclarationToExport's
                // isAddedToExport gate, which only actually emits once stage ==
                // Stages::SourceGeneration, will do anything) - retry the export step alone
                // using the existing GenericClassInfo rather than skipping it entirely.
                if (getExportModifier(classDeclarationAST))
                {
                    addGenericClassDeclarationToExport(fullNameGenericClassesMap.lookup(fullNamePtr));
                }

                return mlir::success();
            }

            llvm::SmallVector<TypeParameterDOM::TypePtr> typeParameters;
            if (mlir::failed(processTypeParameters(classDeclarationAST->typeParameters, typeParameters, genContext)))
            {
                return mlir::failure();
            }

            // register class
            GenericClassInfo::TypePtr newGenericClassPtr = std::make_shared<GenericClassInfo>();
            newGenericClassPtr->name = namePtr;
            newGenericClassPtr->fullName = fullNamePtr;
            newGenericClassPtr->typeParams = typeParameters;
            newGenericClassPtr->classDeclaration = classDeclarationAST;
            newGenericClassPtr->elementNamespace = currentNamespace;
            newGenericClassPtr->sourceFile = sourceFile;
            newGenericClassPtr->writtenIn = textOf(classDeclarationAST);
            newGenericClassPtr->fileName = mainSourceFileName;
            newGenericClassPtr->declaredInFunction =
            (genContext.funcOp && genContext.funcOp != genContext.rootStatementsFuncOp) || !lexicalFuncOps.empty();

            mlirGenClassType(newGenericClassPtr, genContext);

            getGenericClassesMap().insert({namePtr, newGenericClassPtr});
            fullNameGenericClassesMap.insert(fullNamePtr, newGenericClassPtr);

            // support dynamic loading: a generic class is never instantiated in this module
            // if nothing here uses it concretely, so mlirGen(ClassLikeDeclaration) never
            // reaches its own addClassDeclarationToExport call below (that only runs for a
            // SPECIALIZED instantiation, gated on genContext.typeParamsWithArgs being
            // non-empty) - the bare template needs to be exported here instead, the one
            // place every generic declaration passes through regardless of whether it is
            // ever instantiated locally.
            if (getExportModifier(classDeclarationAST))
            {
                addGenericClassDeclarationToExport(newGenericClassPtr);
            }

            return mlir::success();
        }

        return mlir::failure();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ClassDeclaration classDeclarationAST, const GenContext &genContext)
    {
        StringRef fullName;
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());

            auto [result, fullNameRet] = mlirGen(classDeclarationAST.as<ClassLikeDeclaration>(), genContext);
            if (mlir::failed(result))
            {
                return result;
            }

            fullName = fullNameRet;
        }

        // a class whose members read the locals around it: its name is a `const` holding the instance that stands for it,
        // with those locals in it, as `const C = class { ... }` would be (#2364)
        auto classInfo = fullName.empty() ? ClassInfo::TypePtr() : getClassInfoByFullName(fullName);
        if (!classInfo || !classInfo->holdsCaptures() || !classDeclarationAST->name || classDeclarationAST->typeParameters.size() > 0)
        {
            return mlir::success();
        }

        auto location = loc(classDeclarationAST);
        auto inFunction = genContext.funcOp && genContext.funcOp != genContext.rootStatementsFuncOp;
        if (!inFunction && !(genContext.funcOp && classInfo->inModuleBlock))
        {
            emitError(location) << TSLANG_CODE(20891) << "class '" << classInfo->name
                                << "' extends a class that reads locals of the function it is declared in, which a class of the module "
                                   "can't hold: write it as `const " << classInfo->name << " = class extends ...`";
            return mlir::failure();
        }

        auto standIn = mlirGenClassStandIn(location, classDeclarationAST.as<ClassLikeDeclaration>(), classInfo, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(standIn)
        auto standInValue = V(standIn);
        return mlir::success(!!registerVariable(
            location, classInfo->name, false, VariableType::Const,
            [&](mlir::Location, const GenContext &) -> TypeValueInitType {
                return {standInValue.getType(), standInValue, TypeProvided::No};
            },
            genContext));
    }

    // The names `node` reads that nothing in it declares: what it may capture. Not a type's, but for `typeof x`, nor a
    // member's (`p.next`, `{ next: p }`).
    static void collectFreeNames(Node node, const llvm::StringSet<> &bound, llvm::StringSet<> &found)
    {
        if (!node)
        {
            return;
        }

        auto kind = (SyntaxKind)node;
        auto visitChildren = [&](Node parent, const llvm::StringSet<> &names, Node except = undefined) {
            ts::FuncT<> visitNode = [&](Node child) -> Node {
                if (!(except && child == except))
                {
                    collectFreeNames(child, names, found);
                }

                return undefined;
            };
            ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> nodes) -> Node {
                for (auto child : nodes)
                {
                    collectFreeNames(child, names, found);
                }

                return undefined;
            };
            ts::forEachChild(parent, visitNode, visitArray);
        };

        if (kind >= SyntaxKind::FirstTypeNode && kind <= SyntaxKind::LastTypeNode && kind != SyntaxKind::ExpressionWithTypeArguments)
        {
            ts::VisitorAST typeQueries([&](Node child) {
                if (child == SyntaxKind::TypeQuery)
                {
                    Node queried = child.as<TypeQueryNode>()->exprName;
                    while (queried == SyntaxKind::QualifiedName)
                    {
                        queried = queried.as<QualifiedName>()->left;
                    }

                    if (queried == SyntaxKind::Identifier)
                    {
                        collectFreeNames(queried, bound, found);
                    }
                }
            });
            typeQueries.visit(node);
            return;
        }

        std::function<void(Node, llvm::StringSet<> &)> declare = [&](Node name, llvm::StringSet<> &names) {
            if (name == SyntaxKind::Identifier)
            {
                names.insert(MLIRHelper::getName(name.as<Identifier>()));
            }
            else if (name == SyntaxKind::ObjectBindingPattern)
            {
                for (auto element : name.as<ObjectBindingPattern>()->elements)
                {
                    declare(element->name, names);
                }
            }
            else if (name == SyntaxKind::ArrayBindingPattern)
            {
                for (auto element : name.as<ArrayBindingPattern>()->elements)
                {
                    if (element == SyntaxKind::BindingElement)
                    {
                        declare(element.as<BindingElement>()->name, names);
                    }
                }
            }
        };
        auto declareList = [&](Node list, llvm::StringSet<> &names) {
            if (list && list == SyntaxKind::VariableDeclarationList)
            {
                for (auto declaration : list.as<VariableDeclarationList>()->declarations)
                {
                    declare(declaration->name, names);
                }
            }
        };

        switch (kind)
        {
        case SyntaxKind::Identifier: {
            auto name = MLIRHelper::getName(node.as<Identifier>());
            if (!bound.contains(name))
            {
                found.insert(name);
            }

            return;
        }
        case SyntaxKind::PropertyAccessExpression:
            collectFreeNames(node.as<PropertyAccessExpression>()->expression, bound, found);
            return;
        case SyntaxKind::PropertyAssignment:
            if (node.as<PropertyAssignment>()->name == SyntaxKind::ComputedPropertyName)
            {
                collectFreeNames(node.as<PropertyAssignment>()->name, bound, found);
            }

            collectFreeNames(node.as<PropertyAssignment>()->initializer, bound, found);
            return;
        case SyntaxKind::PropertyDeclaration:
            if (node.as<PropertyDeclaration>()->name == SyntaxKind::ComputedPropertyName)
            {
                collectFreeNames(node.as<PropertyDeclaration>()->name, bound, found);
            }

            collectFreeNames(node.as<PropertyDeclaration>()->type, bound, found);
            collectFreeNames(node.as<PropertyDeclaration>()->initializer, bound, found);
            return;
        case SyntaxKind::VariableDeclaration: {
            auto declaration = node.as<VariableDeclaration>();
            if (declaration->name != SyntaxKind::Identifier)
            {
                collectFreeNames(declaration->name, bound, found);
            }

            collectFreeNames(declaration->type, bound, found);
            collectFreeNames(declaration->initializer, bound, found);
            return;
        }
        case SyntaxKind::BindingElement: {
            auto element = node.as<BindingElement>();
            if (element->propertyName == SyntaxKind::ComputedPropertyName)
            {
                collectFreeNames(element->propertyName, bound, found);
            }

            if (element->name != SyntaxKind::Identifier)
            {
                collectFreeNames(element->name, bound, found);
            }

            collectFreeNames(element->initializer, bound, found);
            return;
        }
        case SyntaxKind::LabeledStatement:
            collectFreeNames(node.as<LabeledStatement>()->statement, bound, found);
            return;
        case SyntaxKind::BreakStatement:
        case SyntaxKind::ContinueStatement:
        case SyntaxKind::InterfaceDeclaration:
        case SyntaxKind::TypeAliasDeclaration:
            return;
        case SyntaxKind::ArrowFunction:
        case SyntaxKind::FunctionExpression:
        case SyntaxKind::FunctionDeclaration:
        case SyntaxKind::MethodDeclaration:
        case SyntaxKind::Constructor:
        case SyntaxKind::GetAccessor:
        case SyntaxKind::SetAccessor: {
            auto function = node.as<FunctionLikeDeclarationBase>();
            llvm::StringSet<> names(bound);
            if (function->name && function->name == SyntaxKind::Identifier
                && (kind == SyntaxKind::FunctionExpression || kind == SyntaxKind::FunctionDeclaration))
            {
                declare(function->name, names);
            }

            for (auto parameter : function->parameters)
            {
                declare(parameter->name, names);
            }

            if (function->name && function->name == SyntaxKind::ComputedPropertyName)
            {
                collectFreeNames(function->name, bound, found);
            }

            for (auto parameter : function->parameters)
            {
                if (parameter->name != SyntaxKind::Identifier)
                {
                    collectFreeNames(parameter->name, names, found);
                }

                collectFreeNames(parameter->type, names, found);
                collectFreeNames(parameter->initializer, names, found);
            }

            collectFreeNames(function->type, names, found);
            collectFreeNames(function->body, names, found);
            return;
        }
        case SyntaxKind::ClassDeclaration:
        case SyntaxKind::ClassExpression: {
            auto classLike = node.as<ClassLikeDeclaration>();
            llvm::StringSet<> names(bound);
            if (classLike->name)
            {
                declare(classLike->name, names);
            }

            for (auto &heritageClause : classLike->heritageClauses)
            {
                if (heritageClause->token == SyntaxKind::ExtendsKeyword)
                {
                    for (auto &extendingType : heritageClause->types)
                    {
                        collectFreeNames(extendingType->expression, bound, found);
                    }
                }
            }

            for (auto &member : classLike->members)
            {
                collectFreeNames(member, names, found);
            }

            return;
        }
        case SyntaxKind::Block:
        case SyntaxKind::CaseBlock: {
            llvm::StringSet<> names(bound);
            auto declareStatements = [&](auto &statements) {
                for (auto &statement : statements)
                {
                    if (statement == SyntaxKind::VariableStatement)
                    {
                        declareList(statement.template as<VariableStatement>()->declarationList, names);
                    }
                    else if (statement == SyntaxKind::FunctionDeclaration)
                    {
                        declare(statement.template as<FunctionDeclaration>()->name, names);
                    }
                    else if (statement == SyntaxKind::ClassDeclaration && statement.template as<ClassDeclaration>()->name)
                    {
                        declare(statement.template as<ClassDeclaration>()->name, names);
                    }
                }
            };
            if (kind == SyntaxKind::Block)
            {
                declareStatements(node.as<ts::Block>()->statements);
            }
            else
            {
                for (auto &clause : node.as<CaseBlock>()->clauses)
                {
                    declareStatements(clause->statements);
                }
            }

            visitChildren(node, names);
            return;
        }
        case SyntaxKind::ForStatement:
        case SyntaxKind::ForOfStatement:
        case SyntaxKind::ForInStatement: {
            llvm::StringSet<> names(bound);
            declareList(kind == SyntaxKind::ForStatement     ? node.as<ForStatement>()->initializer.as<Node>()
                        : kind == SyntaxKind::ForOfStatement ? node.as<ForOfStatement>()->initializer.as<Node>()
                                                             : node.as<ForInStatement>()->initializer.as<Node>(),
                        names);
            visitChildren(node, names);
            return;
        }
        case SyntaxKind::CatchClause: {
            llvm::StringSet<> names(bound);
            if (auto declaration = node.as<CatchClause>()->variableDeclaration)
            {
                declare(declaration->name, names);
            }

            visitChildren(node, names);
            return;
        }
        default:
            visitChildren(node, bound);
            return;
        }
    }

    // The locals of the function a class is declared in that its instance members read (ClassInfo::capturedVars), found
    // before the class is laid out: they are a field of it (#2364). A generic class is made where it is used, a @value one is
    // copied, and a @cpp one is laid out as C++ does: those can't hold them (error 20519 where a member reads one).
    void MLIRGenImpl::findClassCaptures(ClassLikeDeclaration classDeclarationAST, ClassInfo::TypePtr classInfo, const GenContext &genContext)
    {
        classInfo->capturedVars.clear();
        auto inFunction = genContext.funcOp && genContext.funcOp != genContext.rootStatementsFuncOp;
        if ((!inFunction && !classInfo->inModuleBlock) || classDeclarationAST->typeParameters.size() > 0 || classInfo->isDeclaration
            || classInfo->isStatic || classInfo->isValue || classInfo->isCppVTable || classInfo->isImport || classInfo->isDynamicImport)
        {
            return;
        }

        llvm::StringSet<> bound;
        if (classDeclarationAST->name)
        {
            bound.insert(MLIRHelper::getName(classDeclarationAST->name));
        }

        llvm::StringSet<> names;
        for (auto &member : classDeclarationAST->members)
        {
            if (!hasModifier(member, SyntaxKind::StaticKeyword) && member != SyntaxKind::ClassStaticBlockDeclaration
                && member != SyntaxKind::IndexSignature)
            {
                collectFreeNames(member, bound, names);
            }
        }

        std::function<void(StringRef)> capture = [&](StringRef name) {
            auto value = symbolTable.lookup(name);
            if (!value.first || !value.second)
            {
                // a function declared in that function, with captures of its own: what it reads is read by the member calling it
                for (auto inNamespace = currentNamespace; inNamespace; inNamespace = inNamespace->parentNamespace)
                {
                    auto function = inNamespace->functionMap.find(name);
                    if (function == inNamespace->functionMap.end())
                    {
                        continue;
                    }

                    if (auto captured = getCaptureVarsMap().find(function->getValue().name); captured != getCaptureVarsMap().end())
                    {
                        for (auto &capturedVar : captured->getValue())
                        {
                            if (!classInfo->capturedVars.contains(capturedVar.getKey()) && capturedVar.getKey() != name)
                            {
                                capture(capturedVar.getKey());
                            }
                        }
                    }

                    return;
                }

                return;
            }

            // as a closure's (resolveIdentifierAsVariable)
            auto valueRegion = value.first.getParentRegion();
            if (!valueRegion || !valueRegion->getParentOp() || value.second->getIgnoreCapturing() || isGenericFunctionReference(value.first))
            {
                return;
            }

            if (!lexicalFuncOps.empty()
                && (isa<mlir_ts::FuncOp>(valueRegion->getParentOp()) || valueRegion->getParentOp()->getParentOfType<mlir_ts::FuncOp>()))
            {
                auto holds = [&](mlir_ts::FuncOp funcOp) {
                    return funcOp && funcOp.getCallableRegion() && funcOp.getCallableRegion()->isAncestor(valueRegion);
                };
                if (llvm::none_of(lexicalFuncOps, holds) && !holds(genContext.funcOp) && !holds(genContext.rootStatementsFuncOp))
                {
                    return;
                }
            }

            auto variable = value.second;
            if (variable->getNarrowedVariable())
            {
                // (a module's is no local to capture)
                if (variable->getNarrowedVariable()->getAssignedByCalls())
                {
                    return;
                }

                variable = variable->getNarrowedVariable();
            }
            else if (auto widened = closureWidenedNarrowing(name, value.first))
            {
                variable = widened->second;
            }

            // (-mm=own: a `let` nothing writes is held as a `const` is, a copy)
            if (compileOptions.memoryModel == MemoryModelOwn && variable->getCaptureByReference() && inFunction && !assignedNamesStack.empty()
                && llvm::none_of(assignedNamesStack, [&](auto &assigned) { return assigned && assigned->contains(name); }))
            {
                variable = std::make_shared<VariableDeclarationDOM>(*variable);
                variable->setCaptureByValue();
            }

            classInfo->capturedVars.insert({variable->getName(), variable});
        };

        for (auto &name : names)
        {
            capture(name.getKey());
        }
    }

    // What `member`, an instance member of a class, reads of the locals its instance holds; null for none
    llvm::StringMap<ts::VariableDeclarationDOM::TypePtr> *MLIRGenImpl::capturesOfClassMember(FunctionLikeDeclarationBase member,
                                                                                            const GenContext &genContext)
    {
        auto kind = (SyntaxKind)member;
        auto classType = dyn_cast_or_null<mlir_ts::ClassType>(genContext.thisType);
        if (!classType || hasModifier(member, SyntaxKind::StaticKeyword)
            || (kind != SyntaxKind::MethodDeclaration && kind != SyntaxKind::Constructor && kind != SyntaxKind::GetAccessor
                && kind != SyntaxKind::SetAccessor))
        {
            return nullptr;
        }

        // (the compiler's own: `.instanceOf`, `.new`)
        if (member->name && member->name == SyntaxKind::Identifier && StringRef(MLIRHelper::getName(member->name.as<Identifier>())).starts_with("."))
        {
            return nullptr;
        }

        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        return classInfo && !classInfo->capturedVars.empty() ? &classInfo->capturedVars : nullptr;
    }

    // -mm=own: `instance..captured.name = value`, the value given as to any field: a string is copied, an object is the
    // instance's
    mlir::LogicalResult MLIRGenImpl::setClassCaptureField(mlir::Location location, mlir::Value instance, StringRef name, Expression value,
                                                          mlir::Value from, const GenContext &genContext)
    {
        SymbolTableScopeT varScope(symbolTable);
        for (auto [declaredName, declaredValue] : {std::make_pair(".captures_to", instance), std::make_pair(".captures_from", from)})
        {
            if (declaredValue)
            {
                auto varDecl = std::make_shared<VariableDeclarationDOM>(declaredName, declaredValue.getType(), location);
                varDecl->setIgnoreCapturing();
                DECLARE(varDecl, declaredValue);
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto assignment = nf.createBinaryExpression(nf.createPropertyAccessExpression(nf.createIdentifier(S(".captures_to")),
                                                                                      nf.createIdentifier(stows(ownCaptureField(name)))),
                                                    nf.createToken(SyntaxKind::EqualsToken), value);
        MLIRLocationGuard vgLoc(overwriteLoc);
        overwriteLoc = location;
        auto result = mlirGen(assignment.as<Expression>(), genContext);
        EXIT_IF_FAILED(result)
        return mlir::success();
    }

    // `to`, a new instance of the class, holds the locals `from`, an instance of it (or of a class extending it), does
    mlir::LogicalResult MLIRGenImpl::copyClassCaptures(mlir::Location location, ClassInfo::TypePtr classInfo, mlir::Value from,
                                                       mlir::Value to, const GenContext &genContext)
    {
        MLIRCodeLogic mcl(builder, compileOptions);
        auto captured = MLIRHelper::TupleFieldName(CAPTURED_NAME, builder.getContext());
        for (auto info = classInfo; info; info = info->baseClasses.empty() ? ClassInfo::TypePtr() : info->baseClasses.front())
        {
            if (info->capturedVars.empty())
            {
                continue;
            }

            CAST_A(fromValue, location, info->classType, from, genContext);
            CAST_A(toValue, location, info->classType, to, genContext);
            if (compileOptions.memoryModel == MemoryModelOwn)
            {
                NodeFactory nf(NodeFactoryFlags::None);
                for (auto &item : info->capturedVars)
                {
                    auto name = item.getValue()->getName();
                    auto held = nf.createPropertyAccessExpression(nf.createIdentifier(S(".captures_from")),
                                                                  nf.createIdentifier(stows(ownCaptureField(name))));
                    if (mlir::failed(setClassCaptureField(location, toValue, name, held, fromValue, genContext)))
                    {
                        return mlir::failure();
                    }
                }

                continue;
            }

            auto box = mlirGenPropertyAccessExpression(location, fromValue, captured, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(box)
            auto boxValue = V(box);
            auto field = mlirGenPropertyAccessExpression(location, toValue, captured, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(field)
            // the instance is an owner of the box
            if (compileOptions.tracksOwnership())
            {
                builder.create<mlir_ts::RetainCellOp>(location, boxValue);
            }

            builder.create<mlir_ts::StoreOp>(location, boxValue, mcl.GetReferenceFromValue(location, V(field)));
        }

        return mlir::success();
    }

    // The instance `new C()` takes the locals from: the one standing for the class, which `C` names, or, in a member of the
    // class itself, `this`
    ValueOrLogicalResult MLIRGenImpl::classCapturesHolder(mlir::Location location, ClassInfo::TypePtr classInfo, mlir::Value value,
                                                          const GenContext &genContext)
    {
        if (!value.getDefiningOp<mlir_ts::ClassRefOp>())
        {
            return value;
        }

        // (the variable `this`: an arrow given to a generic function is made with no `this` type in its context)
        auto thisVariable = symbolTable.lookup(THIS_NAME);
        if (auto thisType = thisVariable.first ? dyn_cast<mlir_ts::ClassType>(thisVariable.second->getType()) : mlir_ts::ClassType())
        {
            auto thisInfo = getClassInfoByFullName(thisType.getName().getValue());
            if (thisInfo && (thisInfo == classInfo || thisInfo->isOrDerivesFrom(classInfo.get())))
            {
                if (auto thisValue = resolveIdentifier(location, THIS_NAME, genContext);
                    thisValue && isa<mlir_ts::ClassType>(thisValue.getType()) && !thisValue.getDefiningOp<mlir_ts::ClassRefOp>())
                {
                    return thisValue;
                }
            }
        }

        emitError(location) << TSLANG_CODE(20892) << "class '" << classInfo->name
                            << "' reads locals of the function it is declared in, which are not known here: it is used before its "
                               "declaration, or in a static member of its own";
        return mlir::failure();
    }

    // The instance that stands for a class, where the class is written: allocated, with its vtable and the locals its members
    // read; its constructor is not run
    ValueOrLogicalResult MLIRGenImpl::mlirGenClassStandIn(mlir::Location location, ClassLikeDeclaration classDeclarationAST,
                                                          ClassInfo::TypePtr classInfo, const GenContext &genContext)
    {
        MLIRCodeLogic mcl(builder, compileOptions);

        // the base's are its own value's: `class D extends C`, `class extends mk("a")`
        mlir::Value baseHolder;
        auto baseInfo = classInfo->baseClasses.empty() ? ClassInfo::TypePtr() : classInfo->baseClasses.front();
        if (baseInfo && baseInfo->holdsCaptures())
        {
            for (auto &heritageClause : classDeclarationAST->heritageClauses)
            {
                if (heritageClause->token == SyntaxKind::ExtendsKeyword)
                {
                    auto base = mlirGen(heritageClause->types.front(), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(base)
                    auto holder = classCapturesHolder(location, baseInfo, V(base), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(holder)
                    baseHolder = V(holder);
                }
            }
        }

        auto own = compileOptions.memoryModel == MemoryModelOwn;
        for (auto &item : classInfo->capturedVars)
        {
            // (one variable of the function and of every instance: nothing would be its owner)
            if (own && item.getValue()->getCaptureByReference())
            {
                emitError(location) << TSLANG_CODE(20894) << "a member of class '" << classInfo->name << "' reads '" << item.getKey()
                                    << "', a local of the function the class is declared in that is written: under -mm=own the instances "
                                       "hold copies of the function's locals, so only one nothing writes can be read (hold it in a field "
                                       "of an object)";
                return mlir::failure();
            }
        }

        mlir::Value box;
        if (!classInfo->capturedVars.empty() && !own)
        {
            SmallVector<mlir::Value> capturedValues;
            if (mlir::failed(mlirGenResolveCapturedVars(location, classInfo->capturedVars, capturedValues, genContext)))
            {
                return mlir::failure();
            }

            auto created = mlirGenCreateCapture(location, mcl.CaptureType(classInfo->capturedVars), capturedValues, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(created)
            box = V(created);
        }

        auto standIn = NewClassInstanceLogicAsOp(location, classInfo, false, genContext);
        if (auto *definingOp = standIn.getDefiningOp())
        {
            definingOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        }

        if (box)
        {
            if (compileOptions.tracksOwnership())
            {
                builder.create<mlir_ts::RetainCellOp>(location, box);
            }

            auto field = mlirGenPropertyAccessExpression(
                location, standIn, MLIRHelper::TupleFieldName(CAPTURED_NAME, builder.getContext()), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(field)
            builder.create<mlir_ts::StoreOp>(location, box, mcl.GetReferenceFromValue(location, V(field)));
        }

        if (own)
        {
            NodeFactory nf(NodeFactoryFlags::None);
            for (auto &item : classInfo->capturedVars)
            {
                Expression value = nf.createIdentifier(stows(item.getKey().str()));
                // (a copy: the function goes on using its own)
                // (a const text, `const k = "s"`, is made again: a copy is a string, no value of the field's type "s", #2761)
                auto literalType = dyn_cast<mlir_ts::LiteralType>(item.getValue()->getType());
                if (auto text = literalType ? dyn_cast<mlir::StringAttr>(literalType.getValue()) : mlir::StringAttr())
                {
                    value = nf.createStringLiteral(stows(text.getValue().str()));
                }
                else if (isa<mlir_ts::StringType>(mth.stripLiteralType(item.getValue()->getType())))
                {
                    value = nf.createBinaryExpression(nf.createStringLiteral(S("")), nf.createToken(SyntaxKind::PlusToken), value);
                }

                if (mlir::failed(setClassCaptureField(location, standIn, item.getValue()->getName(), value, mlir::Value(), genContext)))
                {
                    return mlir::failure();
                }
            }
        }

        if (baseHolder && mlir::failed(copyClassCaptures(location, baseInfo, baseHolder, standIn, genContext)))
        {
            return mlir::failure();
        }

        return standIn;
    }

    // `static create<T extends A>(this: new (n: string) => T, n: string): T { return new this(n); }`: the class it is called
    // on is given as a parameter, `create(.class: new (n: string) => T, n: string)`, and `B.create("q")` is `B.create(B, "q")`
    // (staticCallGivenClass): T is B. Bound as `this`, T was the class that declares it (#2225), and an abstract one's
    // `new this(n)` did not compile (#2241)
    void MLIRGenImpl::nameClassGivenAsThis(ClassLikeDeclaration classDeclarationAST, const GenContext &genContext)
    {
        for (auto &classMember : classDeclarationAST->members)
        {
            if (classMember != SyntaxKind::MethodDeclaration || !hasModifier(classMember, SyntaxKind::StaticKeyword))
            {
                continue;
            }

            auto method = classMember.as<MethodDeclaration>();
            if (method->parameters.size() == 0)
            {
                continue;
            }

            auto parameter = method->parameters.front();
            if (parameter->name != SyntaxKind::Identifier || parameter->type != SyntaxKind::ConstructorType)
            {
                continue;
            }

            auto parameterName = MLIRHelper::getName(parameter->name.as<Identifier>());
            if (parameterName == THIS_NAME)
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto name = nf.createIdentifier(convertUTF8toWide(CLASS_GIVEN_NAME));
                name->pos = parameter->name->pos;
                name->_end = parameter->name->_end;
                parameter->name = name;
            }
            else if (parameterName != CLASS_GIVEN_NAME)
            {
                continue;
            }

            auto methodName = MLIRHelper::getName(method->name);
            staticsGivenClassNames.insert(methodName);
            staticsGivenClass.insert((getFullNamespaceName(className(classDeclarationAST, genContext)) + "." + methodName).str());
        }
    }

    // `B.create("q")` of such a method: `B.create(B, "q")`
    CallExpression MLIRGenImpl::staticCallGivenClass(CallExpression callExpression, const GenContext &genContext)
    {
        Node callee = stripParentheses(callExpression->expression);
        if (staticsGivenClassNames.empty() || callee != SyntaxKind::PropertyAccessExpression)
        {
            return CallExpression();
        }

        // (made here already: its first argument is the callee's own class)
        auto access = callee.as<PropertyAccessExpression>();
        auto methodName = MLIRHelper::getName(access->name);
        if (!staticsGivenClassNames.contains(methodName)
            || (callExpression->arguments.size() > 0
                && static_cast<const void *>(callExpression->arguments.front().operator->())
                       == static_cast<const void *>(access->expression.operator->())))
        {
            return CallExpression();
        }

        auto givenClass = false;
        std::function<bool(ClassInfo::TypePtr)> takesClass = [&](ClassInfo::TypePtr classInfo) {
            auto name = StringRef(classInfo->fullName).take_until([](char c) { return c == '<'; });
            return staticsGivenClass.contains((name + "." + methodName).str())
                || llvm::any_of(classInfo->baseClasses, [&](auto &base) { return takesClass(base); });
        };
        evaluate(access->expression, [&](mlir::Value value) {
            auto classType = dyn_cast<mlir_ts::ClassType>(value.getType());
            auto classInfo = classType && value.getDefiningOp<mlir_ts::ClassRefOp>()
                ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
            givenClass = classInfo && takesClass(classInfo);
        }, genContext);
        if (!givenClass)
        {
            return CallExpression();
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Expression> callArguments;
        callArguments.push_back(access->expression);
        for (auto &argument : callExpression->arguments)
        {
            callArguments.push_back(argument);
        }

        auto call = nf.createCallExpression(callExpression->expression, callExpression->typeArguments, callArguments).as<CallExpression>();
        call->pos = callExpression->pos;
        call->_end = callExpression->_end;
        call->parent = callExpression->parent;
        return call;
    }

    // Members named by a key known only at run time (`class Holder { [fieldName]() { ... } }`, `static [k] = 1`): not
    // members of the class's layout, but entries of one table per class (USER 2026-11-25), its static `.dyn` (a
    // name no program can write), an ObjectDictionary<any> a static block of the class fills. A method is an entry
    // holding the function (its `this` is not the object). A key read at run time (`h[k]`) finds them after the
    // class's own members (makeAnyKeysAdapter); `h.f1` does not, as tsc types them only through an index signature.
    // A field declared with a type only has nothing to hold; one given a value per object, or an accessor, stays
    // the error it was ("a computed property name must be a constant", TSLANG 191).
    void MLIRGenImpl::lowerRunTimeNamedMembers(ClassLikeDeclaration classDeclarationAST, const GenContext &genContext)
    {
        if (!classDeclarationAST->name || !getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME))
        {
            return;
        }

        auto isRunTimeName = [&](Node name) {
            if (!name || name != SyntaxKind::ComputedPropertyName)
            {
                return false;
            }

            auto expression = name.as<ComputedPropertyName>()->expression;
            if (!wellKnownSymbolName(expression).empty() || computedNameConstants.lookup(name.as<ComputedPropertyName>().operator->()))
            {
                return false;
            }

            auto keyType = evaluate(expression, genContext);
            return isRunTimeKeyType(keyType, false);
        };

        NodeFactory nf(NodeFactoryFlags::None);
        auto className = MLIRHelper::getName(classDeclarationAST->name);
        auto dynName = [&]() { return nf.createIdentifier(S(".dyn")); };
        NodeArray<Statement> fills;
        NodeArray<ClassElement> kept;
        auto changed = false;
        for (auto member : classDeclarationAST->members)
        {
            Node name;
            Expression value;
            auto drop = false;
            if (member == SyntaxKind::MethodDeclaration)
            {
                auto method = member.as<MethodDeclaration>();
                name = method->name;
                if (method->body && isRunTimeName(name))
                {
                    ModifiersArray modifiers;
                    auto function = nf.createFunctionExpression(modifiers, method->asteriskToken, undefined, method->typeParameters,
                                                                method->parameters, method->type, method->body);
                    function->pos = method->pos;
                    function->_end = method->_end;
                    value = function;
                }
            }
            else if (member == SyntaxKind::PropertyDeclaration)
            {
                auto property = member.as<PropertyDeclaration>();
                name = property->name;
                if (isRunTimeName(name))
                {
                    if (!property->initializer)
                    {
                        drop = true;
                    }
                    else if (hasModifier(member, SyntaxKind::StaticKeyword))
                    {
                        value = property->initializer;
                    }
                }
            }

            if (!value && !drop)
            {
                kept.push_back(member);
                continue;
            }

            changed = true;
            if (value)
            {
                auto table = nf.createPropertyAccessExpression(nf.createIdentifier(convertUTF8toWide(className)), dynName());
                auto entry = nf.createElementAccessExpression(table, name.as<ComputedPropertyName>()->expression);
                auto assignment = nf.createBinaryExpression(entry, nf.createToken(SyntaxKind::EqualsToken), value);
                auto statement = nf.createExpressionStatement(assignment);
                for (Node node : {Node(table), Node(entry), Node(assignment), Node(statement)})
                {
                    node->pos = member->pos;
                    node->_end = member->_end;
                }

                fills.push_back(statement);
            }
        }

        if (!changed)
        {
            return;
        }

        // `static .dyn: ObjectDictionary<any>;` and `static { Holder..dyn = new ObjectDictionary<any>(); Holder..dyn[k] = ...; }`
        // (made in the block: a static field's object initializer runs after the class's static blocks)
        auto dictionaryName = [&]() { return nf.createIdentifier(S(OBJECT_DICTIONARY_CLASS_NAME)); };
        NodeArray<TypeNode> anyArgument;
        anyArgument.push_back(nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>());
        NodeArray<Expression> noArguments;
        auto tableType = nf.createTypeReferenceNode(dictionaryName(), anyArgument);
        auto tableValue = nf.createNewExpression(dictionaryName(), anyArgument, noArguments);
        auto tableRef = nf.createPropertyAccessExpression(nf.createIdentifier(convertUTF8toWide(className)), dynName());
        auto makeTable = nf.createExpressionStatement(nf.createBinaryExpression(tableRef, nf.createToken(SyntaxKind::EqualsToken), tableValue));
        fills.insert(fills.begin(), makeTable);
        NodeArray<ModifierLike> staticModifiers;
        staticModifiers.push_back(nf.createToken(SyntaxKind::StaticKeyword));
        auto tableDeclaration = nf.createPropertyDeclaration(staticModifiers, dynName(), undefined, tableType, undefined);
        auto fillBlock = nf.createClassStaticBlockDeclaration(nf.createBlock(fills, true));
        for (Node node : {Node(tableType), Node(tableValue), Node(tableRef), Node(makeTable), Node(tableDeclaration), Node(fillBlock)})
        {
            node->pos = classDeclarationAST->pos;
            node->_end = classDeclarationAST->pos;
        }

        tableDeclaration->parent = classDeclarationAST;
        fillBlock->parent = classDeclarationAST;
        kept.push_back(tableDeclaration);
        kept.push_back(fillBlock);
        classDeclarationAST->members = kept;
    }

    // A class's string index signature with nothing behind it (`class Registry { [key: string]: unknown; }`): its
    // entries are kept per object, in an ObjectDictionary<T> of its own (`.entries`, a name no program can write), which
    // the class's indexer - its `get` and `set` - reads and writes. `r["a"] = 1` was "property does not have an index set
    // accessor" (#1876). A class with a `get` or a `set` of its own, a declaration, and the default library's own classes
    // keep what they had.
    void MLIRGenImpl::lowerStringIndexSignatureStorage(ClassLikeDeclaration classDeclarationAST, const GenContext &genContext)
    {
        if (isGeneratingDefaultLib() || !getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME)
            || (classDeclarationAST->flags & NodeFlags::Ambient) == NodeFlags::Ambient
            || hasModifier(classDeclarationAST, SyntaxKind::DeclareKeyword))
        {
            return;
        }

        auto entriesName = S(".entries");
        TypeNode valueType;
        Node signatureNode;
        for (auto member : classDeclarationAST->members)
        {
            auto memberName = member->name ? MLIRHelper::getName(member->name) : std::string();
            if (memberName == INDEX_ACCESS_GET_FIELD_NAME || memberName == INDEX_ACCESS_SET_FIELD_NAME
                || memberName == ".entries")
            {
                // (made already: a generic class's AST is the one of each of its instantiations)
                return;
            }

            if (member == SyntaxKind::IndexSignature && !hasModifier(member, SyntaxKind::StaticKeyword))
            {
                auto indexSignature = member.as<IndexSignatureDeclaration>();
                if (indexSignature->parameters.size() == 1 && indexSignature->parameters.front()->type
                    && indexSignature->parameters.front()->type == SyntaxKind::StringKeyword && indexSignature->type)
                {
                    if (valueType)
                    {
                        return;
                    }

                    valueType = indexSignature->type;
                    signatureNode = member;
                }
                else
                {
                    // (a number index, `[i: number]: T`, has its own `get`/`set` to write)
                    return;
                }
            }
        }

        if (!valueType)
        {
            return;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto dictionaryName = [&]() { return nf.createIdentifier(S(OBJECT_DICTIONARY_CLASS_NAME)); };
        auto typeArguments = [&]() {
            NodeArray<TypeNode> arguments;
            arguments.push_back(valueType);
            return arguments;
        };
        auto entries = [&]() {
            return nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), nf.createIdentifier(entriesName));
        };
        auto keyParameter = [&]() {
            return nf.createParameterDeclaration(undefined, undefined, nf.createIdentifier(S("key")), undefined,
                                                 nf.createToken(SyntaxKind::StringKeyword).as<TypeNode>());
        };

        NodeArray<Expression> noArguments;
        NodeArray<ModifierLike> privateModifiers;
        privateModifiers.push_back(nf.createToken(SyntaxKind::PrivateKeyword));
        auto storage = nf.createPropertyDeclaration(privateModifiers, nf.createIdentifier(entriesName), undefined,
                                                    nf.createTypeReferenceNode(dictionaryName(), typeArguments()),
                                                    nf.createNewExpression(dictionaryName(), typeArguments(), noArguments));

        // get(key: string): T { return <T>this..entries[key]; }
        // (a dictionary's `.get` outside its own methods is its entry "get": its entries are read by key)
        auto getCall = nf.createElementAccessExpression(entries(), nf.createIdentifier(S("key")));
        NodeArray<Statement> getStatements;
        getStatements.push_back(nf.createReturnStatement(nf.createTypeAssertion(valueType, getCall)));
        NodeArray<ParameterDeclaration> getParameters;
        getParameters.push_back(keyParameter());
        NodeArray<ModifierLike> noModifiers;
        auto getMethod = nf.createMethodDeclaration(noModifiers, undefined, nf.createIdentifier(S(INDEX_ACCESS_GET_FIELD_NAME)),
                                                    undefined, undefined, getParameters, valueType,
                                                    nf.createBlock(getStatements, true));

        // set(key: string, value: T) { this..entries[key] = value; }
        auto setCall = nf.createBinaryExpression(nf.createElementAccessExpression(entries(), nf.createIdentifier(S("key"))),
                                                 nf.createToken(SyntaxKind::EqualsToken), nf.createIdentifier(S("value")));
        NodeArray<Statement> setStatements;
        setStatements.push_back(nf.createExpressionStatement(setCall));
        NodeArray<ParameterDeclaration> setParameters;
        setParameters.push_back(keyParameter());
        setParameters.push_back(nf.createParameterDeclaration(undefined, undefined, nf.createIdentifier(S("value")), undefined, valueType));
        auto setMethod = nf.createMethodDeclaration(noModifiers, undefined, nf.createIdentifier(S(INDEX_ACCESS_SET_FIELD_NAME)),
                                                    undefined, undefined, setParameters, undefined,
                                                    nf.createBlock(setStatements, true));

        NodeArray<ClassElement> members;
        for (auto member : classDeclarationAST->members)
        {
            members.push_back(member);
        }

        // (said at the signature: under -mm=own an entry of a heap type is a borrow `get` can't give back)
        for (Node node : {Node(storage), Node(getMethod), Node(setMethod)})
        {
            node->pos = signatureNode->pos;
            node->_end = signatureNode->_end;
            node->parent = classDeclarationAST;
        }

        members.push_back(storage);
        members.push_back(getMethod);
        members.push_back(setMethod);
        classDeclarationAST->members = members;
    }

    // `@log m() {}` of a function `log` of the program: it was never called, and nothing said so (#2182). The decorators
    // here are the compiler's own marks (`@final`, `@dllexport`), whose names no function has
    mlir::LogicalResult MLIRGenImpl::checkDecoratorFunctions(ClassLikeDeclaration classDeclarationAST, const GenContext &genContext)
    {
        if (isGeneratingDefaultLib() || genContext.allowPartialResolve)
        {
            return mlir::success();
        }

        // the compiler's own (`@dictionary class ...`), a function of the program named so or not
        static const llvm::StringSet<> known{
                "atomic", "borrows", "boxed", "cdecl", "copies", "cpp", "cppname", "cppnontrivial", "cppvtable",
                "destructor", "dictionary", "dllexport", "dllimport", "dllname", "dynamic", "final", "gpu",
                "immortalizes", "inline", "invariant", "keeps", "kernel", "lends", "linkname", "nodrops", "noinline",
                "nontemporal", "npu", "optnone", "owned", "record", "sharedElements", "sharesElements", "slot", "static",
                "stdcall", "used", "value", "varargs", "virtual", "volatile", "vtablesize", "weak"};

        auto result = mlir::success();
        auto check = [&](Node node) {
            for (auto modifier : node->modifiers)
            {
                if (modifier != SyntaxKind::Decorator)
                {
                    continue;
                }

                auto decorator = modifier.as<Decorator>()->expression;
                if (decorator == SyntaxKind::CallExpression)
                {
                    decorator = decorator.as<CallExpression>()->expression;
                }

                if (decorator != SyntaxKind::Identifier)
                {
                    continue;
                }

                auto name = MLIRHelper::getName(decorator.as<Identifier>());
                auto isFunction = [&]() {
                    if (known.contains(name))
                    {
                        return false;
                    }

                    if (auto variable = symbolTable.lookup(name).first)
                    {
                        auto refType = dyn_cast<mlir_ts::RefType>(variable.getType());
                        return mth.isAnyFunctionType(refType ? refType.getElementType() : variable.getType());
                    }

                    return getFunctionMap().count(name) > 0 || getGenericFunctionMap().count(name) > 0
                        || (getGlobalsMap().count(name) > 0 && mth.isAnyFunctionType(getGlobalsMap().lookup(name)->getType()));
                };
                if (isFunction())
                {
                    emitError(loc(modifier)) << TSLANG_CODE(20887) << "decorator functions are not supported: '" << name
                                             << "' would never be called. Call it, or wrap the method in it, where the class is used";
                    result = mlir::failure();
                }
            }
        };

        check(classDeclarationAST);
        for (auto &member : classDeclarationAST->members)
        {
            check(member);
        }

        return result;
    }

    std::pair<mlir::LogicalResult, mlir::StringRef> MLIRGenImpl::mlirGen(ClassLikeDeclaration classDeclarationAST,
                                                            const GenContext &genContext)
    {
        // a class of the program named as one of the default library (`class Map<K, V>`, `class ErrorEvent`): both
        // are one name in one namespace, which the library's own code and its DLL's symbols use too. It is an error,
        // not the library's class taking the program's place unannounced (#1417)
        if (genContext.typeParamsWithArgs.size() == 0 && classDeclarationAST->name)
        {
            // (a module's class too: what the compiler makes of the library's by name looks in the module as well)
            auto fullName = withoutModuleNames(getFullNamespaceName(className(classDeclarationAST, genContext)));
            if (isGeneratingDefaultLib())
            {
                defaultLibClassNames.insert(fullName);
            }
            else if (defaultLibClassNames.contains(fullName))
            {
                emitError(loc(classDeclarationAST->name)) << TSLANG_CODE(20383)
                    << "class '" << fullName
                    << "' is a class of the default library, which a program's class cannot be named as: give it "
                       "another name";
                return {mlir::failure(), ""};
            }
        }

        if (mlir::failed(checkDecoratorFunctions(classDeclarationAST, genContext)))
        {
            return {mlir::failure(), ""};
        }

        nameClassGivenAsThis(classDeclarationAST, genContext);

        // do not proceed for Generic Interfaces for declaration
        auto isGenericClass = classDeclarationAST->typeParameters.size() > 0;
        if (isGenericClass && genContext.typeParamsWithArgs.size() == 0)
        {
            // a value is one layout: each instantiation would be another type to copy
            auto isValueClass = false;
            iterateDecorators(classDeclarationAST, genContext, [&](StringRef name, SmallVector<StringRef> args) {
                isValueClass = isValueClass || name == VALUE_DECORATOR;
            });
            if (isValueClass)
            {
                emitError(loc(classDeclarationAST)) << TSLANG_CODE(20384) << "@" VALUE_DECORATOR " class '"
                                                    << MLIRHelper::getName(classDeclarationAST->name)
                                                    << "' cannot have type parameters";
                return {mlir::failure(), ""};
            }

            return {registerGenericClass(classDeclarationAST, genContext), ""};
        }

        lowerRunTimeNamedMembers(classDeclarationAST, genContext);
        lowerStringIndexSignatureStorage(classDeclarationAST, genContext);

        auto newClassPtr = mlirGenClassInfo(classDeclarationAST, genContext);
        if (!newClassPtr)
        {
            return {mlir::failure(), ""};
        }

        newClassPtr->inModuleBlock = newClassPtr->inModuleBlock
            || (classDeclarationAST->internalFlags & InternalFlags::InModuleBlock) == InternalFlags::InModuleBlock;

        // an abstract class is there to be extended, and a C++ binding is called through the C++
        // vtable: neither can be @final
        if (newClassPtr->isFinal && (newClassPtr->isAbstract || newClassPtr->isCppVTable))
        {
            emitError(loc(classDeclarationAST)) << TSLANG_CODE(20385)
                << "class '" << newClassPtr->name << "' cannot be both @" FINAL_DECORATOR " and "
                << (newClassPtr->isAbstract ? "abstract" : "@" CPP_VTABLE);
            return {mlir::failure(), ""};
        }

        // a value has no vtable, so it cannot be abstract, a C++ binding or @final (nothing extends
        // a value: saying so twice would suggest it could be)
        if (newClassPtr->isValue && (newClassPtr->isAbstract || newClassPtr->isCppVTable || newClassPtr->isFinal))
        {
            emitError(loc(classDeclarationAST)) << TSLANG_CODE(20386)
                << "class '" << newClassPtr->name << "' cannot be both @" VALUE_DECORATOR " and "
                << (newClassPtr->isAbstract ? "abstract" : newClassPtr->isCppVTable ? "@" CPP_VTABLE : "@" FINAL_DECORATOR);
            return {mlir::failure(), ""};
        }

        if (isGenericClass && genContext.typeParamsWithArgs.size() > 0)
        {
            // a concrete instantiation of a generic class (e.g. Box<number>) reprocesses the
            // SAME class declaration AST as the bare template (e.g. `export class Box<T>`),
            // so mlirGenClassInfo's isExport = getExportModifier(classDeclarationAST) above
            // would otherwise mark this LOCAL, per-instantiation specialization as exported
            // too - wrong on two counts: (1) semantically, a specialization materialized by
            // whichever module instantiates it is local to that module, not a re-export of
            // it (an importer using M.Box<number> isn't re-exporting M.Box<number> further);
            // (2) mechanically, a multi-type-param instantiation's mangled name contains a
            // raw comma (e.g. M.Pair<!ts.number,!ts.string>..instanceOf), which is a
            // metacharacter in the linker's `/EXPORT:name[,option]` directive syntax - lld
            // rejects it outright ("invalid /export:") the moment anything in it is
            // actually marked for export. The generic TEMPLATE's own declaration is already
            // exported correctly and separately (see registerGenericClass /
            // addGenericClassDeclarationToExport), which is the only export this class
            // needs.
            newClassPtr->isExport = false;
            newClassPtr->isPublic = false;

            // do not process specialized class second time;
            // TODO: investigate why classType is provided already for class
            // Not across modules, though: an import met during discovery is generated in full, but
            // into the discovery module, which is erased. The members of a specialization made there
            // are gone, and the module that uses it has to have its own.
            if (testProcessingState(newClassPtr, ProcessingStages::Processing, genContext)
                && (genContext.allowPartialResolve || newClassPtr->processingModule == theModule.getOperation()))
            {
                return {mlir::success(), newClassPtr->classType.getName().getValue()};
            }

            // Generated (or being generated) for real in this module already: a dry run (allowPartialResolve) has the
            // class there, and generating it again put a second vtable and constructor in the module. A class whose
            // first instance the real pass makes does this - a function whose return type is declared has no
            // discovery-pass body (cheap dry runs 1a-ii) - when a method of it is dry run and makes an instance of it
            // (`copy() { return new Bag<V>(); }`, the default library's Set.difference).
            if (genContext.allowPartialResolve && newClassPtr->processing >= ProcessingStages::Processing
                && newClassPtr->processingModule == theModule.getOperation())
            {
                return {mlir::success(), newClassPtr->classType.getName().getValue()};
            }

            // And the other way round: a dry run of the real pass meeting the class first - the function making its
            // instance has no discovery-pass body (a call in a body taken as void, cheap dry runs phase 2 A:
            // `function mk<T>(xs: T[]) { return new Holder(xs); }` called from `main`). Generated into this module,
            // what it put in fullNameGlobalsMap went with the dry run's scope, and the real body generated the class
            // again: "redefinition of symbol named 'Holder<si32>..rtti'". It is generated for real there, as the
            // real body would: then the real body finds it generated. (Not into the module an
            // expression is evaluated in for its type, which is erased: marked as generated, it was half made by the next dry run
            // of the real module and then made again. `class L<T> { m = new Bx<T>(); }`, #1753.)
            // (or met by the discovery pass only, generated into its module, which is gone: `swap(): Pair<B, A>` of
            // `Pair<number, string>`, a dry run of `p.map(...)` meeting `Pair<string, number>` first, #1810)
            if (genContext.allowPartialResolve && discoveryDepth == 0
                && newClassPtr->processingAtEvaluation < ProcessingStages::Processing
                && (newClassPtr->processing < ProcessingStages::Processing
                    || newClassPtr->processingModule != theModule.getOperation())
                && theModule != tempModule)
            {
                GenContext realGenContext{};
                realGenContext.rootContext = genContext.rootContext;
                realGenContext.postponedMessages = genContext.postponedMessages;
                realGenContext.typeAliasMap = genContext.typeAliasMap;
                realGenContext.typeParamsWithArgs = genContext.typeParamsWithArgs;
                return mlirGen(classDeclarationAST, realGenContext);
            }
        }

        // One library of several modules can declare an imported class more than once: a module
        // whose export depends on a class of another module declares that class too (a derived
        // class's base), so the importer reads `Base` from both modules' __decls. The second is
        // the same external class again, and generating it again redefined `Base..new`.
        if (!isGenericClass && newClassPtr->isImport
            && newClassPtr->processingDeclaration && newClassPtr->processingDeclaration != classDeclarationAST
            && newClassPtr->processingModule == theModule.getOperation()
            && testProcessingState(newClassPtr, ProcessingStages::Processed, genContext))
        {
            return {mlir::success(), newClassPtr->classType.getName().getValue()};
        }

        // A class declared in a function whose body is generated again: the first try failed further on, where it reads what is
        // declared below (`Later.count`). The class's members are the module's functions and are there; generated again, they were
        // a "redefinition of symbol" (#2839). Only the locals it holds are the new body's.
        if (!isGenericClass && !genContext.allowPartialResolve && genContext.funcOp && genContext.funcOp != genContext.rootStatementsFuncOp
            && newClassPtr->processing >= ProcessingStages::Processed && newClassPtr->processingModule == theModule.getOperation()
            && newClassPtr->processingDeclaration == classDeclarationAST)
        {
            findClassCaptures(classDeclarationAST, newClassPtr, genContext);
            return {mlir::success(), newClassPtr->classType.getName().getValue()};
        }

        // (one made in its module already, made again in the module an expression is evaluated in for its type, which is erased: it
        // is its own module's still. Noted as the other's, it was made there a second time: "redefinition of symbol named
        // 'Map<!ts.string,si32>..instanceOf'" of `[j].map((x) => (x as { [k: string]: J })["a"]).join()`, #3056)
        auto *madeInModule = isGenericClass && theModule == tempModule && newClassPtr->processing >= ProcessingStages::Processed
            ? newClassPtr->processingModule : nullptr;
        auto keepModule = llvm::make_scope_exit([&]() {
            if (madeInModule)
            {
                newClassPtr->processingModule = madeInModule;
            }
        });

        if (!genContext.allowPartialResolve)
        {
            newClassPtr->processingModule = theModule.getOperation();
            newClassPtr->processingDeclaration = classDeclarationAST;
            newClassPtr->processingFile = mainSourceFileName.str();
        }
        else if (!newClassPtr->processingDeclaration)
        {
            // what the class declares is read from it while it is first declared too (`typeof this.foo` as a
            // field's type, getTypeByTypeQuery)
            newClassPtr->processingDeclaration = classDeclarationAST;
            newClassPtr->processingFile = mainSourceFileName.str();
        }

        setProcessingState(newClassPtr, ProcessingStages::Processing, genContext);

        auto location = loc(classDeclarationAST);

        if (mlir::succeeded(mlirGenClassType(newClassPtr, genContext)))
        {
            newClassPtr->typeParamsWithArgs = genContext.typeParamsWithArgs;
            // (known to its own members too: `R.one = this`, an R<number> given as an R<any>, is refused there as it is elsewhere -
            // in a class made in a function it was not, and the program crashed, #3080)
            auto genericName = newClassPtr->fullName.take_until([](char c) { return c == '<'; });
            if (auto genericClassInfo = genericName.size() < newClassPtr->fullName.size() ? getGenericClassInfoByFullName(genericName)
                                                                                          : GenericClassInfo::TypePtr())
            {
                newClassPtr->originClassType = genericClassInfo->classType;
            }
            // here, before anything of the type is generated: whether a reference owns anything
            // (MLIRTypeHelper::ownsHeapMemory) is read off the type, and a retain placed while it
            // still said yes would never pair with a release
            mlir::cast<mlir_ts::ClassStorageType>(newClassPtr->classType.getStorageType()).setCpp(newClassPtr->isCppVTable);
        }

        // if this is generic specialized class then do not generate code for it
        if (mth.isGenericType(newClassPtr->classType))
        {
            return {mlir::success(), newClassPtr->classType.getName().getValue()};
        }

        // init this type (needed to use in property evaluations)
        GenContext classGenContext(genContext);
        classGenContext.thisType = newClassPtr->classType;
        classGenContext.thisClassType = newClassPtr->classType;
        classGenContext.specialization = isGenericClass;

        findClassCaptures(classDeclarationAST, newClassPtr, genContext);
        // (a generic class is made where it is used, which is not where it is declared)
        if (!isGenericClass && genContext.thisClassType && genContext.thisClassType != newClassPtr->classType)
        {
            newClassPtr->enclosingClassType = genContext.thisClassType;
        }

        // we need THIS in params
        SymbolTableScopeT varScope(symbolTable);
        resetScope();   

        setProcessingState(newClassPtr, ProcessingStages::ProcessingStorageClass, genContext);
        newClassPtr->fieldsTypedAfterMembers.clear();
        if (mlir::failed(mlirGenClassStorageType(location, classDeclarationAST, newClassPtr, classGenContext)))
        {
            setProcessingState(newClassPtr, ProcessingStages::ErrorInStorageClass, genContext);
            return {mlir::failure(), ""};
        }

        // a discovery pass types the fields whose initializers read the others now that those are laid
        // out (`fn = () => this.prop`), for the constructor it makes to read them (`this.fn()`); again
        // once the members are declared, which an initializer may read too (an abstract property's)
        // (and the real pass of a generic class's instance the discovery pass did not make: an arrow field reading `this`
        // was an `any` there, its calls made through an adapter, #2130. One reading a member stays so.)
        if ((genContext.allowPartialResolve || isGenericClass)
            && mlir::failed(mlirGenClassRetypeFields(newClassPtr, classGenContext, false)))
        {
            setProcessingState(newClassPtr, ProcessingStages::ErrorInStorageClass, genContext);
            return {mlir::failure(), ""};
        }

        if (!genContext.allowPartialResolve)
        {
            newClassPtr->fieldsTypedAfterMembers.clear();
        }

        setProcessingState(newClassPtr, ProcessingStages::ProcessedStorageClass, genContext);

        // the base classes are known now, and no method has been named yet
        if (newClassPtr->isCppVTable)
        {
            if (mlir::failed(mlirGenClassCppVirtualSlots(location, classDeclarationAST, newClassPtr, classGenContext)))
            {
                setProcessingState(newClassPtr, ProcessingStages::ErrorInStorageClass, genContext);
                return {mlir::failure(), ""};
            }

            mlirGenClassCppOverloadNames(classDeclarationAST, newClassPtr, classGenContext);
        }

        mlirGenClassConstructorOverloadNames(classDeclarationAST);
        mlirGenClassMethodOverloadNames(classDeclarationAST, newClassPtr, classGenContext);
        mlirGenDeclaredMethodOverloads(classDeclarationAST, newClassPtr);

        if (mlir::failed(mlirGenClassCppVTableCheck(location, classDeclarationAST, newClassPtr, classGenContext)))
        {
            setProcessingState(newClassPtr, ProcessingStages::ErrorInStorageClass, genContext);
            return {mlir::failure(), ""};
        }

        // if it is ClassExpression we need to know if it is declaration
        mlirGenClassCheckIfDeclaration(location, classDeclarationAST, newClassPtr, classGenContext);

        // go to root
        mlir::OpBuilder::InsertPoint savePoint;
        llvm::SmallVector<bool> membersProcessStates;
        if (isGenericClass)
        {
            savePoint = builder.saveInsertionPoint();
            builder.setInsertionPointToStart(theModule.getBody());

            saveMembersProcessStates(classDeclarationAST, newClassPtr, membersProcessStates);

            // before processing generic class for example array<int> array<string> we need to drop all states of processed members
            clearMembersProcessStates(classDeclarationAST, newClassPtr);
            if (!genContext.allowPartialResolve && newClassPtr->failedInModule == theModule.getOperation())
            {
                markMembersMadeBeforeError(classDeclarationAST, newClassPtr);
            }
        }

        // (all of them, once they are: mlirGenClassMembers clears their marks then)
        auto allMembersMade = false;
        auto keepMembersOfFailed = llvm::make_scope_exit([&]() {
            if (!isGenericClass)
            {
                return;
            }

            if (!genContext.allowPartialResolve)
            {
                newClassPtr->failedInModule = theModule.getOperation();
                noteMembersMadeBeforeError(classDeclarationAST, newClassPtr, allMembersMade);
            }

            builder.restoreInsertionPoint(savePoint);
            restoreMembersProcessStates(classDeclarationAST, newClassPtr, membersProcessStates);
        });

        setProcessingState(newClassPtr, ProcessingStages::ProcessingBody, genContext);

        // prepare VTable
        llvm::SmallVector<VirtualMethodOrInterfaceVTableInfo, 1> virtualTable;
        newClassPtr->getVirtualTable(virtualTable);

        // a @cpp class is never constructed, typed or allocated here: its objects come from C++;
        // unless it implements C++ methods, which it does in an object of its own
        auto hasOwnRuntimeMembers = !newClassPtr->isStatic && (!newClassPtr->isCppVTable || newClassPtr->isCppVTableImplementation);

        if (hasOwnRuntimeMembers)
        {
            mlirGenClassDefaultConstructor(classDeclarationAST, newClassPtr, classGenContext);
        }

        // a @value class has a constructor and nothing an object has: no vtable, no `.instanceOf`,
        // no `..new` - `new` makes the value in place (NewValueClassInstance)
        auto hasObjectMembers = hasOwnRuntimeMembers && !newClassPtr->isValue;

#ifdef ENABLE_RTTI
        // no `.instanceOf`: a C++ vtable has only the C++ methods
        if (hasObjectMembers && !newClassPtr->isCppVTable)
        {
            // INFO: .instanceOf must be first element in VTable for Cast Any
            mlirGenClassInstanceOfMethod(classDeclarationAST, newClassPtr, classGenContext);
        }
#endif

#if ENABLE_TYPED_GC
        auto enabledGC = compileOptions.needsGCRuntime();
        if (enabledGC && hasObjectMembers)
        {
            mlirGenClassTypeBitmap(location, newClassPtr, classGenContext);
            mlirGenClassTypeDescriptorField(location, newClassPtr, classGenContext);
        }
#endif

        if (hasObjectMembers)
        {
            mlirGenClassNew(classDeclarationAST, newClassPtr, classGenContext);
        }

        /*
        // to support call 'static v = new Class();'
        if (mlir::failed(mlirGenClassStaticFields(location, classDeclarationAST, newClassPtr, classGenContext)))
        {
            return {mlir::failure(), ""};
        }
        */

        if (mlir::failed(mlirGenClassMembers(location, classDeclarationAST, newClassPtr, classGenContext)))
        {
            setProcessingState(newClassPtr, ProcessingStages::ErrorInMembers, genContext);
            return {mlir::failure(), ""};
        }

        allMembersMade = true;

        if (mlir::failed(mlirGenClassRetypeFields(newClassPtr, classGenContext, true)))
        {
            setProcessingState(newClassPtr, ProcessingStages::ErrorInMembers, genContext);
            return {mlir::failure(), ""};
        }

        // the slots of a @cpp class's methods, each where its @slot(N) puts it: two in one slot is
        // an error (getVirtualTable finds it, here it's reported)
        if (newClassPtr->isCppVTable)
        {
            llvm::SmallVector<VirtualMethodOrInterfaceVTableInfo, 1> cppVirtualTable;
            newClassPtr->cppSlotConflict.clear();
            newClassPtr->getVirtualTable(cppVirtualTable);
            if (!newClassPtr->cppSlotConflict.empty())
            {
                emitError(location) << TSLANG_CODE(20387) << "@" CPP_SLOT ": " << newClassPtr->cppSlotConflict;
                setProcessingState(newClassPtr, ProcessingStages::ErrorInMembers, genContext);
                return {mlir::failure(), ""};
            }
        }

        // generate vtable for interfaces in base class
        if (mlir::failed(mlirGenClassBaseInterfaces(location, newClassPtr, classGenContext)))
        {
            setProcessingState(newClassPtr, ProcessingStages::ErrorInBaseInterfaces, genContext);
            return {mlir::failure(), ""};
        }

        // generate vtable for interfaces
        for (auto &heritageClause : classDeclarationAST->heritageClauses)
        {
            if (mlir::failed(mlirGenClassHeritageClauseImplements(classDeclarationAST, newClassPtr, heritageClause,
                                                                  classGenContext)))
            {
                setProcessingState(newClassPtr, ProcessingStages::ErrorInHeritageClauseImplements, genContext);
                return {mlir::failure(), ""};
            }
        }

        if (hasObjectMembers)
        {
            if (mlir::failed(mlirGenClassVirtualTableDefinition(location, newClassPtr, classGenContext)))
            {
                setProcessingState(newClassPtr, ProcessingStages::ErrorInVTable, genContext);
                return {mlir::failure(), ""};
            }
        }

        // here we need to process New method;

        keepMembersOfFailed.release();
        newClassPtr->failedInModule = nullptr;
        if (isGenericClass)
        {
            builder.restoreInsertionPoint(savePoint);

            restoreMembersProcessStates(classDeclarationAST, newClassPtr, membersProcessStates);
            //LLVM_DEBUG(llvm::dbgs() << "\n>>>>>>>>>>>>>>>>> module: \n" << theModule << "\n";);
        }

        setProcessingState(newClassPtr, ProcessingStages::ProcessedBody, genContext);

        // support dynamic loading
        // (an instance of an exported generic class is the module's that makes it, not an export: see isExport above.
        // Made by the real pass - the discovery pass that made it first is skipped for a body a dry run teaches
        // nothing (cheap dry runs) - its declaration was exported, `@dllimport class M.Box<number>` by an importer)
        if (getExportModifier(classDeclarationAST) && !(isGenericClass && genContext.typeParamsWithArgs.size() > 0))
        {
            addClassDeclarationToExport(newClassPtr);
        }

        setProcessingState(newClassPtr, ProcessingStages::Processed, genContext);

        return {mlir::success(), newClassPtr->classType.getName().getValue()};
    }

    ClassInfo::TypePtr MLIRGenImpl::mlirGenClassInfo(ClassLikeDeclaration classDeclarationAST, const GenContext &genContext)
    {
        return mlirGenClassInfo(className(classDeclarationAST, genContext), classDeclarationAST, genContext);
    }

    ClassInfo::TypePtr MLIRGenImpl::mlirGenClassInfo(const std::string &name, ClassLikeDeclaration classDeclarationAST,
                                        const GenContext &genContext)
    {
        auto namePtr = StringRef(name).copy(stringAllocator);
        auto fullNamePtr = getFullNamespaceName(namePtr);

        ClassInfo::TypePtr newClassPtr;
        if (fullNameClassesMap.count(fullNamePtr))
        {
            newClassPtr = fullNameClassesMap.lookup(fullNamePtr);
            getClassesMap().insert({namePtr, newClassPtr});
        }
        else
        {
            // register class
            newClassPtr = std::make_shared<ClassInfo>();
            newClassPtr->name = namePtr;
            newClassPtr->fullName = fullNamePtr;
            newClassPtr->elementNamespace = currentNamespace;
            newClassPtr->isAbstract = hasModifier(classDeclarationAST, SyntaxKind::AbstractKeyword);
            newClassPtr->isDeclaration =
                declarationMode || hasModifier(classDeclarationAST, SyntaxKind::DeclareKeyword);
            newClassPtr->isStatic = hasModifier(classDeclarationAST, SyntaxKind::StaticKeyword);
            newClassPtr->isExport = getExportModifier(classDeclarationAST);
            newClassPtr->isPublic = hasModifier(classDeclarationAST, SyntaxKind::ExportKeyword);
            newClassPtr->hasVirtualTable = newClassPtr->isAbstract;

            // check decorator for class
            iterateDecorators(classDeclarationAST, genContext, [&](StringRef name, SmallVector<StringRef> args) {
                if (name == DLL_EXPORT)
                {
                    newClassPtr->isExport = true;
                }

                if (name == DICTIONARY_DECORATOR)
                {
                    newClassPtr->isDictionary = true;
                }

                if (name == DLL_IMPORT)
                {
                    newClassPtr->isDeclaration = true;
                    newClassPtr->isImport = true;
                    // it has parameter, means this is dynamic import, should point to dll path
                    if (args.size() > 0)
                    {
                        newClassPtr->isDynamicImport = true;
                        // its layout is checked when its library loads (mlirGenImportSharedLib)
                        if (!llvm::is_contained(dynamicImportClasses, newClassPtr))
                        {
                            dynamicImportClasses.push_back(newClassPtr);
                            dynamicImportClassLibrary[newClassPtr->fullName] = currentDynamicLibrary;
                        }
                    }
                }

                // a binding to C++ objects: declared (its methods have no bodies), with a vtable
                // field even with no `abstract` method (see ClassInfo::isCppVTable); or, with
                // methods that have bodies, C++ methods implemented here
                // (ClassInfo::isCppVTableImplementation)
                if (name == CPP_VTABLE)
                {
                    newClassPtr->isCppVTable = true;
                    newClassPtr->hasVirtualTable = true;
                    newClassPtr->isCppVTableImplementation = llvm::any_of(classDeclarationAST->members, [](ClassElement member) {
                        return member == SyntaxKind::MethodDeclaration && member.as<MethodDeclaration>()->body;
                    });
                    if (!newClassPtr->isCppVTableImplementation)
                    {
                        newClassPtr->isDeclaration = true;
                    }
                }

                if (name == FINAL_DECORATOR)
                {
                    newClassPtr->isFinal = true;
                }

                if (name == VALUE_DECORATOR)
                {
                    newClassPtr->isValue = true;
                }

                if (name == ATOMIC_DECORATOR)
                {
                    newClassPtr->isAtomic = true;
                }
            });

            newClassPtr->fromDefaultLib = newClassPtr->isDeclaration && isGeneratingDefaultLib();

            getClassesMap().insert({namePtr, newClassPtr});
            fullNameClassesMap.insert(fullNamePtr, newClassPtr);
            moduleClasses.push_back(newClassPtr);
        }

        return newClassPtr;
    }

    // C++ overloads: a @cpp class may declare one name several times, each a method of its own (its
    // own @slot or @linkname). Methods are known by name, so an overload is renamed `name#1`,
    // `name#2`, ... - `#` is in no identifier - and a call of `name` picks one by its arguments
    // (resolveCppOverload). DeclarationPrinter prints the name before the `#`.
    //
    // A method in the slot of a base class's overload takes that overload's name, which is how it
    // overrides it; any other method whose name is taken - by an earlier declaration here, or, with
    // a @slot of its own, by a base class's method - takes the next free `name#N`. Run again on the
    // same declaration (discovery, an import), it leaves the names as they are.
    void MLIRGenImpl::mlirGenClassCppOverloadNames(ClassLikeDeclaration classDeclarationAST, ClassInfo::TypePtr newClassPtr,
                                                   const GenContext &genContext)
    {
        struct BaseMethod
        {
            std::string name;
            int slot;
        };

        llvm::StringMap<SmallVector<BaseMethod>> baseMethods;
        std::function<void(ClassInfo::TypePtr)> collect = [&](ClassInfo::TypePtr classInfo) {
            for (auto &base : classInfo->baseClasses)
            {
                for (auto &method : base->methods)
                {
                    if (!method.isStatic)
                    {
                        baseMethods[cppOverloadedName(method.name)].push_back({method.name, method.cppSlot});
                    }
                }

                collect(base);
            }
        };
        collect(newClassPtr);

        auto isBaseName = [&](StringRef name) {
            auto it = baseMethods.find(cppOverloadedName(name));
            return it != baseMethods.end()
                && llvm::any_of(it->second, [&](BaseMethod &method) { return method.name == name; });
        };

        SmallVector<MethodDeclaration> methods;
        llvm::StringSet<> ownNames;
        for (auto &classMember : classDeclarationAST->members)
        {
            if (classMember == SyntaxKind::MethodDeclaration && !hasModifier(classMember, SyntaxKind::StaticKeyword)
                && classMember.as<MethodDeclaration>()->name == SyntaxKind::Identifier)
            {
                auto methodDeclaration = classMember.as<MethodDeclaration>();
                methods.push_back(methodDeclaration);
                auto name = MLIRHelper::getName(methodDeclaration->name);
                if (name.find(CPP_OVERLOAD_SEPARATOR) != std::string::npos)
                {
                    ownNames.insert(name);
                }
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto rename = [&](MethodDeclaration methodDeclaration, StringRef newName) {
            auto renamed = nf.createIdentifier(stows(newName.str()));
            renamed->pos = methodDeclaration->name->pos;
            renamed->_end = methodDeclaration->name->_end;
            methodDeclaration->name = renamed;
        };

        for (auto methodDeclaration : methods)
        {
            auto name = MLIRHelper::getName(methodDeclaration->name);
            if (name.find(CPP_OVERLOAD_SEPARATOR) != std::string::npos)
            {
                continue;
            }

            auto slot = getCppSlot(methodDeclaration, genContext);
            if (slot >= 0)
            {
                // overriding a base class's overload: its name
                auto it = baseMethods.find(name);
                if (it != baseMethods.end())
                {
                    auto overridden = llvm::find_if(it->second, [&](BaseMethod &method) { return method.slot == slot; });
                    if (overridden != it->second.end())
                    {
                        if (overridden->name != name)
                        {
                            rename(methodDeclaration, overridden->name);
                        }

                        ownNames.insert(overridden->name);
                        continue;
                    }
                }
            }

            // a method without @slot keeps a base class's name: it overrides it by name, or is
            // reported (mlirGenClassCppVTableCheck)
            auto taken = ownNames.contains(name) || (slot >= 0 && isBaseName(name));
            if (!taken)
            {
                ownNames.insert(name);
                continue;
            }

            for (auto index = 1;; index++)
            {
                auto candidate = name + CPP_OVERLOAD_SEPARATOR + std::to_string(index);
                if (!ownNames.contains(candidate) && !isBaseName(candidate))
                {
                    rename(methodDeclaration, candidate);
                    ownNames.insert(candidate);
                    break;
                }
            }
        }
    }

    // Constructor overloads: a class may implement several constructors, each a function of its own.
    // The first is `constructor`, as with one, so whatever looks the constructor up by name (super
    // calls, a default constructor, a cast) finds it; any other is renamed `constructor#1`,
    // `constructor#2`, ... as C++ overloads are, and `new` picks one by its arguments
    // (resolveConstructorOverload). Run again on the same declaration (a specialization of a generic
    // class, an import), it leaves the names as they are.
    void MLIRGenImpl::mlirGenClassConstructorOverloadNames(ClassLikeDeclaration classDeclarationAST)
    {
        // a declared class (`declare class`, a module's declarations) has constructors without bodies, each one a
        // constructor of the class that implements it, in its order (TSLANG 233, user ruling: as the class names its
        // own - the declarations a module writes list them so, DeclarationPrinter): they are named the same way.
        // With a body in any of them, one without is an overload signature, a type only
        auto isConstructor = [](ClassElement classMember) {
            return classMember == SyntaxKind::Constructor && !hasModifier(classMember, SyntaxKind::StaticKeyword);
        };
        auto declaredOnly = llvm::none_of(classDeclarationAST->members, [&](ClassElement classMember) {
            return isConstructor(classMember) && classMember.as<ConstructorDeclaration>()->body;
        });

        NodeFactory nf(NodeFactoryFlags::None);
        auto index = 0;
        for (auto &classMember : classDeclarationAST->members)
        {
            if (!isConstructor(classMember) || (!declaredOnly && !classMember.as<ConstructorDeclaration>()->body))
            {
                continue;
            }

            auto constructorDeclaration = classMember.as<ConstructorDeclaration>();
            if (index++ == 0 || constructorDeclaration->name)
            {
                continue;
            }

            auto renamed = nf.createIdentifier(stows(std::string(CONSTRUCTOR_NAME CPP_OVERLOAD_SEPARATOR) + std::to_string(index - 1)));
            renamed->pos = constructorDeclaration->pos;
            renamed->_end = constructorDeclaration->_end;
            constructorDeclaration->name = renamed;
        }
    }

    // Method overloads, as constructor overloads are: a class may implement one method name several times, each a function
    // of its own (`add(n: number): number { ... }  add(s: string): string { ... }`). The first keeps the name; any other is
    // `add#1`, `add#2`, ... as C++ overloads are, and a call picks one by its arguments (resolveMethodOverload). A method
    // of a derived class whose parameters are those of a base class's overload takes that overload's name, which is how
    // it overrides it; one with other parameters is an overload of its own, `add#N`, when the base class has overloads of
    // the name (with one, a method of the name overrides it, as before). Static methods the same, among the class's
    // static methods. Run again on the same declaration (a specialization of a generic class, an import), it leaves the
    // names as they are.
    void MLIRGenImpl::mlirGenClassMethodOverloadNames(ClassLikeDeclaration classDeclarationAST, ClassInfo::TypePtr newClassPtr,
                                                      const GenContext &genContext)
    {
        if (newClassPtr->isCppVTable)
        {
            return;
        }

        struct Overload
        {
            std::string name;
            mlir_ts::FunctionType funcType;
        };

        // the base classes' methods by the name before `#`, the most derived first; an override hides what it overrides
        std::map<std::pair<bool, std::string>, SmallVector<Overload>> baseMethods;
        llvm::StringSet<> seenNames;
        std::function<void(ClassInfo::TypePtr)> collect = [&](ClassInfo::TypePtr classInfo) {
            for (auto &base : classInfo->baseClasses)
            {
                for (auto &method : base->methods)
                {
                    if (!method.funcType || method.name == CONSTRUCTOR_NAME
                        || cppOverloadedName(method.name) == CONSTRUCTOR_NAME)
                    {
                        continue;
                    }

                    auto key = (method.isStatic ? "static " : "") + method.name;
                    if (!seenNames.insert(key).second)
                    {
                        continue;
                    }

                    baseMethods[{method.isStatic, cppOverloadedName(method.name).str()}].push_back({method.name, method.funcType});
                }

                collect(base);
            }
        };
        collect(newClassPtr);

        // the class's own methods with a body, by staticness and name, in their order
        std::map<std::pair<bool, std::string>, SmallVector<MethodDeclaration>> groups;
        for (auto &classMember : classDeclarationAST->members)
        {
            if (classMember != SyntaxKind::MethodDeclaration || !classMember.as<MethodDeclaration>()->body
                || classMember.as<MethodDeclaration>()->name != SyntaxKind::Identifier)
            {
                continue;
            }

            auto methodDeclaration = classMember.as<MethodDeclaration>();
            groups[{hasModifier(classMember, SyntaxKind::StaticKeyword),
                    cppOverloadedName(MLIRHelper::getName(methodDeclaration->name)).str()}]
                .push_back(methodDeclaration);
        }

        // the parameters' types, as written; none when one has no type written
        auto parameterTypes = [&](MethodDeclaration methodDeclaration, SmallVector<mlir::Type> &types) {
            for (auto parameter : methodDeclaration->parameters)
            {
                if (!parameter->type || parameter->dotDotDotToken)
                {
                    return false;
                }

                auto type = getType(parameter->type, genContext);
                if (!type)
                {
                    return false;
                }

                types.push_back(mth.stripOptionalType(type));
            }

            return true;
        };

        auto sameParameters = [&](ArrayRef<mlir::Type> types, mlir_ts::FunctionType funcType) {
            // input 0 is `this` of an instance method
            auto inputs = funcType.getInputs();
            if (!inputs.empty() && isa<mlir_ts::OpaqueType, mlir_ts::ClassType>(inputs.front()) && inputs.size() == types.size() + 1)
            {
                inputs = inputs.drop_front();
            }

            if (inputs.size() != types.size())
            {
                return false;
            }

            for (auto [type, input] : llvm::zip(types, inputs))
            {
                if (type != mth.stripOptionalType(input))
                {
                    return false;
                }
            }

            return true;
        };

        NodeFactory nf(NodeFactoryFlags::None);
        auto rename = [&](MethodDeclaration methodDeclaration, StringRef newName) {
            auto renamed = nf.createIdentifier(stows(newName.str()));
            renamed->pos = methodDeclaration->name->pos;
            renamed->_end = methodDeclaration->name->_end;
            methodDeclaration->name = renamed;
        };

        for (auto &[key, methods] : groups)
        {
            auto &[isStatic, name] = key;

            // named already (run again)
            if (llvm::any_of(methods, [](MethodDeclaration methodDeclaration) {
                    return MLIRHelper::getName(methodDeclaration->name).find(CPP_OVERLOAD_SEPARATOR) != std::string::npos;
                }))
            {
                continue;
            }

            auto baseIt = baseMethods.find(key);
            auto baseOverloads = baseIt != baseMethods.end() ? baseIt->second : SmallVector<Overload>();
            if (methods.size() < 2 && baseOverloads.size() < 2)
            {
                continue;
            }

            llvm::StringSet<> taken;
            for (auto &overload : baseOverloads)
            {
                taken.insert(overload.name);
            }

            llvm::StringSet<> ownNames;
            for (auto methodDeclaration : methods)
            {
                // overriding a base class's overload of the same parameters: its name
                SmallVector<mlir::Type> types;
                if (parameterTypes(methodDeclaration, types))
                {
                    auto overridden = llvm::find_if(baseOverloads, [&](Overload &overload) {
                        return !ownNames.contains(overload.name) && sameParameters(types, overload.funcType);
                    });
                    if (overridden != baseOverloads.end())
                    {
                        if (overridden->name != name)
                        {
                            rename(methodDeclaration, overridden->name);
                        }

                        ownNames.insert(overridden->name);
                        continue;
                    }
                }

                // the first of the class's own, where no base class has the name, keeps it
                if (!taken.contains(name) && !ownNames.contains(name))
                {
                    ownNames.insert(name);
                    continue;
                }

                for (auto index = 1;; index++)
                {
                    auto candidate = name + CPP_OVERLOAD_SEPARATOR + std::to_string(index);
                    if (!taken.contains(candidate) && !ownNames.contains(candidate))
                    {
                        rename(methodDeclaration, candidate);
                        ownNames.insert(candidate);
                        break;
                    }
                }
            }

            overloadedMethodNames.insert(name);
        }
    }

    // A method a declared class gives several signatures and no body (`m(x: number): string; m(x: string): string;`): the
    // class that implements it exports one function, `C.m`, of its implementation's type - `m(x: number | string)` as
    // the declarations a module writes say (DeclarationPrinter). The first signature is given the others' too: each
    // parameter the union of theirs at its place, optional where one has none there or says `?`, and the result the
    // union of theirs (TSLANG 233, user ruling: option 1). The others are left to mlirGenClassMethodMember, which skips
    // them. Not one with type parameters, a rest parameter or a type left out: those keep the first, with the warning.
    void MLIRGenImpl::mlirGenDeclaredMethodOverloads(ClassLikeDeclaration classDeclarationAST, ClassInfo::TypePtr newClassPtr)
    {
        if (newClassPtr->isCppVTable)
        {
            return;
        }

        auto isDeclaredSignature = [&](ClassElement classMember) {
            if (classMember != SyntaxKind::MethodDeclaration || classMember.as<MethodDeclaration>()->body
                || classMember.as<MethodDeclaration>()->name != SyntaxKind::Identifier
                || hasModifier(classMember, SyntaxKind::AbstractKeyword))
            {
                return false;
            }

            return newClassPtr->isDeclaration || newClassPtr->isImport
                   || (classMember->flags & NodeFlags::Ambient) == NodeFlags::Ambient;
        };

        // by staticness and name, in their order
        std::map<std::pair<bool, std::string>, SmallVector<MethodDeclaration>> groups;
        for (auto &classMember : classDeclarationAST->members)
        {
            if (!isDeclaredSignature(classMember) || isOverloadSignatureOfImplementedMember(classDeclarationAST, classMember))
            {
                continue;
            }

            auto methodDeclaration = classMember.as<MethodDeclaration>();
            groups[{hasModifier(classMember, SyntaxKind::StaticKeyword), MLIRHelper::getName(methodDeclaration->name)}]
                .push_back(methodDeclaration);
        }

        NodeFactory nf(NodeFactoryFlags::None);
        for (auto &[key, signatures] : groups)
        {
            auto first = signatures.front();
            if (signatures.size() < 2 || !!(first->internalFlags & InternalFlags::MergedSignatures))
            {
                continue;
            }

            auto mergeable = llvm::all_of(signatures, [](MethodDeclaration signature) {
                return !signature->typeParameters && signature->type
                       && llvm::all_of(signature->parameters, [](ParameterDeclaration parameter) {
                              return !parameter->dotDotDotToken && parameter->type
                                     && parameter->name == SyntaxKind::Identifier;
                          });
            });
            if (!mergeable)
            {
                continue;
            }

            size_t count = 0;
            for (auto signature : signatures)
            {
                count = std::max(count, signature->parameters.size());
            }

            NodeArray<ParameterDeclaration> parameters;
            for (size_t index = 0; index < count; index++)
            {
                NodeArray<TypeNode> types;
                ParameterDeclaration named;
                auto optional = false;
                for (auto signature : signatures)
                {
                    if (index >= signature->parameters.size())
                    {
                        optional = true;
                        continue;
                    }

                    auto parameter = signature->parameters[index];
                    named = named ? named : parameter;
                    optional = optional || !!parameter->questionToken || !!parameter->initializer;
                    types.push_back(parameter->type);
                }

                auto type = types.size() == 1 ? types.front() : TypeNode(nf.createUnionTypeNode(types));
                auto merged = nf.createParameterDeclaration(undefined, undefined, named->name,
                                                            optional ? nf.createToken(SyntaxKind::QuestionToken) : undefined,
                                                            type);
                merged->pos = named->pos;
                merged->_end = named->_end;
                parameters.push_back(merged);
            }

            NodeArray<TypeNode> results;
            for (auto signature : signatures)
            {
                results.push_back(signature->type);
            }

            first->parameters = parameters;
            first->type = nf.createUnionTypeNode(results);
            first->internalFlags |= InternalFlags::MergedSignatures;
        }
    }

    // A constructor or a method without a body whose class has one of its kind and name with a body (any constructor
    // for a constructor): an overload signature of that implementation
    bool MLIRGenImpl::isOverloadSignatureOfImplementedMember(ClassLikeDeclaration classDeclarationAST, ClassElement classMember)
    {
        auto isStatic = hasModifier(classMember, SyntaxKind::StaticKeyword);
        auto isConstructor = classMember == SyntaxKind::Constructor;
        if (!isConstructor && classMember != SyntaxKind::MethodDeclaration)
        {
            return false;
        }

        auto name = isConstructor ? std::string() : MLIRHelper::getName(classMember.as<MethodDeclaration>()->name);
        return llvm::any_of(classDeclarationAST->members, [&](ClassElement other) {
            if (other == classMember || hasModifier(other, SyntaxKind::StaticKeyword) != isStatic)
            {
                return false;
            }

            if (isConstructor)
            {
                return other == SyntaxKind::Constructor && !!other.as<ConstructorDeclaration>()->body;
            }

            return other == SyntaxKind::MethodDeclaration && !!other.as<MethodDeclaration>()->body
                   && MLIRHelper::getName(other.as<MethodDeclaration>()->name) == name;
        });
    }

    // The name a C++ overload was declared with: `write#1` is `write`
    StringRef MLIRGenImpl::cppOverloadedName(StringRef methodName)
    {
        return methodName.split(CPP_OVERLOAD_SEPARATOR).first;
    }

    // MSVC returns a C++ record (struct, class - RefCountPtr<T> too) from an instance method through
    // a hidden pointer, passed after `this` and returned in turn (clang's
    // MicrosoftCXXABI::classifyReturnType: "MSVC always returns structs indirectly from C++ instance
    // methods"). A @cpp method declared to return a tuple returns that record: its slot is
    // called as (this, Ref<T>, args...) -> Ref<T>, the type kept in the MethodInfo, and a call
    // (mlirGenCall) passes a local of T and reads it back. The declared type stays for
    // DeclarationPrinter, so an importer lowers it again.
    //
    // The Itanium ABI on x86-64 and AArch64 (clang's ItaniumCXXABI::classifyReturnType, then the
    // SysV or AAPCS64 classification) passes the pointer before `this`, for a record with a
    // destructor or a copy constructor, or of more than 16 bytes - the method's @cppnontrivial, as a
    // tuple can't say so - and the call swaps the two and marks the pointer `sret` (X8 on AArch64).
    // A trivial record of up to 16 bytes of integers and pointers comes back in RAX:RDX / X0:X1, the
    // method keeping its declared type: the call reads the registers back as the record
    // (LowerToLLVM's lowerCppCallArgs). One with floating-point fields isn't done here.
    //
    // A record passed by value (a tuple parameter) is passed as each ABI does, by the call's lowering
    // too (lowerCppCallArgs).
    //
    // A method with a body (of a class implementing C++ methods) is called by C++: it is marked
    // CPP_METHOD_ATTR_NAME, and can't take or return a record yet (its body would have to read it
    // as the ABI passes it, write it through the hidden pointer); nor can a C++ non-virtual method,
    // called by its symbol.
    mlir::LogicalResult MLIRGenImpl::mlirGenClassCppVTableHiddenReturn(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                                          mlir_ts::FuncOp funcOp, bool nonTrivial, bool hasBody,
                                                          bool isVirtual)
    {
        auto funcName = funcOp.getName();
        // a method with a body that isn't virtual is TypeScript's, not a C++ method
        if (!newClassPtr->isCppVTable || (hasBody && !isVirtual))
        {
            if (nonTrivial)
            {
                emitError(location) << TSLANG_CODE(20388) << "@" CPP_NON_TRIVIAL " is for a method of a @" CPP_VTABLE " class returning a struct";
                return mlir::failure();
            }

            return mlir::success();
        }

        cppVTableMethods.insert(funcName);
        if (llvm::any_of(newClassPtr->methods, [&](auto &method) { return method.funcName == funcName && method.isCppDestructor; }))
        {
            cppDestructors.insert(funcName);
        }

        if (hasBody)
        {
            funcOp->setAttr(CPP_METHOD_ATTR_NAME, builder.getUnitAttr());
        }
        else
        {
            cppMethodsWithoutBody.insert(funcName);
        }

        auto method = llvm::find_if(newClassPtr->methods, [&](auto &method) { return method.funcName == funcName; });
        if (method == newClassPtr->methods.end() || method->declaredFuncType)
        {
            return mlir::success();
        }

        auto funcType = method->funcType;
        if ((hasBody || !isVirtual)
            && llvm::any_of(funcType.getInputs().drop_front(), [](mlir::Type type) { return isa<mlir_ts::TupleType>(type); }))
        {
            emitError(location) << TSLANG_CODE(20389) << (hasBody ? "a method implementing a C++ method (a @" CPP_VTABLE " class's, with a body)"
                                            : "a C++ non-virtual method (a @" CPP_VTABLE " class's, without @" CPP_SLOT ")")
                                << " can't take a struct by value yet";
            return mlir::failure();
        }

        if (funcType.getNumResults() != 1 || !isa<mlir_ts::TupleType>(funcType.getResult(0)) || funcType.getNumInputs() < 1)
        {
            if (nonTrivial)
            {
                emitError(location) << TSLANG_CODE(20388) << "@" CPP_NON_TRIVIAL " is for a method of a @" CPP_VTABLE " class returning a struct";
                return mlir::failure();
            }

            return mlir::success();
        }

        if (hasBody)
        {
            emitError(location) << TSLANG_CODE(20390) << "a method implementing a C++ method (a @" CPP_VTABLE " class's, with a body) can't return a struct yet";
            return mlir::failure();
        }

        if (!isVirtual)
        {
            emitError(location) << TSLANG_CODE(20391) << "a C++ non-virtual method (a @" CPP_VTABLE " class's, without @" CPP_SLOT ") can't return a struct yet";
            return mlir::failure();
        }

        auto resultType = funcType.getResult(0);
        auto &targetInfo = compileOptions.targetInfo;
        auto beforeThis = false;
        method->cppNonTrivialReturn = nonTrivial;
        if (targetInfo.hiddenReturnPointerBeforeThis)
        {
            if (!nonTrivial)
            {
                if (isCppRecordReturnedInIntegerRegisters(mlir::cast<mlir_ts::TupleType>(resultType)))
                {
                    return mlir::success();
                }

                emitError(location) << TSLANG_CODE(20392) << "on this target a method of a @" CPP_VTABLE " class returns a struct in registers by its fields, "
                                    << "which is supported for up to 16 bytes of integers and pointers, not floating-point ones; one "
                                    << "with a destructor or a copy constructor, or of more than 16 bytes, is returned through a "
                                    << "pointer: mark the method @" CPP_NON_TRIVIAL;
                return mlir::failure();
            }

            beforeThis = true;
        }
        else if (!targetInfo.hiddenReturnPointerAfterThis)
        {
            emitError(location) << TSLANG_CODE(20393) << "a method of a @" CPP_VTABLE " class returning a struct needs the MSVC ABI, or the Itanium ABI on "
                                << "x86-64 or AArch64, which return it through a pointer next to 'this'";
            return mlir::failure();
        }

        auto resultRefType = mlir_ts::RefType::get(resultType);
        SmallVector<mlir::Type> inputs;
        inputs.push_back(funcType.getInput(0));
        inputs.push_back(resultRefType);
        inputs.append(funcType.getInputs().begin() + 1, funcType.getInputs().end());

        method->declaredFuncType = funcType;
        method->funcType = getFunctionType(inputs, {resultRefType}, funcType.isVarArg());
        cppVTableHiddenReturns[funcName] = resultType;
        if (beforeThis)
        {
            cppVTableHiddenReturnsBeforeThis.insert(funcName);
        }

        return mlir::success();
    }

    // The SysV (AAPCS64) classification of a trivial C++ record, as far as tslang returns a tuple the
    // same way: one or two eightbytes of class INTEGER, each a whole field (an LLVM struct of i64s
    // and pointers comes back in RAX:RDX / X0:X1; smaller fields would be packed into one register).
    // Whether a record is made of integers and pointers only (booleans, a pointer that may be null,
    // records of them too), as the Itanium ABI returns in general purpose registers; its size, up
    // to 16 bytes, is the call lowering's to check (lowerCppCallArgs)
    bool MLIRGenImpl::isCppRecordReturnedInIntegerRegisters(mlir_ts::TupleType recordType)
    {
        auto fields = recordType.getFields();
        if (fields.empty())
        {
            return false;
        }

        std::function<bool(mlir::Type)> isInteger = [&](mlir::Type type) {
            if (isa<mlir::IntegerType, mlir_ts::BooleanType, mlir_ts::OpaqueType, mlir_ts::ClassType, mlir_ts::RefType,
                    mlir::IndexType>(type))
            {
                return true;
            }

            // Opaque | null: a pointer that may be null
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                return llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                    return isa<mlir_ts::NullType>(member) || isInteger(member);
                });
            }

            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                return isCppRecordReturnedInIntegerRegisters(tupleType);
            }

            return false;
        };

        return llvm::all_of(fields, [&](auto &field) { return isInteger(field.type); });
    }

    // A @cpp class only names the slots of a vtable made by C++, so everything that would add
    // a slot, a field initializer or code of its own is an error, and so is a hierarchy mixing it
    // with ordinary classes: a slot number off by one calls the wrong C++ method, with no error.
    mlir::LogicalResult MLIRGenImpl::mlirGenClassCppVTableCheck(mlir::Location location,
                                                   ClassLikeDeclaration classDeclarationAST,
                                                   ClassInfo::TypePtr newClassPtr, const GenContext &genContext)
    {
        if (MLIRHelper::hasDecorator(classDeclarationAST, CPP_VTABLE_OLD_NAME))
        {
            emitError(location) << TSLANG_CODE(20394) << "@" CPP_VTABLE_OLD_NAME " is now @" CPP_VTABLE ", and a virtual method needs @" CPP_SLOT "(N)";
            return mlir::failure();
        }

        if (!newClassPtr->isCppVTable)
        {
            // an ordinary class can't add to a C++ vtable
            for (auto &base : newClassPtr->baseClasses)
            {
                // a base that did not resolve is null
                if (base && base->isCppVTable)
                {
                    emitError(location) << TSLANG_CODE(20395) << "class '" << newClassPtr->fullName << "' can't extend the @" CPP_VTABLE " class '"
                                        << base->fullName << "': it has to be @" CPP_VTABLE " too";
                    return mlir::failure();
                }
            }

            if (MLIRHelper::hasDecorator(classDeclarationAST, CPP_VTABLE_SIZE))
            {
                emitError(location) << TSLANG_CODE(20396) << "@" CPP_VTABLE_SIZE " is for a @" CPP_VTABLE " class";
                return mlir::failure();
            }

            for (auto &classMember : classDeclarationAST->members)
            {
                for (auto decorator : {CPP_SLOT, CPP_VIRTUAL, CPP_DESTRUCTOR})
                {
                    if (MLIRHelper::hasDecorator(classMember, decorator))
                    {
                        emitError(loc(classMember)) << TSLANG_CODE(20397) << "@" << decorator << " is for a method of a @" CPP_VTABLE " class";
                        return mlir::failure();
                    }
                }
            }

            return mlir::success();
        }

        auto failed = false;
        auto error = [&](mlir::Location errorLocation) -> mlir::InFlightDiagnostic {
            failed = true;
            return emitError(errorLocation) << TSLANG_CODE(20398);
        };

        if (compileOptions.targetInfo.memberCallsUseThiscall)
        {
            error(location) << "a @" CPP_VTABLE " class can't be used on this target: its C++ methods are __thiscall";
        }

        if (newClassPtr->isStatic)
        {
            error(location) << "a static class can't be @" CPP_VTABLE;
        }

        if (classDeclarationAST->typeParameters.size() > 0)
        {
            error(location) << "a generic class can't be @" CPP_VTABLE;
        }

        for (auto &base : newClassPtr->baseClasses)
        {
            if (!base->isCppVTable)
            {
                error(location) << "the @" CPP_VTABLE " class '" << newClassPtr->fullName << "' can only extend a @" CPP_VTABLE
                                << " class, not '" << base->fullName << "'";
            }
        }

        for (auto &heritageClause : classDeclarationAST->heritageClauses)
        {
            if (heritageClause->token == SyntaxKind::ImplementsKeyword)
            {
                error(loc(heritageClause)) << "a @" CPP_VTABLE " class can't implement an interface";
            }
        }

        // implementing C++ methods (isCppVTableImplementation): bodies, a constructor and field
        // initializers are its own; it is not exported, as an importer would get its declaration
        // only, with the methods' bodies but not the vtable they are in
        auto implementation = newClassPtr->isCppVTableImplementation;
        if (implementation && getExportModifier(classDeclarationAST))
        {
            error(location) << "a @" CPP_VTABLE " class implementing C++ methods can't be exported";
        }

        for (auto &classMember : classDeclarationAST->members)
        {
            auto memberLocation = loc(classMember);
            if (hasModifier(classMember, SyntaxKind::StaticKeyword))
            {
                error(memberLocation) << "a @" CPP_VTABLE " class can't have static members";
                continue;
            }

            // a method with @slot(N) is a C++ virtual method, as is one overriding a base class's
            // slot; with a body, it implements it (isCppVTableImplementation). Without @slot, a
            // method with a body is a TypeScript method of the class, and one without is a C++
            // non-virtual method, called by its symbol.
            if (classMember == SyntaxKind::MethodDeclaration)
            {
                auto slot = getCppSlot(classMember, genContext);
                if (slot == -2)
                {
                    error(memberLocation) << "@" CPP_SLOT " takes the slot number, an integer from 0";
                    continue;
                }

                auto methodName = getCppMethodName(classMember, genContext);
                auto overrides = isCppBaseSlot(newClassPtr, methodName);
                if (slot < 0 && overrides && isCppBaseSlot(newClassPtr, (cppOverloadedName(methodName) + CPP_OVERLOAD_SEPARATOR "1").str()))
                {
                    // by name, it would take the slot of the first of them
                    error(memberLocation) << "'" << cppOverloadedName(methodName) << "' is overloaded in a base class: an override "
                                          << "names the slot it overrides, @" CPP_SLOT "(N)";
                    continue;
                }
                if (slot < 0 && !overrides)
                {
                    auto hasBody = static_cast<bool>(classMember.as<MethodDeclaration>()->body);
                    if (hasModifier(classMember, SyntaxKind::AbstractKeyword))
                    {
                        error(memberLocation) << "the abstract method '" << cppOverloadedName(methodName) << "' of a @" CPP_VTABLE
                                              << " class needs @" CPP_VIRTUAL " or @" CPP_SLOT "(N), its vtable slot";
                    }
                    else if (!hasBody && !newClassPtr->isImport && !declarationMode)
                    {
                        auto hasLinkName = false;
                        iterateDecorators(classMember, genContext, [&](StringRef name, SmallVector<StringRef> args) {
                            // a @cppname that doesn't mangle is reported where the method is made
                            hasLinkName |= (name == DLL_NAME || name == CPP_NAME) && !args.empty();
                        });

                        if (!hasLinkName)
                        {
                            error(memberLocation) << "'" << cppOverloadedName(methodName) << "' has no @" CPP_SLOT ", so it isn't virtual: mark a "
                                                  << "C++ virtual method @" CPP_VIRTUAL " or give it its slot, @" CPP_SLOT "(N), or a non-virtual one its "
                                                  << "symbol, @" LINK_NAME "(\"...\"), or its C++ declaration, @" CPP_NAME "(\"...\")";
                        }
                    }
                }

                continue;
            }

            if (classMember == SyntaxKind::PropertyDeclaration)
            {
                // a field of the C++ object, after its vtable pointer
                auto propertyDeclaration = classMember.as<PropertyDeclaration>();
                if (propertyDeclaration->initializer && !implementation)
                {
                    error(memberLocation) << "a field of a @" CPP_VTABLE " class can't have an initializer";
                }

                if (hasModifier(classMember, SyntaxKind::AccessorKeyword))
                {
                    error(memberLocation) << "a @" CPP_VTABLE " class can't have accessor fields";
                }

                continue;
            }

            if (classMember == SyntaxKind::Constructor)
            {
                if (!implementation)
                {
                    error(memberLocation) << "a @" CPP_VTABLE " class can't have a constructor: its objects are made by C++, "
                                          << "unless its methods have bodies";
                }

                continue;
            }

            // accessors are generated methods: their slots wouldn't follow the declaration order
            error(memberLocation) << "a @" CPP_VTABLE " class can only have methods and fields";
        }

        return failed ? mlir::failure() : mlir::success();
    }

    // The key of a class member in cppVirtualSlots: its node, whatever type it is seen as
    static const void *cppMemberKey(Node member)
    {
        return member.operator->();
    }

    // @slot(N) of a class member: N; -1 without @slot, -2 when its argument isn't a slot number. A
    // @virtual or @destructor method has the slot mlirGenClassCppVirtualSlots gave it (an explicit
    // @slot wins), or -3 before it is given one.
    int MLIRGenImpl::getCppSlot(ClassElement classMember, const GenContext &genContext)
    {
        auto slot = -1;
        auto numbered = false;
        auto explicitSlot = false;
        iterateDecorators(classMember, genContext, [&](StringRef name, SmallVector<StringRef> args) {
            if (name == CPP_VIRTUAL || name == CPP_DESTRUCTOR)
            {
                numbered = true;
                return;
            }

            if (name != CPP_SLOT)
            {
                return;
            }

            explicitSlot = true;

            unsigned value;
            if (args.size() != 1 || args.front().getAsInteger(10, value) || value > (unsigned)std::numeric_limits<int>::max())
            {
                slot = -2;
                return;
            }

            slot = static_cast<int>(value);
        });

        if (numbered && !explicitSlot)
        {
            auto it = cppVirtualSlots.find(cppMemberKey(classMember));
            return it != cppVirtualSlots.end() ? it->second : -3;
        }

        return slot;
    }
    // @virtual and @destructor (CPP_VIRTUAL, CPP_DESTRUCTOR): the compiler numbers a @cpp class's
    // virtual methods for the target as its C++ compiler does, so one binding serves every target.
    // A base class's slots come first. Of this class's methods, one with the name and parameter
    // types of a base class's virtual method overrides it, in its slot; the others are new slots,
    // in declaration order, except that
    // - under MSVC, overloads of one name are grouped where the first of them is declared, in
    //   reverse declaration order, and the destructor is one slot (the scalar deleting destructor);
    // - under the Itanium ABI, the destructor is two slots (the complete and the deleting one).
    // The class declares all its virtual methods (a slot it leaves out shifts the next ones), so a
    // class numbering its new methods with @slot(N) can't use @virtual too, and a base class's
    // size must be known: its own methods are @virtual, or it says @vtablesize(N).
    mlir::LogicalResult MLIRGenImpl::mlirGenClassCppVirtualSlots(mlir::Location location, ClassLikeDeclaration classDeclarationAST,
                                                                ClassInfo::TypePtr newClassPtr, const GenContext &genContext)
    {
        auto msvc = compileOptions.targetInfo.msvcVTableLayout;

        auto baseSize = 0;
        auto baseDestructor = -1;
        ClassInfo::TypePtr baseClass;
        for (auto &base : newClassPtr->baseClasses)
        {
            baseClass = base;
            baseSize = base->cppVTableSize;
            baseDestructor = base->cppDestructorSlot;
        }

        // the base classes' virtual methods, by C++ name: what a method here may override
        struct BaseSlot
        {
            int slot;
            mlir::ArrayRef<mlir::Type> params;
        };

        llvm::StringMap<SmallVector<BaseSlot>> baseSlots;
        std::function<void(ClassInfo::TypePtr)> collect = [&](ClassInfo::TypePtr classInfo) {
            for (auto &base : classInfo->baseClasses)
            {
                for (auto &method : base->methods)
                {
                    auto funcType = method.declaredFuncType ? method.declaredFuncType : method.funcType;
                    if (method.isStatic || method.cppSlot < 0 || method.isCppSlotGap || method.isCppDestructor || !funcType)
                    {
                        continue;
                    }

                    baseSlots[cppOverloadedName(method.name)].push_back(
                        {method.cppSlot, funcType.getInputs().drop_front(funcType.getNumInputs() > 0 ? 1 : 0)});
                }

                collect(base);
            }
        };
        collect(newClassPtr);

        auto declaredSize = -1;
        iterateDecorators(classDeclarationAST, genContext, [&](StringRef name, SmallVector<StringRef> args) {
            unsigned value;
            if (name == CPP_VTABLE_SIZE)
            {
                declaredSize = args.size() == 1 && !args.front().getAsInteger(10, value) && value <= (unsigned)std::numeric_limits<int>::max()
                    ? static_cast<int>(value) : -2;
            }
        });

        if (declaredSize == -2)
        {
            emitError(location) << TSLANG_CODE(20399) << "@" CPP_VTABLE_SIZE " takes the number of slots, an integer from 0";
            return mlir::failure();
        }

        struct NewSlot
        {
            ClassElement member;
            std::string name;
            bool destructor;
        };

        SmallVector<NewSlot> newSlots;
        auto ownDestructor = -1;
        auto slotsOfItsOwn = false;
        auto failed = false;
        for (auto &classMember : classDeclarationAST->members)
        {
            if (classMember != SyntaxKind::MethodDeclaration || hasModifier(classMember, SyntaxKind::StaticKeyword))
            {
                continue;
            }

            auto memberLocation = loc(classMember);
            auto methodDeclaration = classMember.as<MethodDeclaration>();
            auto isVirtual = MLIRHelper::hasDecorator(classMember, CPP_VIRTUAL);
            auto isDestructor = MLIRHelper::hasDecorator(classMember, CPP_DESTRUCTOR);
            auto explicitSlot = -1;
            auto hasSlot = false;
            iterateDecorators(classMember, genContext, [&](StringRef name, SmallVector<StringRef> args) {
                unsigned value;
                if (name == CPP_SLOT)
                {
                    hasSlot = true;
                    if (args.size() == 1 && !args.front().getAsInteger(10, value) && value <= (unsigned)std::numeric_limits<int>::max())
                    {
                        explicitSlot = static_cast<int>(value);
                    }
                }
            });

            if (isDestructor)
            {
                if (methodDeclaration->parameters.size() > 0)
                {
                    emitError(memberLocation) << TSLANG_CODE(20400) << "a C++ destructor (@" CPP_DESTRUCTOR ") takes no parameters";
                    failed = true;
                    continue;
                }

                if (hasSlot)
                {
                    // the destructor in a slot given by hand: an import's, or a binding for one target
                    ownDestructor = explicitSlot;
                    slotsOfItsOwn |= baseSize < 0 || explicitSlot >= baseSize;
                }
                else if (baseDestructor >= 0)
                {
                    // overriding the base class's
                    cppVirtualSlots[cppMemberKey(classMember)] = baseDestructor;
                }
                else
                {
                    newSlots.push_back({classMember, "~", true});
                }

                continue;
            }

            if (hasSlot)
            {
                // a slot of its own, not one of a base class's
                slotsOfItsOwn |= baseSize < 0 || explicitSlot >= baseSize;
                continue;
            }

            if (!isVirtual)
            {
                continue;
            }

            auto name = cppOverloadedName(MLIRHelper::getName(methodDeclaration->name)).str();
            auto it = baseSlots.find(name);
            if (it != baseSlots.end())
            {
                // an override of the base class's method with these parameters
                SmallVector<mlir::Type> params;
                auto typed = true;
                for (auto &parameter : methodDeclaration->parameters)
                {
                    auto type = parameter->type ? getType(parameter->type, genContext) : mlir::Type();
                    typed &= static_cast<bool>(type);
                    params.push_back(type);
                }

                if (!typed)
                {
                    emitError(memberLocation) << TSLANG_CODE(20401) << "'" << name << "' is a virtual method of a base class too: give every parameter "
                                              << "its type, to tell whether this one overrides it";
                    failed = true;
                    continue;
                }

                auto overridden = llvm::find_if(it->second, [&](BaseSlot &base) { return base.params == mlir::ArrayRef<mlir::Type>(params); });
                if (overridden != it->second.end())
                {
                    cppVirtualSlots[cppMemberKey(classMember)] = overridden->slot;
                    continue;
                }
            }

            newSlots.push_back({classMember, name, false});
        }

        if (failed)
        {
            return mlir::failure();
        }

        auto size = baseSize;
        if (!newSlots.empty())
        {
            if (baseSize < 0)
            {
                emitError(location) << TSLANG_CODE(20402) << "the @" CPP_VTABLE " class '" << newClassPtr->fullName << "' numbers its virtual methods with @"
                                    << CPP_VIRTUAL ", but where they start isn't known: its base class '"
                                    << (baseClass ? baseClass->fullName : StringRef()) << "' names its slots with @" CPP_SLOT
                                    "(N). Declare the base class's virtual methods with @" CPP_VIRTUAL " too, or give it @"
                                    CPP_VTABLE_SIZE "(N)";
                return mlir::failure();
            }

            if (slotsOfItsOwn)
            {
                emitError(location) << TSLANG_CODE(20403) << "the @" CPP_VTABLE " class '" << newClassPtr->fullName << "' gives its new virtual methods "
                                    << "both @" CPP_VIRTUAL " and @" CPP_SLOT "(N): number them all with one or the other";
                return mlir::failure();
            }

            SmallVector<NewSlot> ordered;
            if (msvc)
            {
                // grouped by name where the first is declared, each group in reverse order
                SmallVector<std::string> names;
                for (auto &newSlot : newSlots)
                {
                    if (!llvm::is_contained(names, newSlot.name))
                    {
                        names.push_back(newSlot.name);
                    }
                }

                for (auto &name : names)
                {
                    for (auto &newSlot : llvm::reverse(newSlots))
                    {
                        if (newSlot.name == name)
                        {
                            ordered.push_back(newSlot);
                        }
                    }
                }
            }
            else
            {
                ordered = newSlots;
            }

            for (auto &newSlot : ordered)
            {
                cppVirtualSlots[cppMemberKey(newSlot.member)] = size;
                if (newSlot.destructor)
                {
                    ownDestructor = size;
                }

                size += newSlot.destructor && !msvc ? 2 : 1;
            }
        }
        else if (slotsOfItsOwn)
        {
            size = -1;
        }

        if (declaredSize >= 0)
        {
            if (size >= 0 && declaredSize < size)
            {
                emitError(location) << TSLANG_CODE(20404) << "the @" CPP_VTABLE " class '" << newClassPtr->fullName << "' has " << size
                                    << " slots, more than its @" CPP_VTABLE_SIZE "(" << declaredSize << ")";
                return mlir::failure();
            }

            size = declaredSize;
        }

        newClassPtr->cppVTableSize = size;
        newClassPtr->cppDestructorSlot = ownDestructor >= 0 ? ownDestructor : baseDestructor;
        return mlir::success();
    }


    // Whether a base class of a @cpp class has a virtual method named methodName: a method of the
    // class with that name overrides it, as in C++, without @slot of its own
    bool MLIRGenImpl::isCppBaseSlot(ClassInfo::TypePtr classInfo, StringRef methodName)
    {
        for (auto &base : classInfo->baseClasses)
        {
            if (llvm::any_of(base->methods, [&](auto &method) { return method.name == methodName && method.isVirtual && !method.isStatic; })
                || isCppBaseSlot(base, methodName))
            {
                return true;
            }
        }

        return false;
    }

    std::string MLIRGenImpl::getCppMethodName(ClassElement classMember, const GenContext &genContext)
    {
        std::string methodName;
        std::string propertyName;
        if (mlir::failed(getMethodNameOrPropertyName(false, classMember.as<SignatureDeclarationBase>(), methodName, propertyName, genContext)))
        {
            return std::string();
        }

        return methodName;
    }

    // A method of a @cpp class is a C++ virtual method (a vtable slot) with @slot(N), when abstract,
    // or when it overrides a base class's slot by name; otherwise it isn't virtual
    bool MLIRGenImpl::isCppVirtualMethod(ClassInfo::TypePtr classInfo, ClassElement classMember, const GenContext &genContext)
    {
        if (classMember != SyntaxKind::MethodDeclaration || hasModifier(classMember, SyntaxKind::StaticKeyword))
        {
            return false;
        }

        return getCppSlot(classMember, genContext) != -1 || hasModifier(classMember, SyntaxKind::AbstractKeyword)
            || isCppBaseSlot(classInfo, getCppMethodName(classMember, genContext));
    }

    // A @cpp class implements C++ methods when one of its virtual methods has a body; a body of a
    // method that isn't virtual is TypeScript's, and leaves the class a binding to C++ objects
    bool MLIRGenImpl::isCppVTableImplementation(ClassLikeDeclaration classDeclarationAST, ClassInfo::TypePtr classInfo,
                                                const GenContext &genContext)
    {
        return llvm::any_of(classDeclarationAST->members, [&](ClassElement member) {
            return member == SyntaxKind::MethodDeclaration && member.as<MethodDeclaration>()->body
                && isCppVirtualMethod(classInfo, member, genContext);
        });
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassCheckIfDeclaration(mlir::Location location,
                                                       ClassLikeDeclaration classDeclarationAST,
                                                       ClassInfo::TypePtr newClassPtr, const GenContext &genContext)
    {
        if (declarationMode)
        {
            newClassPtr->isDeclaration = true;
            return mlir::success();
        }

        if (classDeclarationAST != SyntaxKind::ClassExpression)
        {
            return mlir::success();
        }

        newClassPtr->isExpression = true;

        // a class expression is a value unless a method of it has no body (`x = class { static func(); }`, a type only):
        // `const C = class {}` (or `class { x: number }`) was taken as declared elsewhere, its `new` was never made and
        // `new C()` failed to link (#1925)
        for (auto &classMember : classDeclarationAST->members)
        {
            if (classMember == SyntaxKind::MethodDeclaration || classMember == SyntaxKind::Constructor ||
                classMember == SyntaxKind::GetAccessor || classMember == SyntaxKind::SetAccessor)
            {
                if (!classMember.as<FunctionLikeDeclarationBase>()->body)
                {
                    newClassPtr->isDeclaration = true;
                    return mlir::success();
                }
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassTypeSetFields(ClassInfo::TypePtr newClassPtr,
                                                  SmallVector<mlir_ts::FieldInfo> &fieldInfos)
    {
        if (newClassPtr)
        {
            mlir::cast<mlir_ts::ClassStorageType>(newClassPtr->classType.getStorageType()).setFields(fieldInfos);
            return mlir::success();
        }

        return mlir::failure();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassStorageType(mlir::Location location, ClassLikeDeclaration classDeclarationAST,
                                                ClassInfo::TypePtr newClassPtr, const GenContext &genContext)
    {
        MLIRCodeLogic mcl(builder, compileOptions);
        SmallVector<mlir_ts::FieldInfo> fieldInfos;

        // add base classes
        for (auto &heritageClause : classDeclarationAST->heritageClauses)
        {
            if (mlir::failed(mlirGenClassHeritageClause(classDeclarationAST, newClassPtr, heritageClause, fieldInfos,
                                                        genContext)))
            {
                return mlir::failure();
            }
        }

        // with the base classes known: a method with a body implements a C++ method when it
        // overrides a base's slot, which the guess made with the class (any method with a body)
        // couldn't tell from a method of TypeScript's own
        if (newClassPtr->isCppVTable && newClassPtr->isCppVTableImplementation
            && !isCppVTableImplementation(classDeclarationAST, newClassPtr, genContext))
        {
            newClassPtr->isCppVTableImplementation = false;
            newClassPtr->isDeclaration = true;
        }

#if ENABLE_RTTI
        if (newClassPtr->isCppVTable || newClassPtr->isValue)
        {
            // no RTTI: a C++ object can't answer `instanceof`, nor can a value, which has no vtable
        }
        else if (newClassPtr->isDynamicImport)
        {
            mlirGenCustomRTTIDynamicImport(location, classDeclarationAST, newClassPtr, genContext);
        }
        else if (!newClassPtr->isStatic)
        {
            newClassPtr->hasVirtualTable = true;
            mlirGenCustomRTTI(location, classDeclarationAST, newClassPtr, genContext);
        }
#endif

        if (!newClassPtr->isStatic && (!newClassPtr->isCppVTable || newClassPtr->isCppVTableImplementation))
        {
            mlirGenClassSizeStaticField(location, classDeclarationAST, newClassPtr, genContext);
        }

        // the locals of the function around it its members read (findClassCaptures)
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            for (auto &item : newClassPtr->capturedVars)
            {
                fieldInfos.push_back({MLIRHelper::TupleFieldName(ownCaptureField(item.getValue()->getName()), builder.getContext()),
                                      mth.convertConstArrayTypeToArrayType(mth.convertConstTupleTypeToTupleType(item.getValue()->getType())),
                                      false, mlir_ts::AccessLevel::Public});
            }
        }
        else if (!newClassPtr->capturedVars.empty())
        {
            fieldInfos.push_back({MLIRHelper::TupleFieldName(CAPTURED_NAME, builder.getContext()),
                                  mcl.CaptureType(newClassPtr->capturedVars), false, mlir_ts::AccessLevel::Public});
        }

        // non-static first
        newClassPtr->fieldDeclarationError = false;
        for (auto &classMember : classDeclarationAST->members)
        {
            if (mlir::failed(mlirGenClassFieldMember(newClassPtr, classMember, fieldInfos, false, genContext)))
            {
                return mlir::failure();
            }
        }

        mlirGenClassGetterOnlyForBase(newClassPtr, classDeclarationAST);

        if (newClassPtr->getHasVirtualTableVariable())
        {
            auto fieldId = MLIRHelper::TupleFieldName(VTABLE_NAME, builder.getContext());
            if (fieldInfos.size() == 0 || fieldInfos.front().id != fieldId)
            {
                fieldInfos.insert(fieldInfos.begin(), {fieldId, getOpaqueType(), false, mlir_ts::AccessLevel::Public});
            }
        }

        mlirGenClassTypeSetFields(newClassPtr, fieldInfos);

        // a field declared wrongly (fieldDeclarationError) is laid out anyway, and the class fails only now: a
        // class left with no layout sent a later read of a base class's field into endless recursion
        return mlir::failure(newClassPtr->fieldDeclarationError);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassStaticFields(mlir::Location location, ClassLikeDeclaration classDeclarationAST,
                                                 ClassInfo::TypePtr newClassPtr, const GenContext &genContext)
    {
        // dummy class, not used, needed to sync code
        // TODO: refactor it
        SmallVector<mlir_ts::FieldInfo> fieldInfos;

        // static second
        // TODO: if I use static method in static field initialization, test if I need process static fields after
        // static methods
        for (auto &classMember : classDeclarationAST->members)
        {
            if (mlir::failed(mlirGenClassFieldMember(newClassPtr, classMember, fieldInfos, true, genContext)))
            {
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassMembers(mlir::Location location, ClassLikeDeclaration classDeclarationAST,
                                            ClassInfo::TypePtr newClassPtr, const GenContext &genContext)
    {
        // clear all flags
        // extra fields - first, we need .instanceOf first for typr Any

        // dummy class, not used, needed to sync code
        // TODO: refactor it
        SmallVector<mlir_ts::FieldInfo> fieldInfos;

        // process indexes first
        for (auto &classMember : classDeclarationAST->members)
        {
            if (classMember == SyntaxKind::IndexSignature)
            {
                if (mlir::failed(mlirGenClassIndexMember(newClassPtr, classMember, genContext)))
                {
                    return mlir::failure();
                }
            }
        }

        addInheritedStaticsReadingThis(classDeclarationAST, newClassPtr);
        inheritAbstractFieldAccessorMarkers(classDeclarationAST, newClassPtr);

        // the indexer's `get` and `set` next: a member before them (`static of(v) { const r = new V<T>(1); r[0] = v; }`)
        // reads and writes through them, and found none (#1677). One that can't be made yet is made in its turn, below
        if (!newClassPtr->indexes.empty())
        {
            auto orderWeight = static_cast<int>(newClassPtr->extraMembers.size());
            for (auto &classMember : classDeclarationAST->members)
            {
                orderWeight++;
                if (classMember != SyntaxKind::MethodDeclaration || hasModifier(classMember, SyntaxKind::StaticKeyword))
                {
                    continue;
                }

                auto memberName = MLIRHelper::getName(classMember->name);
                if (memberName == INDEX_ACCESS_GET_FIELD_NAME || memberName == INDEX_ACCESS_SET_FIELD_NAME)
                {
                    (void)mlirGenClassMethodMember(classDeclarationAST, newClassPtr, classMember, orderWeight, genContext);
                }
            }
        }

        // A member that fails can leave the builder before an op it made and then erased, as a statement can (processStatements): the
        // next one, or its next try, inserted through that dangling position (#2837)
        auto insertionPointBefore = builder.saveInsertionPoint();
        auto isMade = [&](mlir::LogicalResult result) {
            if (mlir::failed(result))
            {
                builder.restoreInsertionPoint(insertionPointBefore);
            }

            return mlir::succeeded(result);
        };

        // add methods when we have classType
        auto notResolved = 0;
        do
        {
            LLVM_DEBUG(llvm::dbgs() << "\n****** \tclass members: " << newClassPtr->fullName << " not resolved: " << notResolved;);

            auto lastTimeNotResolved = notResolved;
            notResolved = 0;

            auto orderWeight = 0;
            for (auto &classMember : newClassPtr->extraMembers)
            {
                orderWeight++;
                if (!isMade(mlirGenClassMethodMember(classDeclarationAST, newClassPtr, classMember, orderWeight, genContext)))
                {
                    notResolved++;
                }
            }

            // the slots again, now that it has its `.instanceOf`, which is the first of them: a method giving `this` as an interface reads
            // the interface's (of a generic class made in a function it read slot 0, and the program crashed, #3078)
            {
                llvm::SmallVector<VirtualMethodOrInterfaceVTableInfo, 1> slots;
                newClassPtr->getVirtualTable(slots);
            }

            for (auto &classMember : classDeclarationAST->members)
            {
                orderWeight++;

                // DEBUG ON
                LLVM_DEBUG(ClassMethodMemberInfo classMethodMemberInfo(newClassPtr, classMember);\
                    auto funcLikeDeclaration = classMember.as<FunctionLikeDeclarationBase>();\
                    getMethodNameOrPropertyName(\
                        newClassPtr->isStatic,\
                        funcLikeDeclaration,\
                        classMethodMemberInfo.methodName,\
                        classMethodMemberInfo.propertyName,\
                        genContext);\
                llvm::dbgs() << "\n****** \tprocessing: " << newClassPtr->fullName << "." << classMethodMemberInfo.methodName;);

                // static fields
                if (!isMade(mlirGenClassFieldMember(newClassPtr, classMember, fieldInfos, true, genContext)))
                {
                    LLVM_DEBUG(llvm::dbgs() << "\n\tNOT RESOLVED FIELD.");
                    notResolved++;
                }

                if (!isMade(mlirGenClassMethodMember(classDeclarationAST, newClassPtr, classMember, orderWeight, genContext)))
                {
                    LLVM_DEBUG(ClassMethodMemberInfo classMethodMemberInfo(newClassPtr, classMember);\
                        auto funcLikeDeclaration = classMember.as<FunctionLikeDeclarationBase>();\
                        getMethodNameOrPropertyName(\
                            newClassPtr->isStatic,\
                            funcLikeDeclaration,\
                            classMethodMemberInfo.methodName,\
                            classMethodMemberInfo.propertyName,\
                            genContext);\
                        llvm::dbgs() << "\n\tNOT RESOLVED MEMBER: " << classMethodMemberInfo.methodName;);
                    notResolved++;
                }

                if (mlir::failed(mlirGenClassStaticBlockMember(classDeclarationAST, newClassPtr, classMember, genContext)))
                {
                    return mlir::failure();
                }
            }

            // Here, not before the members: it is the static fields just made that say they need it. Asked before, a class
            // whose fields were first seen now had none, and `static v: number = C.later()` stayed 0 (#2656)
            if (mlir::failed(mlirGenClassDefaultStaticConstructor(classDeclarationAST, newClassPtr, genContext)))
            {
                return mlir::failure();
            }

            for (auto &classMember : newClassPtr->extraMembersPost)
            {
                orderWeight++;

                // (the static constructor made for it: mlirGenClassDefaultStaticConstructor)
                if (newClassPtr->staticsMadeByAnother && classMember == SyntaxKind::Constructor
                    && hasModifier(classMember, SyntaxKind::StaticKeyword))
                {
                    continue;
                }

                if (!isMade(mlirGenClassMethodMember(classDeclarationAST, newClassPtr, classMember, orderWeight, genContext)))
                {
                    notResolved++;
                }
            }            

            // repeat if not all resolved
            if (lastTimeNotResolved > 0 && lastTimeNotResolved == notResolved)
            {
                // class can depend on other class declarations
                // theModule.emitError("can't resolve dependencies in class: ") << newClassPtr->name;
                staticBlockConstructors.clear();
                return mlir::failure();
            }

        } while (notResolved > 0);

        // the static blocks, after the static constructor that makes the static fields (mlirGenClassStaticBlockMember)
        for (auto &[location, name] : staticBlockConstructors)
        {
            // (a generic class's block runs once, not for each of its types, #2968)
            if (llvm::any_of(theModule.getBody()->getOps<mlir_ts::GlobalConstructorOp>(),
                             [&](auto existing) { return existing.getGlobalName() == name; }))
            {
                continue;
            }

            addGlobalConstructor(location, name);
            noteStaticConstructor(classDeclarationAST.operator->(), name);
        }

        staticBlockConstructors.clear();

        clearMembersProcessStates(classDeclarationAST, newClassPtr);

        return mlir::success();
    }

    // The class a value read from a module `const` names: the const is a constant global set from that class
    // (`ts.ClassRef` in its initializer) and its type is that class's value. Null for anything else.
    mlir::Type MLIRGenImpl::classOfModuleConstClassValue(mlir::Value value, mlir_ts::ClassValueType classValueType)
    {
        auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
        auto addressOfOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>() : mlir_ts::AddressOfOp();
        if (!addressOfOp || addressOfOp.getOffset())
        {
            return mlir::Type();
        }

        auto globalOp = lookupModuleSymbol<mlir_ts::GlobalOp>(addressOfOp.getGlobalName());
        if (!globalOp || !globalOp.getConstant() || globalOp.getType() != classValueType
            || globalOp.getInitializerRegion().empty())
        {
            return mlir::Type();
        }

        auto classType = classValueType.getClassType();
        auto refsTheClass = false;
        auto refsAnother = false;
        globalOp.getInitializerRegion().walk([&](mlir_ts::ClassRefOp classRefOp) {
            (classRefOp.getType() == classType ? refsTheClass : refsAnother) = true;
        });

        return refsTheClass && !refsAnother ? classType : mlir::Type();
    }

    // The default library's Iterable<T> is an object with `next`, as a generator is one; TypeScript's has
    // [Symbol.iterator](), and so has the class. It is made an Iterable where one is wanted, by its iterator
    // (castIterableToIterator), so there is nothing to see it by here (#1682).
    bool MLIRGenImpl::implementsByIterator(ClassLikeDeclaration classDeclarationAST, mlir_ts::InterfaceType interfaceType)
    {
        // (an interface that extends one too, `interface Collection<T> extends Iterable<T> { size: number }`, #3003)
        std::function<bool(StringRef)> isIterable = [&](StringRef name) {
            if (name.starts_with("Iterable") || name.starts_with("AsyncIterable"))
            {
                return true;
            }

            auto interfaceInfo = getInterfaceInfoByFullName(name);
            return interfaceInfo && llvm::any_of(interfaceInfo->extends, [&](auto &extent) { return isIterable(std::get<1>(extent)->fullName); });
        };
        if (!isIterable(interfaceType.getName().getValue()))
        {
            return false;
        }

        // `next(): T | undefined` of a queue, beside its [Symbol.iterator](): no iterator's
        auto isOfIterator = [](Node member) {
            auto type = member == SyntaxKind::MethodDeclaration ? member.as<MethodDeclaration>()->type : TypeNode();
            return !type || type == SyntaxKind::TypeReference || type == SyntaxKind::TypeLiteral;
        };
        auto hasIterator = false;
        for (auto &classMember : classDeclarationAST->members)
        {
            if (!classMember->name)
            {
                continue;
            }

            if (classMember->name == SyntaxKind::ComputedPropertyName)
            {
                auto expression = classMember->name.as<ComputedPropertyName>()->expression;
                if (expression == SyntaxKind::PropertyAccessExpression)
                {
                    auto key = MLIRHelper::getName(expression.as<PropertyAccessExpression>()->name);
                    hasIterator |= key == SYMBOL_ITERATOR || key == SYMBOL_ASYNC_ITERATOR;
                }
            }
            else if (MLIRHelper::getName(classMember->name) == "next" && isOfIterator(classMember))
            {
                return false;
            }
        }

        return hasIterator && iteratorElementType(interfaceType);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassHeritageClause(ClassLikeDeclaration classDeclarationAST,
                                                   ClassInfo::TypePtr newClassPtr, HeritageClause heritageClause,
                                                   SmallVector<mlir_ts::FieldInfo> &fieldInfos,
                                                   const GenContext &genContext)
    {
        MLIRCodeLogic mcl(builder, compileOptions);

        if (heritageClause->token == SyntaxKind::ExtendsKeyword)
        {
            auto &baseClassInfos = newClassPtr->baseClasses;

            for (auto &extendingType : heritageClause->types)
            {
                // (the ops the base expression makes here: only those may be erased below)
                auto *insertionBlock = builder.getInsertionBlock();
                auto insertionPoint = builder.getInsertionPoint();
                mlir::Operation *opBefore =
                    insertionBlock && insertionPoint != insertionBlock->begin() ? &*std::prev(insertionPoint) : nullptr;
                auto result = mlirGen(extendingType, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                auto baseValue = V(result);
                auto madeHere = [&](mlir::Operation *op) {
                    if (!insertionBlock || op->getBlock() != insertionBlock)
                    {
                        return false;
                    }

                    for (auto *made = opBefore ? opBefore->getNextNode() : &insertionBlock->front(); made;
                         made = made->getNextNode())
                    {
                        if (made == op)
                        {
                            return true;
                        }
                    }

                    return false;
                };
                auto baseType = baseValue.getType();

                // a module `const` naming a class (`const k = B; class D extends k`) holds that class's value
                // (TSLANG 172), set once from the class itself: the base is that class, known at compile time
                // (TSLANG 173). A value of a subclass given to the const's type (`const k: typeof B = C`) is not.
                if (auto classValueType = dyn_cast<mlir_ts::ClassValueType>(baseType))
                {
                    if (auto classType = classOfModuleConstClassValue(baseValue, classValueType))
                    {
                        baseType = classType;
                    }
                }

                // only the base's type is wanted. A base named by a parameter (`class extends Base` in a
                // mixin) is read by a load emitted here, outside the function that owns the parameter. Only one made
                // here: a local `const` is read as its initializer's value (`const jS: typeof A = null!; class C
                // extends jS`), and erasing that left the const naming an erased op for the next pass - a crash (tsc's
                // extendPrivateConstructorClass2)
                if (auto baseOp = baseValue.getDefiningOp();
                    baseOp && !isa<mlir_ts::ClassRefOp>(baseOp) && baseOp->use_empty() && madeHere(baseOp))
                {
                    baseOp->erase();
                }

                auto success = false;
                mlir::TypeSwitch<mlir::Type>(baseType)
                    .template Case<mlir_ts::ClassType>([&](auto baseClassType) {
                        auto baseName = baseClassType.getName().getValue();
                        auto classInfo = getClassInfoByFullName(baseName);
                        // a base with no info (not declared yet) went into baseClasses as null, and every walk
                        // of the bases read through it
                        if (!classInfo)
                        {
                            emitError(loc(extendingType)) << TSLANG_CODE(20405) << "base class '" << baseName << "' is not declared yet";
                            return;
                        }

                        // `class A extends A`, or `A extends B` where B already derives from A (TS2506)
                        if (classInfo->isOrDerivesFrom(newClassPtr.get()))
                        {
                            emitError(loc(extendingType)) << TSLANG_CODE(20406) << "'" << newClassPtr->name
                                                          << "' is referenced directly or indirectly in its own base expression";
                            return;
                        }

                        auto fieldId = MLIRHelper::TupleFieldName(baseName, builder.getContext());
                        fieldInfos.push_back({fieldId, baseClassType.getStorageType(), false, mlir_ts::AccessLevel::Public});

                        // a value has no base layout, and nothing extends one: no vtable to override
                        // through
                        if (newClassPtr->isValue)
                        {
                            emitError(loc(extendingType)) << TSLANG_CODE(20407) << "@" VALUE_DECORATOR " class '" << newClassPtr->name
                                                          << "' cannot extend '" << (classInfo ? classInfo->name : baseName) << "'";
                            return;
                        }

                        if (classInfo && classInfo->isValue)
                        {
                            emitError(loc(extendingType)) << TSLANG_CODE(20408) << "class '" << newClassPtr->name << "' cannot extend '"
                                                          << classInfo->name << "': it is @" VALUE_DECORATOR;
                            return;
                        }

                        // calls on a @final class are direct (ClassMethodAccess): an override
                        // would never run
                        if (classInfo && classInfo->isFinal)
                        {
                            emitError(loc(extendingType)) << TSLANG_CODE(20408) << "class '" << newClassPtr->name << "' cannot extend '"
                                                          << classInfo->name << "': it is @" FINAL_DECORATOR;
                            return;
                        }

                        if (std::find(baseClassInfos.begin(), baseClassInfos.end(), classInfo) == baseClassInfos.end())
                        {
                            baseClassInfos.push_back(classInfo);
                        }

                        success = true;
                    })
                    .template Case<mlir_ts::ClassValueType>([&](auto classValueType) {
                        // `typeof A` may hold a subclass of A, laid out otherwise: the base is known at run
                        // time only. A generic mixin given the class (`Mixin(A)`) knows it at compile time
                        emitError(loc(extendingType)) << TSLANG_CODE(20409)
                            << "class cannot extend a class value (" << to_print(classValueType)
                            << "): its class is known at run time only. Take the base as a type parameter, "
                               "`<T extends new (...args: any[]) => {}>(Base: T)`, and give it the class";
                    })
                    .Default([&](auto type) {
                        // e.g. `class Sub extends SomeInterface {}` - real TypeScript rejects
                        // extending an interface (only a class/constructor value is allowed
                        // there) but this compiler doesn't enforce that rule at the heritage-
                        // clause level, so it reaches here instead of being caught earlier.
                        // Confirmed via repro. The original code had no failure-tracking at all
                        // here (unconditionally `return mlir::success()` below regardless of
                        // which case fired) - added `success` so this diagnostic isn't silently
                        // swallowed the way it was on first attempt (emitError alone doesn't
                        // fail this function; verified the fix actually surfaces as a compile
                        // error, not just a silently-succeeding no-op).
                        emitError(loc(extendingType)) << TSLANG_CODE(20410) << "class cannot extend type: " << to_print(type);
                    });

                if (!success)
                {
                    return mlir::failure();
                }
            }
            return mlir::success();
        }

        if (heritageClause->token == SyntaxKind::ImplementsKeyword)
        {
            // a value has no vtable to see it through an interface by
            if (newClassPtr->isValue)
            {
                emitError(loc(heritageClause)) << TSLANG_CODE(20411) << "@" VALUE_DECORATOR " class '" << newClassPtr->name
                                               << "' cannot implement an interface";
                return mlir::failure();
            }

            newClassPtr->hasVirtualTable = true;

            auto &interfaceInfos = newClassPtr->implements;

            for (auto &implementingType : heritageClause->types)
            {
                auto result = mlirGen(implementingType, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                auto ifaceType = V(result);
                auto notDeclaredYet = false;
                mlir::TypeSwitch<mlir::Type>(ifaceType.getType())
                    .template Case<mlir_ts::InterfaceType>([&](mlir_ts::InterfaceType interfaceType) {
                        if (implementsByIterator(classDeclarationAST, interfaceType))
                        {
                            return;
                        }

                        auto ifaceName = interfaceType.getName().getValue();
                        auto found = llvm::find_if(interfaceInfos, [&](ImplementInfo &ifaceInfo) {
                            return ifaceInfo.interface->fullName == ifaceName;
                        });

                        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                        // an interface still being declared has no info yet
                        if (!interfaceInfo)
                        {
                            notDeclaredYet = true;
                            return;
                        }

                        if (found != interfaceInfos.end()) {
                            found->interface = interfaceInfo;
                        } else {
                            interfaceInfos.push_back({interfaceInfo, -1, false});
                        }
                    })
                    .Default([&](auto type) {
                        // e.g. `class X implements SomeTypeAlias` where the alias resolves to an
                        // object-shape TupleType (`type Shape = {area(): number}`) rather than a
                        // declared InterfaceType - real, valid, and common TypeScript (implementing
                        // a type-alias-described shape), confirmed via repro. This compiler's
                        // `implements` handling only accepts a genuine InterfaceType - properly
                        // supporting a TupleType target would need synthesizing an anonymous
                        // interface from it, a separate, scoped feature. Fail cleanly for now.
                        // An interface of a string index signature only is a dictionary (isStringIndexSignatureOnly):
                        // for a class, what it says is only a type check - nothing to implement.
                        if (dictionaryClassInfoOf(type, genContext))
                        {
                            return;
                        }

                        emitError(loc(implementingType)) << TSLANG_CODE(20412) << "class cannot implement type: " << to_print(type);
                    });

                if (notDeclaredYet)
                {
                    emitError(loc(implementingType)) << TSLANG_CODE(20413) << "interface '" << to_print(ifaceType.getType()) << "' is not declared yet";
                    return mlir::failure();
                }
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassDataFieldAccessor(mlir::Location location, ClassInfo::TypePtr newClassPtr, 
            PropertyDeclaration propertyDeclaration, MemberName name, mlir::Type typeIfNotProvided, const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);

        NodeArray<ModifierLike> modifiers;
        for (auto modifier : propertyDeclaration->modifiers)
        {
            if (modifier == SyntaxKind::AccessorKeyword)
            {
                continue;
            }

            modifiers.push_back(modifier);
        }

        // add accessor methods
        if ((propertyDeclaration->internalFlags & InternalFlags::GenerationProcessed) != InternalFlags::GenerationProcessed)
        {            
            // set as generated
            propertyDeclaration->internalFlags |= InternalFlags::GenerationProcessed;

            {
                NodeArray<Statement> statements;

                auto thisToken = nf.createToken(SyntaxKind::ThisKeyword);

                auto propAccess = nf.createPropertyAccessExpression(thisToken, name);

                auto returnStat = nf.createReturnStatement(propAccess);
                statements.push_back(returnStat);

                auto body = nf.createBlock(statements, /*multiLine*/ false);

                auto getMethod = nf.createGetAccessorDeclaration(modifiers, propertyDeclaration->name, {}, undefined, body);

                newClassPtr->extraMembersPost->push_back(getMethod);
            }

            {
                NodeArray<Statement> statements;

                auto thisToken = nf.createToken(SyntaxKind::ThisKeyword);

                auto propAccess = nf.createPropertyAccessExpression(thisToken, name);

                auto setValue =
                    nf.createExpressionStatement(
                        nf.createBinaryExpression(propAccess, nf.createToken(SyntaxKind::EqualsToken), nf.createIdentifier(S("value"))));
                statements.push_back(setValue);

                auto body = nf.createBlock(statements, /*multiLine*/ false);

                auto type = propertyDeclaration->type;
                if (!type && typeIfNotProvided)
                {
                    std::string fieldTypeAlias;
                    fieldTypeAlias += ".";
                    fieldTypeAlias += newClassPtr->fullName.str();
                    fieldTypeAlias += ".";
                    fieldTypeAlias += MLIRHelper::getName(name);
                    type = nf.createTypeReferenceNode(nf.createIdentifier(stows(fieldTypeAlias)), undefined);    

                    getTypeAliasMap().insert({fieldTypeAlias, { typeIfNotProvided, undefined }});
                }

                if (!type)
                {
                    emitError(location) << TSLANG_CODE(20414) << "type for field accessor '" << MLIRHelper::getName(propertyDeclaration->name) << "' must be provided";
                    return mlir::failure();
                }

                auto setMethod = nf.createSetAccessorDeclaration(
                    modifiers, 
                    propertyDeclaration->name, 
                    { nf.createParameterDeclaration(undefined, undefined, nf.createIdentifier(S("value")), undefined, type) }, 
                    body);

                newClassPtr->extraMembersPost->push_back(setMethod);
            }
        }        

        return mlir::success();
    }

    // Accessors made for a field's name (mlirGenClassAbstractFieldAccessors, mlirGenClassFieldAccessorsForBase):
    // abstract ones with no body, or ones reading and writing the class's field of that name - a member
    // access finds a field before an accessor, so `this.prop` in their bodies is the field. A class is
    // processed more than once; they are added once.
    void MLIRGenImpl::mlirGenClassSynthAccessors(ClassInfo::TypePtr newClassPtr, PropertyDeclaration propertyDeclaration,
                                                 mlir::Type type, bool getter, bool setter, bool isAbstract)
    {
        auto name = propertyDeclaration->name;
        auto nameStr = MLIRHelper::getName(name);
        if (llvm::any_of(newClassPtr->extraMembersPost, [&](ClassElement member) {
                return (member == SyntaxKind::GetAccessor || member == SyntaxKind::SetAccessor)
                    && MLIRHelper::getName(member.as<AccessorDeclaration>()->name) == nameStr;
            }))
        {
            return;
        }

        NodeFactory nf(NodeFactoryFlags::None);

        // under own the getter returns a borrow of the field and the setter keeps its value, which a method that
        // can be called through the base from another module says in its signature (`@lends`, `@keeps`)
        auto ownsHeap = compileOptions.memoryModel == MemoryModelOwn && mth.ownsHeapMemory(loc(propertyDeclaration), type);
        auto modifiers = [&](const wchar_t *decorator = nullptr, const wchar_t *argument = nullptr) {
            NodeArray<ModifierLike> modifiers;
            if (ownsHeap && decorator)
            {
                NodeArray<Expression> arguments;
                arguments.push_back(nf.createStringLiteral(argument));
                modifiers.push_back(nf.createDecorator(nf.createCallExpression(nf.createIdentifier(decorator), undefined, arguments)));
            }

            for (auto modifier : propertyDeclaration->modifiers)
            {
                if (modifier == SyntaxKind::PublicKeyword || modifier == SyntaxKind::ProtectedKeyword
                    || modifier == SyntaxKind::PrivateKeyword)
                {
                    modifiers.push_back(modifier);
                }
            }

            if (isAbstract)
            {
                modifiers.push_back(nf.createToken(SyntaxKind::AbstractKeyword));
            }

            return modifiers;
        };

        // the type is known as an mlir type only: named by an alias, as mlirGenClassDataFieldAccessor does
        auto typeAlias = StringRef("." + newClassPtr->fullName.str() + "." + nameStr + ".accessor").copy(stringAllocator);
        getTypeAliasMap()[typeAlias] = { type, undefined };
        auto typeNode = [&]() { return nf.createTypeReferenceNode(nf.createIdentifier(stows(typeAlias.str())), undefined); };

        auto thisField = [&]() { return nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), name); };

        if (getter)
        {
            ts::Block body;
            if (!isAbstract)
            {
                NodeArray<Statement> statements;
                statements.push_back(nf.createReturnStatement(thisField()));
                body = nf.createBlock(statements, /*multiLine*/ false);
            }

            newClassPtr->extraMembersPost.push_back(
                nf.createGetAccessorDeclaration(modifiers(L"" LENDS_DECORATOR, L"this"), name, {}, typeNode(), body));
        }

        if (setter)
        {
            ts::Block body;
            if (!isAbstract)
            {
                NodeArray<Statement> statements;
                statements.push_back(nf.createExpressionStatement(nf.createBinaryExpression(
                    thisField(), nf.createToken(SyntaxKind::EqualsToken), nf.createIdentifier(S("value")))));
                body = nf.createBlock(statements, /*multiLine*/ false);
            }

            newClassPtr->extraMembersPost.push_back(nf.createSetAccessorDeclaration(
                modifiers(L"" KEEPS_DECORATOR, L"value"), name,
                {nf.createParameterDeclaration(undefined, undefined, nf.createIdentifier(S("value")), undefined, typeNode())},
                body));
        }
    }

    // `abstract prop: T` has no storage: it is `abstract get prop(): T` and `abstract set prop(value: T)` (no
    // setter when readonly), virtual as accessors are, so a read or write through the base reaches whatever a
    // subclass implements it with - accessors of its own, or a field (mlirGenClassFieldAccessorsForBase).
    mlir::LogicalResult MLIRGenImpl::mlirGenClassAbstractFieldAccessors(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                                                        PropertyDeclaration propertyDeclaration,
                                                                        const GenContext &genContext)
    {
        auto [type, init] = mlirGenClassDataFieldType(location, propertyDeclaration, genContext);
        if (mth.isNoneType(type))
        {
            if (genContext.allowPartialResolve)
            {
                return mlir::success();
            }

            emitError(location) << TSLANG_CODE(20415) << "type for abstract field '" << MLIRHelper::getName(propertyDeclaration->name)
                                << "' must be provided";
            return mlir::failure();
        }

        mlirGenClassSynthAccessors(newClassPtr, propertyDeclaration, type, true,
                                   !hasModifier(propertyDeclaration, SyntaxKind::ReadonlyKeyword), true);
        return mlir::success();
    }

    // the numeric result of the nearest base class's method (or accessor) of the name, which a method of the same
    // name without a return type overrides: `f() { return 3; }` infers s32, but its slot is called as returning
    // the base's `number`
    mlir::Type MLIRGenImpl::overriddenNumericReturnType(ClassInfo::TypePtr classInfo, StringRef methodName)
    {
        for (auto &base : classInfo->baseClasses)
        {
            auto index = base->getMethodIndex(methodName);
            if (index >= 0)
            {
                auto funcType = base->methods[index].funcType;
                return funcType && funcType.getNumResults() > 0 && mth.isNumericType(funcType.getResult(0))
                    ? funcType.getResult(0)
                    : mlir::Type();
            }

            if (auto found = overriddenNumericReturnType(base, methodName))
            {
                return found;
            }
        }

        // ...or of an interface the class implements: `clean(input: number) { return 123; }` for `clean(input: T): T`
        // of Field<number> ("method signature not matching ... Found method: ... => s32")
        for (auto &implement : classInfo->implements)
        {
            if (!implement.interface)
            {
                continue;
            }

            if (auto *method = implement.interface->findMethod(methodName))
            {
                auto funcType = method->funcType;
                if (funcType && funcType.getNumResults() > 0 && mth.isNumericType(funcType.getResult(0)))
                {
                    return funcType.getResult(0);
                }
            }
        }

        return mlir::Type();
    }

    // whether a class of the file being compiled extends the class named `baseName` and has a method `methodName` of
    // its own (an override): the names of each base's overridden methods, read once from the file's classes
    bool MLIRGenImpl::overriddenInFile(StringRef baseName, StringRef methodName)
    {
        if (!sourceFile)
        {
            return false;
        }

        auto [entry, inserted] = overriddenMethodsByFile.try_emplace(sourceFile.operator->());
        auto &overridden = entry->second;
        if (inserted)
        {
            std::function<void(NodeArray<Statement>)> walkStatements;
            std::function<void(Node)> walk = [&](Node node) {
                if (!node)
                {
                    return;
                }

                switch ((SyntaxKind)node)
                {
                case SyntaxKind::Block:
                    walkStatements(node.as<ts::Block>()->statements);
                    break;
                case SyntaxKind::ModuleDeclaration:
                    if (auto body = node.as<ModuleDeclaration>()->body)
                    {
                        if (body == SyntaxKind::ModuleBlock)
                        {
                            walkStatements(body.as<ModuleBlock>()->statements);
                        }
                        else
                        {
                            walk(body);
                        }
                    }
                    break;
                case SyntaxKind::FunctionDeclaration:
                    walk(node.as<FunctionDeclaration>()->body);
                    break;
                case SyntaxKind::ClassDeclaration: {
                    auto classDeclaration = node.as<ClassDeclaration>();
                    for (auto &heritageClause : classDeclaration->heritageClauses)
                    {
                        if (heritageClause->token != SyntaxKind::ExtendsKeyword || heritageClause->types.empty())
                        {
                            continue;
                        }

                        auto baseExpression = heritageClause->types.front()->expression;
                        if (baseExpression != SyntaxKind::Identifier)
                        {
                            continue;
                        }

                        auto base = MLIRHelper::getName(baseExpression.as<Identifier>());
                        for (auto member : classDeclaration->members)
                        {
                            if (member == SyntaxKind::MethodDeclaration && !hasModifier(member, SyntaxKind::StaticKeyword)
                                && member.as<MethodDeclaration>()->name == SyntaxKind::Identifier)
                            {
                                overridden[base].insert(MLIRHelper::getName(member.as<MethodDeclaration>()->name.as<Identifier>()));
                            }
                        }
                    }

                    break;
                }
                default:
                    break;
                }
            };

            walkStatements = [&](NodeArray<Statement> statements) {
                for (auto statement : statements)
                {
                    walk(statement);
                }
            };

            walkStatements(sourceFile->statements);
        }

        auto found = overridden.find(baseName);
        return found != overridden.end() && found->second.contains(methodName);
    }

    // the nearest base class's accessor of the name: one implemented on the way is not abstract
    static AccessorInfo *nearestBaseAccessor(ClassInfo::TypePtr classInfo, StringRef name)
    {
        for (auto &base : classInfo->baseClasses)
        {
            auto index = base->getAccessorIndex(name);
            if (index >= 0)
            {
                return &base->accessors[index];
            }

            if (auto *found = nearestBaseAccessor(base, name))
            {
                return found;
            }
        }

        return nullptr;
    }

    // A field implementing an abstract accessor of a base class (`abstract prop: T` there, or
    // `abstract get prop(): T`): the class gets accessors over the field, which fill the base's slots, so a
    // read through the base reads the field. Through the class itself the field is read, found first.
    void MLIRGenImpl::mlirGenClassFieldAccessorsForBase(ClassInfo::TypePtr newClassPtr, PropertyDeclaration propertyDeclaration)
    {
        auto nameStr = MLIRHelper::getName(propertyDeclaration->name);
        auto *accessor = nearestBaseAccessor(newClassPtr, nameStr);
        if (!accessor || accessor->isStatic || !accessor->isAbstract)
        {
            return;
        }

        auto type = accessor->get ? accessor->get.funcType.getResult(0) : accessor->set.funcType.getInput(1);
        mlirGenClassSynthAccessors(newClassPtr, propertyDeclaration, type, !!accessor->get, !!accessor->set, false);
    }

    // A getter alone implementing an abstract accessor pair of a base class (`abstract prop: T` there): a write
    // through the base fills the setter's slot, so the class gets a setter that throws, as JavaScript's write to a
    // property with only a getter does - a TypeError, or a failing assert without the default library.
    // -mm=own (USER RULING 2026-11-30): an accessor implementing an `abstract` field of a base says what the field's
    // abstract accessors say (`@lends("this")`, `@keeps("value")`, mlirGenClassSynthAccessors). Saying nothing, its
    // getter returned an owned copy that a read through the base took for a borrow, and never gave back. A getter that
    // cannot lend is then own's error for it. Added once: a class is processed more than once.
    void MLIRGenImpl::inheritAbstractFieldAccessorMarkers(ClassLikeDeclaration classDeclarationAST, ClassInfo::TypePtr newClassPtr)
    {
        if (compileOptions.memoryModel != MemoryModelOwn || newClassPtr->baseClasses.empty())
        {
            return;
        }

        auto ownMarkerOf = [&](ModifierLike modifier) -> StringRef {
            if (modifier != SyntaxKind::Decorator)
            {
                return {};
            }

            auto expr = modifier.as<Decorator>()->expression;
            if (expr != SyntaxKind::CallExpression || expr.as<CallExpression>()->expression != SyntaxKind::Identifier)
            {
                return {};
            }

            auto name = MLIRHelper::getName(expr.as<CallExpression>()->expression.as<Node>(), stringAllocator);
            return name == KEEPS_DECORATOR || name == BORROWS_DECORATOR || name == LENDS_DECORATOR ? name : StringRef();
        };

        // the class's own accessors, and the ones made for it (the throwing setter of a getter-only implementation,
        // mlirGenClassGetterOnlyForBase, which has to say what its sibling overrides say)
        llvm::SmallVector<ClassElement> members(classDeclarationAST->members.begin(), classDeclarationAST->members.end());
        members.append(newClassPtr->extraMembersPost.begin(), newClassPtr->extraMembersPost.end());
        for (auto &classMember : members)
        {
            if ((classMember != SyntaxKind::GetAccessor && classMember != SyntaxKind::SetAccessor) ||
                hasModifier(classMember, SyntaxKind::StaticKeyword) || hasModifier(classMember, SyntaxKind::AbstractKeyword))
            {
                continue;
            }

            auto accessor = classMember.as<AccessorDeclaration>();
            if (llvm::any_of(accessor->modifiers, [&](ModifierLike modifier) { return !ownMarkerOf(modifier).empty(); }))
            {
                continue;
            }

            auto isGetter = classMember == SyntaxKind::GetAccessor;
            auto nameStr = MLIRHelper::getName(accessor->name);
            for (auto *base = newClassPtr->baseClasses.front().get(); base;
                 base = base->baseClasses.empty() ? nullptr : base->baseClasses.front().get())
            {
                auto found = llvm::find_if(base->extraMembersPost, [&](ClassElement member) {
                    return (isGetter ? member == SyntaxKind::GetAccessor : member == SyntaxKind::SetAccessor) && hasModifier(member, SyntaxKind::AbstractKeyword) &&
                           MLIRHelper::getName(member.as<AccessorDeclaration>()->name) == nameStr;
                });
                if (found == base->extraMembersPost.end())
                {
                    continue;
                }

                for (auto modifier : (*found).as<AccessorDeclaration>()->modifiers)
                {
                    auto marker = ownMarkerOf(modifier);
                    if (marker.empty())
                    {
                        continue;
                    }

                    // (a setter's marker names the abstract one's parameter, `value`: this setter's own name for it)
                    if (!isGetter && !accessor->parameters.empty())
                    {
                        NodeFactory nf(NodeFactoryFlags::None);
                        NodeArray<Expression> arguments;
                        arguments.push_back(nf.createStringLiteral(stows(MLIRHelper::getName(accessor->parameters.front()->name))));
                        modifier = nf.createDecorator(nf.createCallExpression(nf.createIdentifier(stows(marker.str())), undefined, arguments));
                    }

                    accessor->modifiers.push_back(modifier);
                }

                break;
            }
        }
    }

    void MLIRGenImpl::mlirGenClassGetterOnlyForBase(ClassInfo::TypePtr newClassPtr, ClassLikeDeclaration classDeclarationAST)
    {
        for (auto &classMember : classDeclarationAST->members)
        {
            if (classMember != SyntaxKind::GetAccessor || hasModifier(classMember, SyntaxKind::StaticKeyword))
            {
                continue;
            }

            auto name = classMember.as<AccessorDeclaration>()->name;
            auto nameStr = MLIRHelper::getName(name);
            auto hasMember = [&](NodeArray<ClassElement> members, SyntaxKind kind) {
                return llvm::any_of(members, [&](ClassElement member) {
                    return member == kind && MLIRHelper::getName(member.as<AccessorDeclaration>()->name) == nameStr;
                });
            };

            if (hasMember(classDeclarationAST->members, SyntaxKind::SetAccessor)
                || hasMember(newClassPtr->extraMembersPost, SyntaxKind::SetAccessor))
            {
                continue;
            }

            auto *accessor = nearestBaseAccessor(newClassPtr, nameStr);
            if (!accessor || accessor->isStatic || !accessor->isAbstract || !accessor->set)
            {
                continue;
            }

            NodeFactory nf(NodeFactoryFlags::None);

            auto typeAlias = StringRef("." + newClassPtr->fullName.str() + "." + nameStr + ".accessor").copy(stringAllocator);
            getTypeAliasMap()[typeAlias] = { accessor->set.funcType.getInput(1), undefined };

            auto message = nf.createStringLiteral(
                stows("Cannot set property " + nameStr + " of " + newClassPtr->name.str() + " which has only a getter"));

            NodeArray<Statement> statements;
            if (getClassInfoByFullName("TypeError"))
            {
                NodeArray<Expression> arguments;
                arguments.push_back(message);
                // (`.TypeError`: the library's, whatever the program calls TypeError, resolveLibraryName)
                statements.push_back(nf.createThrowStatement(
                    nf.createNewExpression(nf.createIdentifier(S(".TypeError")), undefined, arguments)));
            }
            else
            {
                NodeArray<Expression> arguments;
                arguments.push_back(nf.createToken(SyntaxKind::FalseKeyword));
                arguments.push_back(message);
                statements.push_back(nf.createExpressionStatement(
                    nf.createCallExpression(nf.createIdentifier(S("assert")), undefined, arguments)));
            }

            NodeArray<ModifierLike> modifiers;
            for (auto modifier : classMember.as<AccessorDeclaration>()->modifiers)
            {
                if (modifier == SyntaxKind::PublicKeyword || modifier == SyntaxKind::ProtectedKeyword
                    || modifier == SyntaxKind::PrivateKeyword)
                {
                    modifiers.push_back(modifier);
                }
            }

            newClassPtr->extraMembersPost.push_back(nf.createSetAccessorDeclaration(
                modifiers, name,
                {nf.createParameterDeclaration(undefined, undefined, nf.createIdentifier(S("value")), undefined,
                                               nf.createTypeReferenceNode(nf.createIdentifier(stows(typeAlias.str())), undefined))},
                nf.createBlock(statements, /*multiLine*/ false)));
        }
    }

    // `cells = [3, 1, 2]` is a `number[]`, as TypeScript has it: one of integers was copied wherever a `number[]` is expected, and
    // what was written there was lost (#2885). It stays one of integers where the file shows that only its elements are
    // used (addListsGiven): a table of indexes is read twice as fast
    mlir::Type MLIRGenImpl::fieldListType(mlir::Type type, PropertyDeclaration field)
    {
        auto initializer = field->initializer;
        if (initializer != SyntaxKind::ArrayLiteralExpression || !isLiteralOfNumbers(initializer.as<ts::ArrayLiteralExpression>()))
        {
            return type;
        }

        auto innermost = type;
        size_t depth = 0;
        while (auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(innermost))
        {
            innermost = arrayType.getElementType();
            depth++;
        }

        if (!depth || !innermost || !innermost.isSignedInteger(32))
        {
            return type;
        }

        if (depth <= 2 && sourceFile && field->name == SyntaxKind::Identifier)
        {
            auto name = MLIRHelper::getName(field->name);
            auto &uses = usesOfSourceFile();
            if ((!uses.exportsNames || hasModifier(field, SyntaxKind::PrivateKeyword)) && !uses.listsGiven.contains(name) && (depth == 1 || !uses.innerListsGiven.contains(name)))
            {
                return type;
            }
        }

        mlir::Type listType = getNumberType();
        for (; depth; depth--)
        {
            listType = getArrayType(listType);
        }

        return listType;
    }

    std::pair<mlir::Type, bool> MLIRGenImpl::mlirGenClassDataFieldType(mlir::Location location, PropertyDeclaration propertyDeclaration,
                                                                     const GenContext &genContext, bool *fromIntegerLiteral)
    {
        // a field's initializer is code of its own in the constructor: a place for a debugger to stop
        if (propertyDeclaration->initializer)
        {
            recordDebugStatement(propertyDeclaration);
            if (!propertyDeclaration->type && inferredPlacesHoldClosures())
            {
                markUntypedLiterals(propertyDeclaration->initializer);
            }
        }

        auto [type, init, typeProvided] = evaluateTypeAndInit(propertyDeclaration, genContext);
        if (fromIntegerLiteral)
        {
            auto literalType = dyn_cast_or_null<mlir_ts::LiteralType>(type);
            *fromIntegerLiteral = init && !typeProvided && literalType && isa<mlir::IntegerType>(literalType.getElementType());
        }

        // the initializer's type is widened (`x = "a"` is a string); a declared one is kept (`type: "bar" = "bar"`
        // implements an interface's `type: "bar"`), as a parameter property's is
        if (init && !typeProvided)
        {
            type = widenLiterals(loc(propertyDeclaration), type, wideningLiteralsOf(propertyDeclaration->initializer));
            type = mth.characterAsString(mth.wideStorageType(type));

            type = fieldListType(type, propertyDeclaration);
        }

        // a field's type inferred from `fn = () => 0` is `() => number`, which a capturing closure
        // can be assigned to later: store it as a hybrid function, as an annotated field and a `let`
        // (adjustLocalVariableType) are, not as a plain one with no room for the closure's context
        // `cls = B`: a field holding a class holds the class's value, `typeof B` (classRefAsClassValue); the
        // evaluated type alone is that of an instance of B
        if (!typeProvided && init && isa_and_nonnull<mlir_ts::ClassType>(type)
            && propertyDeclaration->initializer != SyntaxKind::ThisKeyword)
        {
            evaluate(
                propertyDeclaration->initializer,
                [&](mlir::Value value) {
                    if (auto classRefOp = value.getDefiningOp<mlir_ts::ClassRefOp>(); classRefOp && !getValueClassInfo(classRefOp.getType()))
                    {
                        type = mlir_ts::ClassValueType::get(classRefOp.getType());
                    }
                },
                genContext);
        }

        if (!typeProvided)
        {
            if (auto funcType = dyn_cast_or_null<mlir_ts::FunctionType>(type); funcType && !funcType.isCVarArg())
            {
                type = mlir_ts::HybridFunctionType::get(builder.getContext(), funcType);
            }
            // `fn = () => this.prop` captures: its type is the bound function's, whose first input is
            // the capture box. Stored as the function without it, as `fn: () => string` is: another
            // function can be assigned later
            else if (auto boundFuncType = dyn_cast_or_null<mlir_ts::BoundFunctionType>(type);
                     boundFuncType && boundFuncType.getNumInputs() > 0)
            {
                auto withoutCapture = mlir_ts::FunctionType::get(builder.getContext(), boundFuncType.getInputs().drop_front(),
                                                                 boundFuncType.getResults(), boundFuncType.isVarArg());
                type = mlir_ts::HybridFunctionType::get(builder.getContext(), withoutCapture);
            }
        }

        // `v?: T` is `v: T | undefined`, as in a type literal: unassigned it reads as undefined, not as T's zero.
        // An interface's `v?: T` member reads it by its flag (see mlirGenClassVirtualTableDefinitionForInterface).
        if (propertyDeclaration->questionToken && type && !mth.isNoneType(type))
        {
            type = getUnionType(location, type, getUndefinedType());
        }

        return {type, init};
    }

    // every `this.x` the initializer reads is of a field laid out (`fields`) and typed (not in `untyped`);
    // a function, method, accessor or class in it has a `this` of its own
    bool MLIRGenImpl::readsOnlyTypedFields(Node initializer, ArrayRef<mlir_ts::FieldInfo> fields,
                                           const llvm::StringSet<> &untyped)
    {
        auto readsOnly = true;
        auto isThis = [](Node expression) {
            while (expression == SyntaxKind::ParenthesizedExpression)
            {
                expression = expression.as<ParenthesizedExpression>()->expression;
            }

            return expression == SyntaxKind::ThisKeyword;
        };

        ts::FuncT<> visitNode;
        ts::ArrayFuncT<> visitArray;
        visitNode = [&](Node node) -> Node {
            if (!readsOnly || !node)
            {
                return undefined;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::Constructor:
            case SyntaxKind::ClassDeclaration:
            case SyntaxKind::ClassExpression:
                return undefined;
            case SyntaxKind::PropertyAccessExpression:
                if (auto access = node.as<PropertyAccessExpression>(); isThis(access->expression))
                {
                    auto name = MLIRHelper::getName(access->name);
                    auto laidOut = llvm::any_of(fields, [&](auto &field) {
                        auto id = mlir::dyn_cast_or_null<mlir::StringAttr>(field.id);
                        return id && id.getValue() == name;
                    });
                    readsOnly = laidOut && !untyped.contains(name);
                    return undefined;
                }

                break;
            case SyntaxKind::ElementAccessExpression:
                if (isThis(node.as<ElementAccessExpression>()->expression))
                {
                    readsOnly = false;
                    return undefined;
                }

                break;
            default:
                break;
            }

            ts::forEachChild(node, visitNode, visitArray);
            return undefined;
        };

        visitArray = [&](NodeArray<Node> array) -> Node {
            for (auto node : array)
            {
                visitNode(node);
            }

            return undefined;
        };

        visitNode(initializer);
        return readsOnly;
    }

    // the fields mlirGenClassDataFieldMember left untyped in a discovery pass get their types now that
    // the members are declared; code made before against the placeholder is thrown away with the pass.
    // The types are kept for the full pass, which lays the fields out before it declares the members
    // (fieldTypesFromMembers).
    // `last`: the members are declared; the types are final, kept, and the list is done
    mlir::LogicalResult MLIRGenImpl::mlirGenClassRetypeFields(ClassInfo::TypePtr newClassPtr, const GenContext &genContext,
                                                              bool last)
    {
        if (newClassPtr->fieldsTypedAfterMembers.empty())
        {
            return mlir::success();
        }

        auto storageType = mlir::cast<mlir_ts::ClassStorageType>(newClassPtr->classType.getStorageType());
        SmallVector<mlir_ts::FieldInfo> fieldInfos(storageType.getFields().begin(), storageType.getFields().end());
        // the fields still to be typed: an initializer reading one of them can't be typed before it is
        llvm::StringSet<> untyped;
        for (auto propertyDeclaration : newClassPtr->fieldsTypedAfterMembers)
        {
            untyped.insert(MLIRHelper::getName(propertyDeclaration->name));
        }

        for (auto propertyDeclaration : newClassPtr->fieldsTypedAfterMembers)
        {
            // before the members are declared, only an initializer whose `this.x` reads are all of fields
            // laid out and typed: one reading a member (an accessor's `this.prop`) would be typed wrong,
            // and its arrow kept so (as returning void)
            if (!last && !readsOnlyTypedFields(propertyDeclaration->initializer, fieldInfos, untyped))
            {
                continue;
            }

            mlir::Type type;
            {
                // `this` in the initializer is the object, as in the constructor it runs in: without
                // it `this` names the class, and `this.prop` a static
                TempModuleScope tempModuleScope(*this);
                SymbolTableScopeT varScope(symbolTable);
                auto location = loc(propertyDeclaration);
                auto thisValue = builder.create<mlir_ts::UndefOp>(location, newClassPtr->classType);
                auto thisDecl = std::make_shared<VariableDeclarationDOM>(THIS_NAME, newClassPtr->classType, location);
                if (mlir::failed(declare(location, thisDecl, thisValue, genContext)))
                {
                    return mlir::failure();
                }

                type = std::get<0>(mlirGenClassDataFieldType(location, propertyDeclaration, genContext));
            }

            if (mth.isNoneType(type))
            {
                continue;
            }

            untyped.erase(MLIRHelper::getName(propertyDeclaration->name));
            if (last)
            {
                newClassPtr->fieldTypesFromMembers[MLIRHelper::getName(propertyDeclaration->name)] = type;
            }

            auto fieldId = TupleFieldName(propertyDeclaration->name, genContext);
            // as mlirGenClassDataFieldMember names a numeric field
            fieldId = numericFieldNameAsString(fieldId, builder);

            for (auto &fieldInfo : fieldInfos)
            {
                if (fieldInfo.id == fieldId)
                {
                    fieldInfo.type = type;
                }
            }

            // the next initializer may read this one (`twice = () => this.fn() + this.fn()`)
            if (mlir::failed(storageType.setFields(fieldInfos)))
            {
                return mlir::failure();
            }
        }

        if (last)
        {
            newClassPtr->fieldsTypedAfterMembers.clear();
        }

        return mlir::success();
    }

    // `class Leaf extends Base { id: number = 3; }` with Base's own `id: number`: one property, as in
    // TypeScript - Leaf's initializer writes Base's field (`this.id = 3` finds it), and a read through
    // Base's type sees it. A field of its own would leave Base's at 1. A field typed otherwise is the
    // same slot, read through Leaf as Leaf's type; `#id` is a name of each class.
    mlir::Type MLIRGenImpl::baseFieldType(ClassInfo::TypePtr newClassPtr, mlir::Attribute fieldId)
    {
        if (auto strAttr = dyn_cast<mlir::StringAttr>(fieldId); strAttr && strAttr.getValue().starts_with("#"))
        {
            return mlir::Type();
        }

        for (auto &baseClass : newClassPtr->baseClasses)
        {
            auto found = false;
            auto baseField = baseClass->findField(fieldId, found);
            if (found)
            {
                return baseField.accessLevel != mlir_ts::AccessLevel::Private ? baseField.type : mlir::Type();
            }
        }

        return mlir::Type();
    }

    bool MLIRGenImpl::redeclaresBaseField(ClassInfo::TypePtr newClassPtr, mlir::Attribute fieldId, mlir::Type type)
    {
        auto baseType = baseFieldType(newClassPtr, fieldId);
        if (!baseType || !type)
        {
            return false;
        }

        if (baseType == type)
        {
            return true;
        }

        // a type of its own (`v: number` over `v: number | string`, `owner: Dog` over `owner: Animal`):
        // still the base's slot, read through this class as this type (classFieldReadType)
        auto strAttr = dyn_cast<mlir::StringAttr>(fieldId);
        if (!strAttr)
        {
            return false;
        }

        newClassPtr->redeclaredFieldTypes[strAttr.getValue()] = type;
        return true;
    }

    // the type a field read through `classInfo` has: the one a class from it up to the field's own
    // declared it again with, if one did (redeclaresBaseField)
    mlir::Type MLIRGenImpl::classFieldReadType(ClassInfo::TypePtr classInfo, mlir::StringRef name)
    {
        auto fieldId = MLIRHelper::TupleFieldName(name, builder.getContext());
        for (auto current = classInfo; current;
             current = current->baseClasses.empty() ? ClassInfo::TypePtr() : current->baseClasses.front())
        {
            if (auto found = current->redeclaredFieldTypes.find(name); found != current->redeclaredFieldTypes.end())
            {
                return found->second;
            }

            // the field's own class: no narrower type above it
            if (auto storageClass = dyn_cast<mlir_ts::ClassStorageType>(current->classType.getStorageType());
                storageClass && storageClass.getIndex(fieldId) >= 0)
            {
                return mlir::Type();
            }
        }

        return mlir::Type();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassDataFieldMember(mlir::Location location, ClassInfo::TypePtr newClassPtr, SmallVector<mlir_ts::FieldInfo> &fieldInfos,
                                                    PropertyDeclaration propertyDeclaration, const GenContext &genContext)
    {
        auto accessLevel = getAccessLevel(propertyDeclaration);

        if (hasModifier(propertyDeclaration, SyntaxKind::AbstractKeyword))
        {
            // an abstract field is a getter and a setter: the class that implements it has the slot
            if (MLIRHelper::hasDecorator(propertyDeclaration, WEAK_DECORATOR))
            {
                emitError(location) << TSLANG_CODE(20416) << "'@" WEAK_DECORATOR "' cannot be on an abstract field: it has no storage of its own";
                newClassPtr->fieldDeclarationError = true;
            }

            return mlirGenClassAbstractFieldAccessors(location, newClassPtr, propertyDeclaration, genContext);
        }

        auto name = propertyDeclaration->name;
        auto isAccessor = hasModifier(propertyDeclaration, SyntaxKind::AccessorKeyword);
        if (isAccessor)
        {
            name = getFieldNameForAccessor(name);
        }

        auto fieldId = TupleFieldName(name, genContext);
        // `1 = 2`: a numeric field name is the string of its digits, as a property key is, so `this["1"]` reaches
        // it (an integer id was reached by no access, and the field's initializer failed)
        fieldId = numericFieldNameAsString(fieldId, builder);

        if (!fieldId)
        {
            // e.g. a computed field name (`[key] = 42;`) that doesn't resolve to a compile-time
            // constant (getNameFromComputedPropertyName already emitted its own diagnostic in
            // that case) - fail cleanly here instead of crashing on the null Attribute below
            // (dyn_cast/cast require their input to be non-null; that's what dyn_cast_or_null is
            // for, and this code wasn't using it).
            return mlir::failure();
        }

        if (auto strAttr = dyn_cast<mlir::StringAttr>(fieldId))
        {
            if (strAttr.getValue().starts_with("#"))
            {
                accessLevel = mlir_ts::AccessLevel::Private;
            }
        }

        // an `accessor` field is a getter and a setter over a hidden slot: what is written is the accessor
        if (!isAccessor)
        {
            newClassPtr->declaredFields[MLIRHelper::getName(propertyDeclaration->name)] =
                hasModifier(propertyDeclaration, SyntaxKind::ReadonlyKeyword);
        }

        // an instance field: a static one is a global, not part of the value
        auto layoutField = valueLayoutField(newClassPtr->isValue, newClassPtr->fullName, newClassPtr->name, location,
                                            MLIRHelper::getName(name));
        // an initializer reading `this.x`, with no type given, is typed once `this` is the object
        // (mlirGenClassRetypeFields): evaluated here, `this` would name the class, `this.prop` a static,
        // and an arrow reading it be kept as returning void
        auto readsThis = !propertyDeclaration->type && propertyDeclaration->initializer &&
                         !readsOnlyTypedFields(propertyDeclaration->initializer, {}, {});
        // (before the initializer is typed)
        if (propertyDeclaration->initializer && !propertyDeclaration->type)
        {
            makeNumbers(propertyDeclaration, propertyDeclaration->initializer, propertyDeclaration->type, genContext);
        }

        auto fromIntegerLiteral = false;
        auto [type, init] = readsThis ? std::pair<mlir::Type, bool>{mlir::Type(), true}
                                      : mlirGenClassDataFieldType(location, propertyDeclaration, genContext, &fromIntegerLiteral);
        if (init)
        {
            newClassPtr->hasInitializers = true;
        }

        if (!isAccessor && !propertyDeclaration->type && propertyDeclaration->initializer)
        {
            Node value = propertyDeclaration->initializer;
            auto isConst = value == SyntaxKind::AsExpression && value.as<AsExpression>()->type == SyntaxKind::TypeReference
                && MLIRHelper::getName(value.as<AsExpression>()->type.as<TypeReferenceNode>()->typeName) == "const";
            if (isConst)
            {
                value = value.as<AsExpression>()->expression;
            }

            if ((isConst || hasModifier(propertyDeclaration, SyntaxKind::ReadonlyKeyword))
                && (value == SyntaxKind::StringLiteral || value == SyntaxKind::NumericLiteral || value == SyntaxKind::TrueKeyword
                    || value == SyntaxKind::FalseKeyword))
            {
                if (auto literalType = dyn_cast_or_null<mlir_ts::LiteralType>(evaluate(value.as<Expression>(), genContext)))
                {
                    newClassPtr->literalFields[MLIRHelper::getName(propertyDeclaration->name)] = literalType;
                }
            }
        }

        if (fromIntegerLiteral && !isAccessor)
        {
            newClassPtr->fieldsFromIntegerLiterals.try_emplace(MLIRHelper::getName(propertyDeclaration->name),
                                                               wholeNumberKey(propertyDeclaration));
        }
        // (`t = [0, 0]`: its elements, as `t[]`)
        else if (!isAccessor && !propertyDeclaration->type && propertyDeclaration->initializer)
        {
            std::vector<std::string> places;
            integerPlacesOf(propertyDeclaration->initializer, MLIRHelper::getName(propertyDeclaration->name), places);
            for (auto &place : places)
            {
                newClassPtr->fieldsFromIntegerLiterals.try_emplace(place, wholeNumberKey(propertyDeclaration));
            }
        }

        // `Hello2 = Hello1`: an enum named as a value is its members at compile time, with nothing at run time a
        // field could hold, as for a `let` (the field was typed as a member, and `f.Hello2.World1` did not
        // resolve; TSLANG 103, 165)
        if (auto enumType = dyn_cast_or_null<mlir_ts::EnumType>(type); enumType && init && !propertyDeclaration->type)
        {
            auto wholeEnum = false;
            evaluate(
                propertyDeclaration->initializer,
                [&](mlir::Value value) {
                    auto constantOp = value.getDefiningOp<mlir_ts::ConstantOp>();
                    wholeEnum = constantOp && isa<mlir::DictionaryAttr>(constantOp.getValue());
                },
                genContext);
            if (wholeEnum)
            {
                emitError(location) << TSLANG_CODE(20417) << "field '" << MLIRHelper::getName(propertyDeclaration->name)
                                    << "' can't hold the enum '" << enumType.getName().getValue()
                                    << "' itself: use its members, or a 'const' outside the class";
                return mlir::failure();
            }
        }

        auto hasType = !!propertyDeclaration->type;

        // `id = 5` over Base's `id: number`: typed as Base's field, as TypeScript has it, not as the
        // literal - the one property Base's field is
        if (!hasType && !isAccessor)
        {
            if (auto baseType = baseFieldType(newClassPtr, fieldId))
            {
                type = baseType;
            }
            // `legs = 4` implementing an interface's `legs?: number`: a number, as TypeScript has it, not the s32 of
            // the literal, which the interface's field could not read (#1815, as an override widens, USER RULING #1781)
            else if (fromIntegerLiteral)
            {
                for (auto &implement : newClassPtr->implements)
                {
                    auto interfaceField = implement.interface ? implement.interface->findField(fieldId) : nullptr;
                    if (!interfaceField)
                    {
                        continue;
                    }

                    auto interfaceFieldType = interfaceField->type;
                    if (auto optionalType = dyn_cast_or_null<mlir_ts::OptionalType>(interfaceFieldType))
                    {
                        interfaceFieldType = optionalType.getElementType();
                    }

                    if (isa_and_nonnull<mlir_ts::NumberType>(interfaceFieldType))
                    {
                        type = getNumberType();
                    }

                    break;
                }
            }
        }

        LLVM_DEBUG(dbgs() << "\n!! class field: " << fieldId << " type: " << type << " access level: " << accessLevel);
        if (mth.isNoneType(type))
        {
            if (hasType)
            {
                return mlir::failure();
            }

            // `fn = () => this.prop`, `fn = this.m`: the fields are laid out before the methods are
            // declared, so the initializer has no type yet. A discovery pass holds the place and types
            // the field once they are (mlirGenClassRetypeFields); the full pass takes that type.
            if (auto found = newClassPtr->fieldTypesFromMembers.find(MLIRHelper::getName(propertyDeclaration->name));
                init && !isAccessor && found != newClassPtr->fieldTypesFromMembers.end())
            {
                fieldInfos.push_back({fieldId, found->second, false, accessLevel});
                return mlir::success();
            }

            if (init && !isAccessor && (genContext.allowPartialResolve || genContext.specialization))
            {
                newClassPtr->fieldsTypedAfterMembers.push_back(propertyDeclaration);
                fieldInfos.push_back({fieldId, getAnyType(), false, accessLevel});
                return mlir::success();
            }

#ifndef ANY_AS_DEFAULT
            emitError(location) << TSLANG_CODE(20418)
                << "type for field '" << fieldId << "' is not provided, field must have type or initializer";
            return mlir::failure();
#else
            emitWarning(location) << TSLANG_CODE(20419) << "type for field '" << fieldId << "' is any";
            type = getAnyType();
#endif
        }

        // `@weak` declared where it cannot be is reported, and the field laid out as an ordinary one (or as
        // the base's): the class fails once its layout is set (fieldDeclarationError)
        auto isWeak = MLIRHelper::hasDecorator(propertyDeclaration, WEAK_DECORATOR);
        auto fieldName = MLIRHelper::getName(propertyDeclaration->name);
        auto weakError = [&]() -> mlir::InFlightDiagnostic {
            newClassPtr->fieldDeclarationError = true;
            return emitError(location) << TSLANG_CODE(20420);
        };

        // a field over a base class's field is that field (redeclaresBaseField): `@weak` on one and not the
        // other would give the one slot two layouts under own
        if (!isAccessor && baseFieldType(newClassPtr, fieldId))
        {
            for (auto &baseClass : newClassPtr->baseClasses)
            {
                auto found = false;
                baseClass->findField(fieldId, found);
                if (!found)
                {
                    continue;
                }

                if (baseClass->isWeakField(fieldName) != isWeak)
                {
                    weakError() << "the field '" << fieldName << "' is " << (isWeak ? "not " : "") << "@" WEAK_DECORATOR
                                << " in '" << baseClass->name << "', so a redeclaration of it "
                                << (isWeak ? "cannot be" : "must be") << " @" WEAK_DECORATOR << (isWeak ? "" : " as well");
                    isWeak = !isWeak;
                }

                break;
            }
        }

        // a base's abstract field is an accessor pair, which would read and write the slot unchecked and
        // uncounted, as an interface would (own spec 93)
        if (isWeak && !isAccessor && compileOptions.memoryModel == MemoryModelOwn)
        {
            auto *accessor = nearestBaseAccessor(newClassPtr, fieldName);
            if (accessor && !accessor->isStatic && accessor->isAbstract)
            {
                weakError() << "the @" WEAK_DECORATOR " field '" << fieldName << "' cannot implement an abstract field of a base class";
                isWeak = false;
            }
        }

        if (isWeak)
        {
            if (isAccessor)
            {
                return refuseWeakDecorator(propertyDeclaration);
            }

            if (mlir::failed(mlirGenWeakField(location, newClassPtr, propertyDeclaration, type, genContext)))
            {
                newClassPtr->fieldDeclarationError = true;
            }
            else if (compileOptions.memoryModel == MemoryModelOwn)
            {
                // under own the slot holds a WeakRef of the class (a null pointer is null or undefined)
                type = mlir_ts::WeakRefType::get(mth.stripOptionalType(NonNullableTypes(type)));
            }
        }

        if (isAccessor || !redeclaresBaseField(newClassPtr, fieldId, type))
        {
            fieldInfos.push_back({fieldId, type, false, accessLevel});
        }

        // add accessor methods
        if (isAccessor)
        {            
            auto res = mlirGenClassDataFieldAccessor(location, newClassPtr, propertyDeclaration, name, type, genContext);
            EXIT_IF_FAILED(res)
        }
        else
        {
            mlirGenClassFieldAccessorsForBase(newClassPtr, propertyDeclaration);
        }

        return mlir::success();
    }

    // `this` in a static method is the class it is called through: `Derived.me()` of `Base`'s
    // `static me() { return this; }` is Derived (TSLANG 108). A static method is compiled once, with
    // `this` the class that declares it, so each subclass gets a copy of its own of a base class's static
    // method that reads `this` - the base's declaration, compiled as if the subclass declared it, which is
    // an override in its vtable too, so a call through a `typeof Base` holding Derived reaches it. Not one
    // that reads `super` (that is the base's base, not the base), nor one of a generic base, of another
    // file or namespace, or one the subclass declares itself: those keep the base's method.
    void MLIRGenImpl::addInheritedStaticsReadingThis(ClassLikeDeclaration classDeclarationAST, ClassInfo::TypePtr newClassPtr)
    {
        auto readsThisNotSuper = [](Node body) {
            auto readsThis = false;
            auto readsSuper = false;
            ts::FuncT<> visitNode;
            ts::ArrayFuncT<> visitArray;
            visitNode = [&](Node node) -> Node {
                if (!node || readsSuper)
                {
                    return undefined;
                }

                // a function or a class of its own has a `this` of its own; an arrow reads the method's
                if (node == SyntaxKind::FunctionDeclaration || node == SyntaxKind::FunctionExpression ||
                    node == SyntaxKind::ClassDeclaration || node == SyntaxKind::ClassExpression)
                {
                    return undefined;
                }

                if (node == SyntaxKind::ThisKeyword)
                {
                    readsThis = true;
                }
                else if (node == SyntaxKind::SuperKeyword)
                {
                    readsSuper = true;
                }

                ts::forEachChild(node, visitNode, visitArray);
                return undefined;
            };
            visitArray = [&](NodeArray<Node> array) -> Node {
                for (auto node : array)
                {
                    visitNode(node);
                }

                return undefined;
            };
            visitNode(body);
            return readsThis && !readsSuper;
        };

        auto declares = [](ClassLikeDeclaration declaration, StringRef name) {
            return llvm::any_of(declaration->members, [&](ClassElement member) {
                return member->name && hasModifier(member, SyntaxKind::StaticKeyword) && MLIRHelper::getName(member->name) == name;
            });
        };

        llvm::StringSet<> seen;
        for (auto base = newClassPtr->baseClasses.empty() ? ClassInfo::TypePtr() : newClassPtr->baseClasses.front(); base;
             base = base->baseClasses.empty() ? ClassInfo::TypePtr() : base->baseClasses.front())
        {
            auto baseDeclaration = base->processingDeclaration;
            if (!baseDeclaration || !base->typeParamsWithArgs.empty() || base->isDeclaration || base->isCppVTable ||
                base->processingFile != newClassPtr->processingFile || base->elementNamespace != newClassPtr->elementNamespace)
            {
                break;
            }

            for (auto member : baseDeclaration->members)
            {
                if (member != SyntaxKind::MethodDeclaration || !hasModifier(member, SyntaxKind::StaticKeyword) ||
                    hasModifier(member, SyntaxKind::AbstractKeyword) || !member->name)
                {
                    continue;
                }

                auto method = member.as<MethodDeclaration>();
                auto name = MLIRHelper::getName(method->name);
                // the nearest declaration counts: one in a class between hides one further up
                if (!method->body || !seen.insert(name).second || declares(classDeclarationAST, name) ||
                    !readsThisNotSuper(method->body))
                {
                    continue;
                }

                if (llvm::none_of(newClassPtr->extraMembers, [&](ClassElement extra) { return extra == member; }))
                {
                    newClassPtr->extraMembers.push_back(member);
                }
            }
        }
    }

    mlir::LogicalResult MLIRGenImpl::refuseWeakDecorator(Node node)
    {
        emitError(loc(node)) << TSLANG_CODE(20421) << "'@" WEAK_DECORATOR "' applies only to a field of a class";
        return mlir::failure();
    }

    // `@weak parent: Node | null` (own spec 93): a field typed by one class (`C`, `C | null`,
    // `C | undefined`, `p?: C`) that does not own its object. Under rc there is no weak count.
    mlir::LogicalResult MLIRGenImpl::mlirGenWeakField(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                                      PropertyDeclaration propertyDeclaration, mlir::Type type,
                                                      const GenContext &genContext)
    {
        if (compileOptions.memoryModel == MemoryModelRC)
        {
            emitError(location) << TSLANG_CODE(20422) << "'@" WEAK_DECORATOR "' is not supported under -mm=rc; use -mm=gc, -mm=own or -mm=none";
            return mlir::failure();
        }

        auto target = mth.stripOptionalType(NonNullableTypes(type));
        auto classType = dyn_cast_or_null<mlir_ts::ClassType>(target);
        auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
        if (!classInfo || classInfo->isValue)
        {
            emitError(location) << TSLANG_CODE(20423) << "a @" WEAK_DECORATOR " field needs a class type";
            return mlir::failure();
        }

        newClassPtr->weakFieldTypes[MLIRHelper::getName(propertyDeclaration->name)] = type;
        return mlir::success();
    }

    mlir::Value MLIRGenImpl::weakFieldRead(mlir::Location location, ClassInfo::TypePtr classInfo, mlir::StringRef name,
                                           mlir::Value loaded, const GenContext &genContext)
    {
        // the class that declares the field names it in the message: `Node.parent`
        auto declaring = classInfo;
        while (declaring && !declaring->weakFieldTypes.count(name))
        {
            declaring = declaring->baseClasses.empty() ? ClassInfo::TypePtr() : declaring->baseClasses.front();
        }

        auto declaredType = classInfo->weakFieldType(name);
        auto weakRefType = mlir::cast<mlir_ts::WeakRefType>(loaded.getType());
        auto fieldName = (declaring ? declaring->name : classInfo->name).str() + "." + name.str();
        auto derefOp = builder.create<mlir_ts::WeakRefDerefOp>(location, weakRefType.getElementType(), loaded);
        derefOp.setChecked(true);
        derefOp.setWeakFieldAttr(builder.getStringAttr(fieldName));

        auto castValue = weakFieldValue(location, derefOp.getResult(), declaredType, genContext);
        if (!castValue)
        {
            return mlir::Value();
        }

        auto viewOp = builder.create<mlir_ts::SafeCastOp>(location, declaredType, castValue, loaded);
        // (naming the field: a reread or a write of the view takes the name from here, weakFieldNameOf)
        viewOp->setAttr(WEAK_FIELD_VIEW_ATTR_NAME, builder.getStringAttr(fieldName));
        return viewOp;
    }

    // the class pointer a @weak field holds as its declared type: null is `undefined` for `p?: C`
    mlir::Value MLIRGenImpl::weakFieldValue(mlir::Location location, mlir::Value pointer, mlir::Type declaredType,
                                            const GenContext &genContext)
    {
        if (!isa<mlir_ts::OptionalType>(declaredType))
        {
            return cast(location, declaredType, pointer, genContext);
        }

        auto condValue = cast(location, getBooleanType(), pointer, genContext);
        if (!condValue)
        {
            return mlir::Value();
        }

        auto result = conditionalValue(location, condValue,
            [&]() -> ValueOrLogicalResult { return V(cast(location, declaredType, pointer, genContext)); },
            [&](mlir::Type trueValueType) {
                return ValueOrLogicalResult(builder.create<mlir_ts::OptionalUndefOp>(location, trueValueType));
            });
        if (!result)
        {
            return mlir::Value();
        }

        // marked: eraseUnusedWeakFieldReads takes this if, and no other, as part of the read
        if (auto *ifOp = V(result).getDefiningOp())
        {
            ifOp->setAttr(WEAK_FIELD_VIEW_ATTR_NAME, builder.getUnitAttr());
        }

        return V(result);
    }

    // The field a @weak field's view reads (weakFieldRead names it on the view): a reread or a write of the view is
    // of the same field. It was taken from the checked read found by walking the first operand of what made the
    // view's value, which did not always reach it - the field's name was then lost from one compile to the next
    // (nondeterministic IR).
    static mlir::StringAttr weakFieldNameOf(mlir::Operation *viewOp)
    {
        return viewOp->getAttrOfType<mlir::StringAttr>(WEAK_FIELD_VIEW_ATTR_NAME);
    }

    mlir::Value MLIRGenImpl::weakFieldReread(mlir::Location location, mlir::Type viewType, mlir::StringAttr name,
                                             mlir::Value loaded, const GenContext &genContext)
    {
        auto weakRefType = mlir::cast<mlir_ts::WeakRefType>(loaded.getType());
        auto derefOp = builder.create<mlir_ts::WeakRefDerefOp>(location, weakRefType.getElementType(), loaded);
        derefOp.setChecked(true);
        if (name)
        {
            derefOp.setWeakFieldAttr(name);
        }

        auto castValue = weakFieldValue(location, derefOp.getResult(), viewType, genContext);
        if (!castValue)
        {
            return mlir::Value();
        }

        auto rereadOp = builder.create<mlir_ts::SafeCastOp>(location, viewType, castValue, loaded);
        if (name)
        {
            rereadOp->setAttr(WEAK_FIELD_VIEW_ATTR_NAME, name);
        }
        else
        {
            rereadOp->setAttr(WEAK_FIELD_VIEW_ATTR_NAME, builder.getUnitAttr());
        }
        return rereadOp;
    }

    void MLIRGenImpl::eraseUnusedWeakFieldReads()
    {
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            return;
        }

        llvm::SmallVector<mlir_ts::WeakRefDerefOp> reads;
        theModule.walk([&](mlir_ts::WeakRefDerefOp derefOp) {
            if (derefOp.getChecked())
            {
                reads.push_back(derefOp);
            }
        });

        for (auto read : reads)
        {
            // the read and the casts and views made of it, when nothing else uses any of them
            llvm::SetVector<mlir::Operation *> closure;
            closure.insert(read);
            auto removable = true;
            for (size_t index = 0; index < closure.size() && removable; index++)
            {
                for (auto user : closure[index]->getUsers())
                {
                    // the optional of `p?: C` (weakFieldValue): an if whose branches give the value; under --di a
                    // narrowing's debug record of the read (ts.DebugVariable) goes with it
                    auto isReadIf = mlir::isa<mlir_ts::IfOp>(user) && user->hasAttr(WEAK_FIELD_VIEW_ATTR_NAME);
                    if (!isReadIf && !mlir::isa<mlir_ts::CastOp, mlir_ts::SafeCastOp, mlir_ts::GetValueFromUnionOp,
                                                mlir_ts::OptionalValueOp, mlir_ts::HasValueOp,
                                                mlir_ts::ValueOp, mlir_ts::ResultOp, mlir_ts::DebugVariableOp>(user))
                    {
                        removable = false;
                        break;
                    }

                    closure.insert(user);
                }
            }

            if (!removable)
            {
                continue;
            }

            // a result op stays only inside an if of the closure, which goes with it
            if (llvm::any_of(closure, [&](mlir::Operation *op) {
                    return mlir::isa<mlir_ts::ResultOp>(op) && !closure.contains(op->getParentOp());
                }))
            {
                continue;
            }

            // what an erased if holds goes with it: only the outermost ops are erased, found before any is
            llvm::SmallVector<mlir::Operation *> outermost;
            for (auto op : llvm::reverse(closure))
            {
                auto nested = false;
                for (auto *parent = op->getParentOp(); parent && !nested; parent = parent->getParentOp())
                {
                    nested = closure.contains(parent);
                }

                if (!nested)
                {
                    outermost.push_back(op);
                }
            }

            for (auto op : closure)
            {
                op->dropAllReferences();
            }

            for (auto op : outermost)
            {
                op->erase();
            }
        }
    }

    mlir_ts::SafeCastOp MLIRGenImpl::weakFieldView(mlir::Value value)
    {
        // a test's narrowing of the field (`if (c.parent !== null) ...`) is a SafeCast over the view
        auto viewOp = value ? value.getDefiningOp<mlir_ts::SafeCastOp>() : mlir_ts::SafeCastOp();
        while (viewOp && !viewOp->hasAttr(WEAK_FIELD_VIEW_ATTR_NAME))
        {
            viewOp = viewOp.getValue().getDefiningOp<mlir_ts::SafeCastOp>();
        }

        return viewOp;
    }

    void MLIRGenImpl::dropWeakFieldView(mlir_ts::SafeCastOp viewOp)
    {
        if (!viewOp.getResult().use_empty())
        {
            return;
        }

        // the view, then the casts and the checked read under it, each once nothing uses it
        auto next = viewOp->getOperand(0).getDefiningOp();
        viewOp->erase();
        while (next && next->use_empty())
        {
            auto isRead = mlir::isa<mlir_ts::WeakRefDerefOp>(next);
            auto below = !isRead && next->getNumOperands() > 0 ? next->getOperand(0).getDefiningOp() : nullptr;
            next->erase();
            if (isRead)
            {
                break;
            }

            next = below;
        }
    }

    void MLIRGenImpl::rawWeakFieldRead(mlir::Location location, mlir::Value &value, const GenContext &genContext)
    {
        auto viewOp = weakFieldView(value);
        if (!viewOp)
        {
            return;
        }

        auto loaded = viewOp.getValue();
        auto weakRefType = mlir::cast<mlir_ts::WeakRefType>(loaded.getType());
        auto derefOp = builder.create<mlir_ts::WeakRefDerefOp>(location, weakRefType.getElementType(), loaded);
        derefOp.setRaw(true);
        auto rawValue = weakFieldValue(location, derefOp.getResult(), viewOp.getType(), genContext);
        if (!rawValue)
        {
            return;
        }

        // the checked read is left to the caller's other uses, or erased once the module is generated
        // (eraseUnusedWeakFieldReads): a caller may still hold it
        value = rawValue;
    }

    mlir::Value MLIRGenImpl::weakFieldWrite(mlir::Location location, mlir_ts::SafeCastOp viewOp, mlir::Value value,
                                            const GenContext &genContext)
    {
        auto loaded = viewOp.getValue();
        auto weakRefType = mlir::cast<mlir_ts::WeakRefType>(loaded.getType());
        auto declared = cast(location, viewOp.getType(), value, genContext);
        if (!declared)
        {
            return mlir::Value();
        }

        auto target = cast(location, weakRefType.getElementType(), declared, genContext);
        if (!target)
        {
            return mlir::Value();
        }

        auto weakRef = builder.create<mlir_ts::WeakRefNewOp>(location, weakRefType, target, mlir::StringAttr());
        if (auto name = weakFieldNameOf(viewOp))
        {
            weakRef.setWeakFieldAttr(name);
        }

        // born with no weak count: the retain the store adds is the first (as `new WeakRef(x)`)
        markFreshBlockOwned(location, weakRef);
        return weakRef;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassStaticFieldMember(mlir::Location location, ClassInfo::TypePtr newClassPtr, PropertyDeclaration propertyDeclaration, const GenContext &genContext)
    {
        if (MLIRHelper::hasDecorator(propertyDeclaration, WEAK_DECORATOR))
        {
            return refuseWeakDecorator(propertyDeclaration);
        }

        if (!propertyDeclaration->type && propertyDeclaration->initializer && inferredPlacesHoldClosures())
        {
            markUntypedLiterals(propertyDeclaration->initializer);
        }

        auto accessLevel = getAccessLevel(propertyDeclaration);
        auto isPublic = accessLevel == mlir_ts::AccessLevel::Public;
        auto name = propertyDeclaration->name;

        auto isAccessor = hasModifier(propertyDeclaration, SyntaxKind::AccessorKeyword);
        if (isAccessor)
        {
            isPublic = false;
            name = getFieldNameForAccessor(name);
        }

        auto fieldId = TupleFieldName(name, genContext);
        if (!fieldId)
        {
            // same shape as mlirGenClassDataFieldMember's identical guard above - a computed
            // field name that failed to resolve to a constant already got its own diagnostic
            // from getNameFromComputedPropertyName; fail cleanly instead of crashing on the
            // unconditional mlir::cast<StringAttr> a few lines below.
            return mlir::failure();
        }

        if (auto strAttr = dyn_cast<mlir::StringAttr>(fieldId))
        {
            if (strAttr.getValue().starts_with("#"))
            {
                isPublic = false;
                accessLevel = mlir_ts::AccessLevel::Private;
            }
        }

        // `static 0 = 1`: a numeric name is the string of its digits, as a property key is (`C[0]` is `C["0"]`)
        fieldId = numericFieldNameAsString(fieldId, builder);

        // process static field - register global. A static field of a generic class is one field, whatever
        // the type arguments (TypeScript gives a static member no type parameter to use): every
        // instantiation's is the generic class's global (`Box.count`, not `Box<number>.count` beside
        // `Box<string>.count`). The first instantiation makes and initializes it, the others take it.
        // (a class's name has type arguments only as an instantiation of the generic class of its first part)
        auto staticOwnerName = newClassPtr->fullName;
        auto genericName = newClassPtr->fullName.take_until([](char c) { return c == '<'; });
        if (genericName.size() < newClassPtr->fullName.size())
        {
            if (auto genericClassInfo = getGenericClassInfoByFullName(genericName))
            {
                staticOwnerName = genericClassInfo->fullName;
            }
        }

        auto fullClassStaticFieldName =
            concat(staticOwnerName, mlir::cast<mlir::StringAttr>(fieldId).getValue());
        VariableClass varClass = newClassPtr->isDeclaration ? VariableType::External : VariableType::Var;
        varClass.isExport = newClassPtr->isExport && isPublic;
        varClass.isImport = newClassPtr->isImport && isPublic;
        varClass.isPublic = isPublic;

        // A generic class's shared static field is exported: a variable that is not would be a constant when
        // its initializer is one (`static made = 0`), held in no memory - and every instantiation has to read
        // and write the one place the field is.
        auto sharedGenericStatic = staticOwnerName != newClassPtr->fullName;
        if (sharedGenericStatic && !newClassPtr->isDeclaration)
        {
            varClass.isExport = true;
        }

        // the class is processed again when a member could not be resolved the first time (`x = C.foo`, an
        // instance field reading the class's own static): the static's global made then is the one it has.
        // So has another instantiation of a generic class, whose global the field is: registered already,
        // even when this module (a pass's own, which only finds types) does not hold it.
        std::pair<std::string, std::string> placesKey;
        std::pair<std::string, std::vector<VariableDeclarationDOM::IntegerPlace>> integerPlaces;
        if (propertyDeclaration->initializer && !propertyDeclaration->type)
        {
            makeNumbers(propertyDeclaration, propertyDeclaration->initializer, propertyDeclaration->type, genContext);
            placesKey = {fullClassStaticFieldName.str(), wholeNumberKey(propertyDeclaration)};
            integerPlaces.first = placesKey.first;
            integerPlaces.second = integerPlacesOfValue(propertyDeclaration->initializer, placesKey.second);
        }

        MLIRValueGuard<std::pair<std::string, std::string>> placesKeyGuard(declaredPlacesKey, placesKey);
        MLIRValueGuard<std::pair<std::string, std::vector<VariableDeclarationDOM::IntegerPlace>>> placesGuard(declaredIntegerPlaces, integerPlaces);
        mlir::Type existingType;
        if (auto existingGlobal = lookupModuleSymbol<mlir_ts::GlobalOp>(fullClassStaticFieldName);
            existingGlobal && fullNameGlobalsMap.count(fullClassStaticFieldName))
        {
            existingType = existingGlobal.getType();
        }
        else if (sharedGenericStatic && fullNameGlobalsMap.count(fullClassStaticFieldName))
        {
            if (auto declaration = fullNameGlobalsMap.lookup(fullClassStaticFieldName))
            {
                existingType = declaration->getType();
            }
        }
        else if (auto kept = sharedGenericStaticDeclarations.find(fullClassStaticFieldName);
                 sharedGenericStatic && existingGlobal && kept != sharedGenericStaticDeclarations.end())
        {
            // made in this module by an instantiation inside a dry run, whose scope of fullNameGlobalsMap is gone:
            // the global is here, so is its name again (generated twice, "redefinition of symbol named 'Box.label'")
            fullNameGlobalsMap.insert(kept->getKey(), kept->getValue());
            existingType = kept->getValue()->getType();
        }
        else if (sharedGenericStatic && existingGlobal && propertyDeclaration->type)
        {
            // `static all: Registry<any>[] = []` of a Registry<number> being made: its value names Registry<any>, which has the same
            // field, and the global is here with no name yet (#3079)
            existingType = getType(propertyDeclaration->type, genContext);
        }

        if (existingType)
        {
            // the class's types share the static fields: one's static constructor makes them. Another's, which had made them in a
            // run that only finds types, made them again, and their arrows ("redefinition of symbol", #2961)
            if (sharedGenericStatic)
            {
                auto maker = sharedGenericStaticMakers.find(fullClassStaticFieldName);
                newClassPtr->staticsMadeByAnother = maker != sharedGenericStaticMakers.end() && maker->second != newClassPtr->fullName;
            }

            auto &staticFieldInfos = newClassPtr->staticFields;
            pushStaticField(staticFieldInfos, fieldId, existingType, fullClassStaticFieldName, -1, accessLevel);
            if (isAccessor)
            {
                auto res = mlirGenClassDataFieldAccessor(location, newClassPtr, propertyDeclaration, name,
                                                         existingType, genContext);
                EXIT_IF_FAILED(res)
            }

            return mlir::success();
        }

        if (sharedGenericStatic)
        {
            sharedGenericStaticMakers[fullClassStaticFieldName] = newClassPtr->fullName.str();
            newClassPtr->staticsMadeByAnother = false;
        }

        auto staticFieldType = registerVariable(
            location, fullClassStaticFieldName, true, varClass,
            [&](mlir::Location location, const GenContext &outerGenContext) {
                // `this` in a static field's initializer is the class, in an arrow there as well
                GenContext genContext(outerGenContext);
                genContext.staticThis = true;

                // `static x` with no type and no initializer is `any`, as an instance field is (it failed
                // with no type, and no error)
                if (!propertyDeclaration->type && !propertyDeclaration->initializer)
                {
                    emitWarning(location) << TSLANG_CODE(20419) << "type for field '" << fieldId << "' is any";
                    return std::make_tuple(mlir::Type(getAnyType()), mlir::Value(), TypeProvided::No);
                }

                // (written into the declaration: its initializer is typed by it)
                if (!propertyDeclaration->type && propertyDeclaration->initializer == SyntaxKind::ArrayLiteralExpression)
                {
                    auto literalType = evaluate(propertyDeclaration->initializer, genContext);
                    literalType = literalType ? mth.wideStorageType(literalType) : literalType;
                    if (auto listType = fieldListType(literalType, propertyDeclaration); listType != literalType)
                    {
                        NodeFactory nf(NodeFactoryFlags::None);
                        TypeNode typeNode = nf.createToken(SyntaxKind::NumberKeyword);
                        for (auto type = listType; isa<mlir_ts::ArrayType>(type); type = mlir::cast<mlir_ts::ArrayType>(type).getElementType())
                        {
                            typeNode = nf.createArrayTypeNode(typeNode);
                        }

                        propertyDeclaration->type = typeNode;
                    }
                }

                auto isConst = false;
                mlir::Type typeInit;
                if (!newClassPtr->isDeclaration && isRunTimeStaticInitializer(propertyDeclaration, genContext))
                {
                    newClassPtr->hasStaticInitializers = true;
                    return getTypeOnly(propertyDeclaration, getType(propertyDeclaration->type, genContext), genContext);
                }

                GenContext initializerGenContext(genContext);
                if (propertyDeclaration->type)
                {
                    setReceiverOfStaticField(initializerGenContext, getType(propertyDeclaration->type, genContext));
                }

                evaluate(
                    propertyDeclaration->initializer,
                    [&](mlir::Value val) {
                        typeInit = val.getType();
                        if (!propertyDeclaration->type)
                        {
                            typeInit = widenLiterals(location, typeInit, wideningLiteralsOf(propertyDeclaration->initializer));
                        }

                        typeInit = mth.wideStorageType(typeInit);
                        isConst = isConstValue(val);

                        // `static self = X;`: the class's value, `typeof X` (classRefAsClassValue) - and `static y = this`,
                        // whose `this` is the class (an instance field's is the instance)
                        if (auto classRefOp = val.getDefiningOp<mlir_ts::ClassRefOp>();
                            classRefOp && !getValueClassInfo(classRefOp.getType()))
                        {
                            typeInit = mlir_ts::ClassValueType::get(classRefOp.getType());
                            isConst = false;
                        }
                    },
                    initializerGenContext);

                // `static n = (log("init"), 3)`: the value is a constant, but what comes before it is run (#2301)
                auto written = stripParentheses(propertyDeclaration->initializer);
                if (written == SyntaxKind::BinaryExpression
                    && (SyntaxKind)written.as<BinaryExpression>()->operatorToken == SyntaxKind::CommaToken)
                {
                    isConst = false;
                }

                if (!newClassPtr->isDeclaration)
                {
                    if (isConst)
                    {
                        return getTypeAndInit(propertyDeclaration, genContext);
                    }

                    newClassPtr->hasStaticInitializers = true;
                }

                return getTypeOnly(propertyDeclaration, typeInit, genContext);
            },
            genContext);

        // a failed initializer (e.g. `null` for a `Ref<string>`) leaves no type; going on with
        // none dropped its diagnostic, since those are only shown when the module fails
        if (!staticFieldType)
        {
            return mlir::failure();
        }

        // (kept past the scope of fullNameGlobalsMap it is in, which a dry run's may be: above)
        if (sharedGenericStatic)
        {
            if (auto declaration = fullNameGlobalsMap.lookup(fullClassStaticFieldName))
            {
                sharedGenericStaticDeclarations[fullClassStaticFieldName] = declaration;
            }
        }

        auto &staticFieldInfos = newClassPtr->staticFields;
        pushStaticField(staticFieldInfos, fieldId, staticFieldType, fullClassStaticFieldName, -1, accessLevel);

        // add accessor methods
        if (isAccessor)
        {
            auto res = mlirGenClassDataFieldAccessor(location, newClassPtr, propertyDeclaration, name, staticFieldType, genContext);
            EXIT_IF_FAILED(res)
        }  

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassStaticFieldMemberDynamicImport(mlir::Location location, ClassInfo::TypePtr newClassPtr, PropertyDeclaration propertyDeclaration, const GenContext &genContext)
    {
        auto fieldId = TupleFieldName(propertyDeclaration->name, genContext);
        if (!fieldId)
        {
            // same shape as mlirGenClassDataFieldMember's/mlirGenClassStaticFieldMember's
            // identical guard - fail cleanly instead of crashing on the unconditional
            // mlir::cast<StringAttr> below.
            return mlir::failure();
        }

        auto accessLevel = getAccessLevel(propertyDeclaration);

        // process static field - register global
        auto fullClassStaticFieldName =
            concat(newClassPtr->fullName, mlir::cast<mlir::StringAttr>(fieldId).getValue());

        auto staticFieldType = registerVariable(
            location, fullClassStaticFieldName, true, VariableType::Var,
            [&](mlir::Location location, const GenContext &genContext) -> TypeValueInitType {
                // detect field Type
                auto isConst = false;
                mlir::Type typeInit;
                if (propertyDeclaration->type)
                {
                    typeInit = getType(propertyDeclaration->type, genContext);
                }
                else if (propertyDeclaration->initializer)
                {
                    evaluate(
                        propertyDeclaration->initializer,
                        [&](mlir::Value val) {
                            typeInit = val.getType();
                            typeInit = mth.wideStorageType(typeInit);
                            isConst = isConstValue(val);
                        },
                        genContext);
                }
                else
                {
                    return {mlir::Type(), mlir::Value(), TypeProvided::No};
                }

                // add command to load reference from DLL
                auto fullName = V(mlirGenStringValue(location, fullClassStaticFieldName.str(), true));
                auto referenceToStaticFieldOpaque = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(location, getOpaqueType(), fullName);
                auto result = cast(location, mlir_ts::RefType::get(typeInit), referenceToStaticFieldOpaque, genContext);
                auto referenceToStaticField = V(result);
                return {referenceToStaticField.getType(), referenceToStaticField, TypeProvided::No};
            },
            genContext);

        if (!staticFieldType)
        {
            return mlir::failure();
        }

        auto &staticFieldInfos = newClassPtr->staticFields;
        pushStaticField(staticFieldInfos, fieldId, staticFieldType, fullClassStaticFieldName, -1, accessLevel);

        return mlir::success();
    }    

    mlir::LogicalResult MLIRGenImpl::mlirGenClassConstructorPublicDataFieldMembers(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                                                      SmallVector<mlir_ts::FieldInfo> &fieldInfos,
                                                                      ConstructorDeclaration constructorDeclaration, const GenContext &genContext)
    {
        // A parameter property's default may read the parameters before it (`constructor(public x: number, public
        // z = x + 1)`), and its field's type is that default's: they are declared by their types while it is
        // evaluated, as mlirGenParameters declares them for a later default ("can't resolve name: x", #1494).
        // The type references made for them are erased after, unless something still uses one.
        SymbolTableScopeT earlierParameters(symbolTable);
        SmallVector<mlir::Operation *> parameterTypeRefs;
        auto eraseTypeRefs = llvm::make_scope_exit([&]() {
            for (auto *op : parameterTypeRefs)
            {
                if (op->use_empty())
                {
                    op->erase();
                }
            }
        });

        auto parameters = constructorDeclaration->parameters;
        auto laterHasInitializer = [&](size_t index) {
            return std::any_of(parameters.begin() + index + 1, parameters.end(),
                               [](auto later) { return !!later->initializer; });
        };

        for (auto [index, parameter] : llvm::enumerate(parameters))
        {
            if (index > 0 && laterHasInitializer(index - 1))
            {
                auto earlier = parameters[index - 1];
                auto earlierName = MLIRHelper::getName(earlier->name, stringAllocator);
                mlir::Type earlierType;
                if (earlier->type)
                {
                    earlierType = getType(earlier->type, genContext);
                }
                else if (earlier->initializer)
                {
                    earlierType = evaluate(earlier->initializer, genContext);
                    if (earlierType)
                    {
                        earlierType = mth.wideStorageType(earlierType);
                    }
                }

                if (!earlierName.empty() && !earlier->dotDotDotToken && earlierType && !mth.isNoneType(earlierType))
                {
                    if (earlier->questionToken)
                    {
                        earlierType = getUnionType(loc(earlier), earlierType, getUndefinedType());
                    }

                    auto varDecl = std::make_shared<VariableDeclarationDOM>(earlierName, earlierType, loc(earlier));
                    auto typeRefOp = builder.create<mlir_ts::TypeRefOp>(loc(earlier), earlierType);
                    parameterTypeRefs.push_back(typeRefOp);
                    declare(loc(earlier), varDecl, typeRefOp, genContext);
                }
            }

            auto isPublic = hasModifier(parameter, SyntaxKind::PublicKeyword);
            auto isProtected = hasModifier(parameter, SyntaxKind::ProtectedKeyword);
            auto isPrivate = hasModifier(parameter, SyntaxKind::PrivateKeyword);
            // `constructor(readonly x: T)` is a public parameter property as well
            auto isReadonly = hasModifier(parameter, SyntaxKind::ReadonlyKeyword);

            if (!(isPublic || isProtected || isPrivate || isReadonly))
            {
                continue;
            }

            auto fieldId = TupleFieldName(parameter->name, genContext);
            if (!fieldId)
            {
                // constructor parameter names can't actually be computed property names (only a
                // plain identifier or binding pattern), so this is believed unreachable in
                // practice - guarded anyway for consistency with this function's siblings above,
                // since dyn_cast (unlike dyn_cast_or_null) still asserts on a null Attribute.
                return mlir::failure();
            }

            if (auto strAttr = dyn_cast<mlir::StringAttr>(fieldId)) {
                isPrivate |= strAttr.getValue().starts_with("#");
            }

            // a field of another constructor overload's parameter property already
            if (llvm::any_of(fieldInfos, [&](mlir_ts::FieldInfo &fieldInfo) { return fieldInfo.id == fieldId; }))
            {
                continue;
            }

            auto layoutField = valueLayoutField(newClassPtr->isValue, newClassPtr->fullName, newClassPtr->name, loc(parameter),
                                                MLIRHelper::getName(parameter->name));
            auto [type, init, typeProvided] = evaluateTypeAndInit(parameter, genContext);

            // `constructor(public x)`, with no type and no default, is an `any` field, as a parameter
            // with neither is `any` (it failed with no type, and no error)
            if (mth.isNoneType(type) && !parameter->type && !parameter->initializer && !parameter->dotDotDotToken)
            {
                emitWarning(loc(parameter)) << TSLANG_CODE(20419) << "type for field '" << fieldId << "' is any";
                type = getAnyType();
            }

            if (mth.isNoneType(type))
            {
                return mlir::failure();
            }

            // `constructor(private flags = "")` is a field of the parameter's type: the default's,
            // widened - a `string`, not the literal `""` (no other value could be given to it)
            if (!typeProvided)
            {
                type = mth.wideStorageType(type);
            }

            // `constructor(public m?: T)` is a field `m?: T`: T | undefined, as a declared one
            // (mlirGenClassDataFieldMember) - `new Error().message` is undefined
            if (parameter->questionToken)
            {
                type = getUnionType(location, type, getUndefinedType());
            }

            LLVM_DEBUG(dbgs() << "\n+++ class auto-gen field: " << fieldId << " type: " << type << "");

            newClassPtr->declaredFields[MLIRHelper::getName(parameter->name)] = isReadonly;
            newClassPtr->parameterProperties.insert(MLIRHelper::getName(parameter->name));
            // (`constructor(public v = 1)`: a `number` stored in the field is an error, checkStoredInWholeNumber)
            if (!parameter->type && parameter->initializer
                && (type.isSignedInteger(32) || type.isSignedInteger(64) || isa<mlir::IndexType>(type)))
            {
                newClassPtr->fieldsFromIntegerLiterals.try_emplace(MLIRHelper::getName(parameter->name), std::string());
            }

            if (redeclaresBaseField(newClassPtr, fieldId, type))
            {
                continue;
            }

            fieldInfos.push_back(
            {
                fieldId, 
                type, 
                false, 
                isPrivate 
                    ? mlir_ts::AccessLevel::Private 
                    : isProtected 
                        ? mlir_ts::AccessLevel::Protected 
                        : mlir_ts::AccessLevel::Public 
            });
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassProcessClassPropertyByFieldMember(ClassInfo::TypePtr newClassPtr, ClassElement classMember)
    {
        auto isStatic = newClassPtr->isStatic || hasModifier(classMember, SyntaxKind::StaticKeyword);
        auto isConstructor = classMember == SyntaxKind::Constructor;
        if (isConstructor)
        {
            if (isStatic)
            {
                newClassPtr->hasStaticConstructor = true;
            }
            else
            {
                newClassPtr->hasConstructor = true;
                newClassPtr->constructorAccessLevel = getAccessLevel(classMember);
            }
        }

        // a @value class has no vtable: its methods are called directly
        if (newClassPtr->isStatic || newClassPtr->isValue)
        {
            return mlir::success();
        }

        auto isMemberAbstract = hasModifier(classMember, SyntaxKind::AbstractKeyword);
        if (isMemberAbstract)
        {
            newClassPtr->hasVirtualTable = true;
        }

        auto isVirtual = (classMember->internalFlags & InternalFlags::ForceVirtual) == InternalFlags::ForceVirtual;
#ifdef ALL_METHODS_VIRTUAL
        isVirtual = !isConstructor;
#endif
        if (isVirtual)
        {
            newClassPtr->hasVirtualTable = true;
        }

        return mlir::success();
    }

    // An instance member of a @value class: every field `readonly` (a parameter property too), and no
    // setter. Statics are as any class's.
    mlir::LogicalResult MLIRGenImpl::mlirGenValueClassMemberRules(ClassInfo::TypePtr newClassPtr, ClassElement classMember)
    {
        auto fieldMustBeReadonly = [&](Node fieldNode, Node nameNode) {
            emitError(loc(fieldNode)) << TSLANG_CODE(20424) << "field '" << MLIRHelper::getName(nameNode) << "' of @" VALUE_DECORATOR " class '"
                                      << newClassPtr->name << "' must be readonly";
            return mlir::failure();
        };

        if (classMember == SyntaxKind::PropertyDeclaration)
        {
            auto propertyDeclaration = classMember.as<PropertyDeclaration>();
            if (!hasModifier(propertyDeclaration, SyntaxKind::ReadonlyKeyword))
            {
                return fieldMustBeReadonly(propertyDeclaration, propertyDeclaration->name);
            }
        }

        if (classMember == SyntaxKind::Constructor)
        {
            for (auto &parameter : classMember.as<ConstructorDeclaration>()->parameters)
            {
                auto isProperty = hasModifier(parameter, SyntaxKind::PublicKeyword) || hasModifier(parameter, SyntaxKind::ProtectedKeyword)
                                  || hasModifier(parameter, SyntaxKind::PrivateKeyword) || hasModifier(parameter, SyntaxKind::ReadonlyKeyword);
                if (isProperty && !hasModifier(parameter, SyntaxKind::ReadonlyKeyword))
                {
                    return fieldMustBeReadonly(parameter, parameter->name);
                }
            }
        }

        if (classMember == SyntaxKind::SetAccessor)
        {
            emitError(loc(classMember)) << TSLANG_CODE(20425) << "@" VALUE_DECORATOR " class '" << newClassPtr->name << "' cannot have a setter";
            return mlir::failure();
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassFieldMember(ClassInfo::TypePtr newClassPtr, ClassElement classMember,
                                                SmallVector<mlir_ts::FieldInfo> &fieldInfos, bool staticOnly,
                                                const GenContext &genContext)
    {
        auto isStatic = newClassPtr->isStatic || hasModifier(classMember, SyntaxKind::StaticKeyword);
        if (staticOnly != isStatic)
        {
            return mlir::success();
        }

        auto location = loc(classMember);

        mlirGenClassProcessClassPropertyByFieldMember(newClassPtr, classMember);

        // the copies of a @value value must not differ: no field it could change, no setter
        if (newClassPtr->isValue && !isStatic && mlir::failed(mlirGenValueClassMemberRules(newClassPtr, classMember)))
        {
            return mlir::failure();
        }

        if (classMember == SyntaxKind::PropertyDeclaration)
        {
            // property declaration
            auto propertyDeclaration = classMember.as<PropertyDeclaration>();
            if (!isStatic)
            {
                if (mlir::failed(mlirGenClassDataFieldMember(location, newClassPtr, fieldInfos, propertyDeclaration, genContext)))
                {
                    return mlir::failure();
                }
            }
            else
            {
                if (newClassPtr->isDynamicImport)
                {
                    if (mlir::failed(mlirGenClassStaticFieldMemberDynamicImport(location, newClassPtr, propertyDeclaration, genContext)))
                    {
                        return mlir::failure();
                    }
                }
                else if (mlir::failed(mlirGenClassStaticFieldMember(location, newClassPtr, propertyDeclaration, genContext)))
                {
                    return mlir::failure();
                }
            }
        }

        if (classMember == SyntaxKind::Constructor && !isStatic)
        {
            auto constructorDeclaration = classMember.as<ConstructorDeclaration>();
            if (mlir::failed(mlirGenClassConstructorPublicDataFieldMembers(location, newClassPtr, fieldInfos, constructorDeclaration, genContext)))
            {
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassNew(ClassLikeDeclaration classDeclarationAST, ClassInfo::TypePtr newClassPtr,
                                        const GenContext &genContext)
    {
        if (newClassPtr->isAbstract || newClassPtr->hasNew)
        {
            return mlir::success();
        }

        // create constructor
        newClassPtr->hasNew = true;

        // if we do not have constructor but have initializers we need to create empty dummy constructor
        NodeFactory nf(NodeFactoryFlags::None);

        ts::Block body;
        auto thisToken = nf.createToken(SyntaxKind::ThisKeyword);

        if (!newClassPtr->isDeclaration)
        {
            NodeArray<Statement> statements;

            auto newCall = nf.createNewExpression(thisToken, undefined, undefined);
            newCall->internalFlags |= InternalFlags::SuppressConstructorCall;

            auto returnStat = nf.createReturnStatement(newCall);
            statements.push_back(returnStat);

            body = nf.createBlock(statements, /*multiLine*/ false);
        }

        ModifiersArray modifiers;
        modifiers->push_back(nf.createToken(SyntaxKind::StaticKeyword));

        if (newClassPtr->isExport || newClassPtr->isImport)
        {
            modifiers.push_back(nf.createToken(SyntaxKind::PublicKeyword));
        }

        auto generatedNew = nf.createMethodDeclaration(modifiers, undefined, nf.createIdentifier(S(NEW_METHOD_NAME)),
                                                       undefined, undefined, undefined, nf.createThisTypeNode(), body);

        /*
        // advance declaration of "new"
        auto isStatic = false;
#ifdef ALL_METHODS_VIRTUAL
        auto isVirtual = true;
#else
        auto isVirtual = false;
#endif
        SmallVector<mlir::Type> inputs;
        SmallVector<mlir::Type> results{newClassPtr->classType};
        mlirGenForwardDeclaration(NEW_METHOD_NAME, getFunctionType(inputs, results), isStatic, isVirtual, newClassPtr,
genContext);

        newClassPtr->extraMembersPost.push_back(generatedNew);
        */

        LLVM_DEBUG(printDebug(generatedNew););

        newClassPtr->extraMembers.push_back(generatedNew);

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassDefaultConstructor(ClassLikeDeclaration classDeclarationAST,
                                                       ClassInfo::TypePtr newClassPtr, const GenContext &genContext)
    {
        // if we do not have constructor but have initializers we need to create empty dummy constructor
        if (newClassPtr->hasInitializers && !newClassPtr->hasConstructor)
        {
            // create constructor
            newClassPtr->hasConstructor = true;

            NodeFactory nf(NodeFactoryFlags::None);

            // errors in the generated code are reported at the class
            auto atClass = [&](auto node) {
                node->pos = classDeclarationAST->pos;
                node->_end = classDeclarationAST->_end;
                return node;
            };

            NodeArray<ParameterDeclaration> parameters;
            NodeArray<Statement> statements;

            if (!newClassPtr->baseClasses.empty())
            {
                // TypeScript's implicit `constructor(...args) { super(...args); }`: it takes the
                // parameters of the base constructor, typed as its function is (a generic base's
                // already specialized), and passes them on; the base applies its defaults
                mlir_ts::FunctionType baseConstructorType;
                for (auto baseClass = newClassPtr->baseClasses.front(); baseClass;
                     baseClass = baseClass->baseClasses.empty() ? ClassInfo::TypePtr() : baseClass->baseClasses.front())
                {
                    if (baseClass->hasConstructor)
                    {
                        auto index = baseClass->getMethodIndex(CONSTRUCTOR_NAME);
                        if (index >= 0)
                        {
                            baseConstructorType = baseClass->methods[index].funcType;
                        }

                        break;
                    }
                }

                NodeArray<Expression> superArguments;
                if (baseConstructorType)
                {
                    auto inputs = baseConstructorType.getInputs();
                    // the first input is `this`
                    for (auto index = 1u; index < inputs.size(); index++)
                    {
                        auto paramType = inputs[index];
                        auto isRest = baseConstructorType.isVarArg() && index == inputs.size() - 1;
                        auto isOptional = false;
                        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(paramType))
                        {
                            paramType = optionalType.getElementType();
                            isOptional = true;
                        }

                        // not a name the field initializers, run in this constructor, could mean
                        auto paramName = ".arg" + std::to_string(index - 1);

                        std::string paramTypeAlias;
                        paramTypeAlias += ".";
                        paramTypeAlias += newClassPtr->fullName.str();
                        paramTypeAlias += ".";
                        paramTypeAlias += CONSTRUCTOR_NAME;
                        paramTypeAlias += paramName;
                        getTypeAliasMap()[paramTypeAlias] = { paramType, undefined };

                        DotDotDotToken dotDotDotToken;
                        if (isRest)
                        {
                            dotDotDotToken = nf.createToken(SyntaxKind::DotDotDotToken);
                        }

                        QuestionToken questionToken;
                        if (isOptional)
                        {
                            questionToken = nf.createToken(SyntaxKind::QuestionToken);
                        }

                        parameters.push_back(atClass(nf.createParameterDeclaration(
                            undefined, dotDotDotToken, nf.createIdentifier(stows(paramName)), questionToken,
                            nf.createTypeReferenceNode(nf.createIdentifier(stows(paramTypeAlias)), undefined))));

                        Expression argument = atClass(nf.createIdentifier(stows(paramName)));
                        if (isRest)
                        {
                            argument = atClass(nf.createSpreadElement(argument));
                        }

                        superArguments.push_back(argument);
                    }
                }

                auto superExpr = atClass(nf.createToken(SyntaxKind::SuperKeyword));
                auto callSuper = atClass(nf.createCallExpression(superExpr, undefined, superArguments));
                statements.push_back(atClass(nf.createExpressionStatement(callSuper)));
            }

            auto body = atClass(nf.createBlock(statements, /*multiLine*/ false));

            auto generatedConstructor = atClass(nf.createConstructorDeclaration(undefined, parameters, body));
            newClassPtr->extraMembers.push_back(generatedConstructor);
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassDefaultStaticConstructor(ClassLikeDeclaration classDeclarationAST,
                                                             ClassInfo::TypePtr newClassPtr,
                                                             const GenContext &genContext)
    {
        // if we do not have constructor but have initializers we need to create empty dummy constructor
        if (newClassPtr->hasStaticInitializers && !newClassPtr->hasStaticConstructor && !newClassPtr->staticsMadeByAnother)
        {
            // create constructor
            newClassPtr->hasStaticConstructor = true;

            NodeFactory nf(NodeFactoryFlags::None);

            NodeArray<Statement> statements;
            auto body = nf.createBlock(statements, /*multiLine*/ false);
            ModifiersArray modifiers;
            modifiers.push_back(nf.createToken(SyntaxKind::StaticKeyword));
            auto generatedConstructor = nf.createConstructorDeclaration(modifiers, undefined, body);
            newClassPtr->extraMembersPost.push_back(generatedConstructor);
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassSizeStaticField(mlir::Location location, ClassLikeDeclaration classDeclarationAST,
                                          ClassInfo::TypePtr newClassPtr, const GenContext &genContext)
    {
        auto &staticFieldInfos = newClassPtr->staticFields;

        auto fieldId = MLIRHelper::TupleFieldName(SIZE_NAME, builder.getContext());

        // register global
        auto fullClassStaticFieldName = concat(newClassPtr->fullName, SIZE_NAME);

        auto staticFieldType = getIndexType();

        if (!fullNameGlobalsMap.count(fullClassStaticFieldName))
        {
            // saving state
            auto declarationModeStore = declarationMode;

            // prevent double generating
            //VariableClass varClass = newClassPtr->isDeclaration ? VariableType::External : VariableType::Var;
            VariableClass varClass = VariableType::Var;
            varClass.isExport = newClassPtr->isExport;
            varClass.isImport = newClassPtr->isImport;
            varClass.isPublic = true;
            // A class of a module imported as source (declared: generated in declaration mode; not ambient - `declare`,
            // in a `declare namespace` - nor of a .d.ts) has its size defined by that module's own object, as every other global of the module: declared
            // here, as reading the module's declarations declares it (the JIT cache's .d.ts beside its object). Defined in every
            // importer too, the objects compiled against the source and against the declarations were not the same.
            // The same for a class of a module the JIT cache declares from its object's declarations, which are read
            // as a .d.ts (declaringCompiledModule).
            // Not a generic's instance (`Map<si32,si32>`, its declaration a copy without type parameters): each module
            // that uses one defines it for itself (linkonce).
            auto ownedByImportedModule = declarationMode && !newClassPtr->isImport &&
                                         !StringRef(newClassPtr->fullName).contains('<') &&
                                         (declaringCompiledModule ||
                                          (!hasModifier(classDeclarationAST, SyntaxKind::DeclareKeyword) &&
                                           (classDeclarationAST->flags & NodeFlags::Ambient) != NodeFlags::Ambient &&
                                           !mainSourceFileName.ends_with(".d.ts")));
            if (ownedByImportedModule)
            {
                varClass.type = VariableType::External;
            }
            else if (!newClassPtr->isImport)
            {                           
                declarationMode = false;
                // decided by the target, not the host: ELF only supports Any (and NoDeduplicate)
                varClass.comdat = compileOptions.isWindows ? Select::ExactMatch : Select::Any;
            }
            else if (newClassPtr->isDeclaration)
            {
                varClass.type = VariableType::External;
            }

            registerVariable(
                location, fullClassStaticFieldName, true, varClass,
                [&](mlir::Location location, const GenContext &genContext) {
                    // if (newClassPtr->isDeclaration)
                    // {
                    //     return std::make_tuple(staticFieldType, mlir::Value(), TypeProvided::Yes);
                    // }

                    // TODO: review usage of SizeOf in code, as size of class pointer is not size of data struct
                    auto sizeOfType =
                        builder.create<mlir_ts::SizeOfOp>(location, mth.getIndexType(), newClassPtr->classType.getStorageType());

                    mlir::Value init = sizeOfType;
                    return std::make_tuple(staticFieldType, init, TypeProvided::Yes);
                },
                genContext);

            // restore state
            declarationMode = declarationModeStore;
        }

        pushStaticField(staticFieldInfos, fieldId, staticFieldType, fullClassStaticFieldName, -1, mlir_ts::AccessLevel::Public);

        return mlir::success();    
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassTypeDescriptorField(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                                        const GenContext &genContext)
    {
        // TODO: experiment if we need it at all even external declaration
        if (newClassPtr->isDeclaration)
        {
            return mlir::success();
        }

        // register global
        auto fullClassStaticFieldName = getTypeDescriptorFieldName(newClassPtr);

        if (!fullNameGlobalsMap.count(fullClassStaticFieldName))
        {
            registerVariable(
                location, fullClassStaticFieldName, true,
                newClassPtr->isDeclaration ? VariableType::External : VariableType::Var,
                [&](mlir::Location location, const GenContext &genContext) {
                    // target-width: the global caches a Boehm GC_descr (= GC_word, the integer the size
                    // of `void *`), so it is pointer-wide rather than a fixed 64 bits.
                    auto typeDescrType = builder.getIntegerType(compileOptions.sizeBits());
                    auto init =
                        builder.create<mlir_ts::ConstantOp>(location, typeDescrType, builder.getIntegerAttr(typeDescrType, 0));
                    return std::make_tuple(init.getType(), init, TypeProvided::Yes);
                },
                genContext);
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassTypeBitmap(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                               const GenContext &genContext)
    {
        // no need to generate
        if (newClassPtr->isDeclaration)
        {
            return mlir::success();
        }

        MLIRCodeLogic mcl(builder, compileOptions);

        // register global
        auto name = TYPE_BITMAP_NAME;
        auto fullClassStaticFieldName = getTypeBitmapMethodName(newClassPtr);

        // target-width: the bitmap method returns the Boehm GC_descr built below (= GC_word, the
        // integer the size of `void *`), and must agree with the descriptor global's type.
        auto funcType = getFunctionType({}, builder.getIntegerType(compileOptions.sizeBits()), false);

        mlirGenFunctionBody(
            location, name, fullClassStaticFieldName, funcType,
            [&](mlir::Location location, const GenContext &genContext) {
                auto bitmapValueType = mth.getTypeBitmapValueType();

                auto nullOp = builder.create<mlir_ts::NullOp>(location, getNullType());
                CAST_A_NULLCHECK(classNull, location, newClassPtr->classType, nullOp, genContext, true);

                auto sizeOfStoreElement =
                    builder.create<mlir_ts::SizeOfOp>(location, mth.getIndexType(), mth.getTypeBitmapValueType());

                auto _8Value = builder.create<mlir_ts::ConstantOp>(location, mth.getIndexType(),
                                                                   builder.getIntegerAttr(mth.getIndexType(), 8));
                auto sizeOfStoreElementInBits = builder.create<mlir_ts::ArithmeticBinaryOp>(
                    location, mth.getIndexType(), builder.getI32IntegerAttr((int)SyntaxKind::AsteriskToken),
                    sizeOfStoreElement, _8Value);

                // calc bitmap size
                auto sizeOfType =
                    builder.create<mlir_ts::SizeOfOp>(location, mth.getIndexType(), newClassPtr->classType.getStorageType());

                // calc count of store elements of type size
                auto sizeOfTypeInBitmapTypes = builder.create<mlir_ts::ArithmeticBinaryOp>(
                    location, mth.getIndexType(), builder.getI32IntegerAttr((int)SyntaxKind::SlashToken), sizeOfType,
                    sizeOfStoreElement);

                // size alligned by size of bits
                auto sizeOfTypeAligned = builder.create<mlir_ts::ArithmeticBinaryOp>(
                    location, mth.getIndexType(), builder.getI32IntegerAttr((int)SyntaxKind::PlusToken),
                    sizeOfTypeInBitmapTypes, sizeOfStoreElementInBits);

                auto _1I64Value = builder.create<mlir_ts::ConstantOp>(location, mth.getIndexType(),
                                                                      builder.getIntegerAttr(mth.getIndexType(), 1));

                sizeOfTypeAligned = builder.create<mlir_ts::ArithmeticBinaryOp>(
                    location, mth.getIndexType(), builder.getI32IntegerAttr((int)SyntaxKind::MinusToken),
                    sizeOfTypeAligned, _1I64Value);

                sizeOfTypeAligned = builder.create<mlir_ts::ArithmeticBinaryOp>(
                    location, mth.getIndexType(), builder.getI32IntegerAttr((int)SyntaxKind::SlashToken),
                    sizeOfTypeAligned, sizeOfStoreElementInBits);

                // allocate in stack
                auto arrayValue = builder.create<mlir_ts::AllocaOp>(location, mlir_ts::RefType::get(bitmapValueType),
                                                                    sizeOfTypeAligned);

                // property ref
                auto count = newClassPtr->fieldsCount();
                for (auto index = 0; (unsigned)index < count; index++)
                {
                    auto fieldInfo = newClassPtr->fieldInfoByIndex(index);
                    // skip virrual table for speed adv.
                    if (index == 0 && isa<mlir_ts::OpaqueType>(fieldInfo.type))
                    {
                        continue;
                    }

                    if (mth.isValueType(fieldInfo.type))
                    {
                        continue;
                    }

                    auto fieldValue = mlirGenPropertyAccessExpression(location, classNull, fieldInfo.id, genContext);
                    assert(fieldValue);
                    auto fieldRef = mcl.GetReferenceFromValue(location, fieldValue);

                    // cast to int64
                    CAST_A(fieldAddrAsInt, location, mth.getIndexType(), fieldRef, genContext);

                    // calc index
                    auto calcIndex = builder.create<mlir_ts::ArithmeticBinaryOp>(
                        location, mth.getIndexType(), builder.getI32IntegerAttr((int)SyntaxKind::SlashToken),
                        fieldAddrAsInt, sizeOfStoreElement);

                    auto elemRef = builder.create<mlir_ts::PointerOffsetRefOp>(
                        location, mlir_ts::RefType::get(bitmapValueType), arrayValue, calcIndex);

                    // calc bit
                    auto indexModIndex = builder.create<mlir_ts::ArithmeticBinaryOp>(
                        location, mth.getIndexType(), builder.getI32IntegerAttr((int)SyntaxKind::PercentToken),
                        calcIndex, sizeOfStoreElementInBits);

                    auto indexMod = builder.create<mlir_ts::CastOp>(location, bitmapValueType, indexModIndex);

                    auto _1Value = builder.create<mlir_ts::ConstantOp>(location, bitmapValueType,
                                                                       builder.getIntegerAttr(bitmapValueType, 1));

                    // 1 << index_mod
                    auto bitValue = builder.create<mlir_ts::ArithmeticBinaryOp>(
                        location, bitmapValueType,
                        builder.getI32IntegerAttr((int)SyntaxKind::GreaterThanGreaterThanToken), _1Value, indexMod);

                    // load val
                    auto val = builder.create<mlir_ts::LoadOp>(location, bitmapValueType, elemRef);

                    // apply or
                    auto valWithBit = builder.create<mlir_ts::ArithmeticBinaryOp>(
                        location, bitmapValueType, builder.getI32IntegerAttr((int)SyntaxKind::BarToken), val, bitValue);

                    // save value
                    auto saveToElement = builder.create<mlir_ts::StoreOp>(location, valWithBit, elemRef);
                }

                // target-width: GC_make_descriptor's result is a GC_descr (= GC_word, the integer the
                // size of `void *`) - see the lowering in LowerToLLVM.cpp GCMakeDescriptorOpLowering.
                auto typeDescr = builder.create<mlir_ts::GCMakeDescriptorOp>(location, builder.getIntegerType(compileOptions.sizeBits()), arrayValue,
                                                                             sizeOfTypeInBitmapTypes);

                auto retVarInfo = symbolTable.lookup(RETURN_VARIABLE_NAME);
                builder.create<mlir_ts::ReturnValOp>(location, typeDescr, retVarInfo.first);
                return ValueOrLogicalResult(mlir::success());
            },
            genContext);

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassInstanceOfMethod(ClassLikeDeclaration classDeclarationAST,
                                                     ClassInfo::TypePtr newClassPtr, const GenContext &genContext)
    {
        // if we do not have constructor but have initializers we need to create empty dummy constructor
        // if (newClassPtr->getHasVirtualTable())
        {
            if (newClassPtr->hasRTTI)
            {
                return mlir::success();
            }

            newClassPtr->hasRTTI = true;

            NodeFactory nf(NodeFactoryFlags::None);

            ts::Block body = undefined;
            if (!newClassPtr->isDeclaration)
            {
                NodeArray<Statement> statements;

                /*
                if (!newClassPtr->baseClasses.empty())
                {
                    auto superExpr = nf.createToken(SyntaxKind::SuperKeyword);
                    auto callSuper = nf.createCallExpression(superExpr, undefined, undefined);
                    statements.push_back(nf.createExpressionStatement(callSuper));
                }
                */

                // access .rtti via this (as virtual method)
                // auto cmpRttiToParam = nf.createBinaryExpression(
                //     nf.createIdentifier(LINSTANCEOF_PARAM_NAME), nf.createToken(SyntaxKind::EqualsEqualsToken),
                //     nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword),
                //                                       nf.createIdentifier(S(RTTI_NAME))));

                // access .rtti via static field
                auto fullClassStaticFieldName = concat(newClassPtr->fullName, RTTI_NAME);

                auto cmpRttiToParam = nf.createBinaryExpression(
                     nf.createIdentifier(S(INSTANCEOF_PARAM_NAME)), nf.createToken(SyntaxKind::EqualsEqualsToken),
                     nf.createIdentifier(convertUTF8toWide(std::string(fullClassStaticFieldName))));

                auto cmpLogic = cmpRttiToParam;

                // an instance of a generic class (`Set<number>`) is an instance of the generic too:
                // `s instanceof Set` asks by the generic's name (mlirGenInstanceOfThroughVTable)
                auto genericName = genericClassNameOfInstance(newClassPtr->fullName);
                if (!genericName.empty())
                {
                    auto cmpGenericToParam = nf.createBinaryExpression(
                        nf.createIdentifier(S(INSTANCEOF_PARAM_NAME)), nf.createToken(SyntaxKind::EqualsEqualsToken),
                        nf.createStringLiteral(convertUTF8toWide(genericName)));
                    cmpLogic = nf.createBinaryExpression(cmpLogic, nf.createToken(SyntaxKind::BarBarToken), cmpGenericToParam);
                }

                if (!newClassPtr->baseClasses.empty())
                {
                    NodeArray<Expression> argumentsArray;
                    argumentsArray.push_back(nf.createIdentifier(S(INSTANCEOF_PARAM_NAME)));
                    cmpLogic =
                        nf.createBinaryExpression(cmpLogic, nf.createToken(SyntaxKind::BarBarToken),
                                                  nf.createCallExpression(nf.createPropertyAccessExpression(
                                                                              nf.createToken(SyntaxKind::SuperKeyword),
                                                                              nf.createIdentifier(S(INSTANCEOF_NAME))),
                                                                          undefined, argumentsArray));
                }

                auto returnStat = nf.createReturnStatement(cmpLogic);
                statements.push_back(returnStat);

                body = nf.createBlock(statements, false);
            }

            NodeArray<ParameterDeclaration> parameters;
            parameters.push_back(nf.createParameterDeclaration(undefined, undefined,
                                                               nf.createIdentifier(S(INSTANCEOF_PARAM_NAME)), undefined,
                                                               nf.createToken(SyntaxKind::StringKeyword), undefined));

            ModifiersArray modifiers;
            if (newClassPtr->isExport || newClassPtr->isImport)
            {
                modifiers.push_back(nf.createToken(SyntaxKind::PublicKeyword));
            }

            auto instanceOfMethod = nf.createMethodDeclaration(
                modifiers, undefined, nf.createIdentifier(S(INSTANCEOF_NAME)), undefined, undefined,
                parameters, nf.createToken(SyntaxKind::BooleanKeyword), body);

            instanceOfMethod->internalFlags |= InternalFlags::ForceVirtual;
            // TODO: you adding new member to the same DOM(parse) instance but it is used for 2 instances of generic
            // type ERROR: do not change members!!!!

            // INFO: .instanceOf must be first element in VTable for Cast Any
            for (auto member : newClassPtr->extraMembers)
            {
                assert(member == SyntaxKind::Constructor);
            }

            newClassPtr->extraMembers.push_back(instanceOfMethod);
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenCreateInterfaceVTableForClass(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                                              InterfaceInfo::TypePtr newInterfacePtr,
                                                              const GenContext &genContext)
    {
        auto fullClassInterfaceVTableFieldName = interfaceVTableNameForClass(newClassPtr, newInterfacePtr);
        auto existValue = resolveFullNameIdentifier(location, fullClassInterfaceVTableFieldName, true, genContext);
        if (existValue)
        {
            return existValue;
        }

        if (mlir::succeeded(
                mlirGenClassVirtualTableDefinitionForInterface(location, newClassPtr, newInterfacePtr, genContext)))
        {
            return resolveFullNameIdentifier(location, fullClassInterfaceVTableFieldName, true, genContext);
        }

        return mlir::failure();
    }

    // A function with the method's own signature, `this` first, that calls the method through the vtable of
    // the object it is given: the override of the object's class, as a call `this.m(...)` would. For an
    // interface vtable built from a static type (mlirGenClassVirtualTableDefinitionForInterface).
    mlir::Value MLIRGenImpl::virtualDispatchThunk(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                                  MethodInfo &methodInfo, mlir::StringRef thunkName,
                                                  const GenContext &genContext)
    {
        auto funcType = methodInfo.funcType;
        if (!funcType || funcType.getInputs().empty())
        {
            return mlir::Value();
        }

        if (!lookupModuleSymbol(thunkName))
        {
            mlir::OpBuilder::InsertionGuard guard(builder);

            // compiler glue with no source to step through, as fewerParametersThunk's
            mlir::Location noLocation = mlir::UnknownLoc::get(builder.getContext());
            auto funcOp = mlir_ts::FuncOp::create(noLocation, thunkName, funcType);
            funcOp.setPrivate();
            funcOp->setAttr("internal_linkage", builder.getUnitAttr());

            // ...but with --di a subprogram of its own, its body scoped under it (fewerParametersThunk). From
            // the file, line and column alone: `location` is a cast's, and what stripMetadata leaves of it
            // can still carry the scope of the function the cast is in - LLVM then rejected the module
            // (a !dbg in another function's subprogram). The module's file where it has none: a vtable
            // filled at run time (a -shared import's class) is built at no location, and a call in a
            // function with a subprogram must have one.
            DITableScopeT debugFuncScope(debugScope);
            auto fileLoc = location->findInstanceOf<mlir::FileLineColLoc>();
            if (!fileLoc)
            {
                fileLoc = mlir::FileLineColLoc::get(builder.getStringAttr(mainSourceFileName), 1, 1);
            }

            if (compileOptions.generateDebugInfo && fileLoc)
            {
                MLIRDebugInfoHelper mdi(builder, debugScope);
                mlir::Location plainLocation = fileLoc;

                funcOp->setLoc(mdi.getSubprogram(plainLocation, thunkName, thunkName, plainLocation, /*glue=*/true));
                noLocation = locFuseWithScope(plainLocation);
            }

            auto &entryBlock = *funcOp.addEntryBlock();
            builder.setInsertionPointToStart(&entryBlock);

            auto results = funcType.getResults();
            auto hasResult = !results.empty() && !isa<mlir_ts::VoidType>(results.front());
            auto entryOp = builder.create<mlir_ts::EntryOp>(
                noLocation, hasResult ? mlir::Type(mlir_ts::RefType::get(results.front())) : mlir::Type());

            // the method in the slot the object's own vtable has for it
            auto thisValue = entryBlock.getArgument(0);
            auto vtableAccess = mlirGenPropertyAccessExpression(noLocation, thisValue, VTABLE_NAME, genContext);
            // (succeeded with no value too: a class whose members failed - a computed name not a constant -
            // made the call of nothing)
            if (vtableAccess.failed_or_no_value())
            {
                emitError(location) << TSLANG_CODE(20426) << "class '" << newClassPtr->fullName << "' missing 'virtual table'";
                eraseGeneratedFunction(funcOp);
                return mlir::Value();
            }

            recordVirtualSlotRead(newClassPtr->fullName, methodInfo.name);
            auto callee = builder.create<mlir_ts::VirtualSymbolRefOp>(
                noLocation, funcType, V(vtableAccess), builder.getI32IntegerAttr(methodInfo.virtualIndex),
                mlir::FlatSymbolRefAttr::get(builder.getContext(), methodInfo.funcName));
            auto callOp = builder.create<mlir_ts::CallIndirectOp>(noLocation, callee, entryBlock.getArguments());
            if (hasResult)
            {
                // handed on as `return this.m(x)` hands it: owned, and taken over by the return
                if (mth.ownsHeapMemory(noLocation, results.front()))
                {
                    callOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                    callOp->setAttr(OWNED_RESULT_CONSUMED_ATTR_NAME, builder.getUnitAttr());
                }

                builder.create<mlir_ts::ReturnValOp>(noLocation, callOp.getResult(0), entryOp.getReference());
            }

            builder.create<mlir_ts::ExitOp>(noLocation, hasResult ? entryOp.getReference() : mlir::Value());

            pushFunction(funcOp);
        }

        return builder.create<mlir_ts::SymbolRefOp>(location, funcType,
                                                    mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));
    }

    // The rest array of a function called through a type whose rest parameter begins at another one (#1536): `leading`, the
    // arguments the type has as parameters of its own, and then the elements of its rest array `rest` from `start` on, those
    // before it being the function's own parameters. A new array, as each call's is, made by a function: its result is
    // given back after the call that takes it, as any call's is - one made here and filled had nothing to do that.
    mlir::Value MLIRGenImpl::restArrayOnto(mlir::Location location, mlir::Type arrayType, mlir::ValueRange leading,
                                           mlir::Value rest, size_t start, const GenContext &genContext)
    {
        auto elementType = mlir::cast<mlir_ts::ArrayType>(arrayType).getElementType();
        SmallVector<mlir::Value> elements;
        for (auto argument : leading)
        {
            auto castResult = cast(location, elementType, argument, genContext);
            if (castResult.failed_or_no_value())
            {
                return mlir::Value();
            }

            elements.push_back(V(castResult));
        }

        mlirGenRetainCaptured(location, elements);
        mlir::Value first = builder.create<mlir_ts::CreateArrayOp>(location, arrayType, elements);

        auto funcName = ".rest_onto";
        removeGenericFunctionMap(funcName);
        {
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(S("function __rest_onto<T, U>(first: U[], from: T[], start: index): U[] {\n"
                                                      "const made: U[] = [];\n"
                                                      "for (let i = 0; i < first.length; i++) made.push(first[i]);\n"
                                                      "for (let i = start; i < from.length; i++) made.push(<U>from[i]);\n"
                                                      "return made;\n}\n"))))
            {
                return mlir::Value();
            }

            auto funcResult = resolveIdentifier(location, funcName, genContext);
            if (!funcResult)
            {
                return mlir::Value();
            }

            GenContext callGenContext(genContext);
            callGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_T", mlir::cast<mlir_ts::ArrayType>(rest.getType()).getElementType());
            callGenContext.typeAliasMap.insert_or_assign(".TYPE_ALIAS_U", elementType);
            SmallVector<mlir::Value, 4> operands{first, rest,
                builder.create<mlir_ts::ConstantOp>(location, builder.getIndexType(), builder.getIndexAttr(start))};
            NodeFactory nf(NodeFactoryFlags::None);
            auto result = mlirGenCallExpression(location, funcResult,
                {nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_T")).as<Node>()),
                 nf.createTypeReferenceNode(nf.createIdentifier(S(".TYPE_ALIAS_U")).as<Node>())},
                operands, callGenContext);
            return result.failed_or_no_value() ? mlir::Value() : V(result);
        }
    }

    // A slot of a class's vtable whose type has another arity than the override it calls (see
    // VirtualMethodOrInterfaceVTableInfo::slotType): a function of the slot's type that calls the override
    // with the arguments it takes - the slot's, as many as the override has, then for a parameter the slot
    // does not have `undefined` (an optional one) or an empty array (the rest). Called with the slot's
    // arguments, the override itself would read them where it does not expect them; natively it got away
    // with that, wasm's call_indirect checks the signature and traps.
    mlir::Value MLIRGenImpl::virtualSlotAdapterThunk(mlir::Location location, mlir::StringRef calleeName,
                                                     mlir_ts::FunctionType calleeType, mlir_ts::FunctionType thunkType,
                                                     const GenContext &genContext)
    {
        GenContext adapterGenContext(genContext);
        // (its name says the types it is called with: a class has a slot for each base's method)
        auto thunkName = (calleeName + ".slot" + std::to_string(thunkType.getNumInputs())).str();
        auto givesAnother = thunkType.getNumResults() > 0 && calleeType.getNumResults() > 0
            && !isa<mlir_ts::VoidType>(calleeType.getResult(0)) && !isa<mlir_ts::VoidType>(thunkType.getResult(0))
            && thunkType.getResult(0) != calleeType.getResult(0);
        if (givesAnother || (thunkType.getNumInputs() == calleeType.getNumInputs() && thunkType.getInputs() != calleeType.getInputs()))
        {
            thunkName += "." + std::to_string(static_cast<size_t>(hash_value(to_print(thunkType))));
        }

        if (!lookupModuleSymbol(thunkName))
        {
            mlir::OpBuilder::InsertionGuard guard(builder);

            // compiler glue, as virtualDispatchThunk's: with --di a subprogram of its own at the file's
            // place, never the scope of the function `location` is in
            mlir::Location noLocation = mlir::UnknownLoc::get(builder.getContext());
            auto funcOp = mlir_ts::FuncOp::create(noLocation, thunkName, thunkType);
            adapterGenContext.funcOp = funcOp;
            funcOp.setPrivate();
            funcOp->setAttr("internal_linkage", builder.getUnitAttr());

            DITableScopeT debugFuncScope(debugScope);
            auto fileLoc = location->findInstanceOf<mlir::FileLineColLoc>();
            if (!fileLoc)
            {
                fileLoc = mlir::FileLineColLoc::get(builder.getStringAttr(mainSourceFileName), 1, 1);
            }

            if (compileOptions.generateDebugInfo && fileLoc)
            {
                MLIRDebugInfoHelper mdi(builder, debugScope);
                mlir::Location plainLocation = fileLoc;
                funcOp->setLoc(mdi.getSubprogram(plainLocation, thunkName, thunkName, plainLocation, /*glue=*/true));
                noLocation = locFuseWithScope(plainLocation);
            }
            else
            {
                // (-mm=own's report of it has a place)
                noLocation = fileLoc;
            }

            auto &entryBlock = *funcOp.addEntryBlock();
            builder.setInsertionPointToStart(&entryBlock);

            auto results = (givesAnother ? thunkType : calleeType).getResults();
            auto hasResult = !results.empty() && !isa<mlir_ts::VoidType>(results.front());
            auto entryOp = builder.create<mlir_ts::EntryOp>(
                noLocation, hasResult ? mlir::Type(mlir_ts::RefType::get(results.front())) : mlir::Type());

            // the slot's rest parameter, where the override has none (`on(a: any)` for `on(...r: any[])`): an element of its
            // array for each parameter past the fixed ones (#1532)
            SmallVector<mlir::Value> arguments(entryBlock.getArguments().begin(), entryBlock.getArguments().end());
            if (thunkType.isVarArg() && !arguments.empty())
            {
                auto fixedCount = arguments.size() - 1;
                auto restType = arguments.back().getType();
                auto tupleType = dyn_cast<mlir_ts::TupleType>(restType);
                if (calleeType.isVarArg() && calleeType.getNumInputs() != thunkType.getNumInputs())
                {
                    auto calleeRest = calleeType.getInputs().back();
                    auto calleeFixed = size_t(calleeType.getNumInputs() - 1);
                    auto rest = arguments.back();
                    if (!isa<mlir_ts::ArrayType>(restType) || !isa<mlir_ts::ArrayType>(calleeRest))
                    {
                        emitError(location) << TSLANG_CODE(20427) << "'" << calleeName << "' overrides a method whose rest parameter begins at another "
                                            << "parameter: this is supported for arrays only. Begin both at the same one";
                        eraseGeneratedFunction(funcOp);
                        return mlir::Value();
                    }

                    SmallVector<mlir::Value> expanded;
                    SmallVector<mlir::Value> leading;
                    if (calleeFixed > fixedCount)
                    {
                        if (mlir::failed(expandRestArguments(noLocation, adapterGenContext, arguments, rest, restType, fixedCount,
                                                             calleeType.getInputs().drop_back(), expanded)))
                        {
                            eraseGeneratedFunction(funcOp);
                            return mlir::Value();
                        }
                    }
                    else
                    {
                        expanded.append(arguments.begin(), arguments.begin() + calleeFixed);
                        leading.append(arguments.begin() + calleeFixed, arguments.end() - 1);
                    }

                    auto made = restArrayOnto(noLocation, calleeRest, leading, rest,
                                              calleeFixed > fixedCount ? calleeFixed - fixedCount : 0, adapterGenContext);
                    if (!made)
                    {
                        eraseGeneratedFunction(funcOp);
                        return mlir::Value();
                    }

                    expanded.push_back(made);
                    arguments = expanded;
                }

                if (!calleeType.isVarArg() && calleeType.getNumInputs() > fixedCount
                    && (isa<mlir_ts::ArrayType>(restType)
                        || (tupleType && calleeType.getNumInputs() - fixedCount <= tupleType.size())))
                {
                    SmallVector<mlir::Value> expanded;
                    if (mlir::failed(expandRestArguments(noLocation, adapterGenContext, arguments, arguments.back(), restType, fixedCount,
                                                         calleeType.getInputs(), expanded)))
                    {
                        eraseGeneratedFunction(funcOp);
                        return mlir::Value();
                    }

                    arguments = expanded;
                }
            }

            SmallVector<mlir::Value, 4> operands;
            for (auto [index, paramType] : llvm::enumerate(calleeType.getInputs()))
            {
                // the override's rest parameter, where the slot has none: an array of the arguments left (#1531)
                auto restType = calleeType.isVarArg() && !thunkType.isVarArg() && index + 1 == calleeType.getNumInputs()
                                    ? dyn_cast<mlir_ts::ArrayType>(paramType) : mlir_ts::ArrayType();
                if (restType && index < arguments.size())
                {
                    SmallVector<mlir::Value> elements;
                    for (mlir::Value argument : llvm::ArrayRef<mlir::Value>(arguments).drop_front(index))
                    {
                        if (argument.getType() != restType.getElementType())
                        {
                            auto castResult = cast(noLocation, restType.getElementType(), argument, adapterGenContext);
                            if (castResult.failed_or_no_value())
                            {
                                eraseGeneratedFunction(funcOp);
                                return mlir::Value();
                            }

                            argument = V(castResult);
                        }

                        elements.push_back(argument);
                    }

                    mlirGenRetainCaptured(noLocation, elements);
                    operands.push_back(builder.create<mlir_ts::CreateArrayOp>(noLocation, paramType, elements));
                }
                else if (index < arguments.size())
                {
                    mlir::Value argument = arguments[index];
                    if (argument.getType() != paramType)
                    {
                        auto castResult = cast(noLocation, paramType, argument, adapterGenContext);
                        if (castResult.failed_or_no_value())
                        {
                            eraseGeneratedFunction(funcOp);
                            return mlir::Value();
                        }

                        argument = V(castResult);
                    }

                    operands.push_back(argument);
                }
                else if (isa<mlir_ts::OptionalType>(paramType))
                {
                    operands.push_back(builder.create<mlir_ts::OptionalUndefOp>(noLocation, paramType));
                }
                else if (calleeType.isVarArg() && index + 1 == calleeType.getNumInputs() && isa<mlir_ts::ArrayType>(paramType))
                {
                    operands.push_back(builder.create<mlir_ts::CreateArrayOp>(noLocation, paramType, mlir::ValueRange{}));
                }
                else
                {
                    operands.push_back(builder.create<mlir_ts::UndefOp>(noLocation, paramType));
                }
            }

            auto callee = builder.create<mlir_ts::SymbolRefOp>(noLocation, calleeType,
                                                               mlir::FlatSymbolRefAttr::get(builder.getContext(), calleeName));
            auto callOp = builder.create<mlir_ts::CallIndirectOp>(noLocation, callee, operands);
            if (hasResult)
            {
                mlir::Value returned = callOp.getResult(0);
                if (givesAnother)
                {
                    if (mth.ownsHeapMemory(noLocation, calleeType.getResult(0)))
                    {
                        callOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                    }

                    auto given = cast(noLocation, results.front(), callOp.getResult(0), adapterGenContext);
                    if (given.failed_or_no_value())
                    {
                        eraseGeneratedFunction(funcOp);
                        return mlir::Value();
                    }

                    returned = V(given);
                    mlirGenRetainCaptured(noLocation, mlir::ValueRange{returned});
                }
                // handed on as `return this.m(x)` hands it: the return's count, and the temporary's, released as any call's result
                // (-mm=own counts a borrow it returns only where it finds both, #3093)
                else if (mth.ownsHeapMemory(noLocation, results.front()))
                {
                    callOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                    builder.create<mlir_ts::RetainOp>(noLocation, callOp.getResult(0));
                }

                builder.create<mlir_ts::ReturnValOp>(noLocation, returned, entryOp.getReference());
            }

            builder.create<mlir_ts::ExitOp>(noLocation, hasResult ? entryOp.getReference() : mlir::Value());

            pushFunction(funcOp);
        }

        return builder.create<mlir_ts::SymbolRefOp>(location, thunkType,
                                                    mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));
    }

    std::pair<mlir::LogicalResult, MethodInfo *> MLIRGenImpl::findErasedGenericMethod(mlir::Location location,
                                                                                    ClassInfo::TypePtr classInfo,
                                                                                    mlir::StringRef name,
                                                                                    const GenContext &genContext)
    {
        // made before, and in this module: a discovery pass makes its own in a module it then drops
        for (auto &erased : classInfo->erasedGenericMethods)
        {
            if (erased.name == name && lookupModuleSymbol(erased.funcName))
            {
                return {mlir::success(), &erased};
            }
        }

        auto index = classInfo->getGenericMethodIndex(name);
        if (index < 0)
        {
            // the nearest base class's
            for (auto &base : classInfo->baseClasses)
            {
                auto [result, found] = findErasedGenericMethod(location, base, name, genContext);
                if (mlir::failed(result) || found)
                {
                    return {result, found};
                }
            }

            return {mlir::success(), nullptr};
        }

        auto &genericMethodInfo = classInfo->staticGenericMethods[index];
        if (genericMethodInfo.isStatic)
        {
            return {mlir::success(), nullptr};
        }

        auto [result, funcType, funcName] =
            instantiateErasedGenericFunction(location, genericMethodInfo.funcProto->getName(), genContext);
        if (mlir::failed(result))
        {
            emitError(location) << TSLANG_CODE(20428) << "can't instantiate generic method '" << name << "' of class '" << classInfo->fullName
                                << "' with 'any' for an interface";
            return {mlir::failure(), nullptr};
        }

        for (auto &erased : classInfo->erasedGenericMethods)
        {
            if (erased.name == name)
            {
                erased.funcName = funcName;
                erased.funcType = funcType;
                return {mlir::success(), &erased};
            }
        }

        MethodInfo methodInfo{};
        methodInfo.name = name.str();
        methodInfo.funcName = funcName;
        methodInfo.funcType = funcType;
        methodInfo.virtualIndex = -1;
        methodInfo.accessLevel = genericMethodInfo.accessLevel;
        classInfo->erasedGenericMethods.push_back(methodInfo);
        return {mlir::success(), &classInfo->erasedGenericMethods.back()};
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassVirtualTableDefinitionForInterface(mlir::Location location,
                                                                       ClassInfo::TypePtr newClassPtr,
                                                                       InterfaceInfo::TypePtr newInterfacePtr,
                                                                       const GenContext &genContext)
    {

        MLIRCodeLogic mcl(builder, compileOptions);

        // a @final interface's vtables are all in this module: a class another module has, or can
        // extend, would bring one of its own
        if (newInterfacePtr->isFinal &&
            (newClassPtr->isExport || newClassPtr->isImport || newClassPtr->isDeclaration || newClassPtr->isDynamicImport))
        {
            emitError(location) << TSLANG_CODE(20429) << "class '" << newClassPtr->name << "' cannot implement @" FINAL_DECORATOR " interface '"
                                << newInterfacePtr->name << "': the class is exported or declared";
            return mlir::failure();
        }

        MethodInfo emptyMethod;
        mlir_ts::FieldInfo emptyFieldInfo;
        // TODO: ...
        auto classStorageType = mlir::cast<mlir_ts::ClassStorageType>(newClassPtr->classType.getStorageType());

        llvm::SmallVector<VirtualMethodOrFieldInfo, 1> virtualTable;
        // the fields stored as optional<T> for an interface's `v?: T`: their slots are tagged
        llvm::SmallVector<mlir::Attribute> optionalStorageFields;
        // the interface's function-typed fields (`fn: () => int`) the class implements with a method
        // (`fn(): int`): their slots point at a cell holding the method (see INTERFACE_METHOD_CELL_TAG)
        llvm::SmallVector<std::pair<mlir::Attribute, MethodInfo>, 1> methodsForFields;
        // of those, the ones filled by an optional class field (`fn?: () => int`): their cells carry the
        // offset of the field's flag, so an access reads the instance's presence
        llvm::SmallVector<mlir::Attribute> optionalFieldsForCells;
        // and the ones filled by a class field stored as the interface field's function made a hybrid: their
        // cells carry the field's offset, so a write through the interface (`h.f = g`) stores to the instance
        llvm::SmallVector<mlir::Attribute> writableFieldsForCells;
        // the interface's fields (not function-typed) the class implements with accessors (`get prop()`): their
        // slots name a cell holding the getter and the setter (see INTERFACE_ACCESSOR_CELL_TAG)
        struct AccessorsForField
        {
            mlir::Attribute id;
            MethodInfo get;
            MethodInfo set;
            // the interface's `name?: T`: they give and take an optional<T> (INTERFACE_OPTIONAL_ACCESSOR_CELL_TAG)
            bool isOptional = false;
        };
        llvm::SmallVector<AccessorsForField, 1> accessorsForFields;
        // accessors of fields that hold less than the interface's (#3047). Made once the table is there: one that reads a
        // `next: Node` as an interface needs the table itself
        struct CheckedAccessor
        {
            StringRef fieldName;
            StringRef funcName;
            mlir::Type type;
            bool isSetter;
        };
        llvm::SmallVector<CheckedAccessor, 1> checkedAccessors;
        // adapters of methods that give a class where the interface gives an interface, `clone(): Point` for `clone(): Cloneable`:
        // made once the table is there too, which may be the one the result is given with
        struct MethodAdapter
        {
            std::string methodName;
            std::string adapterName;
            mlir_ts::FunctionType type;
            mlir_ts::FunctionType methodType;
        };
        llvm::SmallVector<MethodAdapter, 1> methodAdapters;
        // the adapters as the table's slots take them, by reference
        std::deque<MethodInfo> adapterMembers;
        // the class's accessor of a name, or its nearest base class's
        std::function<AccessorInfo *(ClassInfo::TypePtr, mlir::StringRef)> findAccessor =
            [&](ClassInfo::TypePtr classInfo, mlir::StringRef name) -> AccessorInfo * {
            // a base class that did not resolve is null
            if (!classInfo)
            {
                return nullptr;
            }

            auto index = classInfo->getAccessorIndex(name);
            if (index >= 0)
            {
                return classInfo->accessors[index].isStatic ? nullptr : &classInfo->accessors[index];
            }

            for (auto &base : classInfo->baseClasses)
            {
                if (auto *found = findAccessor(base, name))
                {
                    return found;
                }
            }

            return nullptr;
        };
        auto result = newInterfacePtr->getVirtualTable(
            virtualTable,
            [&](mlir::Attribute id, mlir::Type fieldType, bool isConditional) -> std::pair<mlir_ts::FieldInfo, mlir::LogicalResult> {
                auto found = false;
                auto foundField = newClassPtr->findField(id, found);
                // (a computed name that is not a constant, `[s0]: boolean` with s0 a Symbol(), has no id)
                auto accessorName = dyn_cast_if_present<mlir::StringAttr>(id);
                // a @weak field read through an interface would skip its check and its count (own spec 93)
                if (found && accessorName && compileOptions.memoryModel == MemoryModelOwn &&
                    newClassPtr->isWeakField(accessorName.getValue()))
                {
                    emitError(location) << TSLANG_CODE(20331) << "'" << newClassPtr->name << "' cannot be seen as '" << newInterfacePtr->name
                                        << "': its field '" << accessorName.getValue() << "' is @" WEAK_DECORATOR;
                    return {emptyFieldInfo, mlir::failure()};
                }

                // what the slot gives and takes, and whether what the class has is one of that
                auto slotType = isConditional && !isa<mlir_ts::OptionalType>(fieldType) && !MLIRTypeHelper::getMissingValueElement(fieldType)
                    ? getOptionalType(fieldType) : fieldType;
                std::function<bool(mlir::Type, mlir::Type)> isMemberOf = [&](mlir::Type given, mlir::Type wanted) {
                    if (isConditional)
                    {
                        given = mth.stripOptionalType(given);
                        wanted = mth.stripOptionalType(wanted);
                    }

                    if (given == wanted || isa<mlir_ts::AnyType, mlir_ts::UnknownType>(wanted) || (mth.isNumericType(mth.stripLiteralType(given)) && isa<mlir_ts::NumberType>(wanted)))
                    {
                        return true;
                    }

                    // (a string is not one of two literals)
                    if (mth.stripLiteralType(wanted) != wanted || mth.isLiteralOfUntaggedUnion(location, given, wanted))
                    {
                        return mth.isLiteralOfUntaggedUnion(location, given, wanted);
                    }

                    if (auto givenClass = dyn_cast<mlir_ts::ClassType>(given))
                    {
                        auto plainWanted = mth.stripOptionalType(wanted);
                        auto wantedUnion = dyn_cast<mlir_ts::UnionType>(plainWanted);
                        // (a class that is not the interface is an error of the accessor made)
                        if (isa<mlir_ts::InterfaceType>(plainWanted)
                            || (wantedUnion && llvm::count_if(wantedUnion.getTypes(), [](mlir::Type member) { return isa<mlir_ts::InterfaceType>(member); }) == 1
                                && llvm::none_of(wantedUnion.getTypes(), [](mlir::Type member) { return isa<mlir_ts::ClassType>(member); })))
                        {
                            return true;
                        }

                        std::function<bool(ClassInfo::TypePtr)> isWanted = [&](ClassInfo::TypePtr classInfo) {
                            return classInfo && (llvm::is_contained(wantedUnion ? wantedUnion.getTypes() : llvm::ArrayRef<mlir::Type>(plainWanted),
                                                                    mlir::Type(classInfo->classType))
                                                 || llvm::any_of(classInfo->baseClasses, isWanted));
                        };
                        return isWanted(getClassInfoByFullName(givenClass.getName().getValue()));
                    }

                    if (mth.isOneOfResults(given, wanted))
                    {
                        return true;
                    }

                    // `next: Node | null` for a `next: INode | null` (mlirGenHeldOf takes the object out of the interface)
                    auto classOrNull = MLIRTypeHelper::memberBesideNull(given);
                    return isa_and_nonnull<mlir_ts::ClassType>(classOrNull) && isa_and_nonnull<mlir_ts::InterfaceType>(MLIRTypeHelper::memberBesideNull(wanted));
                };

                auto *foundAccessor = !found && accessorName && !isa<mlir_ts::FunctionType>(fieldType)
                    ? findAccessor(newClassPtr, accessorName.getValue()) : nullptr;
                if (foundAccessor)
                {
                    auto getType = foundAccessor->get ? foundAccessor->get.funcType.getResult(0) : mlir::Type();
                    auto setType = foundAccessor->set ? foundAccessor->set.funcType.getInput(1) : mlir::Type();
                    // what the getter gives is one of what the interface reads, as another type (`get size() { return
                    // this.xs.length; }` for a `size: number`, `get b() { return this.dog; }` for a `b: Animal | null`), and
                    // what the interface is given one of what the setter takes: accessors made for the slot convert it (#3043)
                    auto isConverted = ((getType && getType != slotType) || (setType && setType != slotType))
                                       && (!getType || isMemberOf(getType, slotType))
                                       && (!setType || isMemberOf(slotType, setType)
                                           || (mth.isNumericType(setType) && isa<mlir_ts::NumberType>(mth.stripOptionalType(fieldType))));
                    if (!isConverted && ((getType && getType != slotType) || (setType && setType != slotType)))
                    {
                        emitError(location) << TSLANG_CODE(20430) << "accessor type not matching for " << id << ":" << to_print(fieldType)
                                            << " for interface '" << newInterfacePtr->fullName << "' in class '"
                                            << newClassPtr->fullName << "'";
                        return {emptyFieldInfo, mlir::failure()};
                    }

                    if (llvm::none_of(accessorsForFields, [&](auto &accessorsForField) { return accessorsForField.id == id; }))
                    {
                        auto methodInfoOf = [&](FunctionEntry funcEntry) {
                            MethodInfo methodInfo{};
                            if (funcEntry)
                            {
                                methodInfo.name = funcEntry.name;
                                methodInfo.funcName = funcEntry.name;
                                methodInfo.dllName = funcEntry.dllName;
                                methodInfo.funcType = funcEntry.funcType;
                                methodInfo.virtualIndex = -1;
                                methodInfo.accessLevel = mlir_ts::AccessLevel::Public;
                            }

                            return methodInfo;
                        };

                        auto convertingAccessorOf = [&](bool setter) {
                            auto funcName = concat(interfaceVTableNameForClass(newClassPtr, newInterfacePtr),
                                                   accessorName.getValue(), setter ? "set" : "get");
                            MethodInfo methodInfo{};
                            methodInfo.funcType = generateSynthFieldAccessor(location, newClassPtr->classType, accessorName.getValue(),
                                                                             funcName, slotType, setter, genContext);
                            methodInfo.name = funcName.str();
                            methodInfo.funcName = funcName.str();
                            methodInfo.virtualIndex = -1;
                            methodInfo.accessLevel = mlir_ts::AccessLevel::Public;
                            return methodInfo;
                        };

                        auto getter = isConverted && getType ? convertingAccessorOf(false) : methodInfoOf(foundAccessor->get);
                        auto setter = isConverted && setType ? convertingAccessorOf(true) : methodInfoOf(foundAccessor->set);
                        if (isConverted && ((getType && !getter.funcType) || (setType && !setter.funcType)))
                        {
                            return {emptyFieldInfo, mlir::failure()};
                        }

                        accessorsForFields.push_back({id, getter, setter, isConditional});
                    }

                    return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
                }

                if (!found && isa<mlir_ts::FunctionType>(fieldType))
                {
                    auto fieldName = dyn_cast<mlir::StringAttr>(id);
                    auto *foundMethodPtr = fieldName ? newClassPtr->findMethod(fieldName.getValue()) : nullptr;
                    if (foundMethodPtr && !foundMethodPtr->isStatic)
                    {
                        // the method's first input is its `this`, the field's type has none
                        auto match = mth.TestFunctionTypesMatchWithObjectMethods(
                            location, foundMethodPtr->funcType, mlir::cast<mlir_ts::FunctionType>(fieldType), 1, 0);
                        // (a rest parameter is no match for an array, #1531: isArityAdaptableObjectMethod)
                        if (foundMethodPtr->funcType.isVarArg() != mlir::cast<mlir_ts::FunctionType>(fieldType).isVarArg()
                            && match.result == MatchResultType::Match)
                        {
                            match = {MatchResultType::NotMatchArg, foundMethodPtr->funcType.getNumInputs() - 1};
                        }

                        // a method whose parameters take wider types than the property's (`on(a: any)` for `on: (s: string)
                        // => void`, #1527): the cell holds an adapter calling it, as an interface's method's slot does
                        if (match.result != MatchResultType::Match)
                        {
                            auto fieldFuncType = mlir::cast<mlir_ts::FunctionType>(fieldType);
                            auto hasThis = fieldFuncType.getNumInputs() > 0 && MLIRTypeHelper::isThisParamType(fieldFuncType.getInput(0));
                            SmallVector<mlir::Type> inputs;
                            if (!hasThis)
                            {
                                inputs.push_back(getOpaqueType());
                            }

                            inputs.append(fieldFuncType.getInputs().begin(), fieldFuncType.getInputs().end());
                            auto adapterType = getFunctionType(inputs, fieldFuncType.getResults(), fieldFuncType.isVarArg());
                            // the method as an object's would be: its `this` is the interface's, not the class
                            SmallVector<mlir::Type> methodInputs(foundMethodPtr->funcType.getInputs());
                            if (!methodInputs.empty())
                            {
                                methodInputs.front() = adapterType.getInput(0);
                            }

                            auto methodType = getFunctionType(methodInputs, foundMethodPtr->funcType.getResults(),
                                                              foundMethodPtr->funcType.isVarArg());
                            if (mth.isArityAdaptableObjectMethod(location, methodType, adapterType))
                            {
                                auto adapterName = concat(newClassPtr->fullName, newInterfacePtr->fullName, fieldName.getValue()).str()
                                                   + "..field_adapt";
                                // made in this module (a discovery pass's module is thrown away)
                                if (lookupModuleSymbol<mlir_ts::FuncOp>(adapterName)
                                    || mlir::succeeded(generateSynthMethodToCallField(location, newClassPtr->classType,
                                                                                      fieldName.getValue(), adapterName,
                                                                                      adapterType, genContext,
                                                                                      methodType.isVarArg() ? ~0u
                                                                                          : methodInputs.size() - 1,
                                                                                      methodType)))
                                {
                                    if (!newClassPtr->findMethod(adapterName))
                                    {
                                        newClassPtr->methods.push_back({adapterName, adapterType, adapterName, false, false, false,
                                                                        -1, -1, mlir_ts::AccessLevel::Public});
                                    }

                                    foundMethodPtr = newClassPtr->findMethod(adapterName);
                                    match.result = MatchResultType::Match;
                                }
                            }
                        }

                        if (match.result != MatchResultType::Match)
                        {
                            emitError(location) << TSLANG_CODE(20431) << "method signature not matching '" << fieldName.getValue() << ":"
                                                << to_print(fieldType) << "' for interface '" << newInterfacePtr->fullName
                                                << "' in class '" << newClassPtr->fullName << "'."
                                                << " Found method: " << fieldName.getValue() << ":"
                                                << to_print(foundMethodPtr->funcType);
                            return {emptyFieldInfo, mlir::failure()};
                        }

                        // a field reached twice through a diamond `extends` has two slots and one cell
                        if (llvm::none_of(methodsForFields, [&](auto &methodForField) { return methodForField.first == id; }))
                        {
                            methodsForFields.push_back({id, *foundMethodPtr});
                        }

                        return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
                    }
                }

                // a class field holding a function (`fn: () => int = ...`) stores a hybrid function -
                // {function, `this` or null} - or, unannotated (`fn = () => 7`), a plain one: neither can be handed out
                // as a function taking the object as its `this`. A thunk calling `this.fn(...)` fills the
                // slot as a method does; it reads the field at each call, so a field assigned later is seen.
                // An optional field (`fn?: () => int`) fills only an optional one (`fn?: () => int`), and its cell
                // carries the offset of the field's flag: the cell is shared, the flag is the instance's.
                // A getter that gives a function (`get make() { return () => this.t; }`) is called by the thunk so too (#3126)
                mlir::Type heldFunction = found ? foundField.type : mlir::Type();
                if (auto *functionGetter = !found && accessorName && isa<mlir_ts::FunctionType>(fieldType)
                        ? findAccessor(newClassPtr, accessorName.getValue()) : nullptr; functionGetter && functionGetter->get)
                {
                    heldFunction = functionGetter->get.funcType.getResult(0);
                }

                auto optionalField = heldFunction && isa<mlir_ts::OptionalType>(heldFunction);
                if (heldFunction && isa<mlir_ts::FunctionType>(fieldType) && fieldType != heldFunction
                    && (!optionalField || isConditional) && mth.isAnyFunctionType(heldFunction))
                {
                    auto fieldName = dyn_cast<mlir::StringAttr>(id);
                    auto match = mth.TestFunctionTypesMatchWithObjectMethods(location, heldFunction, fieldType);
                    // (one whose results are among the interface's, or that takes fewer parameters: the thunk's call converts,
                    // `run = () => 2` for `run: () => number`, #2705)
                    auto argumentCount = ~0u;
                    if (match.result != MatchResultType::Match)
                    {
                        auto withThis = [&](mlir::Type type) {
                            auto funcType = mth.GetFunctionType(type);
                            auto inputs = funcType.getInputs();
                            auto hasThis = !inputs.empty()
                                           && (isa<mlir_ts::BoundFunctionType>(type) || MLIRTypeHelper::isThisParamType(inputs.front()));
                            SmallVector<mlir::Type> withOpaque{getOpaqueType()};
                            withOpaque.append(inputs.begin() + (hasThis ? 1 : 0), inputs.end());
                            return getFunctionType(withOpaque, funcType.getResults(), funcType.isVarArg());
                        };
                        auto heldType = withThis(heldFunction);
                        if (!heldType.isVarArg() && mth.isArityAdaptableObjectMethod(location, heldType, withThis(fieldType)))
                        {
                            argumentCount = heldType.getNumInputs() - 1;
                            match.result = MatchResultType::Match;
                        }
                    }

                    if (!fieldName || match.result != MatchResultType::Match)
                    {
                        emitError(location) << TSLANG_CODE(20432) << "field type not matching for " << id << ":" << to_print(fieldType)
                                            << " for interface '" << newInterfacePtr->fullName << "' in class '"
                                            << newClassPtr->fullName << "'. Found field: " << id << ":"
                                            << to_print(heldFunction);
                        return {emptyFieldInfo, mlir::failure()};
                    }

                    // a field reached twice through a diamond `extends` has two slots and one cell
                    if (llvm::none_of(methodsForFields, [&](auto &methodForField) { return methodForField.first == id; }))
                    {
                        auto funcType = mlir::cast<mlir_ts::FunctionType>(fieldType);
                        auto thunkName = concat(interfaceVTableNameForClass(newClassPtr, newInterfacePtr),
                                                fieldName.getValue(), "thunk");
                        if (mlir::failed(generateSynthMethodToCallField(location, newClassPtr->classType, fieldName.getValue(),
                                                                         thunkName, funcType, genContext, argumentCount)))
                        {
                            return {emptyFieldInfo, mlir::failure()};
                        }

                        MethodInfo thunkInfo{};
                        thunkInfo.name = thunkName.str();
                        thunkInfo.funcType = funcType;
                        thunkInfo.funcName = thunkName.str();
                        thunkInfo.virtualIndex = -1;
                        thunkInfo.accessLevel = mlir_ts::AccessLevel::Public;
                        methodsForFields.push_back({id, thunkInfo});
                        if (optionalField)
                        {
                            optionalFieldsForCells.push_back(id);
                        }

                        if (found && mth.isInterfaceFieldFunctionPlace(mth.stripOptionalType(heldFunction), funcType))
                        {
                            writableFieldsForCells.push_back(id);
                        }
                    }

                    return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
                }

                // a base's field this class declared again with the interface's type (`v: number` over
                // `v: number | string`): stored as the base has it, so the slot names a getter and a
                // setter that read and write it as that type
                if (found && fieldType != foundField.type && !isConditional && accessorName &&
                    classFieldReadType(newClassPtr, accessorName.getValue()) == fieldType)
                {
                    // `owner: Dog` over `owner: Animal`: a reference either way, read in place
                    if (isa<mlir_ts::ClassType>(fieldType) && isa<mlir_ts::ClassType>(foundField.type))
                    {
                        return {foundField, mlir::success()};
                    }

                    if (llvm::none_of(accessorsForFields, [&](auto &accessorsForField) { return accessorsForField.id == id; }))
                    {
                        auto accessorOf = [&](bool setter) {
                            auto funcName = concat(interfaceVTableNameForClass(newClassPtr, newInterfacePtr),
                                                   accessorName.getValue(), setter ? "set" : "get");
                            MethodInfo methodInfo{};
                            methodInfo.funcType = generateSynthFieldAccessor(location, newClassPtr->classType,
                                                                             accessorName.getValue(), funcName,
                                                                             fieldType, setter, genContext);
                            methodInfo.name = funcName.str();
                            methodInfo.funcName = funcName.str();
                            methodInfo.virtualIndex = -1;
                            methodInfo.accessLevel = mlir_ts::AccessLevel::Public;
                            return methodInfo;
                        };

                        auto getter = accessorOf(false);
                        auto setter = accessorOf(true);
                        if (!getter.funcType || !setter.funcType)
                        {
                            return {emptyFieldInfo, mlir::failure()};
                        }

                        accessorsForFields.push_back({id, getter, setter});
                    }

                    return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
                }

                // a field that holds less than the interface's, `n = 1` for `n: number`, `v = "s"` for `v: string | null`: read as
                // what the interface has, and what is written is checked (#3047)
                auto isStoredAsSlot = found && (fieldType == foundField.type || slotType == foundField.type
                                                || mth.isLiteralOfUntaggedUnion(location, foundField.type, fieldType));
                if (found && accessorName && !isStoredAsSlot && !isa<mlir_ts::FunctionType>(fieldType)
                    && !MLIRTypeHelper::getPlainValueForOptionalMember(fieldType, foundField.type) && isMemberOf(foundField.type, slotType))
                {
                    if (llvm::none_of(accessorsForFields, [&](auto &accessorsForField) { return accessorsForField.id == id; }))
                    {
                        auto accessorOf = [&](bool setter) {
                            auto funcName = concat(interfaceVTableNameForClass(newClassPtr, newInterfacePtr),
                                                   accessorName.getValue(), setter ? "set" : "get");
                            MethodInfo methodInfo{};
                            methodInfo.funcType = setter ? getFunctionType({getOpaqueType(), slotType}, {}, false)
                                                         : getFunctionType({getOpaqueType()}, {slotType}, false);
                            checkedAccessors.push_back({accessorName.getValue(), funcName, slotType, setter});
                            methodInfo.name = funcName.str();
                            methodInfo.funcName = funcName.str();
                            methodInfo.virtualIndex = -1;
                            methodInfo.accessLevel = mlir_ts::AccessLevel::Public;
                            return methodInfo;
                        };

                        auto getter = accessorOf(false);
                        auto setter = accessorOf(true);
                        accessorsForFields.push_back({id, getter, setter, isConditional});
                    }

                    return {mlir_ts::FieldInfo{id, fieldType, false, mlir_ts::AccessLevel::Public}, mlir::success()};
                }

                // a class's `v?: T` is stored as optional<T>; the interface's `v?: T` reads it by its flag
                // (a tagged slot, see isStoredAsOptional below)
                auto optionalStorage = found && isConditional && isa<mlir_ts::OptionalType>(foundField.type)
                    && mlir::cast<mlir_ts::OptionalType>(foundField.type).getElementType() == fieldType;
                // a class field narrowing the interface's (`type: "bar"` for `type: "foo" | "bar"`) is read as the
                // wider one: both are stored as their base type
                auto narrowedLiteral = found && mth.isLiteralOfUntaggedUnion(location, foundField.type, fieldType);
                if (!found || (fieldType != foundField.type && !optionalStorage && !narrowedLiteral))
                {
                    if (!found && !isConditional || found)
                    {
                        if (auto valueType = found ? MLIRTypeHelper::getPlainValueForOptionalMember(fieldType, foundField.type) : mlir_ts::ValueType())
                        {
                            MLIRTypeHelper::emitPlainValueForOptionalMemberError(location, id, valueType, newInterfacePtr->fullName);
                            return {emptyFieldInfo, mlir::failure()};
                        }

                        emitError(location) << TSLANG_CODE(20433)
                            << "field type not matching for " << id << " for interface '" << newInterfacePtr->fullName
                            << "' in class '" << newClassPtr->fullName << "'";

                        return {emptyFieldInfo, mlir::failure()};
                    }

                    return {emptyFieldInfo, mlir::success()};
                }

                if (optionalStorage)
                {
                    optionalStorageFields.push_back(id);
                }

                return {foundField, mlir::success()};
            },
            [&](std::string name, mlir_ts::FunctionType funcType, bool isConditional, int interfacePosIndex) -> std::pair<MethodInfo &, mlir::LogicalResult> {
                auto foundMethodPtr = newClassPtr->findMethod(name);
                // a generic method fills the interface's slot for it erased to `any`
                if (!foundMethodPtr)
                {
                    auto [result, erasedMethodPtr] = findErasedGenericMethod(location, newClassPtr, name, genContext);
                    if (mlir::failed(result))
                    {
                        return {emptyMethod, mlir::failure()};
                    }

                    foundMethodPtr = erasedMethodPtr;
                }

                if (!foundMethodPtr)
                {
                    // TODO: generate method wrapper for calling new/ctor method
                    if (name == NEW_CTOR_METHOD_NAME)
                    {
                        // TODO: generate method                        
                        foundMethodPtr = generateSynthMethodToCallNewCtor(
                            location, newClassPtr, newInterfacePtr, funcType, interfacePosIndex, genContext);
                    }

                    if (!foundMethodPtr)
                    {
                        if (!isConditional)
                        {
                            emitError(location) << TSLANG_CODE(20434)
                                << "can't find method '" << name << "' for interface '" << newInterfacePtr->fullName
                                << "' in class '" << newClassPtr->fullName << "'";

                            return {emptyMethod, mlir::failure()};
                        }

                        return {emptyMethod, mlir::success()};
                    }
                }

                auto foundMethodFunctionType = foundMethodPtr->funcType;

                auto result = mth.TestFunctionTypesMatch(funcType, foundMethodFunctionType, 1);
                // (a rest parameter is no match for an array: `on(...r: any[])` given `on(a: any[])`'s argument has it as its
                // first element, #1531, and `on(a: any[])` takes the first element of `on(...r: any[])`'s, #1532)
                if (foundMethodFunctionType.isVarArg() != funcType.isVarArg() && result.result == MatchResultType::Match
                    && name != NEW_CTOR_METHOD_NAME && !foundMethodPtr->isStatic)
                {
                    result = {MatchResultType::NotMatchArg, foundMethodFunctionType.getNumInputs() - 1};
                }

                // a method the interface calls otherwise than it is declared - with a result the interface drops
                // (`foo(): void` of `foo() { return "x"; }`), or without the optional parameters the method has
                // further (`method(a = 0)` for `method()`): the slot holds an adapter calling it as the class does
                // (only a result the interface drops, or one both have: a method returning nothing can't give the
                // interface's `boolean` - a type predicate's `this is ...` of `method1() { }` crashed the compiler)
                auto interfaceResult = mth.getReturnTypeFromFuncRef(funcType);
                auto methodResult = mth.getReturnTypeFromFuncRef(foundMethodFunctionType);
                auto isOneOfResults = [&](mlir::Type given, mlir::Type wanted) {
                    given = mth.stripLiteralType(given);
                    wanted = mth.stripOptionalType(wanted);
                    auto unionType = dyn_cast<mlir_ts::UnionType>(wanted);
                    return llvm::any_of(unionType ? unionType.getTypes() : llvm::ArrayRef<mlir::Type>(wanted), [&](mlir::Type member) {
                        member = mth.stripLiteralType(member);
                        if (mth.isAnyFunctionType(member) && mth.isAnyFunctionType(given))
                        {
                            // (the result of one with none written is no result, of the other `void`)
                            auto wantedFunction = mlir::cast<mlir_ts::FunctionType>(mth.GetFunctionType(member));
                            auto givenFunction = mlir::cast<mlir_ts::FunctionType>(mth.GetFunctionType(given));
                            auto wantedResult = mth.getReturnTypeFromFuncRef(wantedFunction);
                            auto givenResult = mth.getReturnTypeFromFuncRef(givenFunction);
                            // (nor is what a closure carries a parameter)
                            auto parameters = [](mlir_ts::FunctionType type) {
                                auto inputs = type.getInputs();
                                return !inputs.empty() && isa<mlir_ts::OpaqueType>(inputs.front()) ? inputs.drop_front() : inputs;
                            };
                            return parameters(wantedFunction) == parameters(givenFunction)
                                   && (wantedResult == givenResult || !wantedResult || isa<mlir_ts::VoidType>(wantedResult));
                        }

                        return member == given || (isa<mlir_ts::NumberType>(member) && isa<mlir::IntegerType>(given));
                    });
                };
                // (`scale(k): Square` in a class derived from the one that implements `Scalable<Shape>`, #3063)
                // (the class this table is of may not have it among those it implements yet)
                std::function<bool(const ClassInfo::TypePtr &, mlir::Type)> isGivenAsInterface =
                    [&](const ClassInfo::TypePtr &givenInfo, mlir::Type wanted) {
                        return (wanted == newInterfacePtr->interfaceType
                                && (givenInfo == newClassPtr || givenInfo->hasBase(newClassPtr->classType)))
                            || llvm::any_of(givenInfo->implements, [&](auto &implement) { return implement.interface->interfaceType == wanted; })
                            || llvm::any_of(givenInfo->baseClasses, [&](auto &base) { return isGivenAsInterface(base, wanted); });
                    };
                auto isSubclassOf = [&](mlir::Type given, mlir::Type wanted) {
                    auto givenClass = dyn_cast<mlir_ts::ClassType>(given);
                    auto givenInfo = givenClass ? getClassInfoByFullName(givenClass.getName().getValue()) : ClassInfo::TypePtr();
                    wanted = mth.stripOptionalType(wanted);
                    auto unionType = dyn_cast<mlir_ts::UnionType>(wanted);
                    return givenInfo && llvm::any_of(unionType ? unionType.getTypes() : llvm::ArrayRef<mlir::Type>(wanted), [&](mlir::Type member) {
                        if (auto wantedClass = dyn_cast<mlir_ts::ClassType>(member))
                        {
                            return givenClass == wantedClass || givenInfo->hasBase(wantedClass);
                        }

                        return isGivenAsInterface(givenInfo, member);
                    });
                };
                // (`get() { return { x: 1.5 }; }` for `get(): Point`, `object`, `unknown` or `any`, #3091)
                auto isObjectGivenAs = [&](mlir::Type given, mlir::Type wanted) {
                    given = mth.stripLiteralType(given);
                    if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(wanted))
                    {
                        return true;
                    }

                    auto fieldsOf = [&](mlir::Type type) {
                        auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
                        return objectType ? objectType.getStorageType() : type;
                    };
                    auto isObject = isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType>(given);
                    if (isa<mlir_ts::UnionType, mlir_ts::OptionalType>(given))
                    {
                        return false;
                    }

                    wanted = mth.stripOptionalType(wanted);
                    auto unionType = dyn_cast<mlir_ts::UnionType>(wanted);
                    return llvm::any_of(unionType ? unionType.getTypes() : llvm::ArrayRef<mlir::Type>(wanted), [&](mlir::Type member) {
                        if (isUntypedObject(member))
                        {
                            return isObject || isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ArrayType, mlir_ts::ConstArrayType>(given);
                        }

                        llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;
                        // (a class too, for an interface it meets and does not name)
                        return (isObject || (isa<mlir_ts::ClassType>(given) && isa<mlir_ts::InterfaceType>(member)))
                            && (isa<mlir_ts::InterfaceType>(member) || isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(fieldsOf(member)))
                            && isTrue(mth.extendsType(location, fieldsOf(given), isa<mlir_ts::InterfaceType>(member) ? member : fieldsOf(member),
                                                      typeParamsWithArgs));
                    });
                };
                auto resultsAdapt = !interfaceResult || isa<mlir_ts::VoidType>(interfaceResult)
                    || (methodResult && isObjectGivenAs(methodResult, interfaceResult))
                    || (methodResult && mth.stripLiteralType(methodResult) == mth.stripLiteralType(interfaceResult))
                    // `setup() { }` or `setup() { return () => ...; }` for `setup(): void | (() => void)`: undefined, or the
                    // function as one of the two, and `get() { return "x"; }` for `get(): string | undefined` (#2346)
                    || (mth.takesUndefined(interfaceResult)
                        && (!methodResult || isa<mlir_ts::VoidType>(methodResult) || isOneOfResults(methodResult, interfaceResult)))
                    // (`*[Symbol.iterator](): Generator<T>` for `[Symbol.iterator](): Iterator<T>`, #3024)
                    || (methodResult && isIteratorGivenAs(methodResult, interfaceResult))
                    || (methodResult && isSubclassOf(methodResult, interfaceResult))
                    // (`run() { return "s"; }` for `run(): number | string`, #2705)
                    || (methodResult && mth.isOneOfResults(methodResult, interfaceResult));
                // two rest parameters that begin at different places (`on(a: any, ...r: any[])` for `on(...r: any[])`): an array
                // of other elements, which the adapter makes (restArrayOnto, #1536) - of arrays, not of tuples
                auto restsDiffer = foundMethodFunctionType.isVarArg() && funcType.isVarArg()
                                   && foundMethodFunctionType.getNumInputs() != funcType.getNumInputs()
                                   && !(isa<mlir_ts::ArrayType>(foundMethodFunctionType.getInputs().back())
                                        && isa<mlir_ts::ArrayType>(funcType.getInputs().back()));
                if (result.result != MatchResultType::Match && resultsAdapt && !restsDiffer && !foundMethodPtr->isStatic
                    && name != NEW_CTOR_METHOD_NAME && funcType.getNumInputs() > 0)
                {
                    auto adapterName = concat(newClassPtr->fullName, newInterfacePtr->fullName, name, interfacePosIndex)
                                           .str() + "..adapt";
                    auto adapterType = getFunctionType(funcType.getInputs(), funcType.getResults(), funcType.isVarArg());
                    // made in this module (a discovery pass's module is thrown away)
                    auto givesInterface = [&]() {
                        auto wanted = interfaceResult ? mth.stripOptionalType(interfaceResult) : mlir::Type();
                        auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(wanted);
                        return isa_and_nonnull<mlir_ts::ClassType, mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType>(methodResult)
                            && llvm::any_of(unionType ? unionType.getTypes() : llvm::ArrayRef<mlir::Type>(wanted),
                                            llvm::IsaPred<mlir_ts::InterfaceType>);
                    };
                    auto made = !!lookupModuleSymbol<mlir_ts::FuncOp>(adapterName);
                    if (!made && givesInterface())
                    {
                        methodAdapters.push_back({name, adapterName, adapterType, foundMethodFunctionType});
                        made = true;
                    }

                    if (made
                        || mlir::succeeded(generateSynthMethodToCallField(location, newClassPtr->classType, name,
                                                                          adapterName, adapterType, genContext, ~0u,
                                                                          foundMethodFunctionType)))
                    {
                        // (the table's slot has the member's name, which a call through the interface asks for: -mm=own
                        // resolves the call by it, #3093)
                        auto asMember = [&](const MethodInfo &adapter) -> std::pair<MethodInfo &, mlir::LogicalResult> {
                            adapterMembers.push_back(adapter);
                            adapterMembers.back().name = name;
                            return {adapterMembers.back(), mlir::success()};
                        };
                        if (auto existing = newClassPtr->findMethod(adapterName))
                        {
                            return asMember(*existing);
                        }

                        newClassPtr->methods.push_back({adapterName, adapterType, adapterName, false, false, false, -1,
                                                        interfacePosIndex, mlir_ts::AccessLevel::Public});
                        return asMember(newClassPtr->methods.back());
                    }
                }

                if (result.result != MatchResultType::Match)
                {
                    emitError(location) << TSLANG_CODE(20431) << "method signature not matching '" << name << ":" << to_print(funcType)
                                        << "' for interface '" << newInterfacePtr->fullName << "' in class '"
                                        << newClassPtr->fullName << "'."
                                        << " Found method: " << name << ":" << to_print(foundMethodFunctionType);
                    return {emptyMethod, mlir::failure()};
                }

                return {*foundMethodPtr, mlir::success()};
            });

        if (mlir::failed(result))
        {
            return result;
        }

        // the header (INTERFACE_VTABLE_HEADER_SLOTS), ahead of the interface's members: the class's
        // type tag, through which an interface value over an object of it is released and retained,
        // and its own `.instanceOf`, so an interface value can be asked what class it holds. A class
        // with no `.instanceOf` (no vtable of its own) is an instance of nothing it can answer for.
        if (auto *instanceOf = newClassPtr->findMethod(INSTANCEOF_NAME))
        {
            virtualTable.insert(virtualTable.begin(), VirtualMethodOrFieldInfo(*instanceOf));
        }
        else
        {
            auto noInstanceOf = mlirGenNoInstanceOfFunction(location);
            virtualTable.insert(virtualTable.begin(), VirtualMethodOrFieldInfo(noInstanceOf));
        }

        virtualTable.insert(virtualTable.begin(), interfaceVTableTypeSlot());

        // a method implementing this interface can itself be owned by a dynamically imported
        // class (not just a base of it) - such a slot can't be a link-time constant SymbolRefOp
        // and must be resolved at runtime instead (see the dynamic-import handling in the method
        // branch below, mirroring mlirGenClassVirtualTableDefinition's existing treatment of its
        // own (non-interface) vtable slots).
        std::function<ClassInfo::TypePtr(ClassInfo::TypePtr, mlir::StringRef)> findMethodOwner =
            [&](ClassInfo::TypePtr cls, mlir::StringRef funcName) -> ClassInfo::TypePtr {
            if (llvm::any_of(cls->methods, [&](auto &m) { return m.funcName == funcName; }))
            {
                return cls;
            }

            for (auto &base : cls->baseClasses)
            {
                if (auto owner = findMethodOwner(base, funcName))
                {
                    return owner;
                }
            }

            return ClassInfo::TypePtr();
        };

        auto needsRuntimeSymbolResolution = llvm::any_of(virtualTable, [&](auto &methodOrField) {
            if (methodOrField.isMissing || methodOrField.isField)
            {
                return false;
            }

            auto owner = findMethodOwner(newClassPtr, methodOrField.methodInfo.funcName);
            return owner && owner->isDynamicImport;
        });

        // the symbol of a method implementing an interface slot - resolved at runtime when the method is owned
        // by a dynamically imported class (`location` is then UnknownLoc, see needsRuntimeSymbolResolution)
        auto methodSymbolValue = [&](mlir::Location location, MethodInfo &methodInfo, const GenContext &genContext) -> mlir::Value {
            auto owner = findMethodOwner(newClassPtr, methodInfo.funcName);
            if (owner && owner->isDynamicImport)
            {
                // `location` is already UnknownLoc here (see
                // needsRuntimeSymbolResolution above, computed from this same
                // owner->isDynamicImport condition) - the resulting
                // SearchForAddressOfSymbolOp forces this whole global's
                // initializer into a synthesized __cctor function via
                // GlobalOpLowering, and a "live" (main-scoped) location on any op
                // living there would attach the wrong DISubprogram to it.
                auto symbolNameValue = V(mlirGenStringValue(location,
                    methodInfo.dllName.empty() ? methodInfo.funcName : methodInfo.dllName, true));
                auto referenceToSymbolOpaque = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(
                    location, getOpaqueType(), symbolNameValue);
                auto castResult = cast(location, methodInfo.funcType, referenceToSymbolOpaque, genContext);
                if (castResult.failed_or_no_value())
                {
                    return mlir::Value();
                }

                return V(castResult);
            }

            return builder.create<mlir_ts::SymbolRefOp>(
                location, methodInfo.funcType,
                mlir::FlatSymbolRefAttr::get(builder.getContext(), methodInfo.funcName));
        };

        // register global
        auto fullClassInterfaceVTableFieldName = interfaceVTableNameForClass(newClassPtr, newInterfacePtr);

        // one cell per method filling a function-typed field: the field's slot holds its address
        // (tagged), since the object itself has no field holding the method. The variable keeps the
        // name it is registered with, so the name is allocated like the vtable's own.
        auto methodCellName = [&](mlir::Attribute id) {
            return concat(fullClassInterfaceVTableFieldName, mlir::cast<mlir::StringAttr>(id).getValue(), "method");
        };

        for (auto &[id, methodInfo] : methodsForFields)
        {
            auto owner = findMethodOwner(newClassPtr, methodInfo.funcName);
            auto cellType = registerVariable(
                location, methodCellName(id), true, VariableType::Var,
                [&](mlir::Location location, const GenContext &genContext) {
                    if (owner && owner->isDynamicImport)
                    {
                        location = mlir::UnknownLoc::get(builder.getContext());
                    }

                    auto methodValue = methodSymbolValue(location, methodInfo, genContext);
                    if (!methodValue)
                    {
                        return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                    }

                    // the cell is {method, flag offset, field offset}, the method first so the slot is a ref to it.
                    // The flag offset is of the flag of an optional class field (`fn?: () => int`), from `this`; -1
                    // is always present (a method, or a field that is not optional). The field offset is of the
                    // class field a write through the interface stores to; -1 is not written.
                    auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());
                    auto negative1 = [&]() -> mlir::Value {
                        return builder.create<mlir_ts::ConstantOp>(location, ptrIntType, builder.getIntegerAttr(ptrIntType, -1));
                    };

                    // &(null)->field
                    auto fieldRefOf = [&]() -> mlir::Value {
                        MLIRCodeLogic mcl(builder, compileOptions);
                        auto nullObj = builder.create<mlir_ts::NullOp>(location, getNullType());
                        auto classNull = cast(location, newClassPtr->classType, nullObj, genContext, true);
                        auto fieldValue = mlirGenPropertyAccessExpression(location, classNull, id, genContext);
                        auto fieldRef = fieldValue ? mcl.GetReferenceFromValue(location, slotOfFieldRead(V(fieldValue))) : mlir::Value();
                        if (!fieldRef)
                        {
                            emitError(location) << TSLANG_CODE(20435) << "can't find reference for field: " << id
                                                << " in interface: " << newInterfacePtr->fullName
                                                << " for class: " << newClassPtr->fullName;
                        }

                        return fieldRef;
                    };

                    mlir::Value flagOffsetValue;
                    if (llvm::is_contained(optionalFieldsForCells, id))
                    {
                        // stored as optional<T> - {T, flag}, the flag right after T
                        auto fieldRef = fieldRefOf();
                        if (!fieldRef)
                        {
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                        }

                        auto optionalType = mlir::cast<mlir_ts::OptionalType>(
                            mlir::cast<mlir_ts::RefType>(fieldRef.getType()).getElementType());
                        auto fieldOffset = builder.create<mlir_ts::CastOp>(location, ptrIntType, fieldRef);
                        auto valueSize = builder.create<mlir_ts::SizeOfOp>(location, mth.getIndexType(),
                                                                           optionalType.getElementType());
                        auto valueSizeInt = builder.create<mlir_ts::CastOp>(location, ptrIntType, valueSize);
                        flagOffsetValue = builder.create<mlir_ts::ArithmeticBinaryOp>(
                            location, ptrIntType, builder.getI32IntegerAttr((int)SyntaxKind::PlusToken), fieldOffset,
                            valueSizeInt);
                    }
                    else
                    {
                        flagOffsetValue = negative1();
                    }

                    mlir::Value fieldOffsetValue;
                    if (llvm::is_contained(writableFieldsForCells, id))
                    {
                        auto fieldRef = fieldRefOf();
                        if (!fieldRef)
                        {
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                        }

                        fieldOffsetValue = builder.create<mlir_ts::CastOp>(location, ptrIntType, fieldRef);
                    }
                    else
                    {
                        fieldOffsetValue = negative1();
                    }

                    mlir::SmallVector<mlir_ts::FieldInfo> cellFields{
                        {MLIRHelper::TupleFieldName("method", builder.getContext()), methodInfo.funcType, false,
                         mlir_ts::AccessLevel::Public},
                        {MLIRHelper::TupleFieldName("flagOffset", builder.getContext()), ptrIntType, false,
                         mlir_ts::AccessLevel::Public},
                        {MLIRHelper::TupleFieldName("fieldOffset", builder.getContext()), ptrIntType, false,
                         mlir_ts::AccessLevel::Public}};
                    auto cellTupleType = getTupleType(cellFields);
                    mlir::Value cellValue = builder.create<mlir_ts::UndefOp>(location, cellTupleType);
                    cellValue = builder.create<mlir_ts::InsertPropertyOp>(location, cellTupleType, methodValue, cellValue,
                                                                          MLIRHelper::getStructIndex(builder, 0));
                    cellValue = builder.create<mlir_ts::InsertPropertyOp>(location, cellTupleType, flagOffsetValue,
                                                                          cellValue, MLIRHelper::getStructIndex(builder, 1));
                    cellValue = builder.create<mlir_ts::InsertPropertyOp>(location, cellTupleType, fieldOffsetValue,
                                                                          cellValue, MLIRHelper::getStructIndex(builder, 2));
                    return TypeValueInitType{cellTupleType, cellValue, TypeProvided::Yes};
                },
                genContext);
            if (!cellType)
            {
                return mlir::failure();
            }
        }

        // one cell per field filled by accessors: {getter, setter}, either null when the class has none
        auto accessorCellName = [&](mlir::Attribute id) {
            return concat(fullClassInterfaceVTableFieldName, mlir::cast<mlir::StringAttr>(id).getValue(), "accessor");
        };

        for (auto &accessorsForField : accessorsForFields)
        {
            auto cellType = registerVariable(
                location, accessorCellName(accessorsForField.id), true, VariableType::Var,
                [&](mlir::Location location, const GenContext &genContext) {
                    auto isOwnedByDynamicImport = [&](MethodInfo &methodInfo) {
                        auto owner = methodInfo.funcType ? findMethodOwner(newClassPtr, methodInfo.funcName) : ClassInfo::TypePtr();
                        return owner && owner->isDynamicImport;
                    };
                    if (isOwnedByDynamicImport(accessorsForField.get) || isOwnedByDynamicImport(accessorsForField.set))
                    {
                        location = mlir::UnknownLoc::get(builder.getContext());
                    }

                    auto accessorValue = [&](MethodInfo &methodInfo) -> mlir::Value {
                        if (!methodInfo.funcType)
                        {
                            auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                            return cast(location, getOpaqueType(), nullValue, genContext, true);
                        }

                        auto methodValue = methodSymbolValue(location, methodInfo, genContext);
                        return methodValue ? functionAddressForItself(location, methodValue) : mlir::Value();
                    };

                    auto getterValue = accessorValue(accessorsForField.get);
                    auto setterValue = accessorValue(accessorsForField.set);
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

        auto registeredType = registerVariable(
            location, fullClassInterfaceVTableFieldName, true, VariableType::Var,
            [&](mlir::Location location, const GenContext &genContext) {
                // build vtable from names of methods

                // this global's initializer can be rebuilt lazily from a call site deep inside
                // an unrelated function (a cast expression in main(), via
                // mlirGenCreateInterfaceVTableForClass); `location` still carries that call
                // site's debug scope. Once any slot needs runtime symbol resolution,
                // GlobalOpLowering promotes the WHOLE initializer into a synthesized __cctor
                // function with its own DISubprogram (see the comment there) - so EVERY op
                // built in this callback (not just the one slot that triggered the promotion)
                // ends up living in __cctor, and must not carry a `!dbg` pointing at the
                // calling site's (wrong) subprogram. This is compiler-synthesized glue, not
                // user source worth stepping through, so drop location info entirely rather
                // than try to keep it consistent per-op.
                if (needsRuntimeSymbolResolution)
                {
                    location = mlir::UnknownLoc::get(builder.getContext());
                }

                MLIRCodeLogic mcl(builder, compileOptions);

                auto virtTuple = getVirtualTableType(virtualTable);

                mlir::Value vtableValue = builder.create<mlir_ts::UndefOp>(location, virtTuple);
                auto fieldIndex = 0;
                for (auto methodOrField : virtualTable)
                {
                    if (isInterfaceVTableTypeSlot(methodOrField))
                    {
                        auto typeTag = mlirGenInterfaceVTableTypeTag(location, newClassPtr->classType, newInterfacePtr);
                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, typeTag, vtableValue, MLIRHelper::getStructIndex(builder, fieldIndex));
                    }
                    else if (methodOrField.isMissing)
                    {
                        // a genuinely-absent optional (`?`) interface field/method the class
                        // doesn't implement - mirrors the object-literal handling in
                        // mlirGenObjectVirtualTableDefinitionForInterface
                        // (MLIRGenInterfaces.cpp): querying the class for a field/method it
                        // doesn't have (via mlirGenPropertyAccessExpression, below) crashes
                        // internally instead of failing gracefully, so this case must be
                        // detected and handled up front rather than falling into the "present"
                        // branches - use the same -1 sentinel placeholder, cast to the slot's
                        // ref/func-pointer type.
                        // target-width: a -1 pointer sentinel, cast straight to a ref/func-pointer slot
                        // below. The lowering that tests it (InterfaceSymbolRefOpLowering in
                        // LowerToLLVM.cpp) builds its -1 at compileOptions.sizeBits(), so this must match.
                        auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());
                        auto negative1 = builder.create<mlir_ts::ConstantOp>(location, ptrIntType,
                                                                             builder.getIntegerAttr(ptrIntType, -1));
                        auto slotType = methodOrField.isField ? methodOrField.fieldInfo.type : methodOrField.methodInfo.funcType;
                        auto castedPtr = cast(location, mlir_ts::RefType::get(slotType), negative1, genContext);
                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, castedPtr, vtableValue,
                            MLIRHelper::getStructIndex(builder, fieldIndex));
                    }
                    else if (methodOrField.isField && llvm::any_of(methodsForFields, [&](auto &methodForField) {
                                 return methodForField.first == methodOrField.fieldInfo.id;
                             }))
                    {
                        // a method filling a function-typed field: the slot is the address of its cell plus
                        // INTERFACE_METHOD_CELL_TAG, so an access reads the cell instead of `this` + offset
                        // (InterfaceSymbolRefOpLowering)
                        auto cellRef = resolveFullNameIdentifier(location, methodCellName(methodOrField.fieldInfo.id), true, genContext);
                        if (!cellRef)
                        {
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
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
                    else if (methodOrField.isField && llvm::any_of(accessorsForFields, [&](auto &accessorsForField) {
                                 return accessorsForField.id == methodOrField.fieldInfo.id;
                             }))
                    {
                        // a field filled by accessors: the slot is the address of their cell plus
                        // INTERFACE_ACCESSOR_CELL_TAG, so a load or a store through it calls them
                        auto isOptionalCell = llvm::any_of(accessorsForFields, [&](auto &accessorsForField) {
                            return accessorsForField.id == methodOrField.fieldInfo.id && accessorsForField.isOptional;
                        });
                        auto cellRef = resolveFullNameIdentifier(location, accessorCellName(methodOrField.fieldInfo.id), true, genContext);
                        if (!cellRef)
                        {
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                        }

                        auto ptrIntType = builder.getIntegerType(compileOptions.sizeBits());
                        auto cellAddress = builder.create<mlir_ts::CastOp>(location, ptrIntType, cellRef);
                        auto tagValue = builder.create<mlir_ts::ConstantOp>(
                            location, ptrIntType,
                            builder.getIntegerAttr(ptrIntType, llvm::APInt(compileOptions.sizeBits(),
                                isOptionalCell ? INTERFACE_OPTIONAL_ACCESSOR_CELL_TAG(compileOptions.sizeBits(), compileOptions.isWasm)
                                               : INTERFACE_ACCESSOR_CELL_TAG(compileOptions.sizeBits(), compileOptions.isWasm))));
                        auto taggedValue = builder.create<mlir_ts::ArithmeticBinaryOp>(
                            location, ptrIntType, builder.getI32IntegerAttr((int)SyntaxKind::PlusToken), cellAddress, tagValue);
                        auto slotValue = builder.create<mlir_ts::CastOp>(
                            location, mlir_ts::RefType::get(methodOrField.fieldInfo.type), taggedValue);

                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, slotValue, vtableValue,
                            MLIRHelper::getStructIndex(builder, fieldIndex));
                    }
                    else if (methodOrField.isField)
                    {
                        auto nullObj = builder.create<mlir_ts::NullOp>(location, getNullType());
                        auto classNull = cast(location, newClassPtr->classType, nullObj, genContext, true);
                        auto fieldValue = mlirGenPropertyAccessExpression(location, classNull,
                                                                          methodOrField.fieldInfo.id, genContext);
                        if (!fieldValue)
                        {
                            emitError(location) << TSLANG_CODE(20436) << "can't find field (or it is inaccessible): " << methodOrField.fieldInfo.id
                                                << " in interface: " << newInterfacePtr->fullName
                                                << " for class: " << newClassPtr->fullName;
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                        }

                        auto fieldRef = mcl.GetReferenceFromValue(location, slotOfFieldRead(V(fieldValue)));
                        if (!fieldRef)
                        {
                            emitError(location) << TSLANG_CODE(20435) << "can't find reference for field: " << methodOrField.fieldInfo.id
                                                << " in interface: " << newInterfacePtr->fullName
                                                << " for class: " << newClassPtr->fullName;
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                        }

                        // stored as optional<T> - {T, flag}, value first - for an interface's `v?: T`: the slot is
                        // the offset plus INTERFACE_OPTIONAL_STORAGE_TAG, so an access reads the flag
                        // (InterfaceSymbolRefOpLowering)
                        if (llvm::is_contained(optionalStorageFields, methodOrField.fieldInfo.id))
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
                        // the interface-implementing method can itself be owned by a
                        // dynamically imported class (not just a base of it - the class
                        // satisfying the interface may live in another module entirely) - same
                        // "not a link-time constant, resolve at runtime" situation
                        // mlirGenClassVirtualTableDefinition already handles for its own
                        // (non-interface) vtable slots, just not previously mirrored here.
                        // A class that does not declare the interface (a structural cast, `const n: Named = k`):
                        // this vtable is built once, from the static type, and made for any object of it -
                        // a subclass's too. A virtual method's slot dispatches through the object's own
                        // vtable, then: named directly, an override was never called (Base's `title` for a
                        // Derived), and an abstract method was a symbol with no body. A class declaring the
                        // interface has a vtable of its own for each class, read from the object.
                        auto &methodInfo = methodOrField.methodInfo;
                        std::function<bool(ClassInfo::TypePtr)> declares = [&](ClassInfo::TypePtr cls) {
                            return cls->getImplementIndex(newInterfacePtr->fullName) >= 0 ||
                                   llvm::any_of(cls->baseClasses, declares);
                        };
                        auto dispatches = !declares(newClassPtr) && !methodInfo.isStatic &&
                                          (methodInfo.isVirtual || methodInfo.isAbstract) && methodInfo.virtualIndex >= 0;
                        auto methodValueRef =
                            dispatches
                                ? virtualDispatchThunk(location, newClassPtr, methodInfo,
                                                       concat(fullClassInterfaceVTableFieldName, methodInfo.name, "dispatch"),
                                                       genContext)
                                : methodSymbolValue(location, methodInfo, genContext);
                        if (!methodValueRef)
                        {
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                        }

                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, methodValueRef, vtableValue,
                            MLIRHelper::getStructIndex(builder, fieldIndex));
                    }

                    fieldIndex++;
                }

                return TypeValueInitType{virtTuple, vtableValue, TypeProvided::Yes};
            },
            genContext);

        if (registeredType && newInterfacePtr->isFinal)
        {
            if (auto globalOp = lookupModuleSymbol<mlir_ts::GlobalOp>(fullClassInterfaceVTableFieldName))
            {
                globalOp->setAttr(FINAL_INTERFACE_ATTR_NAME, builder.getStringAttr(newInterfacePtr->fullName));
            }
        }

        for (auto &accessor : checkedAccessors)
        {
            if (registeredType && !generateSynthFieldAccessor(location, newClassPtr->classType, accessor.fieldName, accessor.funcName,
                                                              accessor.type, accessor.isSetter, genContext, true))
            {
                return mlir::failure();
            }
        }

        for (auto &adapter : methodAdapters)
        {
            if (registeredType && mlir::failed(generateSynthMethodToCallField(location, newClassPtr->classType, adapter.methodName,
                                                                              adapter.adapterName, adapter.type, genContext, ~0u,
                                                                              adapter.methodType)))
            {
                return mlir::failure();
            }
        }

        return registeredType ? mlir::success() : mlir::failure();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassBaseInterfaces(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                                   const GenContext &genContext)
    {
        // No instance of an abstract class carries its vtable, and that vtable's interface slots are
        // null (mlirGenClassVirtualTable), so the class's own interface vtables are never read: an
        // interface value of one of its instances is made from the instance's class. Built anyway, one
        // named the abstract methods, which have no body - a link error wherever optimization did not
        // drop the unread global first (-O0). Same in mlirGenClassHeritageClauseImplements.
        if (newClassPtr->isAbstract)
        {
            return mlir::success();
        }

        // (of every class above, as its virtual table has a slot for: only the nearest one's were made, and a class whose
        // grandparent implements an interface named a table that was not there)
        std::function<mlir::LogicalResult(const ClassInfo::TypePtr &)> tablesOfBases = [&](const ClassInfo::TypePtr &classInfo) {
            for (auto &baseClass : classInfo->baseClasses)
            {
                if (mlir::failed(tablesOfBases(baseClass)))
                {
                    return mlir::failure();
                }

                for (auto &implement : baseClass->implements)
                {
                    if (newClassPtr->isDeclaration)
                    {
                        noteHeldByInterface(newClassPtr, implement.interface);
                    }
                    else if (mlir::failed(mlirGenClassVirtualTableDefinitionForInterface(location, newClassPtr,
                                                                                         implement.interface, genContext)))
                    {
                        return mlir::failure();
                    }
                }
            }

            return mlir::success();
        };

        return tablesOfBases(newClassPtr);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassHeritageClauseImplements(ClassLikeDeclaration classDeclarationAST,
                                                             ClassInfo::TypePtr newClassPtr,
                                                             HeritageClause heritageClause,
                                                             const GenContext &genContext)
    {
        if (heritageClause->token != SyntaxKind::ImplementsKeyword)
        {
            return mlir::success();
        }

        for (auto &implementingType : heritageClause->types)
        {
            auto result = mlirGen(implementingType, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto ifaceType = V(result);
            auto success = false;
            mlir::TypeSwitch<mlir::Type>(ifaceType.getType())
                .template Case<mlir_ts::InterfaceType>([&](auto interfaceType) {
                    auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                    assert(interfaceInfo);
                    if (implementsByIterator(classDeclarationAST, interfaceType))
                    {
                        success = true;
                        return;
                    }

                    // an abstract class's are never read (mlirGenClassBaseInterfaces)
                    if (newClassPtr->isDeclaration && !newClassPtr->isAbstract)
                    {
                        noteHeldByInterface(newClassPtr, interfaceInfo);
                        success = true;
                    }
                    else if (!newClassPtr->isAbstract)
                    {
                        success = !failed(mlirGenClassVirtualTableDefinitionForInterface(
                            loc(implementingType), newClassPtr, interfaceInfo, genContext));
                    }
                    else
                    {
                        success = true;
                    }
                })
                .Default([&](auto type) {
                    // same shape as mlirGenClassHeritageClause's `implements` branch above (a
                    // type-alias-resolved TupleType target, not a genuine InterfaceType) - this
                    // function builds the vtable definition for whatever `implements` already
                    // registered, so it hits the same real gap from a different stage.
                    // A dictionary (an interface of a string index signature only): nothing to implement.
                    if (dictionaryClassInfoOf(type, genContext))
                    {
                        success = true;
                        return;
                    }

                    emitError(loc(implementingType)) << TSLANG_CODE(20412) << "class cannot implement type: " << to_print(type);
                });

            if (!success)
            {
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassVirtualTableDefinition(mlir::Location location, ClassInfo::TypePtr newClassPtr,
                                                           const GenContext &genContext)
    {
        // an abstract class has one too, though no instance carries it: a value of the class
        // (`const k: typeof A = A`) reads its static members through it. Its abstract methods'
        // and its interfaces' slots are null, as only a static is read through it.
        if (!newClassPtr->getHasVirtualTable())
        {
            return mlir::success();
        }

        auto nullSlot = [&](mlir::Location location, mlir::Type slotType) -> mlir::Value {
            // through Opaque: a null function is no TypeScript value
            auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
            auto nullOpaque = builder.create<mlir_ts::CastOp>(location, getOpaqueType(), nullValue);
            auto castResult = cast(location, slotType, nullOpaque, genContext);
            return castResult.failed_or_no_value() ? mlir::Value() : V(castResult);
        };

        // TODO: ...
        llvm::SmallVector<VirtualMethodOrInterfaceVTableInfo, 1> virtualTable;
        newClassPtr->getVirtualTable(virtualTable);

        // the slots of a base's methods whose overrides give another result
        struct ConvertedSlot
        {
            std::string methodName;
            std::string symbolName;
            std::string thunkName;
            mlir_ts::FunctionType type;
            mlir_ts::FunctionType methodType;
        };
        llvm::SmallVector<ConvertedSlot, 1> convertedSlots;

        // TODO: this is pure hack, add ability to clean up created globals while "dummyRun = true"
        // look into examnple with class declaraion in generic function
        auto fullClassVTableFieldName = concat(newClassPtr->fullName, VTABLE_NAME);
        if (fullNameGlobalsMap.count(fullClassVTableFieldName))
        {
            return mlir::success();
        }

        // (asked before anything is made: the class is tried again after a failure, and what was made is there then)
        for (auto &vtRecord : virtualTable)
        {
            if (!vtRecord.adaptTo || vtRecord.convertedName.empty() || newClassPtr->isDeclaration)
            {
                continue;
            }

            auto slotType = vtRecord.methodInfo.funcType;
            auto refused = [&](mlir::Type from, mlir::Type to, StringRef what) {
                if (!from || !to || from == to || isa<mlir_ts::VoidType>(from) || isa<mlir_ts::VoidType>(to) || castCompiles(location, from, to, genContext))
                {
                    return false;
                }

                emitError(location) << TSLANG_CODE(20909) << "'" << vtRecord.convertedName << "' of '" << newClassPtr->fullName
                                    << "' can't be called as the method it overrides: " << what << " of type '" << to_print(from)
                                    << "' can't be given as '" << to_print(to) << "'. Declare the types of the method it overrides";
                return true;
            };
            for (unsigned index = 1; index < std::min(slotType.getNumInputs(), vtRecord.adaptTo.getNumInputs()); index++)
            {
                auto isRest = [&](mlir_ts::FunctionType type) { return type.isVarArg() && index + 1 == type.getNumInputs(); };
                if (isRest(slotType) == isRest(vtRecord.adaptTo)
                    && refused(slotType.getInput(index), vtRecord.adaptTo.getInput(index), "an argument"))
                {
                    return mlir::failure();
                }
            }

            if (slotType.getNumResults() > 0 && vtRecord.adaptTo.getNumResults() > 0
                && refused(vtRecord.adaptTo.getResult(0), slotType.getResult(0), "a result"))
            {
                return mlir::failure();
            }
        }

        // register global
        VariableClass varClass = newClassPtr->isDeclaration ? VariableType::External : VariableType::Var;
        varClass.isExport = newClassPtr->isExport;
        varClass.isImport = newClassPtr->isImport;
        varClass.isPublic = newClassPtr->isPublic;            
        auto vtableRegisteredType = registerVariable(
            location, fullClassVTableFieldName, true,
            varClass,
            [&](mlir::Location location, const GenContext &genContext) {
                auto virtTuple = getVirtualTableType(virtualTable);
                if (newClassPtr->isDeclaration)
                {
                    return TypeValueInitType{virtTuple, mlir::Value(), TypeProvided::Yes};
                }

                // build vtable from names of methods
                MLIRCodeLogic mcl(builder, compileOptions);
                mlir::Value vtableValue = builder.create<mlir_ts::UndefOp>(location, virtTuple);
                auto fieldIndex = 0;
                for (auto vtRecord : virtualTable)
                {
                    if (vtRecord.isMembersTable)
                    {
                        // the class's own member table (CLASS_VTABLE_MEMBERS_SLOT), made at the module's end
                        // (makeMemberTables): what reads it by name is not all known yet
                        // an imported class's table is its module's (only this module's are made here)
                        // Not a class seen by discovery: its module is thrown away, and the class asks again when it is
                        // generated. Kept, an import included with its bodies (--jit-cache=false) made the table of a
                        // class of the program's file at the import's end, before the class was in the module: with no
                        // keys, though the import reads it by its base's name (#2624)
                        if (discoveryDepth == 0 && !newClassPtr->isImport && !newClassPtr->isDynamicImport &&
                            llvm::none_of(membersTableClasses, [&](auto &pair) { return pair.second == newClassPtr; }))
                        {
                            membersTableClasses.push_back({location, newClassPtr});
                        }

                        auto membersRef = builder.create<mlir_ts::AddressOfOp>(
                            location, mlir_ts::RefType::get(getMemberTableHeaderType()),
                            concat(newClassPtr->fullName, MEMBERS_NAME), ::mlir::IntegerAttr());
                        auto membersAddress = builder.create<mlir_ts::CastOp>(location, getOpaqueType(), membersRef);
                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, membersAddress, vtableValue,
                            MLIRHelper::getStructIndex(builder, fieldIndex++));
                    }
                    else if (vtRecord.isInterfaceVTable && newClassPtr->isAbstract)
                    {
                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, nullSlot(location, getOpaqueType()), vtableValue,
                            MLIRHelper::getStructIndex(builder, fieldIndex++));
                    }
                    else if (vtRecord.isInterfaceVTable)
                    {
                        // TODO: write correct full name for vtable
                        auto fullClassInterfaceVTableFieldName =
                            concat(newClassPtr->fullName, vtRecord.methodInfo.name, VTABLE_NAME);
                        auto interfaceVTableValue =
                            resolveFullNameIdentifier(location, fullClassInterfaceVTableFieldName, true, genContext);

                        if (!interfaceVTableValue)
                        {
                            return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                        }

                        auto interfaceVTableValueAsAny =
                            cast(location, getOpaqueType(), interfaceVTableValue, genContext);

                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, interfaceVTableValueAsAny, vtableValue,
                            MLIRHelper::getStructIndex(builder, fieldIndex++));
                    }
                    else
                    {
                        // The vtable is extends-recursive, so a derived class's vtable can
                        // contain slots whose symbols (inherited virtual methods, and - with
                        // ADD_STATIC_MEMBERS_TO_VTABLE - inherited static fields like the
                        // RTTI `.rtti`/`.size`) are owned by a base class that lives in a
                        // dynamically imported module. Those cannot be constant SymbolRefOp
                        // references: with no import library, the address is not a link-time
                        // constant. Resolve them at runtime instead (SearchForAddressOfSymbolOp
                        // + cast) - GlobalOpLowering already routes any initializer containing
                        // a SearchForAddressOfSymbolOp through the __cctor global-constructor
                        // path, and the module-load ctor is emitted before all per-symbol
                        // ctors, so the DLL is loaded by the time this resolves.
                        auto isOwnedByDynamicImport = [&](mlir::StringRef symbolName, bool isStaticField) {
                            std::function<ClassInfo::TypePtr(ClassInfo::TypePtr)> findOwner =
                                [&](ClassInfo::TypePtr cls) -> ClassInfo::TypePtr {
                                if (isStaticField
                                        ? llvm::any_of(cls->staticFields, [&](auto &f) { return f.globalVariableName == symbolName; })
                                        : llvm::any_of(cls->methods, [&](auto &m) { return m.funcName == symbolName; }))
                                {
                                    return cls;
                                }

                                for (auto &base : cls->baseClasses)
                                {
                                    if (auto owner = findOwner(base))
                                    {
                                        return owner;
                                    }
                                }

                                return ClassInfo::TypePtr();
                            };

                            auto owner = findOwner(newClassPtr);
                            return owner && owner->isDynamicImport;
                        };

                        mlir::Value methodOrFieldNameRef;
                        mlir::StringRef symbolName;
                        mlir::Type slotType;
                        if (!vtRecord.isStaticField)
                        {
                            if (vtRecord.methodInfo.isAbstract && !newClassPtr->isAbstract)
                            {
                                emitError(location) << TSLANG_CODE(20437) << "Abstract method '" << vtRecord.methodInfo.name <<  "' is not implemented in '" << newClassPtr->name << "'";
                                return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                            }

                            symbolName = vtRecord.methodInfo.funcName;
                            slotType = vtRecord.methodInfo.funcType;
                        }
                        else
                        {
                            symbolName = vtRecord.staticFieldInfo.globalVariableName;
                            slotType = mlir_ts::RefType::get(vtRecord.staticFieldInfo.type);
                        }

                        // a class implementing C++ methods: a slot it leaves to a method of the
                        // C++ class it extends, which has no body, is null, as a pure virtual's
                        auto isUnimplementedCppMethod = [&]() {
                            if (!newClassPtr->isCppVTable || vtRecord.isStaticField)
                            {
                                return false;
                            }

                            // a slot no method names (@slot skipped it), or one named by a method of
                            // this class without a body
                            if (vtRecord.methodInfo.isCppSlotGap)
                            {
                                return true;
                            }

                            if (cppMethodsWithoutBody.contains(symbolName))
                            {
                                return true;
                            }

                            std::function<ClassInfo::TypePtr(ClassInfo::TypePtr)> findOwner =
                                [&](ClassInfo::TypePtr cls) -> ClassInfo::TypePtr {
                                if (llvm::any_of(cls->methods, [&](auto &m) { return m.funcName == symbolName; }))
                                {
                                    return cls;
                                }

                                for (auto &base : cls->baseClasses)
                                {
                                    if (auto owner = findOwner(base))
                                    {
                                        return owner;
                                    }
                                }

                                return ClassInfo::TypePtr();
                            };

                            auto owner = findOwner(newClassPtr);
                            return owner && owner->isCppVTable && !owner->isCppVTableImplementation;
                        };

                        if (isUnimplementedCppMethod() || (!vtRecord.isStaticField && vtRecord.methodInfo.isAbstract))
                        {
                            methodOrFieldNameRef = nullSlot(location, slotType);
                            if (!methodOrFieldNameRef)
                            {
                                return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                            }
                        }
                        else if (isOwnedByDynamicImport(symbolName, vtRecord.isStaticField))
                        {
                            auto dllSymbolName = !vtRecord.isStaticField && !vtRecord.methodInfo.dllName.empty()
                                ? StringRef(vtRecord.methodInfo.dllName)
                                : symbolName;
                            auto symbolNameValue = V(mlirGenStringValue(location, dllSymbolName.str(), true));
                            auto referenceToSymbolOpaque = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(
                                location, getOpaqueType(), symbolNameValue);
                            auto castResult = cast(location, slotType, referenceToSymbolOpaque, genContext);
                            if (castResult.failed_or_no_value())
                            {
                                return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                            }

                            methodOrFieldNameRef = V(castResult);
                        }
                        else if (!vtRecord.isStaticField && vtRecord.adaptTo && !vtRecord.convertedName.empty())
                        {
                            // an override with another result than the slot's: made below, when the class has its table
                            auto thunkName = (newClassPtr->fullName + "." + vtRecord.convertedName + ".slot" + std::to_string(fieldIndex)).str();
                            convertedSlots.push_back({vtRecord.convertedName, vtRecord.methodInfo.funcName, thunkName, vtRecord.methodInfo.funcType, vtRecord.adaptTo});
                            methodOrFieldNameRef = builder.create<mlir_ts::SymbolRefOp>(
                                location, slotType, mlir::FlatSymbolRefAttr::get(builder.getContext(), thunkName));
                        }
                        else if (!vtRecord.isStaticField && vtRecord.adaptTo)
                        {
                            // an override of another arity than the slot: a thunk of the slot's type
                            methodOrFieldNameRef = virtualSlotAdapterThunk(
                                location, symbolName, vtRecord.adaptTo, vtRecord.methodInfo.funcType, genContext);
                            if (!methodOrFieldNameRef)
                            {
                                return TypeValueInitType{mlir::Type(), mlir::Value(), TypeProvided::No};
                            }
                        }
                        else
                        {
                            methodOrFieldNameRef = builder.create<mlir_ts::SymbolRefOp>(
                                location, slotType,
                                mlir::FlatSymbolRefAttr::get(builder.getContext(), symbolName));
                        }

                        vtableValue = builder.create<mlir_ts::InsertPropertyOp>(
                            location, virtTuple, methodOrFieldNameRef, vtableValue,
                            MLIRHelper::getStructIndex(builder, fieldIndex++));
                    }
                }

                return TypeValueInitType{virtTuple, vtableValue, TypeProvided::Yes};
            },
            genContext);

        for (auto &slot : convertedSlots)
        {
            MLIRValueGuard<std::string> calleeGuard(directSlotCallee);
            directSlotCallee = slot.symbolName;
            if (vtableRegisteredType && !lookupModuleSymbol<mlir_ts::FuncOp>(slot.thunkName)
                && mlir::failed(generateSynthMethodToCallField(location, newClassPtr->classType, slot.methodName, slot.thunkName, slot.type, genContext,
                                                               slot.methodType.isVarArg() ? ~0u : slot.methodType.getNumInputs() - 1,
                                                               slot.methodType)))
            {
                return mlir::failure();
            }
        }

        return (vtableRegisteredType) ? mlir::success() : mlir::failure();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassIndexMember(ClassInfo::TypePtr newClassPtr, ClassElement classMember,
                                                const GenContext &genContext)
    {
        if (classMember->processed)
        {
            LLVM_DEBUG(llvm::dbgs() << "\n\tALREADY PROCESSED.");
            return mlir::success();
        }

        // TODO:
        auto indexElement = classMember.as<IndexSignatureDeclaration>();
        if (mlir::failed(checkIndexSignatureParameter(indexElement)))
        {
            return mlir::failure();
        }

        auto &indexInfos = newClassPtr->indexes;

        auto res = mlirGenFunctionSignaturePrototype(indexElement.as<SignatureDeclaration>(), false, genContext);
        auto funcType = std::get<1>(res);

        LLVM_DEBUG(llvm::dbgs() << "\n\tindex signature: " << funcType << "\n");

        if (std::find_if(
            indexInfos.begin(), 
            indexInfos.end(), 
            [&] (auto& item) { 
                return item.indexSignature == funcType; 
            }) == indexInfos.end())
        {
            indexInfos.push_back({funcType, {}, {}});
        } 

        return mlir::success();
    }    

    mlir::LogicalResult MLIRGenImpl::mlirGenClassMethodMember(ClassLikeDeclaration classDeclarationAST,
                                                 ClassInfo::TypePtr newClassPtr, ClassElement classMember,
                                                 int orderWeight,
                                                 const GenContext &genContext)
    {
        if (classMember->processed)
        {
            LLVM_DEBUG(llvm::dbgs() << "\n\tALREADY PROCESSED.");
            return mlir::success();
        }

        ClassMethodMemberInfo classMethodMemberInfo(newClassPtr, classMember);
        if (!classMethodMemberInfo.isFunctionLike())
        {
            // process indexer here
            return mlir::success();
        }

        auto location = loc(classMember);

        auto accessLevel = getAccessLevel(classMember);
        auto funcLikeDeclaration = classMember.as<FunctionLikeDeclarationBase>();

        // an overload signature of a method or a constructor, as for a function: the implementation
        // that follows it is the member
        // (a method of a @cpp class without a body is a C++ method, a class implementing some has
        // methods of both kinds, and none is overloaded)
        auto isAmbientMember = newClassPtr->isDeclaration || newClassPtr->isImport
            || (classMember->flags & NodeFlags::Ambient) == NodeFlags::Ambient
            || (newClassPtr->isCppVTable && classMember == SyntaxKind::MethodDeclaration);
        if (!funcLikeDeclaration->body && !classMethodMemberInfo.isAbstract && !isAmbientMember
            && (classMember == SyntaxKind::MethodDeclaration || classMember == SyntaxKind::Constructor))
        {
            return mlir::success();
        }

        // ...and of an imported class too, when the class has the implementation (an import of a module's source:
        // `constructor(x: number); constructor(x: string); constructor(x: number | string) {}` was three
        // constructors, "redefinition of symbol named 'B.constructor'")
        if (!funcLikeDeclaration->body && !classMethodMemberInfo.isAbstract && isAmbientMember
            && !(newClassPtr->isCppVTable && classMember == SyntaxKind::MethodDeclaration)
            && isOverloadSignatureOfImplementedMember(classDeclarationAST, classMember))
        {
            return mlir::success();
        }

        // A declared method's second signature (`m(x: number): string; m(x: string): string;` of a declared class): the
        // first was given it (mlirGenDeclaredMethodOverloads), or, where they can't be merged (type parameters, a rest
        // parameter, a type left out), the first is kept and a warning says so (TSLANG 233).
        if (!funcLikeDeclaration->body && !classMethodMemberInfo.isAbstract && isAmbientMember
            && classMember == SyntaxKind::MethodDeclaration && !newClassPtr->isCppVTable
            && classMember.as<MethodDeclaration>()->name == SyntaxKind::Identifier)
        {
            auto name = MLIRHelper::getName(classMember.as<MethodDeclaration>()->name);
            auto isStatic = hasModifier(classMember, SyntaxKind::StaticKeyword);
            auto declaredBefore = false;
            auto merged = false;
            for (auto &other : classDeclarationAST->members)
            {
                if (other == classMember)
                {
                    break;
                }

                if (other == SyntaxKind::MethodDeclaration && !other.as<MethodDeclaration>()->body
                    && hasModifier(other, SyntaxKind::StaticKeyword) == isStatic
                    && other.as<MethodDeclaration>()->name == SyntaxKind::Identifier
                    && MLIRHelper::getName(other.as<MethodDeclaration>()->name) == name)
                {
                    declaredBefore = true;
                    merged = merged || !!(other.as<MethodDeclaration>()->internalFlags & InternalFlags::MergedSignatures);
                }
            }

            // given to the first (mlirGenDeclaredMethodOverloads)
            if (declaredBefore && merged)
            {
                return mlir::success();
            }

            if (declaredBefore)
            {
                emitWarning(location) << TSLANG_CODE(20438) << "'" << name << "' of a declared class has another signature before this one: "
                                      << "the class that implements it exports one function, so only the first is used. "
                                      << "Declare it once, with optional or union parameters";
                return mlir::success();
            }
        }

        if (mlir::failed(getMethodNameOrPropertyName(
            newClassPtr->isStatic,
            funcLikeDeclaration, 
            classMethodMemberInfo.methodName, 
            classMethodMemberInfo.propertyName, 
            genContext)))
        {
            return mlir::failure();
        }

        assert (!classMethodMemberInfo.methodName.empty());

        // a method of a @cpp class is virtual only as a C++ virtual method (isCppVirtualMethod)
        if (newClassPtr->isCppVTable && !classMethodMemberInfo.isConstructor && !classMethodMemberInfo.isStatic)
        {
            classMethodMemberInfo.cppSlot = std::max(getCppSlot(classMember, genContext), -1);
            classMethodMemberInfo.isCppDestructor = MLIRHelper::hasDecorator(classMember, CPP_DESTRUCTOR);
            classMethodMemberInfo.isVirtual = isCppVirtualMethod(newClassPtr, classMember, genContext);
            classMethodMemberInfo.isForceVirtual = classMethodMemberInfo.isVirtual;
        }

        // update access based on name
        if (StringRef(classMethodMemberInfo.getName()).starts_with("#")) {
            accessLevel = mlir_ts::AccessLevel::Private;
        }

        if (classMethodMemberInfo.isAbstract && !newClassPtr->isAbstract)
        {
            emitError(location) << TSLANG_CODE(20439) << "Can't use abstract member '" 
                << classMethodMemberInfo.getName()
                << "' in non-abstract class '" << newClassPtr->fullName << "'";
            return mlir::failure();
        }

        classMember->parent = classDeclarationAST;

        auto funcGenContext = GenContext(genContext);
        funcGenContext.clearScopeVars();
        funcGenContext.thisType = newClassPtr->classType;
        funcGenContext.thisClassType = newClassPtr->classType;
        funcGenContext.staticThis = classMethodMemberInfo.isStatic;
        if (!classMethodMemberInfo.isStatic && !classMethodMemberInfo.isConstructor && !funcLikeDeclaration->type)
        {
            if (auto baseReturnType = overriddenNumericReturnType(newClassPtr, classMethodMemberInfo.methodName))
            {
                funcGenContext.overriddenReturnType = baseReturnType;
                funcGenContext.overriddenReturnFor = funcLikeDeclaration.operator->();
            }
            // ...and a method a class of the file overrides returns a `number`, not the s32 of its literals: `area() {
            // return 0; }` of a Shape whose Circle returns Math.PI * r * r cut the circle's area to 3 (#1781, USER RULING
            // 2026-12-18: the base widens)
            else if (classDeclarationAST->name && classDeclarationAST->name == SyntaxKind::Identifier
                     && overriddenInFile(MLIRHelper::getName(classDeclarationAST->name.as<Identifier>()),
                                         classMethodMemberInfo.methodName))
            {
                funcGenContext.overriddenReturnType = getNumberType();
                funcGenContext.overriddenReturnFor = funcLikeDeclaration.operator->();
            }
        }
        // `this` of a @value class: in the constructor the slot `new` made, whose fields it assigns
        // (the variable `this` is that slot: mlirGenFunctionParams); in a method or a getter the value
        // itself, a copy. A static member's `this` is the class.
        if (newClassPtr->isValue && !classMethodMemberInfo.isStatic)
        {
            auto valueType = getValueTypeOfClass(newClassPtr);
            funcGenContext.thisType = classMethodMemberInfo.isConstructor
                ? mlir::Type(mlir_ts::RefType::get(valueType))
                : mlir::Type(valueType);
        }

        if (classMethodMemberInfo.isConstructor)
        {
            if (classMethodMemberInfo.isStatic && !genContext.allowPartialResolve)
            {
                createGlobalConstructor(classMember, genContext);
            }

            // adding missing statements; a failure here left the constructor without its field initializers, and no error
            if (mlir::failed(generateConstructorStatements(classDeclarationAST, classMethodMemberInfo.isStatic, classMember,
                                                           funcGenContext)))
            {
                return mlir::failure();
            }
        }

        // process dynamic import
        // TODO: why ".new" is virtual method?
        if (newClassPtr->isDynamicImport 
            && (classMethodMemberInfo.isStatic || classMethodMemberInfo.isConstructor || classMethodMemberInfo.methodName == NEW_METHOD_NAME))
        {
            return mlirGenClassMethodMemberDynamicImport(classMethodMemberInfo, orderWeight, genContext);
        }

        if (classMethodMemberInfo.isExport)
        {
            funcLikeDeclaration->internalFlags |= InternalFlags::DllExport;
        }

        if (classMethodMemberInfo.isImport)
        {
            funcLikeDeclaration->internalFlags |= InternalFlags::DllImport;
            //MLIRHelper::addDecoratorIfNotPresent(funcLikeDeclaration, DLL_IMPORT);
        }

        if (newClassPtr->isPublic && accessLevel != mlir_ts::AccessLevel::Private)
        {
            funcLikeDeclaration->internalFlags |= InternalFlags::IsPublic;
        }

        if (newClassPtr->inModuleBlock)
        {
            funcLikeDeclaration->internalFlags |= InternalFlags::InModuleBlock;
        }

        // a body C++ calls (mlirGenClassCppVTableHiddenReturn): with C's text for its strings (copyTextGivenByCpp)
        if (newClassPtr->isCppVTable && funcLikeDeclaration->body && classMethodMemberInfo.isVirtual
            && !classMethodMemberInfo.isConstructor && !classMethodMemberInfo.isStatic)
        {
            bodiesCalledByCpp.insert(cppMemberKey(funcLikeDeclaration));
        }

        auto [result, funcOp, funcName, isGeneric] =
            mlirGenFunctionLikeDeclaration(funcLikeDeclaration, funcGenContext);
        // the entry a generator method was known by while its own body was generated (mlirGenFunctionPrototype):
        // the method is registered as what it is below
        // (it stays when the body can't be generated yet: another generator method it names is not known yet, and
        // may name this one)
        if (mlir::failed(result))
        {
            return mlir::failure();
        }

        llvm::erase_if(newClassPtr->methods, [&](const MethodInfo &methodInfo) {
            return methodInfo.orderWeight == GENERATOR_SELF_METHOD_ORDER && methodInfo.name == classMethodMemberInfo.methodName &&
                   methodInfo.isStatic == classMethodMemberInfo.isStatic;
        });

        if (funcOp)
        {
            if (classMethodMemberInfo.isAbstract)
            {
                funcOp->setAttr(ABSTRACT_MEMBER_ATTR_NAME, builder.getUnitAttr());
            }

            classMethodMemberInfo.setFuncOp(funcOp);
            if (classMethodMemberInfo.registerClassMethodMember(loc(funcLikeDeclaration), orderWeight, accessLevel))
            {
                if (mlir::failed(checkOverrideResultFacts(loc(funcLikeDeclaration), newClassPtr, classMethodMemberInfo)))
                {
                    return mlir::failure();
                }

                // C++ methods: not a constructor, nor `.new` (static)
                if (!classMethodMemberInfo.isConstructor && !classMethodMemberInfo.isStatic
                    && mlir::failed(mlirGenClassCppVTableHiddenReturn(loc(funcLikeDeclaration), newClassPtr, funcOp,
                                                                      MLIRHelper::hasDecorator(funcLikeDeclaration, CPP_NON_TRIVIAL),
                                                                      static_cast<bool>(funcLikeDeclaration->body),
                                                                      classMethodMemberInfo.isVirtual)))
                {
                    return mlir::failure();
                }

                funcLikeDeclaration->processed = true;
                return mlir::success();
            }

            return mlir::failure();
        }

        return registerGenericClassMethod(classMethodMemberInfo, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassStaticBlockMember(ClassLikeDeclaration classDeclarationAST,
                                                 ClassInfo::TypePtr newClassPtr, ClassElement classMember,
                                                 const GenContext &genContext)
    {
        // we need to add all static blocks to it
        if (classMember == SyntaxKind::ClassStaticBlockDeclaration)
        {
            auto classStaticBlock = classMember.as<ClassStaticBlockDeclaration>();

            // create function
            auto location = loc(classStaticBlock);

            auto name = MLIRHelper::getAnonymousName(location, ".csb", "");
            auto fullInitGlobalFuncName = getFullNamespaceName(name);

            mlir::OpBuilder::InsertionGuard insertGuard(builder);

            // create global construct
            auto funcType = getFunctionType({}, {}, false);

            // what it reads of the function the class is declared in is an error (resolveIdentifier)
            classStaticBlockDepth++;
            auto leaveStaticBlock = llvm::make_scope_exit([&]() { classStaticBlockDepth--; });
            if (mlir::failed(mlirGenFunctionBody(location, name, fullInitGlobalFuncName, funcType,
                [&](mlir::Location location, const GenContext &genContext) {
                    return mlirGen(classStaticBlock->body, genContext);
                }, genContext)))
            {
                return mlir::failure();
            }

            // run after the class's static initializers, made by its static constructor once all members are (#1860):
            // `static d = { level: 2 }; static { C.d.level = 3; }` read d before it was made
            if (llvm::none_of(staticBlockConstructors, [&](auto &entry) { return entry.second == fullInitGlobalFuncName; }))
            {
                staticBlockConstructors.push_back({location, fullInitGlobalFuncName.str()});
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::registerGenericClassMethod(ClassMethodMemberInfo &classMethodMemberInfo, const GenContext &genContext)
    {
        // if funcOp is null, means it is generic
        if (classMethodMemberInfo.funcOp)
        {
            return mlir::success();
        }

        auto funcLikeDeclaration = classMethodMemberInfo.classMember.as<FunctionLikeDeclarationBase>();

        // if it is generic - remove virtual flag
        if (classMethodMemberInfo.isForceVirtual)
        {
            classMethodMemberInfo.isVirtual = false;
        }

        if (classMethodMemberInfo.isStatic || (!classMethodMemberInfo.isAbstract && !classMethodMemberInfo.isVirtual))
        {
            if (classMethodMemberInfo.newClassPtr->getGenericMethodIndex(classMethodMemberInfo.methodName) < 0)
            {
                // a generic method is instantiated for the class a call names, never dispatched: an override
                // would be skipped by every call through a base class's reference
                std::function<bool(ClassInfo::TypePtr)> baseHasGeneric = [&](ClassInfo::TypePtr classInfo) {
                    return llvm::any_of(classInfo->baseClasses, [&](ClassInfo::TypePtr base) {
                        auto index = base->getGenericMethodIndex(classMethodMemberInfo.methodName);
                        return (index >= 0 && !base->staticGenericMethods[index].isStatic) || baseHasGeneric(base);
                    });
                };
                if (!classMethodMemberInfo.isStatic && !dispatchedMethods.contains(Node(classMethodMemberInfo.classMember).operator->())
                    && baseHasGeneric(classMethodMemberInfo.newClassPtr))
                {
                    emitError(loc(classMethodMemberInfo.classMember)) << TSLANG_CODE(20440)
                        << "generic method '" << classMethodMemberInfo.methodName
                        << "' overrides a base class's generic method, which a call through the base class would not "
                           "reach: generic methods are not virtual (declare it in an interface to dispatch it)";
                    return mlir::failure();
                }

                llvm::SmallVector<TypeParameterDOM::TypePtr> typeParameters;
                if (mlir::failed(
                        processTypeParameters(funcLikeDeclaration->typeParameters, typeParameters, genContext)))
                {
                    return mlir::failure();
                }

                // TODO: review it, ignore in case of ArrowFunction,
                auto [result, funcProto] =
                    getFuncArgTypesOfGenericMethod(funcLikeDeclaration, typeParameters, false, genContext);
                if (mlir::failed(result))
                {
                    return mlir::failure();
                }

                LLVM_DEBUG(llvm::dbgs() << "\n!! registered generic method: " << classMethodMemberInfo.methodName
                                        << ", type: " << funcProto->getFuncType() << "\n";);

                auto &genericMethodInfos = classMethodMemberInfo.newClassPtr->staticGenericMethods;

                // this is generic method
                // the main logic will use Global Generic Functions
                genericMethodInfos.push_back({
                    classMethodMemberInfo.methodName, 
                    funcProto->getFuncType(), 
                    funcProto, 
                    classMethodMemberInfo.isStatic,
                    classMethodMemberInfo.accessLevel});
            }

            return mlir::success();
        }

        emitError(loc(classMethodMemberInfo.classMember)) << TSLANG_CODE(20441) << "virtual generic methods in class are not allowed";
        return mlir::failure();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenClassMethodMemberDynamicImport(ClassMethodMemberInfo &classMethodMemberInfo, int orderWeight, const GenContext &genContext)
    {
        auto funcLikeDeclaration = classMethodMemberInfo.classMember.as<FunctionLikeDeclarationBase>();

        auto [funcOp, funcProto, result, isGeneric] =
            mlirGenFunctionPrototype(funcLikeDeclaration, genContext);
        if (mlir::failed(result))
        {
            // in case of ArrowFunction without params and receiver is generic function as well
            return mlir::failure();
        }

        classMethodMemberInfo.setFuncOp(funcOp);

        auto location = loc(funcLikeDeclaration);
        auto dllNameAttr = funcOp->getAttrOfType<mlir::StringAttr>(DLL_NAME);
        if (mlir::succeeded(mlirGenFunctionLikeDeclarationDynamicImport(
            location, funcOp, funcOp.getName(), funcOp.getFunctionType(), dllNameAttr ? dllNameAttr.getValue() : funcOp.getName(), genContext)))
        {
            // no need to generate method in code
            funcLikeDeclaration->processed = true;
            classMethodMemberInfo.registerClassMethodMember(location, orderWeight, classMethodMemberInfo.getAccessLevel());
            return mlir::success();
        }

        return mlir::failure();
    }

    mlir::LogicalResult MLIRGenImpl::createGlobalConstructor(ClassElement classMember, const GenContext &genContext)
    {
        auto location = loc(classMember);
        auto funcName = getNameOfFunction(classMember, genContext);

        addGlobalConstructor(location, std::get<0>(funcName));
        if (classMember->parent)
        {
            noteStaticConstructor(classMember->parent.operator->(), std::get<0>(funcName));
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::generateConstructorStatements(ClassLikeDeclaration classDeclarationAST, bool staticConstructor,
                                                      ClassElement constructorMember, const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);

        auto isClassStatic = hasModifier(classDeclarationAST, SyntaxKind::StaticKeyword);
        for (auto &classMember : classDeclarationAST->members)
        {
            auto isStatic = isClassStatic || hasModifier(classMember, SyntaxKind::StaticKeyword);
            if (classMember == SyntaxKind::PropertyDeclaration)
            {
                if (isStatic != staticConstructor)
                {
                    continue;
                }

                auto propertyDeclaration = classMember.as<PropertyDeclaration>();
                if (!propertyDeclaration->initializer)
                {
                    continue;
                }

                if (staticConstructor)
                {
                    auto written = stripParentheses(propertyDeclaration->initializer);
                    // (by the field's type, as it is made: an arrow asked of without it was a generic function, which nothing made)
                    GenContext initializerGenContext(genContext);
                    if (propertyDeclaration->type)
                    {
                        setReceiverOfStaticField(initializerGenContext, getType(propertyDeclaration->type, genContext));
                    }

                    auto isConst = !isRunTimeStaticInitializer(propertyDeclaration, genContext)
                        && !(written == SyntaxKind::BinaryExpression
                             && (SyntaxKind)written.as<BinaryExpression>()->operatorToken == SyntaxKind::CommaToken)
                        && isConstValue(propertyDeclaration->initializer, initializerGenContext);
                    if (isConst)
                    {
                        continue;
                    }
                }

                auto _this = nf.createIdentifier(S(THIS_NAME));
                Node _name;
                Expression _this_name;
                if (propertyDeclaration->name != SyntaxKind::Identifier
                    && propertyDeclaration->name != SyntaxKind::PrivateIdentifier)
                {
                    // `[k] = 10`, `1 = 2`, `"a b" = 3`: `this["k"] = 10`, the name a constant as the field's own
                    // (getNameFromComputedPropertyName, TupleFieldName). Refused here, the class lost every field
                    // initializer, with no error.
                    auto nameAttr = TupleFieldName(propertyDeclaration->name, genContext);
                    if (!nameAttr)
                    {
                        return mlir::failure();
                    }

                    std::string keyText;
                    if (auto strAttr = dyn_cast<mlir::StringAttr>(numericFieldNameAsString(nameAttr, builder)))
                    {
                        keyText = strAttr.getValue().str();
                    }
                    else
                    {
                        emitError(loc(propertyDeclaration)) << TSLANG_CODE(20442) << "this field name is not supported here";
                        return mlir::failure();
                    }

                    auto keyLiteral = nf.createStringLiteral(stows(keyText));
                    keyLiteral->pos = propertyDeclaration->pos;
                    keyLiteral->_end = propertyDeclaration->_end;
                    _name = keyLiteral;
                    _this_name = nf.createElementAccessExpression(_this, keyLiteral);
                }
                else
                {
                    auto memberNamePtr = MLIRHelper::getName(propertyDeclaration->name, stringAllocator);
                    if (memberNamePtr.empty())
                    {
                        emitError(loc(propertyDeclaration)) << TSLANG_CODE(20442) << "this field name is not supported here";
                        return mlir::failure();
                    }

                    auto nameIdentifier = nf.createIdentifier(stows(std::string(memberNamePtr)));
                    nameIdentifier->pos = propertyDeclaration->pos;
                    nameIdentifier->_end = propertyDeclaration->_end;
                    _name = nameIdentifier;
                    _this_name = nf.createPropertyAccessExpression(_this, nameIdentifier);
                }
                auto _this_name_equal = nf.createBinaryExpression(_this_name, nf.createToken(SyntaxKind::EqualsToken),
                                                                  propertyDeclaration->initializer);
                auto expr_statement = nf.createExpressionStatement(_this_name_equal);

                // errors in the assignment (the initializer's cast to the field type) are reported at
                // the field, not at the start of the file
                for (Node node : {Node(_this), Node(_this_name), Node(_this_name_equal), Node(expr_statement)})
                {
                    node->pos = propertyDeclaration->pos;
                    node->_end = propertyDeclaration->_end;
                }

                fieldInitializerStatements[static_cast<const void *>(expr_statement.operator->())] = expr_statement;

                // NOTE: upward mailbox: drained when the constructor body is generated - see GenContext
                const_cast<GenContext &>(genContext).generatedStatements.push_back(expr_statement.as<Statement>());
            }

            // the parameter properties of this constructor only: another overload's parameters
            // aren't in scope here (`this.data = data` in `constructor(count: int)`)
            if (classMember == SyntaxKind::Constructor && classMember == constructorMember)
            {
                if (isStatic != staticConstructor)
                {
                    continue;
                }

                auto constructorDeclaration = classMember.as<ConstructorDeclaration>();
                for (auto &parameter : constructorDeclaration->parameters)
                {
                    auto isPublic = hasModifier(parameter, SyntaxKind::PublicKeyword);
                    auto isProtected = hasModifier(parameter, SyntaxKind::ProtectedKeyword);
                    auto isPrivate = hasModifier(parameter, SyntaxKind::PrivateKeyword);
                    auto isReadonly = hasModifier(parameter, SyntaxKind::ReadonlyKeyword);

                    if (!(isPublic || isProtected || isPrivate || isReadonly))
                    {
                        continue;
                    }

                    auto propertyNamePtr = MLIRHelper::getName(parameter->name, stringAllocator);
                    if (propertyNamePtr.empty())
                    {
                        // e.g. a parameter property combined with a destructuring pattern
                        // (`constructor(public {x, y}: T) {}`) - real TS rejects this combination
                        // (TS2369) but this compiler doesn't enforce that, so the binding pattern
                        // reaches here with no plain-identifier name. Tried as a repro but it
                        // crashes earlier, in MLIRGenExpressions.cpp's expression dispatcher
                        // (fixed separately this pass), so this specific branch's reachability
                        // is unconfirmed. Fail cleanly rather than crash regardless.
                        emitError(loc(parameter)) << TSLANG_CODE(20443) << "a parameter property cannot use a binding pattern";
                        return mlir::failure();
                    }

                    auto _this = nf.createIdentifier(stows(THIS_NAME));
                    auto _name = nf.createIdentifier(stows(std::string(propertyNamePtr)));
                    auto _this_name = nf.createPropertyAccessExpression(_this, _name);
                    auto _this_name_equal =
                        nf.createBinaryExpression(_this_name, nf.createToken(SyntaxKind::EqualsToken), _name);
                    auto expr_statement = nf.createExpressionStatement(_this_name_equal);
                    parameterPropertyStatements[static_cast<const void *>(expr_statement.operator->())] = expr_statement;


                    // NOTE: upward mailbox: drained when the constructor body is generated - see GenContext
                    const_cast<GenContext &>(genContext).generatedStatements.push_back(expr_statement.as<Statement>());
                }
            }
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenClassValue(mlir::Location location, mlir_ts::ClassType classType,
                                                        const GenContext &genContext)
    {
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        if (!classInfo)
        {
            emitError(location) << TSLANG_CODE(20309) << "Can't find class " << to_print(classType);
            return mlir::failure();
        }

        if (classInfo->isValue)
        {
            emitError(location) << TSLANG_CODE(20444) << "class '" << classInfo->fullName << "' can't be used as a value yet";
            return mlir::failure();
        }

        // a @cpp class implemented here has its vtable (C++'s layout), `.new` and constructor; one made
        // by C++ only has none of them here
        if (classInfo->isCppVTable && !classInfo->isCppVTableImplementation)
        {
            emitError(location) << TSLANG_CODE(20445) << "the @cpp class '" << classInfo->fullName
                                << "' can't be used as a value: its objects are made by C++";
            return mlir::failure();
        }

        auto opaqueType = getOpaqueType();
        auto nullOpaque = [&]() -> mlir::Value {
            return builder.create<mlir_ts::CastOp>(location, opaqueType, builder.create<mlir_ts::NullOp>(location, getNullType()));
        };
        // a class of a shared library (-shared) has its functions and its rtti behind pointers the
        // importer resolves at load time (mlirGenClassMethodMemberDynamicImport,
        // mlirGenCustomRTTIDynamicImport): the value is read through them
        auto loadedOpaque = [&](mlir::StringRef name) -> mlir::Value {
            auto value = resolveFullNameIdentifier(location, name, false, genContext);
            if (!value)
            {
                return mlir::Value();
            }

            if (auto refType = dyn_cast<mlir_ts::RefType>(value.getType()))
            {
                value = builder.create<mlir_ts::LoadOp>(location, refType.getElementType(), value);
            }

            return functionAddressForItself(location, value);
        };
        auto functionAddress = [&](MethodInfo *methodInfo) -> mlir::Value {
            if (!methodInfo)
            {
                return nullOpaque();
            }

            // the class that has the method: a class without a constructor of its own has its base's,
            // which may be a shared library's
            std::function<bool(ClassInfo::TypePtr)> ownedByDynamicImport = [&](ClassInfo::TypePtr cls) -> bool {
                if (llvm::any_of(cls->methods, [&](auto &m) { return m.funcName == methodInfo->funcName; }))
                {
                    return cls->isDynamicImport;
                }

                return llvm::any_of(cls->baseClasses, [&](auto &base) { return ownedByDynamicImport(base); });
            };

            if (ownedByDynamicImport(classInfo))
            {
                return loadedOpaque(methodInfo->funcName);
            }

            auto symbolRefOp = builder.create<mlir_ts::SymbolRefOp>(
                location, methodInfo->funcType, mlir::FlatSymbolRefAttr::get(builder.getContext(), methodInfo->funcName));
            return functionAddressForItself(location, symbolRefOp);
        };

        // the vtable, for a static read through the value (an abstract class has one for that)
        mlir::Value vtable;
        if (classInfo->isDynamicImport)
        {
            // the importer has no global of it: it is looked up in the library, as a vtable slot a
            // library's class owns is (mlirGenClassVirtualTableDefinition)
            auto vtableName = V(mlirGenStringValue(location, concat(classInfo->fullName, VTABLE_NAME), true));
            vtable = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(location, opaqueType, vtableName);
        }
        else if (classInfo->getHasVirtualTable())
        {
            // as an instance gets it (mlirGenSetVTableToInstance)
            auto vtableName = concat(classInfo->fullName, VTABLE_NAME);
            if (auto vtableAddress = resolveFullNameIdentifier(location, vtableName, true, genContext))
            {
                vtable = builder.create<mlir_ts::CastOp>(location, opaqueType, vtableAddress);
            }
            else
            {
                vtable = builder.create<mlir_ts::AddressOfOp>(location, opaqueType, vtableName, ::mlir::IntegerAttr());
            }
        }
        else
        {
            vtable = nullOpaque();
        }

        // an abstract class has no `.new`: its value can't make an instance of it
        auto newFunc = functionAddress(classInfo->isAbstract ? nullptr : classInfo->findMethod(NEW_METHOD_NAME));
        auto constructorFunc = functionAddress(classInfo->getHasConstructor() ? classInfo->findMethod(CONSTRUCTOR_NAME) : nullptr);

        // the rtti: every class has one, and no two the same - but a @cpp class, whose identity is its
        // vtable, which each class implementing C++ methods has of its own
        mlir::Value rtti;
        auto rttiName = concat(classInfo->fullName, RTTI_NAME);
        if (classInfo->isCppVTable)
        {
            rtti = vtable;
        }
        else if (classInfo->isDynamicImport)
        {
            rtti = loadedOpaque(rttiName);
        }
        else if (classInfo->isValue || classInfo->isStatic)
        {
            // no `..rtti` global (CLASSES_WITHOUT_RTTI_ATTR_NAME): a static class has no instances,
            // and a value class no class identity to test
            rtti = nullOpaque();
        }
        else if (auto rttiAddress = resolveFullNameIdentifier(location, rttiName, true, genContext))
        {
            rtti = builder.create<mlir_ts::CastOp>(location, opaqueType, rttiAddress);
        }
        else
        {
            rtti = builder.create<mlir_ts::AddressOfOp>(location, opaqueType, rttiName, ::mlir::IntegerAttr());
        }

        if (!newFunc || !constructorFunc || !rtti)
        {
            emitError(location) << TSLANG_CODE(20446) << "class '" << classInfo->fullName << "' of a shared library can't be used as a value: "
                                << "its functions can't be resolved";
            return mlir::failure();
        }

        auto storageType = MLIRTypeHelper::getClassValueStorageType(builder.getContext());
        auto storage = builder.create<mlir_ts::CreateTupleOp>(location, storageType,
                                                              mlir::ValueRange{vtable, newFunc, constructorFunc, rtti});
        return V(builder.create<mlir_ts::CastOp>(location, mlir_ts::ClassValueType::get(classType), storage));
    }

    static void emitClassHoldsCaptures(mlir::Location location, ClassInfo::TypePtr classInfo, const std::string &typeText)
    {
        emitError(location) << TSLANG_CODE(20893) << "class '" << classInfo->name
                            << "' reads locals of the function it is declared in, which a value of '" << typeText
                            << "' can't hold: leave the type out, or give a function that makes one, `() => new "
                            << classInfo->name << "()`";
    }

    ValueOrLogicalResult MLIRGenImpl::castToClassValue(mlir::Location location, mlir_ts::ClassValueType classValueType,
                                                       mlir::Value value, const GenContext &genContext)
    {
        auto baseClassType = mlir::cast<mlir_ts::ClassType>(classValueType.getClassType());
        mlir_ts::ClassType classType;
        mlir::Value classValue;
        if (auto classRefOp = value.getDefiningOp<mlir_ts::ClassRefOp>())
        {
            classType = classRefOp.getType();

            // a generic class named with no type arguments, given to a specialization of itself (`make(Box, 4)` of
            // `make<T>(c: new (n: number) => T, n)`, T inferred as Box<number>): that specialization (TSLANG 171)
            if (classType != baseClassType && !getClassInfoByFullName(classType.getName().getValue()))
            {
                if (auto baseClassInfo = getClassInfoByFullName(baseClassType.getName().getValue());
                    baseClassInfo && baseClassInfo->originClassType == classType)
                {
                    classType = baseClassType;
                }
            }
        }
        else if (auto valueClassValueType = dyn_cast<mlir_ts::ClassValueType>(value.getType()))
        {
            classType = mlir::cast<mlir_ts::ClassType>(valueClassValueType.getClassType());
            classValue = value;
        }
        // `show(c ? A : B)` of `show(k: typeof A)`: one of several classes, each of which must be one of the base's. They are
        // stored alike, so what the union holds is read as any of them (#3098)
        else if (auto unionType = dyn_cast<mlir_ts::UnionType>(value.getType());
                 unionType && llvm::all_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::ClassValueType>(member); }))
        {
            mlir::Value result;
            for (auto member : unionType.getTypes())
            {
                auto memberResult = castToClassValue(location, classValueType,
                                                     builder.create<mlir_ts::GetValueFromUnionOp>(location, member, value), genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(memberResult)
                result = V(memberResult);
            }

            return result;
        }
        // the value of a class expression (`const P = class { ... }; make(P, 3)`): an instance standing for the class
        // (mlirGen(ClassExpression)), given as its class (#1861)
        else if (auto instanceType = dyn_cast<mlir_ts::ClassType>(value.getType());
                 instanceType && getClassInfoByFullName(instanceType.getName().getValue())
                 && getClassInfoByFullName(instanceType.getName().getValue())->isExpression)
        {
            classType = instanceType;
        }
        // no value in the default library's code (`<T>undefined` of a dictionary of classes, #2314): no class, its parts all null
        else if (isa<mlir_ts::UndefinedType, mlir_ts::NullType>(value.getType()) && isLocationInDefaultLib(location))
        {
            auto nullOpaque = [&]() -> mlir::Value {
                return builder.create<mlir_ts::CastOp>(location, getOpaqueType(), builder.create<mlir_ts::NullOp>(location, getNullType()));
            };
            auto storage = builder.create<mlir_ts::CreateTupleOp>(
                location, MLIRTypeHelper::getClassValueStorageType(builder.getContext()),
                mlir::ValueRange{nullOpaque(), nullOpaque(), nullOpaque(), nullOpaque()});
            return V(builder.create<mlir_ts::CastOp>(location, classValueType, storage));
        }
        else
        {
            emitError(location) << TSLANG_CODE(20447) << "'" << to_print(value.getType()) << "' is not a class, so it can't be a value of '"
                                << to_print(classValueType) << "'";
            return mlir::failure();
        }

        // (its value is data of the program's, with no place for them)
        if (auto valueInfo = classValue ? ClassInfo::TypePtr() : getClassInfoByFullName(classType.getName().getValue());
            valueInfo && valueInfo->holdsCaptures())
        {
            emitClassHoldsCaptures(location, valueInfo, to_print(classValueType));
            return mlir::failure();
        }

        if (classType != baseClassType)
        {
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            auto baseClassInfo = getClassInfoByFullName(baseClassType.getName().getValue());
            std::function<bool(ClassInfo::TypePtr)> extends = [&](ClassInfo::TypePtr derived) {
                return llvm::any_of(derived->baseClasses,
                                    [&](ClassInfo::TypePtr base) { return base == baseClassInfo || extends(base); });
            };
            if (!classInfo || !baseClassInfo || !extends(classInfo))
            {
                emitError(location) << TSLANG_CODE(20448) << "class '" << to_print(classType) << "' does not extend '" << to_print(baseClassType)
                                    << "', so it can't be a value of '" << to_print(classValueType) << "'";
                return mlir::failure();
            }

            // `new c(args)` passes what the base's constructor takes: the class's must take the same
            auto parametersOf = [&](ClassInfo::TypePtr info) {
                auto *constructorInfo = info->getHasConstructor() ? info->findMethod(CONSTRUCTOR_NAME) : nullptr;
                return constructorInfo ? constructorInfo->funcType.getInputs().drop_front() : llvm::ArrayRef<mlir::Type>();
            };
            auto parameters = parametersOf(classInfo);
            auto baseParameters = parametersOf(baseClassInfo);
            if (parameters.size() > baseParameters.size() ||
                !std::equal(parameters.begin(), parameters.end(), baseParameters.begin()))
            {
                emitError(location) << TSLANG_CODE(20449) << "the constructor of class '" << to_print(classType)
                                    << "' does not take the arguments the constructor of '" << to_print(baseClassType)
                                    << "' does, so it can't be a value of '" << to_print(classValueType) << "'";
                return mlir::failure();
            }
        }

        if (!classValue)
        {
            auto result = mlirGenClassValue(location, classType, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            classValue = V(result);
        }

        if (classValue.getType() == classValueType)
        {
            return classValue;
        }

        // laid out the same: the base's value is the subclass's
        return V(builder.create<mlir_ts::CastOp>(location, classValueType, classValue));
    }

    mlir::Value MLIRGenImpl::classValuePart(mlir::Location location, mlir::Value classValue, int index)
    {
        auto storageType = MLIRTypeHelper::getClassValueStorageType(builder.getContext());
        auto storage = builder.create<mlir_ts::CastOp>(location, storageType, classValue);
        return builder.create<mlir_ts::ExtractPropertyOp>(location, getOpaqueType(), storage,
                                                          builder.getDenseI64ArrayAttr({index}));
    }

    ValueOrLogicalResult MLIRGenImpl::NewClassInstanceFromClassValue(mlir::Location location, mlir::Value classValue,
                                                                     NodeArray<Expression> arguments,
                                                                     const GenContext &genContext)
    {
        auto classType = mlir::cast<mlir_ts::ClassType>(mlir::cast<mlir_ts::ClassValueType>(classValue.getType()).getClassType());
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        if (!classInfo)
        {
            emitError(location) << TSLANG_CODE(20309) << "Can't find class " << to_print(classType);
            return mlir::failure();
        }

        if (classInfo->isAbstract)
        {
            emitError(location) << TSLANG_CODE(20450) << "Cannot create an instance of an abstract class through a value of '"
                                << to_print(classValue.getType()) << "'";
            return mlir::failure();
        }

        // the arguments, for the constructor the class itself has: a class whose value this can be
        // extends it, and takes what its constructor takes (castToClassValue)
        auto *constructorInfo = classInfo->getHasConstructor() ? classInfo->findMethod(CONSTRUCTOR_NAME) : nullptr;
        if (!constructorInfo && arguments.size() > 0)
        {
            emitError(location) << TSLANG_CODE(20451) << "Expected 0 arguments, but got " << arguments.size();
            return mlir::failure();
        }

        SmallVector<mlir::Value, 4> operands;
        if (constructorInfo)
        {
            if (mlir::failed(mlirGenOperands(arguments, operands, constructorInfo->funcType, genContext, 1/*this params shift*/)))
            {
                emitError(location) << TSLANG_CODE(20302) << "Call constructor: can't resolve values of all parameters";
                return mlir::failure();
            }
        }

        return NewClassInstanceFromClassValue(location, classValue, classInfo, operands, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::NewClassInstanceFromClassValue(mlir::Location location, mlir::Value classValue,
                                                                     ClassInfo::TypePtr classInfo,
                                                                     ArrayRef<mlir::Value> operands,
                                                                     const GenContext &genContext)
    {
        auto classType = classInfo->classType;
        auto *constructorInfo = classInfo->getHasConstructor() ? classInfo->findMethod(CONSTRUCTOR_NAME) : nullptr;

        // allocate: the class's own `.new`, which sets its vtable
        auto newFuncType = getFunctionType({}, {classType}, false);
        auto newFunc = builder.create<mlir_ts::CastOp>(location, newFuncType, classValuePart(location, classValue, 1));
        auto callNewOp = builder.create<mlir_ts::CallIndirectOp>(location, newFunc, mlir::ValueRange{});
        callNewOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        callNewOp->setAttr(OWN_FRESH_RESULT_ATTR_NAME, builder.getUnitAttr());
        auto instance = callNewOp.getResult(0);

        // construct: its constructor, when it has one
        auto constructorPart = classValuePart(location, classValue, 2);
        CAST_A(hasConstructor, location, getBooleanType(), constructorPart, genContext);
        // the instance first, as a method's `this` (which the call borrows), then the arguments as a
        // call of the constructor takes them: cast to its parameters, optional ones left out undefined,
        // a rest parameter packed into its array
        auto constructorFuncType = constructorInfo ? constructorInfo->funcType : getFunctionType({classType}, {}, false);
        auto failed = false;
        builder.create<mlir_ts::IfOp>(
            location, hasConstructor, [&](mlir::OpBuilder &opBuilder, mlir::Location loc) {
                auto constructorFunc = builder.create<mlir_ts::CastOp>(location, constructorFuncType, constructorPart);
                SmallVector<mlir::Value, 4> callOperands(operands.begin(), operands.end());
                auto result = mlirGenCallFunction(location, constructorFuncType, constructorFunc, instance, callOperands, genContext);
                failed = mlir::failed(result);
                builder.create<mlir_ts::ResultOp>(loc);
            });
        if (failed)
        {
            return mlir::failure();
        }

        return instance;
    }

    // A value of a constructor type whose result is not one class (`new (s: number) => Shape` of an interface, #1195) is
    // a function: `C..new_as.<hash>`, one per class and constructor type, made of the class value of C
    // (mlirGenClassValue) and NewClassInstanceFromClassValue, and returning the instance cast to the type's result.
    // The value was an error ("a value of the constructor type ... is not supported"), and `new c(s)` of one
    // "'new' on a value of type ... is not supported: it is not a class".
    ValueOrLogicalResult MLIRGenImpl::mlirGenConstructorFactory(mlir::Location location, mlir_ts::ClassType classType,
                                                                mlir_ts::ConstructFunctionType constructType,
                                                                const GenContext &genContext)
    {
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        if (!classInfo)
        {
            emitError(location) << TSLANG_CODE(20309) << "Can't find class " << to_print(classType);
            return mlir::failure();
        }

        if (classInfo->isAbstract)
        {
            emitError(location) << TSLANG_CODE(20450) << "Cannot create an instance of an abstract class through a value of '"
                                << to_print(constructType) << "'";
            return mlir::failure();
        }

        if (classInfo->holdsCaptures())
        {
            emitClassHoldsCaptures(location, classInfo, to_print(constructType));
            return mlir::failure();
        }

        auto funcType = getFunctionType(constructType.getInputs(), constructType.getResults(), constructType.isVarArg());

        std::string typeText;
        {
            llvm::raw_string_ostream os(typeText);
            os << constructType;
        }

        auto name = (classType.getName().getValue() + "..new_as." + llvm::utohexstr(llvm::hash_value(typeText))).str();

        auto existing = lookupModuleSymbol<mlir_ts::FuncOp>(name);
        // one a discovery run left without its body (GenContext::clean) is made again
        if (existing && existing.isDeclaration())
        {
            forgetModuleSymbol(existing);
            existing->erase();
            existing = mlir_ts::FuncOp();
        }

        if (!existing)
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());

            // a function of its own, made wherever the class is first given: the scopes of the function that gives it
            // are not its own
            GenContext funcGenContext(genContext);
            funcGenContext.clearScopeVars();
            funcGenContext.thisType = nullptr;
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
                location, name, name, funcType,
                [&](mlir::Location location, const GenContext &genContext) -> mlir::LogicalResult {
                    auto funcOp = genContext.funcOp;
                    auto arguments = funcOp.getBody().front().getArguments();
                    auto classValue = mlirGenClassValue(location, classType, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(classValue)

                    // a constructor may take fewer parameters than the type gives (`new (s: number) => Shape` of a class
                    // without a constructor of its own), as TypeScript allows: the rest are not passed
                    auto *constructorInfo = classInfo->getHasConstructor() ? classInfo->findMethod(CONSTRUCTOR_NAME) : nullptr;
                    size_t taken = arguments.size();
                    if (!constructorInfo)
                    {
                        taken = 0;
                    }
                    else if (!constructorInfo->funcType.isVarArg())
                    {
                        // its first parameter is `this`
                        taken = std::min<size_t>(taken, constructorInfo->funcType.getInputs().size() - 1);
                    }

                    SmallVector<mlir::Value, 4> operands(arguments.begin(), arguments.begin() + taken);
                    auto instance = NewClassInstanceFromClassValue(location, V(classValue), classInfo, operands, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(instance)

                    // returned as a `return` statement returns it (mlirGen(ReturnStatement)): cast to the type's result,
                    // retained for the caller, then the scope's exit
                    mlir::Value expressionValue = V(instance);
                    EXIT_IF_FAILED(castToDeclaredReturnType(location, expressionValue, genContext))
                    mlirGenRetainCaptured(location, mlir::ValueRange{expressionValue}, /*atLastUse=*/true);
                    EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::FullStack, {}, &genContext));
                    return mlirGenReturnValue(location, expressionValue, false, genContext);
                },
                funcGenContext);
            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            // each module that gives the class makes its own, so it is the module's alone: two defining it would
            // fail to link (LNK2005), as the throwing method stubs did (TSLANG 243)
            if (auto factoryOp = lookupModuleSymbol<mlir_ts::FuncOp>(name))
            {
                factoryOp->setAttr("internal_linkage", builder.getUnitAttr());
            }
        }

        auto factory = builder.create<mlir_ts::SymbolRefOp>(location, funcType,
                                                            mlir::FlatSymbolRefAttr::get(builder.getContext(), name));
        return V(builder.create<mlir_ts::CastOp>(location, constructType, factory));
    }

    ValueOrLogicalResult MLIRGenImpl::NewClassInstanceFromClassValueUnion(mlir::Location location, mlir::Value classValues,
                                                                          NodeArray<Expression> arguments,
                                                                          const GenContext &genContext)
    {
        auto unionType = mlir::cast<mlir_ts::UnionType>(classValues.getType());

        // every member a class TypeScript lets `new` make: none of them abstract
        SmallVector<mlir::Type> members;
        SmallVector<ClassInfo::TypePtr> memberClassInfos;
        SmallVector<mlir::Type> instanceTypes;
        auto nullable = false;
        for (auto member : unionType.getTypes())
        {
            // `| null`, `| undefined`: checked below, before anything is made
            if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member))
            {
                nullable = true;
                continue;
            }

            auto classType = mlir::cast<mlir_ts::ClassType>(mlir::cast<mlir_ts::ClassValueType>(member).getClassType());
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            if (!classInfo)
            {
                emitError(location) << TSLANG_CODE(20309) << "Can't find class " << to_print(classType);
                return mlir::failure();
            }

            if (classInfo->isAbstract)
            {
                emitError(location) << TSLANG_CODE(20452) << "Cannot create an instance of an abstract class through a value of '"
                                    << to_print(unionType) << "': '" << to_print(classType) << "' is abstract";
                return mlir::failure();
            }

            members.push_back(member);
            memberClassInfos.push_back(classInfo);
            instanceTypes.push_back(classType);
        }

        // the arguments are generated once, before the class is known: every member's constructor has
        // to take the same, as a subclass's value given as its base's must (castToClassValue)
        auto parametersOf = [&](ClassInfo::TypePtr info) {
            auto *constructorInfo = info->getHasConstructor() ? info->findMethod(CONSTRUCTOR_NAME) : nullptr;
            return constructorInfo ? constructorInfo->funcType.getInputs().drop_front() : llvm::ArrayRef<mlir::Type>();
        };
        auto *firstConstructorInfo = memberClassInfos.front()->getHasConstructor()
                                         ? memberClassInfos.front()->findMethod(CONSTRUCTOR_NAME)
                                         : nullptr;
        auto parameters = parametersOf(memberClassInfos.front());
        for (auto classInfo : memberClassInfos)
        {
            if (parametersOf(classInfo) != parameters)
            {
                emitError(location) << TSLANG_CODE(20453) << "Cannot create an instance through a value of '" << to_print(unionType)
                                    << "': the constructors of '" << to_print(memberClassInfos.front()->classType)
                                    << "' and '" << to_print(classInfo->classType) << "' take different arguments";
                return mlir::failure();
            }
        }

        if (!firstConstructorInfo && arguments.size() > 0)
        {
            emitError(location) << TSLANG_CODE(20451) << "Expected 0 arguments, but got " << arguments.size();
            return mlir::failure();
        }

        SmallVector<mlir::Value, 4> operands;
        if (firstConstructorInfo)
        {
            if (mlir::failed(mlirGenOperands(arguments, operands, firstConstructorInfo->funcType, genContext, 1/*this params shift*/)))
            {
                emitError(location) << TSLANG_CODE(20302) << "Call constructor: can't resolve values of all parameters";
                return mlir::failure();
            }
        }

        // `| null`, `| undefined`: after the arguments, as JavaScript asks whether it has a constructor
        if (nullable && mlir::failed(mlirGenClassValuePresent(location, classValues, genContext)))
        {
            return mlir::failure();
        }

        // members laid out as one (a union merged into a single class value) have no tag to tell them apart
        mlir::Type baseType;
        if (!mth.isUnionTypeNeedsTag(location, unionType, baseType))
        {
            if (!isa<mlir_ts::ClassValueType>(baseType))
            {
                emitError(location) << TSLANG_CODE(20454) << "Cannot create an instance through a value of '" << to_print(unionType) << "'";
                return mlir::failure();
            }

            auto classValue = builder.create<mlir_ts::CastOp>(location, baseType, classValues);
            auto baseClassType = mlir::cast<mlir_ts::ClassType>(mlir::cast<mlir_ts::ClassValueType>(baseType).getClassType());
            auto baseClassInfo = getClassInfoByFullName(baseClassType.getName().getValue());
            if (!baseClassInfo)
            {
                emitError(location) << TSLANG_CODE(20309) << "Can't find class " << to_print(baseClassType);
                return mlir::failure();
            }

            return NewClassInstanceFromClassValue(location, classValue, baseClassInfo, operands, genContext);
        }

        // Every class value is laid out alike ({vtable, .new, constructor, rtti}), and a union's tag
        // names a layout, not a class: it can't tell the members apart, and needn't. `.new` and the
        // constructor are read from the value, so the class it holds is made whichever member it is
        // read as; their constructors take the same arguments (above).
        auto resultType = mth.getUnionTypeWithMerge(location, instanceTypes);
        auto classValue = builder.create<mlir_ts::GetValueFromUnionOp>(location, members.front(), classValues);
        auto instance = NewClassInstanceFromClassValue(location, classValue, memberClassInfos.front(), operands, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(instance)
        if (V(instance).getType() == resultType)
        {
            return instance;
        }

        return cast(location, resultType, V(instance), genContext);
    }

    bool MLIRGenImpl::unionMethodMembers(mlir::Location location, mlir_ts::UnionType unionType, StringRef name,
                                         SmallVectorImpl<ClassInfo::TypePtr> &memberClassInfos)
    {
        for (auto member : unionType.getTypes())
        {
            // `A | B | null`: a call of a member of null is null's own fault, as it is of `A | null`
            if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member))
            {
                continue;
            }

            auto classType = dyn_cast<mlir_ts::ClassType>(member);
            if (!classType)
            {
                return false;
            }

            // the class an object is of is asked of its vtable: a @value or @cpp class's has none to ask
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            if (!classInfo || classInfo->isValue || classInfo->isCppVTable)
            {
                return false;
            }

            auto *methodInfo = classInfo->findMethod(name);
            if (!methodInfo || methodInfo->isStatic || !methodInfo->funcType || mth.isGenericType(methodInfo->funcType)
                || methodInfo->declaredFuncType)
            {
                return false;
            }

            // (their parameters may differ: unionMethodArguments)
            if (methodInfo->funcType.getResults().size() > 1)
            {
                return false;
            }

            memberClassInfos.push_back(classInfo);
        }

        // a subclass before its bases: without a tag the object is asked whether it is an instance of
        // each in turn, and an instance of C extending B is one of B too
        auto depthOf = [](ClassInfo::TypePtr info) {
            auto depth = 0;
            for (; !info->baseClasses.empty(); info = info->baseClasses.front())
            {
                depth++;
            }

            return depth;
        };
        std::stable_sort(memberClassInfos.begin(), memberClassInfos.end(),
                         [&](ClassInfo::TypePtr a, ClassInfo::TypePtr b) { return depthOf(a) > depthOf(b); });

        return memberClassInfos.size() > 1;
    }

    // What the arguments of a call of a method of each of these classes are made for (`v.m(3)` of `m(x: number)` and `m(x: number,
    // y = 50)`): the methods' parameters where they are alike, or what each of them takes. With unlike parameters the first
    // class's method was called, whichever object it was (#2958). Null where no argument suits all
    mlir_ts::FunctionType MLIRGenImpl::unionMethodArguments(ArrayRef<ClassInfo::TypePtr> memberClassInfos, StringRef name, size_t count)
    {
        auto first = memberClassInfos.front()->findMethod(name)->funcType;
        if (llvm::all_of(memberClassInfos, [&](ClassInfo::TypePtr classInfo) {
                auto funcType = classInfo->findMethod(name)->funcType;
                return funcType.getInputs().drop_front() == first.getInputs().drop_front() && funcType.isVarArg() == first.isVarArg();
            }))
        {
            return first;
        }

        SmallVector<mlir::Type> inputs{first.getInput(0)};
        for (size_t index = 1; index <= count; index++)
        {
            SmallVector<mlir::Type> taken;
            for (auto classInfo : memberClassInfos)
            {
                auto funcType = classInfo->findMethod(name)->funcType;
                auto types = funcType.getInputs();
                auto restType = funcType.isVarArg() ? dyn_cast<mlir_ts::ArrayType>(types.back()) : mlir_ts::ArrayType();
                if (funcType.isVarArg() && !restType)
                {
                    return {};
                }

                if (index + (restType ? 1 : 0) < types.size())
                {
                    taken.push_back(types[index]);
                }
                else if (restType)
                {
                    taken.push_back(restType.getElementType());
                }
            }

            if (taken.empty())
            {
                break;
            }

            // (or a part of one: a number of `number | undefined` and `number | null`)
            SmallVector<mlir::Type> candidates(taken);
            for (auto type : taken)
            {
                auto present = mth.stripOptionalType(type);
                candidates.push_back(present);
                if (auto unionType = dyn_cast<mlir_ts::UnionType>(present))
                {
                    llvm::append_range(candidates, unionType.getTypes());
                }
            }

            // (a number for an integer and a number: the call converts it)
            std::function<bool(mlir::Type, mlir::Type)> suits = [&](mlir::Type type, mlir::Type other) {
                auto present = mth.stripOptionalType(other);
                // (a number[] for a (number | string)[], converted as one given for it alone is, #3099)
                auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
                if (auto otherArrayType = dyn_cast<mlir_ts::ArrayType>(present); arrayType && otherArrayType && type != other)
                {
                    return suits(arrayType.getElementType(), otherArrayType.getElementType());
                }

                auto isPresent = !isa<mlir_ts::OptionalType>(type) || isa<mlir_ts::OptionalType>(other);
                return type == other || givenFitsCallbackParameter(type, other)
                    || (isPresent && isa<mlir_ts::NumberType>(mth.stripOptionalType(type)) && mth.isNumericType(present)
                        && present != getBooleanType());
            };
            auto suitsAll = llvm::find_if(candidates, [&](mlir::Type type) {
                return llvm::all_of(taken, [&](mlir::Type other) { return suits(type, other); });
            });
            if (suitsAll == candidates.end())
            {
                return {};
            }

            inputs.push_back(*suitsAll);
        }

        return mlir_ts::FunctionType::get(builder.getContext(), inputs, first.getResults(), false);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenUnionMethodCall(mlir::Location location, mlir::Value funcResult,
                                                             mlir::Value unionValue, StringRef name,
                                                             CallExpression callExpression, const GenContext &genContext)
    {
        auto unionType = mlir::cast<mlir_ts::UnionType>(unionValue.getType());
        SmallVector<ClassInfo::TypePtr> memberClassInfos;
        if (!unionMethodMembers(location, unionType, name, memberClassInfos))
        {
            emitError(location) << TSLANG_CODE(20455) << "can't call '" << name << "' of '" << to_print(unionType) << "'";
            return mlir::failure();
        }

        // the method read through the first member, for the access: not called, nothing uses it
        std::function<void(mlir::Operation *)> eraseUnused = [&](mlir::Operation *op) {
            if (!op || !op->use_empty())
            {
                return;
            }

            SmallVector<mlir::Operation *> operandOps;
            for (auto operand : op->getOperands())
            {
                if (operand != unionValue)
                {
                    operandOps.push_back(operand.getDefiningOp());
                }
            }

            op->erase();
            for (auto *operandOp : operandOps)
            {
                eraseUnused(operandOp);
            }
        };
        eraseUnused(funcResult.getDefiningOp());

        // the arguments once, for the parameters every member's method takes
        auto argumentsType = unionMethodArguments(memberClassInfos, name, callExpression->arguments.size());
        auto sameParameters = argumentsType && llvm::all_of(memberClassInfos, [&](ClassInfo::TypePtr classInfo) {
            auto funcType = classInfo->findMethod(name)->funcType;
            return funcType.getInputs().drop_front() == argumentsType.getInputs().drop_front()
                && funcType.isVarArg() == argumentsType.isVarArg();
        });
        if (!argumentsType || (!sameParameters && llvm::any_of(callExpression->arguments, [](auto argument) {
                return argument == SyntaxKind::SpreadElement; })))
        {
            emitError(location) << TSLANG_CODE(20455) << "can't call '" << name << "' of '" << to_print(unionType)
                                << "': no argument suits the parameters of each";
            return mlir::failure();
        }

        SmallVector<mlir::Value, 4> operands;
        if (mlir::failed(mlirGenOperands(callExpression->arguments, operands, argumentsType, genContext, 1/*this*/)))
        {
            return mlir::failure();
        }

        SmallVector<mlir::Type> resultTypes;
        for (auto classInfo : memberClassInfos)
        {
            auto results = classInfo->findMethod(name)->funcType.getResults();
            if (!results.empty() && !isa<mlir_ts::VoidType>(results.front()))
            {
                resultTypes.push_back(results.front());
            }
        }

        auto hasResult = !resultTypes.empty();
        auto resultType = hasResult ? mth.getUnionTypeWithMerge(location, resultTypes) : mlir::Type();
        // (and undefined, of one that returns nothing)
        if (hasResult && resultTypes.size() < memberClassInfos.size() && !isa<mlir_ts::OptionalType>(resultType))
        {
            resultType = getOptionalType(resultType);
        }

        // the class of the object is asked of it, as `instanceof` asks: a union's tag names a member's
        // layout, which every class shares (a pointer), so it can't tell A from B
        mlir::Type baseType;
        auto tagged = mth.isUnionTypeNeedsTag(location, unionType, baseType);
        auto holdsMember = [&](size_t index) -> ValueOrLogicalResult {
            auto classType = memberClassInfos[index]->classType;
            mlir::Value object = tagged
                ? builder.create<mlir_ts::GetValueFromUnionOp>(location, classType, unionValue).getResult()
                : unionValue;
            auto thisPtr = builder.create<mlir_ts::CastOp>(location, getOpaqueType(), object);
            auto classRef = builder.create<mlir_ts::ClassRefOp>(
                location, classType, mlir::FlatSymbolRefAttr::get(builder.getContext(), classType.getName().getValue()));
            return mlirGenInstanceOfOpaque(location, thisPtr, classRef, genContext);
        };

        // the method of member `index`, called on the union's value as it
        auto callOfMember = [&](size_t index) -> ValueOrLogicalResult {
            auto classType = memberClassInfos[index]->classType;
            mlir::Value memberValue = tagged
                ? builder.create<mlir_ts::GetValueFromUnionOp>(location, classType, unionValue).getResult()
                : builder.create<mlir_ts::CastOp>(location, classType, unionValue).getResult();
            auto method = mlirGenPropertyAccessExpression(location, memberValue, name, false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(method)
            SmallVector<mlir::Value, 4> callOperands(operands.begin(), operands.end());
            // (one that takes fewer)
            auto methodType = memberClassInfos[index]->findMethod(name)->funcType;
            if (!sameParameters && !methodType.isVarArg() && callOperands.size() + 1 > methodType.getNumInputs())
            {
                callOperands.truncate(methodType.getNumInputs() - 1);
            }

            // (an array of fewer types than this one takes: converted element by element)
            auto declaredCount = methodType.getNumInputs() - 1 - (methodType.isVarArg() ? 1 : 0);
            for (auto [position, operand] : llvm::enumerate(callOperands))
            {
                auto parameterType = position < declaredCount ? mth.stripOptionalType(methodType.getInput(position + 1)) : mlir::Type();
                if (isa_and_nonnull<mlir_ts::ArrayType>(parameterType) && isa<mlir_ts::ArrayType>(operand.getType())
                    && operand.getType() != parameterType)
                {
                    auto converted = cast(location, parameterType, operand, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(converted)
                    operand = V(converted);
                }
            }

            auto result = mlirGenCallExpression(location, V(method), callExpression->typeArguments, callOperands, genContext);
            EXIT_IF_FAILED(result)
            if (!hasResult)
            {
                return mlir::success();
            }

            if (!result.value)
            {
                return V(builder.create<mlir_ts::OptionalUndefOp>(location, resultType));
            }

            if (V(result).getType() == resultType)
            {
                return result;
            }

            return cast(location, resultType, V(result), genContext);
        };

        std::function<ValueOrLogicalResult(size_t)> callOf = [&](size_t index) -> ValueOrLogicalResult {
            if (index + 1 == memberClassInfos.size())
            {
                return callOfMember(index);
            }

            auto holds = holdsMember(index);
            EXIT_IF_FAILED_OR_NO_VALUE(holds)

            auto ifOp = hasResult ? builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{resultType}, V(holds), true)
                                  : builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{}, V(holds), true);

            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            // without a result the branches have their terminators already: the call goes before them
            auto thenValue = callOfMember(index);
            EXIT_IF_FAILED(thenValue)
            if (hasResult)
            {
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(thenValue)});
            }

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto elseValue = callOf(index + 1);
            EXIT_IF_FAILED(elseValue)
            if (hasResult)
            {
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});
            }

            builder.setInsertionPointAfter(ifOp);
            if (!hasResult)
            {
                return mlir::success();
            }

            return V(ifOp.getResults().front());
        };

        return callOf(0);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenUnionFieldRead(mlir::Location location, mlir::Value unionValue,
                                                            StringRef name, const GenContext &genContext, CallExpression called,
                                                            mlir::Value written)
    {
        auto unionType = dyn_cast<mlir_ts::UnionType>(unionValue.getType());
        if (!unionType)
        {
            return mlir::Value();
        }

        mlir::Type baseType;
        if (!mth.isUnionTypeNeedsTag(location, unionType, baseType))
        {
            return mlir::Value();
        }

        auto hasTextOrArray = false;
        // the members a value may be: shapes and interfaces told apart by the tag, classes by instanceof
        // (every class has the same layout id), a subclass before its bases
        SmallVector<mlir::Type> members;
        auto depthOf = [&](mlir::Type type) {
            auto depth = 0;
            if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
            {
                for (auto info = getClassInfoByFullName(classType.getName().getValue());
                     info && !info->baseClasses.empty(); info = info->baseClasses.front())
                {
                    depth++;
                }
            }

            return depth;
        };

        for (auto member : unionType.getTypes())
        {
            if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member))
            {
                continue;
            }

            if (auto classType = dyn_cast<mlir_ts::ClassType>(member))
            {
                auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                if (!classInfo || classInfo->isValue || classInfo->isCppVTable)
                {
                    return mlir::Value();
                }
            }
            // the length of a text or an array (`v.length` of `string | number[]`): read as the first member's, it was wrong for
            // the others, or not compiled (#2957)
            else if (name == LENGTH_FIELD_NAME && isa<mlir_ts::StringType, mlir_ts::ArrayType>(mth.stripLiteralType(member)))
            {
                hasTextOrArray = true;
            }
            // (an object type over a tuple as the tuple is: object-literal references)
            else if (!isa<mlir_ts::TupleType, mlir_ts::InterfaceType>(objectTypesAsTuples(member)))
            {
                return mlir::Value();
            }

            members.push_back(member);
        }

        if (members.size() < 2)
        {
            return mlir::Value();
        }

        // shapes alike up to the field (`{kind: "a", n} | {kind: "b", s}` reading `kind`) are read as the first,
        // whichever the value is
        auto nameAttr = builder.getStringAttr(name);
        auto alikeUpToField = [&]() {
            auto first = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(members.front()));
            if (!first)
            {
                return false;
            }

            auto index = first.getIndex(nameAttr);
            if (index < 0)
            {
                return false;
            }

            for (auto member : members)
            {
                auto tuple = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(member));
                if (!tuple || tuple.getIndex(nameAttr) != index)
                {
                    return false;
                }

                for (auto fieldIndex = 0; fieldIndex <= index; fieldIndex++)
                {
                    auto type = mth.stripLiteralType(tuple.getFields()[fieldIndex].type);
                    if (type != mth.stripLiteralType(first.getFields()[fieldIndex].type))
                    {
                        return false;
                    }
                }
            }

            return true;
        };

        if (alikeUpToField())
        {
            return mlir::Value();
        }

        // (what is no class first: what is left is an object of a class, which can be asked for its class)
        std::stable_sort(members.begin(), members.end(), [&](mlir::Type a, mlir::Type b) {
            auto isClassA = isa<mlir_ts::ClassType>(a);
            return isClassA != isa<mlir_ts::ClassType>(b) ? !isClassA : depthOf(a) > depthOf(b);
        });

        // a field some shapes have and another has not (`v.msg` of `{ valid } | { valid; msg }`, read where the value is
        // narrowed to one that has it in ways not followed here - `switch (true)` clauses, a truthy discriminant): read
        // from the members that have it, and the type's empty value for one that has not (TypeScript has `undefined`).
        // It was read as the first member that has it, whichever the value was: past the end of a smaller one (TSLANG 194)
        auto hasField = [&](mlir::Type member) {
            auto tuple = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(member));
            return !tuple || tuple.getIndex(nameAttr) >= 0;
        };
        auto someLack = llvm::any_of(members, [&](mlir::Type member) { return !hasField(member); })
            && llvm::any_of(members, [&](mlir::Type member) { return isa<mlir_ts::TupleType>(objectTypesAsTuples(member)) && hasField(member); });

        // the field's type in each member: a field every member has, not a method
        SmallVector<mlir::Type> fieldTypes;
        for (auto member : members)
        {
            if (someLack && !hasField(member))
            {
                continue;
            }

            auto memberValue = builder.create<mlir_ts::GetValueFromUnionOp>(location, member, unionValue);
            auto fieldType = evaluateProperty(location, memberValue, name.str(), genContext);
            // (nor an array method of a tuple, `x.slice(1)` of `[number, string] | [number, string, string]`: an
            // extension function, called on the object, not a value to merge, TSLANG 191)
            if (!fieldType || isa<mlir_ts::ExtensionFunctionType>(fieldType))
            {
                return mlir::Value();
            }

            fieldTypes.push_back(fieldType);
        }

        // a function of each (`o.run()` of `{ run: () => string } | { run: () => number }`): one that can be called as any of
        // them, given by the member the value holds. Read as the first member's, a text was a number (#2686). A method of
        // classes only is dispatched where it is called (mlirGenUnionMethodCall)
        auto isFunction = [](mlir::Type type) {
            return isa<mlir_ts::FunctionType, mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType>(type);
        };
        mlir::Type functionType;
        if (llvm::any_of(fieldTypes, isFunction))
        {
            // (a field of each that holds a function is read as any field is: `v.f()` of two classes stopped the compiler, #2957)
            SmallVector<ClassInfo::TypePtr> classesOfMethod;
            if (!llvm::all_of(fieldTypes, isFunction) || unionMethodMembers(location, unionType, name, classesOfMethod))
            {
                return mlir::Value();
            }

            functionType = mth.getMergedFunctionType(fieldTypes);
            if (!functionType)
            {
                // the same parameters and results, of another kind (a class's method and a literal's function)
                functionType = fieldTypes.front();
                for (auto fieldType : llvm::drop_begin(fieldTypes))
                {
                    auto merged = fieldType == functionType;
                    functionType = merged ? functionType : mth.mergeFuncTypes(functionType, fieldType, merged);
                    if (!merged)
                    {
                        return mlir::Value();
                    }
                }
            }

            if (!isa<mlir_ts::HybridFunctionType>(functionType))
            {
                return mlir::Value();
            }
        }

        auto resultType = written ? mlir::Type() : functionType ? functionType : mth.getUnionTypeWithMerge(location, fieldTypes);

        // called: the arguments once, for the parameters of the one that takes the most
        SmallVector<mlir::Value, 4> operands;
        if (called)
        {
            auto calledType = functionType ? mth.GetFunctionType(functionType) : mlir_ts::FunctionType();
            if (!calledType)
            {
                return mlir::failure();
            }

            EXIT_IF_FAILED(mlirGenOperands(called->arguments, operands, calledType, genContext))
            resultType = calledType.getNumResults() > 0 && !isa<mlir_ts::VoidType>(calledType.getResult(0)) ? calledType.getResult(0)
                                                                                                           : mlir::Type();
        }

        // (a call that gives nothing, from the last thing in a branch that has its terminator)
        auto callOfMember = [&](mlir::Type member) -> ValueOrLogicalResult {
            auto memberValue = builder.create<mlir_ts::GetValueFromUnionOp>(location, member, unionValue);
            auto function = mlirGenPropertyAccessExpression(location, memberValue, name, false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(function)
            auto parameters = mth.GetFunctionType(V(function).getType()).getInputs().size()
                - (isa<mlir_ts::BoundFunctionType>(V(function).getType()) ? 1 : 0);
            SmallVector<mlir::Value, 4> callOperands(ArrayRef<mlir::Value>(operands).take_front(parameters));
            auto result = mlirGenCallExpression(location, V(function), called->typeArguments, callOperands, genContext);
            EXIT_IF_FAILED(result)
            if (!resultType)
            {
                return mlir::success();
            }

            mlir::Value value = result.value ? V(result) : getUndefined(location);
            return value.getType() == resultType ? ValueOrLogicalResult(value) : cast(location, resultType, value, genContext);
        };

        // (a class is asked for when what is no class is not what the union holds: that is no object to ask, #2707)
        auto holdsMember = [&](mlir::Type member) -> ValueOrLogicalResult {
            if (auto classType = dyn_cast<mlir_ts::ClassType>(member))
            {
                auto object = builder.create<mlir_ts::GetValueFromUnionOp>(location, classType, unionValue);
                auto thisPtr = builder.create<mlir_ts::CastOp>(location, getOpaqueType(), object);
                auto classRef = builder.create<mlir_ts::ClassRefOp>(
                    location, classType, mlir::FlatSymbolRefAttr::get(builder.getContext(), classType.getName().getValue()));
                return mlirGenInstanceOfOpaque(location, thisPtr, classRef, genContext);
            }

            auto tag = builder.create<mlir_ts::GetTypeInfoFromUnionOp>(location, getStringType(), unionValue);
            return V(builder.create<mlir_ts::IsTypeTagOfOp>(location, getBooleanType(), tag, mlir::TypeAttr::get(member)));
        };

        auto readOfMember = [&](mlir::Type member) -> ValueOrLogicalResult {
            if (someLack && !hasField(member))
            {
                return resultType ? ValueOrLogicalResult(V(builder.create<mlir_ts::DefaultOp>(location, resultType)))
                                  : ValueOrLogicalResult(mlir::success());
            }

            if (called)
            {
                return callOfMember(member);
            }

            if (written)
            {
                auto memberValue = builder.create<mlir_ts::GetValueFromUnionOp>(location, member, unionValue);
                auto place = mlirGenPropertyAccessExpression(location, memberValue, name, false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(place)
                auto saved = mlirGenSaveLogicOneItem(location, V(place), written, genContext);
                EXIT_IF_FAILED(saved)
                return mlir::success();
            }

            auto memberValue = builder.create<mlir_ts::GetValueFromUnionOp>(location, member, unionValue);
            auto value = mlirGenPropertyAccessExpression(location, memberValue, name, false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(value)
            if (V(value).getType() == resultType)
            {
                return value;
            }

            // an `unknown` field, read as the `any` box it is, given to a union with `unknown` in it (`string |
            // number | unknown`): it is that member ("'ts.Cast' op type ['!ts.any'] can't be stored in", TSLANG 191)
            if (auto resultUnion = dyn_cast<mlir_ts::UnionType>(mth.stripOptionalType(resultType));
                resultUnion && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(V(value).getType()))
            {
                for (auto subType : resultUnion.getTypes())
                {
                    if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(subType))
                    {
                        auto memberValue = V(value);
                        if (memberValue.getType() != subType)
                        {
                            CAST(memberValue, location, subType, memberValue, genContext);
                        }

                        mlir::Value unionValue = builder.create<mlir_ts::CastOp>(location, resultUnion, memberValue);
                        if (resultUnion == resultType)
                        {
                            return unionValue;
                        }

                        return cast(location, resultType, unionValue, genContext);
                    }
                }
            }

            return cast(location, resultType, V(value), genContext);
        };

        std::function<ValueOrLogicalResult(size_t)> readOf = [&](size_t index) -> ValueOrLogicalResult {
            if (index + 1 == members.size())
            {
                return readOfMember(members[index]);
            }

            auto holds = holdsMember(members[index]);
            EXIT_IF_FAILED_OR_NO_VALUE(holds)

            auto ifOp = resultType ? builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{resultType}, V(holds), true)
                                   : builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{}, V(holds), true);

            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            auto thenValue = readOfMember(members[index]);
            EXIT_IF_FAILED(thenValue)
            if (resultType)
            {
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(thenValue)});
            }

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto elseValue = readOf(index + 1);
            EXIT_IF_FAILED(elseValue)
            if (resultType)
            {
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(elseValue)});
            }

            builder.setInsertionPointAfter(ifOp);
            return resultType ? ValueOrLogicalResult(V(ifOp.getResults().front())) : ValueOrLogicalResult(mlir::success());
        };

        auto read = readOf(0);
        if (functionType && !called && !read.failed() && read.value)
        {
            unionFunctionReads[V(read)] = {unionValue, name.str()};
        }

        // `v.n = 7` of `v: A | B`: written in the one it holds (mlirGenSaveLogicOneItem), where each is a reference
        if (!called && !written && !read.failed() && read.value && !hasTextOrArray && !someLack
            && llvm::all_of(members, llvm::IsaPred<mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::InterfaceType>))
        {
            if (auto ifOp = V(read).getDefiningOp<mlir_ts::IfOp>())
            {
                ifOp->setAttr(UNION_FIELD_READ_ATTR_NAME, builder.getUnitAttr());
                unionFieldReads[V(read)] = {unionValue, name.str()};
            }
        }

        return read;
    }

    mlir::LogicalResult MLIRGenImpl::checkOverrideResultFacts(mlir::Location location, ClassInfo::TypePtr classInfo,
                                                              ClassMethodMemberInfo &member)
    {
        if (compileOptions.memoryModel != MemoryModelOwn || member.isStatic || member.isConstructor)
        {
            return mlir::success();
        }

        auto index = classInfo->getMethodIndex(member.methodName);
        if (index < 0)
        {
            return mlir::success();
        }

        auto saysBorrow = [](const MethodInfo &method) {
            return method.ownLendsMask != 0 || !method.ownBorrows.empty() || method.ownRecord || method.ownReturnsThis;
        };

        auto &method = classInfo->methods[index];
        if (!saysBorrow(method))
        {
            return mlir::success();
        }

        // the nearest base that has the method
        std::function<ClassInfo::TypePtr(ClassInfo::TypePtr)> overridden = [&](ClassInfo::TypePtr of) -> ClassInfo::TypePtr {
            for (auto &baseClass : of->baseClasses)
            {
                if (baseClass->getMethodIndex(member.methodName) >= 0)
                {
                    return baseClass;
                }

                if (auto found = overridden(baseClass))
                {
                    return found;
                }
            }

            return nullptr;
        };

        auto baseClass = overridden(classInfo);
        if (!baseClass)
        {
            return mlir::success();
        }

        auto &baseMethod = baseClass->methods[baseClass->getMethodIndex(member.methodName)];
        if (baseMethod.isStatic || saysBorrow(baseMethod))
        {
            return mlir::success();
        }

        emitError(location) << TSLANG_CODE(20456) << "method '" << member.methodName << "' returns a borrow ('@lends', '@borrows', '@record' or "
                            << "the result type 'this'), but the method of '" << baseClass->name
                            << "' it overrides does not: under -mm=own a call through '" << baseClass->name
                            << "' takes the result for its own";
        return mlir::failure();
    }

} // namespace mlirgen
} // namespace typescript
